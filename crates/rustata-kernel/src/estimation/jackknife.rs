//! The `jackknife` prefix.
//!
//! Black-box Stata 19.5: the command runs once on the rows of `if` and `in`, then once without each
//! unit: a row of `e(sample)`, or of these rows if the command posts none, or a cluster of them.
//! The data stay as they are, and every run gets its rows through an `if` condition. So lags see
//! the rows that are left out, a program that ignores `if` has no variance, and what a program does
//! to the data stays. The replicates are held as `float`, or as `double` if an option asks for it.
//! `saving()` writes them to a file, and `keep` adds a variable with the pseudovalues.
//!
//! The command gets its weight as a variable. Without a unit, the others stand for it: their
//! `pweight` grows by N/(N-1). An `fweight` counts equal units, so a run lowers the weight of one
//! unit by 1 and counts as often as this unit does.

use std::collections::BTreeSet;

use crate::byte_text::truncate_label_bytes;
use crate::commands::{
    extract_if_in, is_reserved_stata_name, is_valid_stata_name_syntax, parse_options,
    resolve_varlist_repeats, split_options,
};
use crate::dataset::{
    ColumnData, MAX_STATA_FLOAT, PackedLong, StataDataset, StataNum, StataStorageType,
    StataVariable,
};
use crate::estimation::bootstrap::{
    ExpItem, KeyAtom, Replicated, SavingSpec, Stat, StatSource, bits, canonical_bootstrap_cmdname,
    check_base_outcome, command_cluster, command_options, condition_rows, counts_all,
    drop_only_equation, evaluate_stats, find_bars, find_top_level, from_bits, group_rows,
    joint_level, leaves_out_the_same, left_out, name_expressions, parse_exp_list, posted_command,
    posted_stripes, quoted_list, resolve_stats, row_key, row_matrix, shows_ratios,
    split_bootstrap_command, split_top_tokens, split_weight, stat_var_label, take_condition,
    version_of_command,
};
use crate::estimation::ml_common::{aggregate_jackknife, apply_jackknife_weight_adjustment};
use crate::estimation::result::{DisplayOptions, is_level_option, parse_level_option};
use crate::estimation::rolling::save_rolling_dataset;
use crate::estimation::sample::{
    WeightKind, WeightSpec, parse_weight_spec_with_default, refuse_random_weight,
};
use crate::estimation::simulate::{Repeat, add_result, check_file, leading_quote};
use crate::runtime::ado_loader::{OptionToken, scan_syntax_options, split_option_tokens};
use crate::runtime::expr::eval_scalar_expr;
use crate::runtime::expr_ext::{DisplayFormat, NumericKind, parse_display_format};
use crate::runtime::repetitions::{finds_its_own_sample, repeat_all};
use crate::runtime::{begin_sortpreserve, end_sortpreserve};
use crate::session::{
    ProgramClass, ReturnStore, SessionError, StataScalar, StataSession, format_macro_number,
};

const PREFIXES: &str =
    "bootstrap bs jackknife jknife permute simulate statsby rolling stepwise sw nestreg";
/// Options that the prefix hands to the command.
const PASSED_ON: [&str; 8] = ["or", "irr", "rrr", "hr", "shr", "tr", "nohr", "coef"];

/// Commands whose exponentiated coefficients are the same as in Stata. It has none for others.
const WITH_EFORM: &str = "regress logit probit poisson cloglog gnbreg ologit oprobit mlogit glm \
    clogit ivregress zip tobit truncreg rreg anova eivreg";

/// Commands that take all variables if they get none.
const ALL_VARIABLES: &str = "summarize ameans means centile ci inspect codebook correlate pwcorr";

/// Options of built-in commands whose text is an expression or a title, with the shortest name in
/// capitals. A `*` there is no wildcard, and neither is one in an option with quotes.
const NOT_VARIABLES: &str =
    "DERIVative TEXP EForm TItle SUBtitle XTItle YTItle CAPtion NOTE TEXT LEGend";

/// The variable for the factor of each replicate in the sums, if there are weights.
const MULTIPLIER: &str = "__jk_multiplier";

/// Black-box Stata 19.5: they keep the rows with an `fweight` of 0 in `e(sample)`, and post no
/// `e(V)` for a list with just the coefficients.
const MEANS: &str = "mean total proportion";

const LAST_RESULTS: &str = "the last results again; use ereturn display";

fn is_in(words: &str, name: &str) -> bool {
    words.split_whitespace().any(|word| word == name)
}

/// The digits have to fit, and `e` does not go with a comma.
fn is_table_format(format: &str) -> bool {
    use DisplayFormat::{Numeric, Time};
    match parse_display_format(format) {
        Some(Numeric {
            decimals: d, width, ..
        }) if d >= width => false,
        Some(Numeric { kind, comma, .. }) => !comma || kind != NumericKind::Exponential,
        other => matches!(other, Some(Time { .. })),
    }
}

/// The names, wildcards and ranges in a text.
fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_alphanumeric() || "_*?~-".contains(c)))
}

fn finite(variable: &StataVariable, row: usize) -> Option<f64> {
    match variable.data().get_num(row) {
        Some(StataNum::Finite(value)) => Some(value),
        _ => None,
    }
}

/// The replicates of the units, none where a run failed.
struct Replicates {
    values: Vec<Option<Vec<f64>>>,
    /// The factor of each in the sums, missing where the run failed.
    multipliers: Vec<f64>,
    /// How many of them count. With an `fweight`, how many rows.
    n: f64,
}

/// Whether an expression is just `r(name)` or `e(name)` of a matrix.
pub(super) fn is_matrix(session: &StataSession, exp: &str) -> bool {
    let name = |store| exp.trim().strip_prefix(store)?.strip_suffix(')');
    let has = |store: &ReturnStore, name: &str| store.get_matrix(name.trim()).is_some();
    name("r(").is_some_and(|name| has(session.r_returns(), name))
        || name("e(").is_some_and(|name| has(session.e_returns(), name))
}

/// Adds a variable without a label.
fn add_number(
    data: &mut StataDataset,
    name: &str,
    values: impl Iterator<Item = f64>,
    double: bool,
) -> Result<(), SessionError> {
    let values = values.map(StataNum::from_f64);
    let column = if double {
        ColumnData::Double(values.map(StataNum::to_packed_double).collect())
    } else {
        ColumnData::Float(values.map(StataNum::to_packed_float).collect())
    };
    data.add_variable(StataVariable::new(name, column))
}

fn refuse<T>(what: &str) -> Result<T, SessionError> {
    Err(SessionError::not_implemented(format!("jackknife, {what}")))
}

#[derive(Default)]
struct Options {
    clusters: Vec<String>,
    /// The number of observations a run used, by `n()`, `eclass` or `rclass`.
    count: Option<String>,
    level: f64,
    mse: bool,
    noisily: bool,
    title: Option<String>,
    /// The text in `saving()`.
    saving: Option<String>,
    /// The results of a run do not count if this is true.
    reject: Option<String>,
    keep: bool,
    /// The variable for the number of the cluster, which only `keep` adds or replaces.
    idcluster: Option<String>,
    double: bool,
    /// The names of all options.
    given: BTreeSet<String>,
    /// One of `PASSED_ON`.
    ratio: Option<String>,
    display: DisplayOptions,
}

impl Options {
    fn new(text: &str, level: f64) -> Result<Self, SessionError> {
        let mut o = Options {
            level,
            ..Options::default()
        };
        let mut no_dots = false;
        for opt in parse_options(text)? {
            let (name, arg) = (opt.raw_name.as_str(), opt.arg.as_deref());
            let mut count = None;
            let name = match name {
                "noi" => "noisily",
                _ if is_level_option(name) => "level",
                _ if name.len() >= 2 && "cluster".starts_with(name) => "cluster",
                _ if name.len() >= 2 && "saving".starts_with(name) => "saving",
                _ if name.len() >= 2 && "idcluster".starts_with(name) => "idcluster",
                _ if name.len() >= 4 && "double".starts_with(name) => "double",
                "eform" if arg.is_some() => "eform()",
                _ => name,
            };
            // Of two levels, Stata takes one by their order and by `set level`.
            let repeats = is_in("mse nodots eclass rclass noomitted", name);
            if !o.given.insert(name.to_string()) && !repeats {
                return Err(SessionError::syntax(format!("option {name} given twice")));
            }
            if name == "eform()" && arg.is_some_and(|arg| arg.trim().is_empty()) {
                continue;
            }
            let eform = matches!(name, "eform" | "eform()");
            if eform || (PASSED_ON.contains(&name) && arg.is_none()) {
                if o.display.eform || o.ratio.is_some() {
                    return Err(SessionError::syntax("only one of eform(), or, irr, ..."));
                }
                o.display.eform = eform;
                o.ratio = (!eform).then(|| name.to_string());
                continue;
            }
            match (name, arg) {
                ("cluster", Some(vars)) => {
                    o.clusters = vars.split_whitespace().map(str::to_string).collect();
                }
                ("level", arg) => o.level = parse_level_option(arg)?,
                ("n", Some(exp)) => count = Some(exp),
                ("eclass", None) => count = Some("e(N)"),
                ("rclass", None) => count = Some("r(N)"),
                ("mse", None) => o.mse = true,
                ("title", Some(title)) => {
                    o.title = Some(title.to_string()).filter(|title| !title.is_empty());
                }
                ("dots", Some("" | "0")) => no_dots = true,
                ("dots", Some(n)) if n.parse::<u32>().is_ok() => {}
                ("cformat" | "pformat" | "sformat", Some(format)) => {
                    if !format.is_empty() && !is_table_format(format) {
                        return Err(SessionError::runtime(7, format!("invalid format {format}")));
                    }
                }
                ("noisily" | "trace", None) => o.noisily = true,
                ("notable", None) => o.display.notable = true,
                ("noheader", None) => o.display.noheader = true,
                (
                    "nodots" | "dots" | "verbose" | "nolegend" | "header" | "table" | "nodrop"
                    | "nopvalues" | "noomitted" | "coeflegend",
                    None,
                ) => {}
                ("saving", Some(file)) => {
                    o.saving = opt.is_given().then(|| file.to_string());
                }
                ("keep", None) => o.keep = true,
                ("double", None) => o.double = true,
                ("reject", Some(exp)) => o.reject = Some(exp.to_string()).filter(|e| !e.is_empty()),
                ("idcluster", Some(name)) => {
                    o.idcluster = Some(name.trim().to_string()).filter(|name| !name.is_empty());
                }
                ("force" | "noforce", None) => {}
                _ => return Err(SessionError::option_not_allowed(name)),
            }
            if count.is_some() && o.count.is_some() {
                return Err(SessionError::syntax("only one of n(), eclass and rclass"));
            }
            o.count = o.count.or(count.map(str::to_string));
        }
        let both = |yes, no| o.given.contains(yes) && o.given.contains(no);
        let dots = !no_dots && both("dots", "nodots");
        let force = both("force", "noforce");
        if dots || force || both("table", "notable") || both("header", "noheader") {
            return Err(SessionError::syntax("an option and its opposite"));
        }
        Ok(o)
    }
}

/// Takes the weight out of a command or an expression list and reads it.
fn take_weight(text: &str) -> Result<(String, Option<WeightSpec>), SessionError> {
    let (rest, Some(weight)) = split_weight(text)? else {
        return Ok((text.to_string(), None));
    };
    let inner = weight.trim().strip_prefix('[');
    let weight = inner.and_then(|w| w.strip_suffix(']')).unwrap_or(&weight);
    let weight = parse_weight_spec_with_default(weight, WeightKind::Frequency)?;
    // aweights end in r(101) anyway, after the first run.
    if weight.kind != WeightKind::Analytic {
        refuse_random_weight(&weight.expr)?;
    }
    let mut parts = weight.expr.split_whitespace();
    if parts.any(|part| matches!(part, "if" | "in")) {
        return Err(SessionError::syntax("a condition inside a weight"));
    }
    if weight.kind == WeightKind::Importance {
        return refuse("iweights");
    }
    Ok((rest, Some(weight)))
}

/// Puts a blank between a `)` and a `[`. Stata reads `r(m)[1]` as two statistics, `r(m)` and `[1]`,
/// and `e(ll)[2]_b[x]` as `e(ll)` and `[2]_b[x]`. A statistic with a quote stays as it is.
fn split_statistics(list: &str) -> String {
    let mut split = String::new();
    for token in split_top_tokens(list) {
        split.push(' ');
        if token.contains('"') {
            split += &token;
            continue;
        }
        let inner = token
            .strip_prefix('(')
            .and_then(|text| text.strip_suffix(')'));
        if let Some(inner) = inner
            && let Some(colon) = find_top_level(inner, ':')
        {
            let group = split_statistics(&inner[colon + 1..]);
            split += &format!("({}:{group})", &inner[..colon]);
            continue;
        }
        let mut depth = 0;
        for c in token.chars() {
            if c == '[' && depth == 0 && split.ends_with(')') {
                split.push(' ');
            }
            depth += match c {
                '(' | '[' => 1,
                ')' | ']' => -1,
                _ => 0,
            };
            split.push(c);
        }
    }
    split
}

/// An expression with an operator has to stand in parentheses, but `_b[x]/_se[x]` need not.
fn check_operators(list: &str) -> Result<(), SessionError> {
    let has_operator = |token: &String| {
        let named = token.split_once('=').filter(|_| !token.starts_with('('));
        let exp = named.map_or(token.as_str(), |(_, exp)| exp);
        // The equation in `[eq]_b[x]`.
        let equation = exp.strip_prefix('[').and_then(|exp| exp.split(']').next());
        let equation = equation.unwrap_or_default();
        let mut operators = "+-*^<>&|!=".chars();
        let mut depth = 0;
        let has_call = exp.chars().any(|c| {
            depth += i32::from(c == '[') - i32::from(c == ']');
            c == '(' && depth == 0
        });
        has_call && find_top_level(exp, '/').is_some()
            || operators.any(|c| find_top_level(exp, c).is_some() || equation.contains(c))
    };
    if split_top_tokens(list).iter().any(has_operator) {
        return Err(SessionError::syntax("expressions need parentheses"));
    }
    Ok(())
}

/// The text in `saving()`: a file and `replace`, `double` and `every()`, which has no effect here.
fn read_file(text: &str) -> Result<SavingSpec, SessionError> {
    let (typed, options) = split_options(text);
    let quoted = leading_quote(typed.trim());
    let (path, rest) = quoted.unwrap_or((typed.trim(), ""));
    // Stata keeps the blanks in the quotes.
    if quoted.is_some() && !typed.contains(&format!("\"{path}\"")) {
        return refuse("a file name with blanks at its ends");
    }
    if path.is_empty() {
        let rc = if quoted.is_some() { 111 } else { 100 };
        return Err(SessionError::runtime(rc, "saving() needs a file"));
    }
    if !rest.trim().is_empty() || find_top_level(options, ',').is_some() {
        return Err(SessionError::syntax("saving() takes one file"));
    }
    let mut file = SavingSpec {
        path: path.to_string(),
        ..SavingSpec::default()
    };
    let mut has_every = false;
    for opt in parse_options(options)? {
        let most = f64::from(i32::MAX);
        let is_whole = |n: f64| (0.0..=most).contains(&n) && n.fract() == 0.0;
        let given = match (opt.raw_name.as_str(), opt.arg.as_deref()) {
            ("replace", None) => &mut file.replace,
            ("doub" | "doubl" | "double", None) => &mut file.double,
            ("ev" | "eve" | "ever" | "every", Some(n)) if n.parse().is_ok_and(is_whole) => {
                &mut has_every
            }
            (name, _) => return Err(SessionError::option_not_allowed(name)),
        };
        if std::mem::replace(given, true) {
            return Err(SessionError::syntax("an option of saving() given twice"));
        }
    }
    // Stata adds nothing to a name with a dot. It writes `.a` for `.a`, and `a` for `a.`.
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    if name.is_empty() || name.starts_with('.') || name.ends_with('.') {
        return refuse(&format!("saving({path})"));
    }
    if !name.contains('.') {
        file.path.push_str(".dta");
    }
    Ok(file)
}

/// Whether a word can name an equation or a statistic. `_cons` and `str8` can, other reserved words
/// cannot.
fn is_free_name(word: &str) -> bool {
    let is_other = word == "_cons" || word.starts_with("str") && word != "strL";
    is_valid_stata_name_syntax(word) && (is_other || !is_reserved_stata_name(word))
}

/// Names the variables for `saving()` and `keep`. An expression gets its equation and its name, or
/// 12 characters of both if that is too long, and its place in the list behind a name that is
/// taken. A coefficient without a valid name gets its place. Returns a name that is there twice.
fn name_variables(stats: &mut [Stat]) -> Result<Option<String>, SessionError> {
    let is_long = |name: &str| name.chars().count() > 32;
    let is_expression = |stat: &Stat| matches!(stat.source, StatSource::Expr(_));
    let n_coefficients = stats.iter().filter(|stat| !is_expression(stat)).count();
    let mut names: Vec<String> = Vec::new();
    let (mut last, mut n_equations, mut twice) = (None, 0, None);
    for (stat, place) in stats.iter().zip(1..) {
        let (eq, name) = (stat.stripe.0.as_str(), stat.stripe.1.as_str());
        let by_place = format!("_jk_{place}");
        let mut var;
        if is_expression(stat) {
            let joined = !eq.is_empty() && !name.starts_with('_');
            let name = format!("{}{name}", if joined { "_" } else { "" });
            var = format!("{eq}{name}");
            if is_long(&var) {
                var = eq.chars().take(12).chain(name.chars().take(12)).collect();
            }
            if names[n_coefficients..].contains(&var) {
                var.push_str(&place.to_string());
            }
            if is_long(&var) {
                var = by_place;
            }
            if names.contains(&var) {
                twice = twice.or(Some(var.clone()));
            }
        } else {
            let is_se = matches!(stat.source, StatSource::Se(_));
            n_equations += usize::from(last != Some(eq));
            last = Some(eq);
            let is_name = eq.is_empty() || is_free_name(eq);
            let number = format!("_eq{n_equations}");
            let short = name.strip_prefix('_').unwrap_or(name);
            let kind = if is_se { "se" } else { "b" };
            var = format!("{}_{kind}_{short}", if is_name { eq } else { &number });
            if is_long(&var) || !is_valid_stata_name_syntax(name) {
                var = by_place;
            }
            if names.contains(&var) {
                let what = format!("two coefficients named {var}");
                return Err(SessionError::runtime(322, what));
            }
        }
        names.push(var);
    }
    for (stat, name) in stats.iter_mut().zip(names) {
        stat.var = name;
    }
    Ok(twice)
}

fn already_defined(rc: i32, name: &str) -> SessionError {
    SessionError::runtime(rc, format!("variable {name} already defined"))
}

/// The names of the variables with the replicates or the pseudovalues.
fn variables<'a>(stats: impl IntoIterator<Item = &'a Stat>) -> String {
    let names: Vec<&str> = stats.into_iter().map(|stat| stat.var.as_str()).collect();
    names.join(" ")
}

/// The options with their comma, but without those that `drops` picks.
fn options_without(options: &[OptionToken], drops: impl Fn(&OptionToken) -> bool) -> String {
    let kept = options.iter().filter(|o| !drops(o)).map(|o| o.raw.as_str());
    let kept = kept.collect::<Vec<_>>().join(" ");
    let comma = if kept.is_empty() { "" } else { ", " };
    format!("{comma}{kept}")
}

/// Execute `jackknife [exp_list] [if] [in] [, options] : command`. `run` executes one command line
/// in the caller's runtime context.
pub fn exec_jackknife(
    session: &mut StataSession,
    rest: &str,
    run: &Repeat<'_>,
) -> Result<(), SessionError> {
    let colon = find_top_level(rest, ':');
    let (head, command) = rest.split_at(colon.unwrap_or(rest.len()));
    let mut command = command.trim_start_matches(':').trim().to_string();
    let (list, options) = split_options(head);
    let default_level = crate::runtime::ado_spine::confidence_level(session);
    let again = session.e_returns().get_macro("prefix") == Some("jackknife");
    if command.is_empty() && list.trim().is_empty() && !again {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    // Black-box Stata 19.5: conditions see the coefficients of the last command, but not its `r()`.
    session.r_returns_mut().clear();
    if command.is_empty() {
        return match list.trim() {
            "" => Options::new(options, default_level).and_then(|_| refuse(LAST_RESULTS)),
            list if list.starts_with('"') => refuse("the command in quotes"),
            _ => Err(SessionError::syntax("jackknife requires a command")),
        };
    }
    let mut options = Options::new(options, default_level)?;
    if !options.clusters.is_empty() {
        let vars = options.clusters.join(" ");
        options.clusters = resolve_varlist_repeats(session.dataset(), &vars)?;
    }
    let (list, on_prefix) = take_weight(list)?;
    let (exp_text, mut only_if, mut only_in) = extract_if_in(&list)?;

    let posted_at = command.clone();
    let (raw_name, Some(args)) = split_bootstrap_command(&posted_at) else {
        return refuse("another prefix behind it");
    };
    if find_bars(args).is_some() {
        return refuse("commands with ||");
    }
    let (main, opts) = split_options(args);
    let is_bare = main.trim().is_empty();
    let (main, on_command) = take_weight(main)?;
    if on_prefix.is_some() && on_command.is_some() && on_prefix != on_command {
        return Err(SessionError::syntax("two weights"));
    }
    let weight = on_command.or(on_prefix);
    let mut cmd_opts = command_options(&raw_name, args);
    options.level = joint_level(default_level, options.level, &cmd_opts)?;
    let name = canonical_bootstrap_cmdname(&raw_name);
    if is_in(PREFIXES, &name) {
        return refuse("another prefix behind it");
    }
    let mut tokens = split_option_tokens(opts);
    if let Some(ratio) = options.ratio.take()
        && !tokens.iter().any(|o| o.name == ratio)
    {
        tokens.extend(split_option_tokens(&ratio));
        cmd_opts.extend(parse_options(&ratio)?);
    }
    let cmdline = format!("jackknife {}", rest.trim());
    // Without arguments, Stata shows the last results of the same command (`olog` is `ologit`),
    // whatever the data are now. It runs only some commands for survival data again.
    let last = session.e_returns().get_macro("cmdname").unwrap_or_default();
    let native = |name: &str| session.program(name).is_none();
    let short = last.starts_with(&name) || name.starts_with(last);
    let same_command = last == name || short && native(last) && native(&name);
    let distribution = |o: &OptionToken| "distribution".starts_with(&o.name) && o.arg.is_some();
    let runs_again = match name.as_str() {
        "streg" => tokens.iter().any(distribution),
        "stsum" => true,
        _ => name.starts_with("stdes") || name.starts_with("st") && !native(&name),
    };
    if again && same_command && !runs_again && is_bare {
        return match tokens.iter().find(|o| !is_level_option(&o.name)) {
            Some(other) => Err(SessionError::option_not_allowed(&other.name)),
            None => refuse(LAST_RESULTS),
        };
    }
    let shows_other = |o: &OptionToken| PASSED_ON.contains(&o.name.as_str());
    if options.display.eform && tokens.iter().any(shows_other) {
        return Err(SessionError::syntax("only one of eform(), or, irr, ..."));
    }
    let is_vce = |o: &OptionToken| o.name == "vce" && o.arg.is_some();
    let vce = tokens.iter().find(|o| is_vce(o));
    let vce = vce.map_or("", |o| o.arg.as_deref().unwrap_or_default().trim_start());
    let mut replications = ["boot", "bs", "jack", "jkn"].iter();
    if replications.any(|kind| vce.starts_with(kind)) {
        return refuse("vce() of another replication");
    }
    // One cluster variable of the command belongs to the prefix, and `vce(cluster)` goes.
    let inherited = command_cluster(session.dataset(), &raw_name, args, &cmd_opts)?;
    let inherited = inherited.filter(|vars| vars.len() == 1);
    let differs = |vars: &Vec<String>| *vars != options.clusters;
    if !options.clusters.is_empty() && inherited.as_ref().is_some_and(differs) {
        return Err(SessionError::syntax("cluster() differs from the command"));
    }
    // Our `stcox` has no option for the ratios it shows anyway.
    let hazards = |o: &OptionToken| o.name == "hr" && name == "stcox";
    let run_options = options_without(&tokens, |o| is_vce(o) && inherited.is_some() || hazards(o));
    options.clusters = inherited.unwrap_or(options.clusters);
    command.truncate(command.len() - args.len());
    command.push_str(&main);
    take_condition(&mut command, &mut only_if, &mut only_in)?;
    let rows = condition_rows(session, only_if.as_deref(), only_in.as_ref())?;
    let (_, bare) = split_bootstrap_command(&command);
    let mut posted = bare.unwrap_or_default().to_string();
    if let Some(WeightSpec { kind, expr }) = &weight {
        posted += &format!(" [{}= {expr}]", kind.stata_name());
    }
    if let Some(condition) = &only_if {
        posted += &format!(" if {condition}");
    }
    if let Some(range) = only_in {
        let range = range.resolve(rows.len())?;
        posted += &format!(" in {}/{}", range.start() + 1, range.end() + 1);
    }
    posted += &options_without(&tokens, |o| is_vce(o) || o.name == "eform");
    let posted = posted_command(&name, &posted).trim_end().to_string();

    let exp_text = exp_text.trim();
    let quoted = exp_text
        .strip_prefix('"')
        .and_then(|text| text.strip_suffix('"'));
    let exp_text = match quoted.filter(|t| !t.contains('"')) {
        Some(text) => quoted_list(text)?,
        None => exp_text,
    };
    let exp_text = split_statistics(exp_text);
    check_operators(&exp_text)?;
    let mut items = parse_exp_list(&exp_text)?;
    for item in &items {
        if let ExpItem::Expr { eq, name, .. } = item
            && let Some(word) = eq.iter().chain(name).find(|word| !is_free_name(word))
        {
            return Err(SessionError::runtime(7, format!("{word} found")));
        }
    }
    name_expressions(&mut items, "_jk")?;
    let blanket = |item: &ExpItem| matches!(item, ExpItem::Blanket { .. });
    let coefficients = items.is_empty() || items.iter().any(blanket);
    if options.display.eform && coefficients && (items.len() > 1 || !is_in(WITH_EFORM, &name)) {
        return refuse(&format!("eform for the coefficients of {name}"));
    }
    let name_of = |variable: &StataVariable| variable.name.to_string();
    let known = session.dataset().variables().iter().map(name_of).collect();
    // Black-box Stata 19.5: the rows come back in their old order, also after an error.
    let order = begin_sortpreserve(session)?;
    let mut call = Call {
        items,
        options,
        name,
        command,
        run_options,
        posted,
        version: version_of_command(&posted_at),
        cmdline,
        unit: session.allocate_tempvar(),
        weight,
        factor: session.allocate_tempvar(),
        position: order.position_var.clone(),
        known,
        leaves_results: false,
    };
    let shown = session.output_enabled();
    session.set_output_enabled(false);
    let weighed = call.weight.as_ref().map_or(Ok(()), |weight| {
        run(
            session,
            &format!("generate double {} = ({})", call.factor, weight.expr),
        )
    });
    session.set_output_enabled(shown);
    session.clear_estimation();
    // Black-box Stata 19.5: only the first three fits count their search of `ml`.
    let searches = session.limit_searches(Some(3));
    let found = weighed
        .and_then(|()| check_base_outcome(&raw_name, &cmd_opts))
        .and_then(|()| call.replicate(session, rows, run));
    session.limit_searches(searches);
    session.set_output_enabled(shown);
    for name in [&call.unit, &call.factor] {
        if session.dataset().variable(name).is_some() {
            session.dataset_mut().remove_variable(name)?;
        }
    }
    let result = found.and_then(|mut found| {
        found.display.eform |= found.default_b && shows_ratios(&found.model_e, &cmd_opts, false);
        found.post(session)
    });
    let rc = result.as_ref().err().map_or(0, |err| err.rc());
    let leaves_results = call.leaves_results && rc != 199;
    if matches!(rc, 110 | 199 | 2000) && !leaves_results {
        session.r_returns_mut().clear();
        session.clear_estimation();
    }
    end_sortpreserve(session, order);
    result
}

/// One use of the prefix.
struct Call {
    options: Options,
    items: Vec<ExpItem>,
    name: String,
    /// The command up to its options, without `if` and `in`; then its options with their comma.
    command: String,
    run_options: String,
    /// `e(command)` and `e(cmdline)`.
    posted: String,
    version: Option<String>,
    cmdline: String,
    /// The variable with the number of the unit of each row, 0 for the rows of none.
    unit: String,
    weight: Option<WeightSpec>,
    /// The variable with the weight of each row in a run.
    factor: String,
    /// The variable with the place of each row before the first run.
    position: String,
    /// The variables before the first run.
    known: BTreeSet<String>,
    /// Whether an error now leaves the `e()` and `r()` of the first run.
    leaves_results: bool,
}

impl Call {
    fn number_units(&self, session: &mut StataSession, of: Vec<i32>) -> Result<(), SessionError> {
        let numbers = ColumnData::Long(of.into_iter().map(PackedLong::finite).collect());
        let ds = session.dataset_mut();
        if ds.variable(&self.unit).is_some() {
            ds.replace_variable_data(&self.unit, numbers)
        } else {
            ds.add_variable(StataVariable::new(self.unit.as_str(), numbers))
        }
    }

    /// Whether the statistics are just the coefficients.
    fn is_default(&self) -> bool {
        self.items
            == [ExpItem::Blanket {
                se: false,
                eq: None,
            }]
    }

    /// Whether this is a temporary variable of the prefix or the command.
    fn is_new(&self, name: &str) -> bool {
        name.starts_with("__0") && !self.known.contains(name)
    }

    fn has_weight(&self, kind: WeightKind) -> bool {
        self.weight
            .as_ref()
            .is_some_and(|weight| weight.kind == kind)
    }

    /// The weight of each row in a run, NaN if it has none.
    fn weights(&self, session: &StataSession) -> Vec<f64> {
        let weights = session.dataset().variable(&self.factor);
        let weight = |row| weights.and_then(|weights| finite(weights, row));
        let rows = 0..session.dataset().n_obs();
        rows.map(|row| weight(row).unwrap_or(f64::NAN)).collect()
    }

    /// Changes the weights by the unit of their row.
    fn change_weights(
        &self,
        session: &mut StataSession,
        new: impl Fn(f64, usize) -> f64,
    ) -> Result<(), SessionError> {
        let weights = self.weights(session).into_iter().enumerate();
        let Some(units) = session.dataset().variable(&self.unit) else {
            return refuse("programs that drop its variables");
        };
        let unit = |row| finite(units, row).map_or(0, |unit| unit as usize);
        let weights = weights.map(|(row, weight)| StataNum::from_f64(new(weight, unit(row))));
        let weights = ColumnData::Double(weights.map(StataNum::to_packed_double).collect());
        let ds = session.dataset_mut();
        ds.replace_variable_data(&self.factor, weights)
    }

    /// Whether the command takes the variables of the prefix, by an empty list or a wildcard. The
    /// `*` in the arguments of a program may also be a product. In those of `nl` and `gmm` it is
    /// one, as in [`NOT_VARIABLES`], and `duplicates` gives the same numbers.
    fn takes_new_variables(&self, session: &StataSession) -> bool {
        let mut list = split_bootstrap_command(&self.command).1.unwrap_or_default();
        let native = session.program(&self.name).is_none();
        let full_name = |word: &str| native && word.starts_with(&self.name);
        let kinds = usize::from(self.name == "ci");
        let no_list = list.split_whitespace().nth(kinds).is_none();
        if is_in("nl gmm duplicates", &self.name) {
            list = "";
        }
        let options = self.run_options.trim_start_matches([',', ' ']);
        let is_text = |o: &OptionToken| {
            let is_short = |full: &str| {
                let shortest = full.trim_end_matches(char::is_lowercase).len();
                o.name.len() >= shortest && full.to_lowercase().starts_with(&o.name)
            };
            o.raw.contains('"') || NOT_VARIABLES.split(' ').any(is_short)
        };
        let mut lists = vec![list.to_string(), options.to_string()];
        if native && let Ok(options) = scan_syntax_options(options) {
            lists.pop();
            lists.extend(options.into_iter().filter(|o| !is_text(o)).map(|o| o.raw));
        }
        let mut words = lists.iter().flat_map(|list| words(list));
        let has_new = |word| {
            resolve_varlist_repeats(session.dataset(), word)
                .is_ok_and(|vars| vars.iter().any(|name| self.is_new(name)))
        };
        no_list && ALL_VARIABLES.split(' ').any(full_name) || words.any(has_new)
    }

    /// Black-box Stata 19.5: the first run is rejected if `reject()` holds in every row. The others
    /// take it in the first row. They do not have the `r()` of an estimation command, and lack some
    /// `e()` of `mean` and its kin.
    fn check_reject(&self, session: &StataSession) -> Result<(), SessionError> {
        let Some(exp) = &self.options.reject else {
            return Ok(());
        };
        let wrong = || SessionError::syntax("reject() is no condition");
        if is_matrix(session, exp) {
            return Err(wrong());
        }
        let holds = condition_rows(session, Some(exp), None).map_err(|_| wrong())?;
        if holds.iter().all(|&holds| holds) {
            return Err(SessionError::runtime(9, "reject() holds for the first run"));
        }
        if session.program(&self.name).is_some() {
            return Ok(());
        }
        let exp: String = exp.split_whitespace().collect();
        let is_name = |c: char| c.is_alphanumeric() || c == '_';
        // Whether the first run has a result in it that is not one of those `kept`.
        let reads = |store: &str, results: &ReturnStore, kept: &str| {
            exp.match_indices(store).any(|(at, _)| {
                let name = exp[at + 2..].split(')').next().unwrap_or_default();
                let posted = results.get_scalar(name).is_some()
                    || results.get_matrix(name).is_some()
                    || results.get_macro(name).is_some();
                posted && !exp[..at].ends_with(is_name) && !is_in(kept, name)
            })
        };
        let (e, r) = (session.e_returns(), session.r_returns());
        let of_means = is_in(MEANS, &self.name)
            && (exp.contains("_se") || reads("e(", e, "N b df_r N_over k_eq _N error"));
        if of_means || e.get_matrix("b").is_some() && reads("r(", r, "") {
            return refuse(&format!("reject() with these results of {}", self.name));
        }
        Ok(())
    }

    /// Runs the command on the rows of `condition`.
    fn run_on(
        &self,
        condition: &str,
        session: &mut StataSession,
        run: &Repeat<'_>,
    ) -> Result<(), SessionError> {
        let kind = self.weight.as_ref().map(|weight| weight.kind.stata_name());
        let weight = kind.map_or(String::new(), |kind| format!(" [{kind}={}]", self.factor));
        let line = format!(
            "{}{weight} if {condition}{}",
            self.command, self.run_options
        );
        let shown = session.output_enabled();
        session.set_output_enabled(shown && self.options.noisily);
        let result = run(session, &line);
        session.set_output_enabled(shown);
        result
    }

    /// The rows in the order they had before the first run. Black-box Stata 19.5: `mean` and its
    /// kin sort them by the groups of `over()`.
    fn in_old_order(&self, session: &StataSession) -> Vec<usize> {
        let mut rows: Vec<usize> = (0..session.dataset().n_obs()).collect();
        if let Some(position) = session.dataset().variable(&self.position) {
            let place = |&row: &usize| finite(position, row).unwrap_or(f64::INFINITY);
            rows.sort_by(|a, b| place(a).total_cmp(&place(b)));
        }
        let options = split_option_tokens(self.run_options.trim_start_matches([',', ' ']));
        let over = options.iter().find(|o| o.name == "over");
        let over = over.filter(|_| is_in(MEANS, &self.name));
        let groups = over.and_then(|o| Some(split_options(o.arg.as_deref()?).0));
        let groups = groups.map(|groups| resolve_varlist_repeats(session.dataset(), groups));
        for name in groups.and_then(Result::ok).iter().flatten().rev() {
            if let Some(group) = session.dataset().variable(name) {
                let group = |&row: &usize| finite(group, row).unwrap_or(f64::INFINITY);
                rows.sort_by(|a, b| group(a).total_cmp(&group(b)));
            }
        }
        rows
    }

    /// Whether the data already have a variable that `keep` adds.
    fn check_new(&self, session: &StataSession, stats: &[Stat]) -> Result<(), SessionError> {
        let taken = |name: &&str| session.dataset().variable(name).is_some();
        let multiplier = self.weight.as_ref().map(|_| MULTIPLIER);
        let mut names = multiplier
            .into_iter()
            .chain(stats.iter().map(|stat| stat.var.as_str()));
        match names.find(taken).filter(|_| self.options.keep) {
            Some(name) => Err(already_defined(110, name)),
            None => Ok(()),
        }
    }

    /// The file of `saving()`, and the names for it and for `keep`. Stata looks at them after the
    /// first run.
    fn check_targets(
        &self,
        session: &StataSession,
        stats: &mut [Stat],
    ) -> Result<Option<SavingSpec>, SessionError> {
        let writes = self.options.keep || self.options.saving.is_some();
        let is_multiplier = |stat: &Stat| stat.stripe.1 == MULTIPLIER;
        if (writes || self.weight.is_some()) && stats.iter().any(is_multiplier) {
            return Err(already_defined(111, MULTIPLIER));
        }
        if !writes {
            return Ok(None);
        }
        let twice = name_variables(stats)?;
        self.check_new(session, stats)?;
        if let Some(name) = twice.as_ref().filter(|_| self.options.keep) {
            return Err(already_defined(110, name));
        }
        let id = self.options.idcluster.as_deref();
        if let Some(name) = id.filter(|_| self.options.keep) {
            if !is_free_name(name) {
                return Err(SessionError::syntax(format!("idcluster({name})")));
            }
            let is_multiplier = self.weight.is_some() && name == MULTIPLIER;
            if is_multiplier || stats.iter().any(|stat| stat.var == name) {
                return refuse("idcluster() with the name of another new variable");
            }
        }
        let file = self.options.saving.as_deref().map(read_file).transpose()?;
        if let Some(file) = &file {
            let path = session.lexical_path(&file.path);
            let closed = |rc| {
                let what = format!("file {} could not be opened", path.display());
                Err(SessionError::runtime(rc, what))
            };
            let found = check_file(session, file);
            let denied = found.as_ref().is_err_and(|err| err.rc() != 602);
            if !denied && session.fs_is_dir(&path) {
                return closed(111);
            }
            found?;
            if !path.parent().is_none_or(|folder| session.fs_is_dir(folder)) {
                return closed(if file.replace { 111 } else { 603 });
            }
        }
        if let Some(name) = twice {
            return Err(already_defined(111, &name));
        }
        let is_reserved = |stat: &&Stat| {
            ["_all", "_skip"].contains(&stat.var.as_str()) || is_reserved_stata_name(&stat.var)
        };
        if let Some(stat) = stats.iter().find(is_reserved) {
            let what = format!("{} is no name for a variable", stat.var);
            return Err(SessionError::runtime(111, what));
        }
        Ok(file)
    }

    /// Refuses results that cannot be shown, before anything is written.
    fn check_results(
        &self,
        session: &StataSession,
        n_rows: usize,
        model_e: &ReturnStore,
        stats: &[Stat],
    ) -> Result<(), SessionError> {
        // Stata shows such results by a call of the program, which may do anything.
        let own_program = |cmd| session.program(cmd).is_some();
        if self.is_default() && model_e.get_macro("cmd").is_some_and(own_program) {
            return refuse("the coefficients of a program that names itself in e(cmd)");
        }
        if session.dataset().n_obs() != n_rows {
            return refuse("programs that change the number of observations");
        }
        let other = |stat: &Stat| stat.stripe.0 != stats[0].stripe.0;
        if self.options.display.eform && !self.is_default() && stats.iter().any(other) {
            return refuse("eform for several equations");
        }
        Ok(())
    }

    /// Writes the replicates to a file, one row for each unit, missing where the run failed.
    fn save(
        &self,
        session: &StataSession,
        file: &SavingSpec,
        about: Vec<(&str, String)>,
        stats: &[Stat],
        observed: &[f64],
        replicates: &Replicates,
    ) -> Result<(), SessionError> {
        let mut data = StataDataset::new();
        data.set_obs(replicates.values.len())?;
        let label = format!("jackknife: {}", self.name);
        data.set_dataset_label_bytes(Some(truncate_label_bytes(label.as_bytes(), 80)));
        let is_expression = |stat: &&Stat| matches!(stat.source, StatSource::Expr(_));
        let (expressions, coefficients): (Vec<_>, Vec<_>) = stats.iter().partition(is_expression);
        let names = format!("{} {}", variables(coefficients), variables(expressions));
        data.set_characteristic("_dta", "jk_names", names);
        for (key, value) in about {
            data.set_characteristic("_dta", format!("jk_{key}"), value);
        }
        if self.weight.is_some() {
            let multipliers = replicates.multipliers.iter().copied();
            add_number(&mut data, MULTIPLIER, multipliers, file.double)?;
        }
        for (j, (stat, stripe)) in stats.iter().zip(&posted_stripes(stats)).enumerate() {
            let value = |r: &Option<Vec<f64>>| r.as_ref().map_or(f64::NAN, |values| values[j]);
            let column = replicates.values.iter().map(value);
            let column = column.map(StataNum::from_f64);
            add_result(&mut data, stat, column, file.double, Some(stripe))?;
            let observed = format_macro_number(observed[j]);
            data.set_characteristic(&stat.var, "observed", observed);
            if matches!(stripe.0.as_str(), "" | "/") {
                let eq = if stripe.0.is_empty() { "" } else { "/:" };
                data.set_characteristic(&stat.var, "coleq", eq);
            }
        }
        save_rolling_dataset(session, file, &data)
    }

    /// Adds the pseudovalues of each unit to the data, in its first row.
    fn keep_pseudovalues(
        &self,
        session: &mut StataSession,
        double: bool,
        stats: &[Stat],
        observed: &[f64],
        replicates: &Replicates,
    ) -> Result<(), SessionError> {
        let mut first = vec![None; replicates.values.len()];
        let mut of_rows = vec![f64::NAN; session.dataset().n_obs()];
        let mut numbers = of_rows.clone();
        if let Some(units) = session.dataset().variable(&self.unit) {
            for row in self.in_old_order(session) {
                let unit = finite(units, row).map_or(0, |unit| unit as usize);
                let unit = unit.checked_sub(1).filter(|&unit| unit < first.len());
                if let Some(unit) = unit {
                    first[unit].get_or_insert(row);
                    of_rows[row] = replicates.multipliers[unit];
                    numbers[row] = unit as f64 + 1.0;
                }
            }
        }
        // Black-box Stata 19.5: `idcluster()` replaces a variable, and `set type` counts for it.
        if let Some(name) = &self.options.idcluster {
            let double = double || session.default_numeric_type() == StataStorageType::Double;
            if session.dataset().variable(name).is_some() {
                session.dataset_mut().remove_variable(name)?;
            }
            add_number(session.dataset_mut(), name, numbers.into_iter(), double)?;
        }
        if self.weight.is_some() {
            let values = of_rows.into_iter();
            add_number(session.dataset_mut(), MULTIPLIER, values, double)?;
        }
        for (j, stat) in stats.iter().enumerate() {
            let mut column = vec![StataNum::from_f64(f64::NAN); session.dataset().n_obs()];
            for (row, values) in first.iter().zip(&replicates.values) {
                if let (Some(row), Some(values)) = (row, values) {
                    // Bit for bit what Stata has. `n * observed` can be too large.
                    let value = values[j] + replicates.n * (observed[j] - values[j]);
                    column[*row] = StataNum::from_f64(value);
                }
            }
            let data = session.dataset_mut();
            add_result(data, stat, column.into_iter(), double, None)?;
            let label = format!("pseudovalues: {}", stat_var_label(stat));
            let label = truncate_label_bytes(label.as_bytes(), 79);
            data.set_variable_label_bytes(&stat.var, Some(label))?;
        }
        Ok(())
    }

    /// The first run on the rows of `if` and `in`, the runs without a unit, and the sums over them.
    fn replicate(
        &mut self,
        session: &mut StataSession,
        rows: Vec<bool>,
        run: &Repeat<'_>,
    ) -> Result<Replicated, SessionError> {
        self.number_units(session, rows.into_iter().map(i32::from).collect())?;
        if self.takes_new_variables(session) {
            return refuse("a command for all variables");
        }
        self.leaves_results = true;
        let first = self.run_on(&self.unit, session, run);
        let program = session.program(&self.name).map(|program| program.class);
        if first.is_err() && program == Some(ProgramClass::RClass) {
            // Stata has only what the program returned before the error.
            session.r_returns_mut().clear();
        }
        first?;
        self.leaves_results = false;
        self.check_reject(session)?;
        let has_b = session.e_returns().get_matrix("b").is_some();
        if self.items.is_empty() {
            if !has_b {
                let what = "expression list required for commands that do not post e(b)";
                return Err(SessionError::runtime(100, what));
            }
            self.items.push(ExpItem::Blanket {
                se: false,
                eq: None,
            });
        }
        let is_blanket = |item: &ExpItem| matches!(item, ExpItem::Blanket { .. });
        if !has_b && self.items.iter().any(is_blanket) {
            return Err(SessionError::syntax("_b and _se need estimation results"));
        }
        drop_only_equation(session, &mut self.items);
        let mut stats = resolve_stats(session, &self.items)?;
        let stripes = posted_stripes(&stats);
        let has_new = |text: &str| words(text).any(|name| self.is_new(name));
        if stats
            .iter()
            .any(|stat| has_new(&stat.stripe.0) || has_new(&stat.stripe.1))
        {
            let what = "a temporary variable has no fixed name";
            return Err(SessionError::runtime(2000, what));
        }
        let value = |session: &StataSession, exp: &str| match eval_scalar_expr(session, exp) {
            Ok(StataScalar::Float(x)) if x.is_finite() => Ok(x),
            Ok(_) => Err(SessionError::runtime(322, format!("'{exp}' is missing"))),
            Err(err) => Err(err),
        };
        let is_matrix =
            |stat: &Stat| matches!(&stat.source, StatSource::Expr(exp) if is_matrix(session, exp));
        if stats.iter().any(is_matrix) {
            return Err(SessionError::runtime(109, "a matrix is no statistic"));
        }
        let observed = evaluate_stats(session, &stats);
        for (stat, observed) in stats.iter().zip(&observed) {
            if let (StatSource::Expr(exp), false) = (&stat.source, observed.is_finite()) {
                value(session, exp)?;
            }
        }
        if self.has_weight(WeightKind::Analytic) {
            if self.options.given.contains("force") {
                return refuse("aweights with force");
            }
            return Err(SessionError::runtime(101, "aweights not allowed"));
        }
        self.leaves_results = true;
        let file = self.check_targets(session, &mut stats)?;
        self.leaves_results = false;
        let double = self.options.double || file.as_ref().is_some_and(|file| file.double);
        let left = left_out(session);
        let model_e = session.e_returns().clone();
        let clusters = &self.options.clusters;
        if self.options.given.contains("idcluster") && clusters.is_empty() {
            return Err(SessionError::syntax("idcluster() needs cluster()"));
        }
        let model_est = session.active_estimation().cloned();

        // The rows used, by unit.
        let n_rows = session.dataset().n_obs();
        // The command may have sorted the rows and added some.
        let marked = format!("{0} & {0} < .", self.unit);
        let mut sample = condition_rows(session, Some(&marked), None)?;
        if let Some(posted) = session.e_sample().filter(|posted| posted.len() == n_rows) {
            let both = sample.iter_mut().zip(posted);
            both.for_each(|(used, &posted)| *used &= posted);
        }
        let used = self.in_old_order(session).into_iter();
        let used = used.filter(|&row| sample.get(row) == Some(&true));
        let units = if clusters.is_empty() {
            used.map(|row| vec![row]).collect()
        } else {
            group_rows(session.dataset(), clusters, used)?
        };
        for unit in units.iter().filter(|_| !clusters.is_empty()) {
            let key = row_key(session.dataset(), clusters, unit[0])?;
            if key.iter().any(KeyAtom::is_missing) {
                let what = "missing values in the variables of cluster()";
                return Err(SessionError::runtime(459, what));
            }
        }
        let by_row = self.has_weight(WeightKind::Frequency);
        let too_few = units.len() < if clusters.is_empty() { 2 } else { 3 };
        let weights = self.weights(session);
        let differ = |unit: &Vec<usize>| unit.iter().any(|&row| weights[row] != weights[unit[0]]);
        let differ = by_row && units.iter().any(differ);
        if by_row && is_in(MEANS, &self.name) && weights.contains(&0.0) {
            return refuse(&format!("{} with fweights of 0", self.name));
        }
        if !clusters.is_empty() && (too_few || differ) {
            let n = StataScalar::from_f64(units.len() as f64);
            session.r_returns_mut().clear();
            session.r_returns_mut().set_scalar("N", n);
        }
        if too_few {
            return Err(SessionError::runtime(459, "too few units to leave one out"));
        }
        if by_row && units.iter().any(|unit| weights[unit[0]].is_nan()) {
            return refuse("missing fweights");
        }
        if differ {
            return Err(SessionError::syntax("fweights that differ in a cluster"));
        }

        // The number of observations of a run: a run that did not use just the others is missing.
        let default_count = || {
            let posted = model_e.get_scalar("N").map(|_| "e(N)");
            let returned = session.r_returns().get_scalar("N").map(|_| "r(N)");
            posted.or(returned).map(str::to_string)
        };
        let count = self.options.count.clone().or_else(default_count);
        let n_full = count.as_deref().map(|exp| value(session, exp));
        let n_full = n_full.transpose()?;
        if n_full.is_some_and(|n| (0.0..2.0).contains(&n)) {
            return Err(SessionError::runtime(322, "the command used too few rows"));
        }
        let mut numbers = vec![0; n_rows];
        for (unit, number) in units.iter().zip(1..) {
            unit.iter().for_each(|&row| numbers[row] = number);
        }
        self.number_units(session, numbers)?;
        let n_units = units.len() as f64;
        let by_unit = self.has_weight(WeightKind::Probability);
        let mut multipliers: Vec<f64> = units.iter().map(|unit| weights[unit[0]]).collect();
        if by_unit {
            self.change_weights(session, |weight, _| weight * n_units / (n_units - 1.0))?;
            multipliers.fill((n_units - 1.0) / n_units);
        }
        let replicate = |session: &mut StataSession, i: usize| {
            session.check_cancelled()?;
            session.r_returns_mut().clear();
            let (rows, number) = (&units[i], i + 1);
            let mut others = format!("{0} & {0} != {number}", self.unit);
            let lower = |weight, unit| weight - f64::from(u8::from(unit == number));
            let higher = |weight, unit| weight + f64::from(u8::from(unit == number));
            if by_row {
                self.change_weights(session, lower)?;
                others.clone_from(&self.unit);
            }
            let result = self.run_on(&others, session, run);
            if by_row {
                self.change_weights(session, higher)?;
            }
            match result {
                Err(err) if err.ends_repetitions() => return Err(err),
                Err(_) => return Ok(None),
                Ok(()) => {}
            }
            let n = count.as_deref().map(|exp| value(session, exp));
            let others = n_full.map(|n| n.floor() - rows.len() as f64);
            let reject = self.options.reject.as_deref();
            let reject = reject.map_or(Ok(StataScalar::Float(0.0)), |exp| {
                eval_scalar_expr(session, exp)
            });
            let kind = self.weight.as_ref().map(|weight| weight.kind);
            let is_right = |n: f64, others| counts_all(kind, n.floor(), others);
            if others.is_some_and(|others| !matches!(n, Some(Ok(n)) if is_right(n, others)))
                || !matches!(reject, Ok(StataScalar::Float(0.0)))
                || !leaves_out_the_same(session, &left)
            {
                return Ok(None);
            }
            let values = evaluate_stats(session, &stats);
            let held = |x: f64| match f64::from(x as f32) {
                _ if double => x,
                float if float.abs() > f64::from(MAX_STATA_FLOAT) => f64::NAN,
                float => float,
            };
            Ok(Some(bits(values.into_iter().map(held))))
        };
        // The fits of an estimator each leave another `e(sample)` that none of them reads. Without
        // it a run leaves the data as they were.
        let line = format!("{}{}", self.command, self.run_options);
        let is_own = finds_its_own_sample(session, &line);
        let full = is_own.then(|| session.estimation_snapshot());
        if is_own {
            session.set_e_sample(None)?;
        }
        let replicate = |session: &mut StataSession, i: usize| {
            let result = replicate(session, i);
            if is_own {
                session.set_e_sample(None)?;
            }
            result
        };
        // Runs that change the weights and put them back need their order.
        let alone = self.options.noisily || by_row;
        let mut found = Vec::with_capacity(units.len());
        let ran = repeat_all(session, units.len(), alone, replicate, &mut found);
        if let (Err(_), Some(full)) = (&ran, full) {
            // A break leaves the fit of all rows, with its sample.
            session.restore_estimation_snapshot(full);
        }
        ran?;
        let found = found.into_iter().map(|values| values.map(from_bits));
        let replicates: Vec<Option<Vec<f64>>> = found.collect();
        // An error leaves nothing of the last run.
        session.r_returns_mut().clear();
        session.clear_estimation();
        let mse = self.options.mse;
        let is_good = |values: &&Vec<f64>| values.iter().all(|value| value.is_finite());
        for (multiplier, values) in multipliers.iter_mut().zip(&replicates) {
            if values.is_none() {
                *multiplier = f64::NAN;
            }
        }
        let good = || replicates.iter().flatten().filter(is_good);
        let times = multipliers.iter().zip(&replicates);
        let times = times.filter(|(_, values)| values.as_ref().is_some_and(|v| is_good(&v)));
        let times = times.map(|(times, _)| if by_row { *times } else { 1.0 });
        // Differences to the first run keep the digits that sums of large numbers lose, and equal
        // numbers have no variance. A `float` has digits to spare.
        let base = good().next().filter(|_| double && !mse).cloned();
        let base = base.unwrap_or(vec![0.0; observed.len()]);
        let minus_base = |v: &Vec<f64>| v.iter().zip(&base).map(|(x, b)| x - b).collect::<Vec<_>>();
        let runs: Vec<_> = good().map(minus_base).zip(times).collect();
        let n: f64 = runs.iter().map(|run| run.1).sum();
        let (b, single) = (minus_base(&observed), by_unit && !mse);
        let mut sums = aggregate_jackknife(&b, &runs, units.len(), mse, single);
        if let Ok(sums) = &mut sums {
            let kind = self.weight.as_ref().map(|weight| weight.kind);
            apply_jackknife_weight_adjustment(sums, &b, units.len(), kind, mse);
            if by_unit && !double {
                // Stata holds the factor as `float`.
                let factor = (n_units - 1.0) / n_units;
                let rounded = f64::from(factor as f32) / factor;
                sums.v.iter_mut().for_each(|v| *v *= rounded);
                for (mean, b) in sums.b_jk.iter_mut().zip(&b).filter(|_| !mse) {
                    let whole = sums.n_reps as f64 * b;
                    *mean = whole - rounded * (whole - *mean);
                }
            }
            self.check_results(session, n_rows, &model_e, &stats)?;
        }
        self.check_new(session, &stats)?;
        // The command may have left the rows in another order than in the first run.
        let esample = condition_rows(session, Some(&self.unit), None)?;
        let n_used = sample.iter().filter(|&&used| used).count();
        let used = weights.iter().zip(&sample).filter(|(_, used)| **used);
        let n_obs = match n_full {
            Some(n) if by_row => n.floor(),
            None if by_row => used.map(|(weight, _)| weight).sum(),
            _ => n_used as f64,
        };
        let replicates = Replicates {
            values: replicates,
            multipliers,
            n,
        };
        if let Some(mut file) = file {
            file.double = double;
            let nfunction = count.as_deref().unwrap_or_default();
            let mut about = vec![
                ("command", self.posted.clone()),
                ("cmdname", self.name.clone()),
                ("nfunction", nfunction.to_string()),
                ("N", n_used.to_string()),
                ("version", "1".to_string()),
            ];
            if !clusters.is_empty() {
                let n_clusters = units.len().to_string();
                about.extend([("cluster", clusters.join(" ")), ("N_cluster", n_clusters)]);
            }
            if let Some(weight) = &self.weight {
                about.extend([
                    ("wtype", weight.kind.stata_name().to_string()),
                    ("wexp", weight.stata_wexp()),
                    ("multiplier", MULTIPLIER.to_string()),
                ]);
            }
            self.save(session, &file, about, &stats, &observed, &replicates)?;
        }
        if self.options.keep {
            self.keep_pseudovalues(session, double, &stats, &observed, &replicates)?;
        }
        // Without replicates, Stata fails after it wrote them.
        let mut sums = sums?;
        // With a `pweight` and missing replicates, the factors in `b_jk` do not add up to 1.
        let share = if by_unit { n / n_units } else { 1.0 };
        for (mean, base) in sums.b_jk.iter_mut().zip(&base) {
            if *base != 0.0 {
                *mean += share * base;
            }
        }

        let alone = f64::from(u8::from(sums.n_reps == 1));
        let mut scalars = vec![("singleton", if single { alone } else { f64::NAN })];
        let mut macros = vec![("cmdline", self.cmdline.clone())];
        if let Some(weight) = &self.weight {
            macros.push(("wtype", weight.kind.stata_name().to_string()));
            macros.push(("wexp", weight.stata_wexp()));
        }
        if let Some(exp) = count {
            macros.push(("nfunction", exp));
        }
        if !clusters.is_empty() {
            scalars.push(("N_clust", units.len() as f64));
            macros.push(("cluster", clusters.join(" ")));
            macros.push(("clustvar", clusters.join(" ")));
        }
        if sums.n_misreps > 0 {
            macros.push(("missing", "missing".to_string()));
        }
        if self.options.keep {
            macros.push(("keep", "keep".to_string()));
            macros.push(("pseudo", variables(&stats)));
        }
        let blanket = |se| ExpItem::Blanket { se, eq: None };
        let is_se = |item: &ExpItem| matches!(item, ExpItem::Blanket { se: true, .. });
        Ok(Replicated {
            prefix: "jackknife",
            default_b: self.is_default(),
            keeps: self.items.contains(&blanket(false)) && !self.items.iter().any(is_se),
            observed,
            v: sums.v,
            model_e,
            model_est,
            cmdname: self.name.clone(),
            command: self.posted.clone(),
            version: self.version.clone(),
            vcetype: if mse { "Jknife *" } else { "Jackknife" },
            title: self.options.title.clone(),
            default_title: "Jackknife results",
            mse,
            level: self.options.level,
            display: self.options.display,
            counts: [n_obs, sums.n_reps as f64, sums.n_misreps as f64],
            df_r: Some(sums.df_r),
            esample,
            scalars,
            macros,
            matrices: vec![("b_jk", row_matrix(&stripes, "y1", &sums.b_jk))],
            stats,
        })
    }
}
