//! `permute permvar exp_list [if] [in] [, options] : command`: Monte Carlo permutation tests.
//!
//! The random numbers, the order of the rows during the runs, the sample, the results and the
//! errors are black-box Stata 19.5. `version` below 17 has other shuffles, and also `left`,
//! `right` and `force`. Not here, and r(199): `enumerate`, a replay (`permute using`), a command
//! behind another prefix, a command that adds rows, one that sorts the data of `strata()` (Stata
//! then goes on in an order that depends on how its `sort` leaves ties), and for an old version the
//! form `permute var "command" list` and, below 9.1, the shuffle of more than two values.

use super::bootstrap::{
    ExpItem, SavingSpec, Stat, StatSource, canonical_bootstrap_cmdname, find_top_level,
    leaves_out_the_same, left_out, posted_command, posted_stripes, split_bootstrap_command,
    stat_var_label,
};
use super::result::{is_level_option, parse_level_option};
use super::rolling::save_rolling_dataset;
use super::sample::{WeightKind, split_weight_clause};
use super::simulate::{
    Repeat, add_result, check_file, list_stats, read_list, read_saving, shown_command, squeeze,
    typed_command, unquoted_list, values,
};
use crate::byte_text::truncate_label_bytes;
use crate::commands::data_glue::norm_inv;
use crate::commands::{
    InRange, eval_row_mask, extract_if_in, parse_options, resolve_varlist, split_options,
};
use crate::dataset::{
    ColumnData, PackedDouble, StataDataset, StataNum, StataValue, StataVariable, gather_column,
};
use crate::runtime::ado_loader::strip_enclosing_quotes;
use crate::runtime::ado_spine::confidence_level;
use crate::runtime::control_flow::{expand_numlist_capped, visit_outside_quotes};
use crate::runtime::expr::eval_scalar_expr;
use crate::runtime::expr_ext::{eval_inv_f_tail_pub, format_display};
use crate::runtime::repetitions::{Prepare, repeat, watched_run};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
    format_macro_number,
};
use std::cmp::Reverse;
use std::ops::Range;

/// The options, with the letters that are needed in capitals. Those with `()` have a text.
const NAMES: &str = "Reps() Level() STRata() SAving() TItle() EPS() REJECT() SEED() DOTS() DOTS \
    NODOTS NOIsily TRace NODROP NOWARNing NOHeader NOLegend NOTABLE Verbose DOUBle Header Legend \
    TABLE";
/// Only before version 17, and only from it on.
const OLD: &str = "LEft RIght FORCE";
const NEW: &str = "RSEED() STANDardize ENUMerate";

fn fail(rc: i32, text: impl Into<String>) -> SessionError {
    SessionError::runtime(rc, text)
}

fn gone(name: &str) -> SessionError {
    fail(111, format!("variable {name} not found"))
}

struct Options {
    /// The full name of each option, and its text.
    given: Vec<(String, String)>,
    reps: usize,
    strata: Vec<String>,
    saving: Option<SavingSpec>,
    level: Option<f64>,
    eps: f64,
    /// A mark for every so many repetitions; none for 0.
    dots: usize,
}

impl Options {
    fn has(&self, name: &str) -> bool {
        self.given.iter().any(|(given, _)| given == name)
    }

    /// The text of an option, if it has one.
    fn text(&self, name: &str) -> Option<&str> {
        let mut given = self.given.iter();
        let found = given.find(|(given, text)| given == name && !text.is_empty());
        found.map(|(_, text)| text.as_str())
    }
}

fn read_options(session: &StataSession, raw: &str, old: bool) -> Result<Options, SessionError> {
    let mut given: Vec<(String, String)> = Vec::new();
    let mut entries = Vec::new();
    for opt in parse_options(raw)? {
        let typed = &*opt.raw_name;
        let refused = || fail(198, format!("option {typed} not allowed"));
        let names = if old { OLD } else { NEW }.split_whitespace();
        let mut names = names.chain(NAMES.split_whitespace());
        let found = names.find(|name| {
            let full = name.trim_end_matches("()");
            let least = full.bytes().take_while(u8::is_ascii_uppercase).count();
            opt.arg.is_some() == name.ends_with("()")
                && typed.len() >= least
                && full.to_ascii_lowercase().starts_with(typed)
        });
        let entry = match found.ok_or_else(refused)? {
            "RSEED()" => "SEED()",
            entry => entry,
        };
        // Only `nodots` may come again, and `dots` next to `dots()`.
        if entry != "NODOTS" && entries.contains(&entry) {
            return Err(refused());
        }
        entries.push(entry);
        let text = opt.arg.as_deref().unwrap_or_default().trim();
        let text = if entry == "DOTS" { "1" } else { text };
        let name = entry.trim_end_matches("()").to_ascii_lowercase();
        given.push((name, text.to_string()));
    }
    let mut o = Options {
        given,
        reps: 100,
        strata: Vec::new(),
        saving: None,
        level: None,
        eps: 1e-7,
        dots: 1,
    };
    let both = |a: &str, b: &str| o.has(a) && o.has(b);
    let shown = ["header", "legend", "table"].map(|name| both(name, &format!("no{name}")));
    let counted = both("enumerate", "reps") || both("enumerate", "seed");
    let dots = o.has("nodots") && o.text("dots").is_some_and(|every| every != "0");
    if both("left", "right") || shown.contains(&true) || counted || dots {
        return Err(fail(198, "options may not be combined"));
    }
    if o.has("enumerate") {
        return Err(SessionError::not_implemented("permute, enumerate"));
    }
    if let Some(text) = o.text("reps") {
        // A numlist of one positive integer.
        o.reps = match expand_numlist_capped(text, 1)?.first() {
            Some(n) if *n > 0.0 && n.fract() == 0.0 => *n as usize,
            Some(n) if *n > 0.0 => return Err(fail(126, "reps() must be an integer")),
            _ => return Err(fail(125, "reps() must be positive")),
        };
    }
    if let Some(level) = o.text("level") {
        o.level = Some(parse_level_option(Some(level))?);
    }
    if let Some(list) = o.text("strata") {
        if list.contains('.') {
            return Err(fail(101, "factor and time-series operators not allowed"));
        }
        o.strata = resolve_varlist(session.dataset(), list, false)?;
    }
    if o.has("eps") {
        let eps = o.text("eps").and_then(|text| text.parse::<f64>().ok());
        let eps = eps.filter(|eps| eps.is_finite() && *eps >= 0.0);
        o.eps = eps.ok_or_else(|| fail(198, "option eps() invalid"))?;
    }
    if let Some(every) = o.text("dots") {
        let every = every.parse();
        o.dots = every.map_err(|_| fail(198, "option dots() invalid"))?;
    }
    // `trace` shows no more than `noisily`, like `set trace on`.
    if o.has("nodots") || o.has("noisily") || o.has("trace") {
        o.dots = 0;
    }
    o.saving = o.text("saving").map(read_saving).transpose()?;
    if let Some(file) = &o.saving {
        check_file(session, file)?;
        let path = session.lexical_path(&file.path);
        if path.parent().is_some_and(|dir| !session.fs_exists(dir)) {
            return Err(fail(603, format!("file {} could not be opened", file.path)));
        }
    }
    Ok(o)
}

/// Everything before the first run.
struct Call {
    old: bool,
    var: String,
    items: Vec<ExpItem>,
    options: Options,
    level: f64,
    /// The command of the first run, and of the repetitions.
    first: String,
    again: String,
    if_expr: Option<String>,
    in_range: Option<InRange>,
    /// `r(command)`, and its first word.
    shown: String,
    name: String,
}

/// `text` with blanks for what is in quotes, parentheses or brackets, and a `;` behind it. The `;`
/// is a blank if a quote, a parenthesis or a bracket is still open there.
fn outline(text: &str) -> Vec<u8> {
    let text = format!("{text};");
    let (mut open, mut depth) = (vec![b' '; text.len()], [0usize; 2]);
    visit_outside_quotes(&text, |at, byte| {
        let kind = usize::from(matches!(byte, b'[' | b']'));
        if matches!(byte, b')' | b']') {
            depth[kind] = depth[kind].saturating_sub(1);
        }
        if depth == [0, 0] {
            open[at] = byte;
        }
        depth[kind] += usize::from(matches!(byte, b'(' | b'['));
    });
    open
}

/// Whether a bracket outside quotes and parentheses holds a weight, as in `[aw=w]`. A subscript has
/// no `=` other than in a comparison.
fn weighted(text: &str) -> bool {
    let (open, bytes) = (outline(text), text.as_bytes());
    let mut inside = false;
    let single = |at: usize| {
        let near = [at.checked_sub(1), Some(at + 1)];
        let near = near.map(|at| at.and_then(|at| bytes.get(at)));
        !near.iter().flatten().any(|b| b"=<>!~".contains(b))
    };
    (0..bytes.len()).any(|at| {
        inside = if inside {
            open[at] != b']'
        } else {
            open[at] == b'['
        };
        inside && bytes[at] == b'=' && single(at)
    })
}

/// Whether an `if` or an `in` is outside quotes and parentheses. No variable has these names, so the
/// words are qualifiers wherever they stand.
fn qualified(text: &str) -> bool {
    let open = outline(text);
    String::from_utf8_lossy(&open)
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|word| word == "if" || word == "in")
}

fn read_call(session: &StataSession, rest: &str, old: bool) -> Result<Call, SessionError> {
    let Some(colon) = find_top_level(rest, ':') else {
        let words: Vec<&str> = split_options(rest).0.split_whitespace().collect();
        let first_form = words
            .get(1)
            .is_some_and(|word| word.starts_with(['"', '`']));
        if words.len() < 2 || words.contains(&"using") || old && first_form {
            return Err(SessionError::not_implemented("permute without a colon"));
        }
        return Err(fail(101, "permute requires a command after a colon"));
    };
    let command = typed_command(&rest[colon + 1..])?;
    if command.is_empty() || command.starts_with(':') {
        return Err(fail(198, "command required"));
    }

    let (list, options) = split_options(&rest[..colon]);
    let list = list.trim();
    let (word, list) = list.split_once(char::is_whitespace).unwrap_or((list, ""));
    if word.is_empty() {
        return Err(fail(102, "too few variables specified"));
    }
    if word.contains(['*', '?', '-', '~']) {
        return Err(fail(198, "one variable required"));
    }
    if word.contains(['.', '=']) {
        return Err(fail(
            101,
            format!("'{word}' found where a name is expected"),
        ));
    }
    if word == "_all" {
        return Err(gone(word));
    }
    let var = resolve_varlist(session.dataset(), word, false)?.remove(0);
    let (list, outer_if, outer_in) = extract_if_in(list)?;
    let weights = |text: &str| split_weight_clause(text, WeightKind::Frequency);
    if matches!(weights(&list), Ok((_, Some(_)))) {
        return Err(fail(101, "weights not allowed"));
    }
    if list.trim().is_empty() {
        return Err(fail(100, "exp_list required"));
    }
    let items = read_list(session, &unquoted_list(&list)?, "_pm")?;
    let options = read_options(session, options, old)?;
    if options.strata.contains(&var) {
        return Err(fail(198, format!("{var} is also in strata()")));
    }

    // Before the arguments only plain words are allowed: the checks below do not see what is glued
    // to the name of the command, as in `svy:regress y if x` or `summarize(y)if x`.
    let (word, args) = split_bootstrap_command(&command);
    let open = outline(&command);
    let levels = open.windows(2).position(|two| two == b"||");
    let prefix = open[..levels.unwrap_or(open.len())].contains(&b':');
    let plain = |c: char| c.is_alphanumeric() || c == '_' || c.is_ascii_whitespace();
    let alone = |args: &&str| {
        let before = &command[..command.len() - args.len()];
        before.chars().all(plain) && !qualified(before)
    };
    let args = args.filter(|_| !prefix).filter(alone).ok_or_else(|| {
        SessionError::not_implemented("permute with a prefix or with text glued to the command")
    })?;
    if open.last() != Some(&b';') {
        let text = "permute with an open quote, parenthesis or bracket in the command";
        return Err(SessionError::not_implemented(text));
    }
    let (main, more) = split_options(args);
    let default = confidence_level(session);
    for opt in parse_options(more).unwrap_or_default() {
        let other = Some(&opt).filter(|opt| is_level_option(&opt.name));
        let other = other.and_then(|opt| parse_level_option(opt.arg.as_deref()).ok());
        let differ = |a: f64, b: f64| a != default && b != default && a != b;
        if options.level.zip(other).is_some_and(|(a, b)| differ(a, b)) {
            return Err(fail(198, "level() specified twice"));
        }
    }
    let name = canonical_bootstrap_cmdname(&word);
    let mut call = Call {
        old,
        var,
        items,
        level: options.level.unwrap_or(default),
        options,
        first: command.clone(),
        again: command.clone(),
        if_expr: None,
        in_range: None,
        shown: shown_command(&name, args),
        name,
    };
    // What stays in the command would choose rows again in every repetition.
    let text = "permute with if, in or a weight at this place of the command";
    let refused = Err(SessionError::not_implemented(text));
    if levels.is_some() {
        let outer = outer_if.is_some() || outer_in.is_some();
        let left = outer || weighted(args) || qualified(args);
        return if left { refused } else { Ok(call) };
    }
    let (body, weight) = weights(main)?;
    let (body, inner_if, inner_in) = extract_if_in(&body)?;
    let left = |text: &str| weighted(text) || qualified(text);
    if left(more) || left(&body) {
        return refused;
    }
    if outer_if.is_some() && inner_if.is_some() || outer_in.is_some() && inner_in.is_some() {
        return Err(fail(198, "if and in are allowed on one side of the colon"));
    }
    if old && weight.is_some() && !call.options.has("force") {
        return Err(fail(101, "weights not allowed"));
    }
    call.if_expr = outer_if.or(inner_if);
    call.in_range = outer_in.or(inner_in);
    let mut sample = String::new();
    if let Some(text) = &call.if_expr {
        sample += &format!(" if {}", text.trim());
    }
    if let Some(range) = &call.in_range {
        let rows = range.resolve(session.dataset().n_obs())?;
        sample += &format!(" in {}/{}", rows.start() + 1, rows.end() + 1);
    }
    let weight = weight.map(|w| format!(" [{}= {}]", w.kind.stata_name(), squeeze(&w.expr)));
    let main = format!("{}{}", body.trim(), weight.unwrap_or_default());
    let comma = if more.trim().is_empty() { "" } else { "," };
    let before = command[..command.len() - args.len()].trim_end();
    call.first = format!("{before} {main}{sample}{comma}{more}");
    if !call.options.has("nodrop") {
        sample.clear();
    }
    call.again = format!("{before} {main}{sample}{comma}{more}");
    let shown = posted_command(&call.name, &format!("{main}{sample}{comma}{more}"));
    call.shown = shown.trim_end().to_string();
    Ok(call)
}

/// How the values of the variable move in one repetition.
enum Rule {
    /// All rows of a stratum change places, from where the last repetition left them.
    All,
    /// Only so many first rows do (0: the first one of each stratum), from the start, which is
    /// in this variable.
    First(String, usize),
    /// Version 16, one or two values: each row takes the higher one with the probability of the
    /// rows and values left in its stratum. The two, and how many higher ones each stratum has.
    Two(ColumnData, Vec<usize>),
    /// Version 16: the rows are sorted by two random numbers, and a row takes the value that is
    /// now at its place of the start, which is in this variable.
    Sort(String),
}

struct Shuffle {
    var: String,
    /// The variable with the number of the stratum, by which the data are sorted.
    group: Option<String>,
    rule: Rule,
    rows: usize,
}

/// `runiformint(0, m - 1)`: the leading bits of random numbers until one is small enough.
fn below(session: &StataSession, m: usize) -> Result<usize, SessionError> {
    if m <= 1 {
        return Ok(0);
    }
    let bits = usize::BITS - (m - 1).leading_zeros();
    loop {
        let raw = session.rng_raw_u64();
        let raw = raw.ok_or_else(|| SessionError::not_implemented("permute, this generator"))?;
        let k = (raw >> (64 - bits)) as usize;
        if k < m {
            return Ok(k);
        }
    }
}

/// Without the numbers of the generator in use nothing would be shuffled.
fn check_generator(session: &StataSession) -> Result<(), SessionError> {
    match session.rng_is_supported() {
        true => Ok(()),
        false => Err(SessionError::not_implemented(format!(
            "permute with {}",
            rustata_mata::stdlib::random::NO_DRAWS
        ))),
    }
}

fn temporary(session: &mut StataSession, data: ColumnData) -> Result<String, SessionError> {
    let name = session.allocate_tempvar();
    let variable = StataVariable::new(name.clone(), data);
    session.dataset_mut().add_variable(variable)?;
    Ok(name)
}

fn numbers(numbers: impl Iterator<Item = usize>) -> ColumnData {
    let numbers = numbers.map(|n| PackedDouble::from_f64_lossy(n as f64));
    ColumnData::Double(numbers.collect())
}

fn column(session: &StataSession, name: &str) -> Result<ColumnData, SessionError> {
    let variable = session.dataset().variable(name).ok_or_else(|| gone(name))?;
    Ok(variable.data().clone())
}

impl Shuffle {
    /// Sorts the data for the runs and finds the rule; also the number of strata.
    fn new(session: &mut StataSession, call: &Call) -> Result<(Self, usize), SessionError> {
        let data = session.dataset();
        let rows = data.n_obs();
        let index = |name: &String| data.variable_index(name).ok_or_else(|| gone(name));
        let var = index(&call.var)?;
        let strata = call.options.strata.iter().map(index);
        let strata = strata.collect::<Result<Vec<usize>, _>>()?;
        let by = |keys: &[usize]| {
            let vars = data.variables();
            StataDataset::group_variables_all_rows_sorted_with_threads(vars, rows, keys, 1)
        };
        let values = by(&[var]);
        // The place of the value of each row among the values.
        let mut value = vec![0; rows];
        for k in 0..values.len() {
            values.group(k).iter().for_each(|row| value[*row] = k);
        }
        let source = data.variables()[var].data().clone();
        let missing = |k| match source.get(values.first_row(k)) {
            Some(StataValue::Numeric(StataNum::Missing(kind))) => Some(kind),
            _ => None,
        };
        let text = data.variables()[var].storage_type().is_string();
        let two = !text && values.len() <= 2 && (0..values.len()).all(|k| missing(k).is_none());
        let mut groups: Vec<Vec<usize>> = vec![(0..rows).collect()];
        if !strata.is_empty() {
            let strata = by(&strata);
            groups = (0..strata.len())
                .map(|k| strata.group(k).to_vec())
                .collect();
        }
        let count = |rows: &Vec<usize>, k| rows.iter().filter(|row| value[**row] == k).count();
        let mut first = None;
        if !call.old {
            if (groups.iter()).all(|rows| count(rows, value[rows[0]]) == rows.len()) {
                return Err(fail(409, format!("{} does not vary", call.var)));
            }
            if text {
                return Err(fail(109, format!("{} is a string variable", call.var)));
            }
            if strata.is_empty() {
                // One value that fills more than 40 percent of the rows stays, except `.`.
                let size = |k: &usize| (values.group_len(*k), two && *k == 1, Reverse(*k));
                let most = (0..values.len()).max_by_key(size).unwrap_or(0);
                let same = values.group_len(most);
                if 5 * same > 2 * rows && missing(most) != Some(StataMissing::Dot) {
                    groups[0].sort_by_key(|row| value[*row] == most);
                    first = Some(rows - same);
                }
            } else if two {
                // One of the two values is in every stratum once.
                let once = |k: &usize| groups.iter().all(|rows| count(rows, *k) == 1);
                if let Some(one) = (0..2).find(once) {
                    let front = |rows: &mut Vec<usize>| rows.sort_by_key(|row| value[*row] != one);
                    groups.iter_mut().for_each(front);
                    first = Some(0);
                }
            }
        }
        let high = values.len() - 1;
        let pair = [0, high].map(|k| Some(values.first_row(k)));
        let pair = gather_column(&source, &pair);
        let highs = groups.iter().map(|rows| count(rows, high)).collect();
        let order: Vec<usize> = groups.iter().flatten().copied().collect();
        if order.iter().enumerate().any(|(to, from)| to != *from) {
            session.dataset_mut().permute_rows(&order)?;
        }
        let mut group = None;
        if !strata.is_empty() || first.is_some() {
            // Without strata the rows that stay are a second group.
            let stay = first.filter(|first| *first > 0).unwrap_or(rows);
            let number = groups.iter().zip(1..);
            let number = number.flat_map(|(rows, k)| rows.iter().map(move |_| k));
            let number = number.enumerate().map(|(i, k)| k + usize::from(i >= stay));
            let name = temporary(session, numbers(number))?;
            session.dataset_mut().set_sort_keys(vec![name.clone()]);
            group = Some(name);
        }
        let rule = if let Some(first) = first {
            let start = column(session, &call.var)?;
            Rule::First(temporary(session, start)?, first)
        } else if !call.old {
            Rule::All
        } else if two {
            Rule::Two(pair, highs)
        } else if session.version_num() < 9.1 {
            let text = "permute of more than two values before version 9.1";
            return Err(SessionError::not_implemented(text));
        } else {
            Rule::Sort(temporary(session, numbers(0..rows))?)
        };
        let shuffle = Self {
            var: call.var.clone(),
            group,
            rule,
            rows,
        };
        Ok((shuffle, groups.len()))
    }

    /// The variables whose values [`Self::next`] reads.
    fn reads(&self) -> Vec<String> {
        let mut names = vec![self.var.clone()];
        names.extend(self.group.clone());
        if let Rule::First(name, _) | Rule::Sort(name) = &self.rule {
            names.push(name.clone());
        }
        names
    }

    fn next(&self, session: &mut StataSession) -> Result<(), SessionError> {
        let now = column(session, &self.var)?;
        let rows = session.dataset().n_obs();
        if rows > self.rows {
            let text = "permute of a command that adds observations";
            return Err(SessionError::not_implemented(text));
        }
        if rows == 0 && !matches!(self.rule, Rule::Sort(_)) {
            let two = matches!(self.rule, Rule::Two(..));
            let rc = if two { 198 } else { 2000 };
            return Err(fail(rc, "the command left no observations"));
        }
        check_generator(session)?;
        let read = |session: &StataSession, name: &str| {
            let numbers = column(session, name)?;
            let number = |row| match numbers.get_num(row) {
                Some(StataNum::Finite(v)) => v as usize,
                _ => 0,
            };
            Ok::<_, SessionError>((0..rows).map(number).collect::<Vec<usize>>())
        };
        let mut group = vec![1; rows];
        if let Some(name) = &self.group {
            if session.dataset().sort_keys().first() != Some(name) {
                let text = "permute, strata() of a command that sorts the data";
                return Err(match self.rule {
                    Rule::First(..) => fail(5, "not sorted"),
                    _ => SessionError::not_implemented(text),
                });
            }
            if !matches!(self.rule, Rule::First(_, 1..)) {
                group = read(session, name)?;
            }
        }
        let mut strata: Vec<Range<usize>> = Vec::new();
        for part in group.chunk_by(|a, b| a == b) {
            let start = strata.last().map_or(0, |last| last.end);
            strata.push(start..start + part.len());
        }
        // Where each row takes its value from.
        let mut from: Vec<Option<usize>> = (0..rows).map(Some).collect();
        let column = match &self.rule {
            Rule::All | Rule::First(..) => {
                let (source, places) = match &self.rule {
                    Rule::First(start, first) => (column(session, start)?, (*first).max(1)),
                    _ => (now, rows),
                };
                for part in strata {
                    for i in part.clone().take(places) {
                        from.swap(i, i + below(session, part.end - i)?);
                    }
                }
                gather_column(&source, &from)
            }
            Rule::Two(pair, highs) => {
                for part in strata {
                    let mut left = highs[group[part.start] - 1];
                    for i in part.clone() {
                        let take = session.rng_uniform() < left as f64 / (part.end - i) as f64;
                        left -= usize::from(take);
                        from[i] = Some(usize::from(take));
                    }
                }
                gather_column(pair, &from)
            }
            Rule::Sort(place) => {
                let draw = |_| session.rng_uniform();
                let one: Vec<f64> = (0..rows).map(draw).collect();
                let two: Vec<f64> = (0..rows).map(draw).collect();
                let mut order: Vec<usize> = (0..rows).collect();
                order.sort_by(|a, b| {
                    let ties = one[*a].total_cmp(&one[*b]);
                    let ties = ties.then(two[*a].total_cmp(&two[*b]));
                    group[*a].cmp(&group[*b]).then(ties)
                });
                session.dataset_mut().permute_rows(&order)?;
                let keys = self.group.iter().cloned().collect();
                session.dataset_mut().set_sort_keys(keys);
                let place = read(session, place)?.into_iter();
                let from: Vec<_> = place.map(|row| order.get(row).copied()).collect();
                gather_column(&now, &from)
            }
        };
        let data = session.dataset_mut();
        data.replace_variable_data(&self.var, column)
    }
}

/// What the runs give.
struct Results {
    stats: Vec<Stat>,
    observed: Vec<f64>,
    /// For each statistic its values, `NaN` for a missing one.
    values: Vec<Vec<f64>>,
    rows: usize,
    strata: usize,
    state: String,
}

fn is_expression(stat: &Stat) -> bool {
    matches!(stat.source, StatSource::Expr(_))
}

/// `keep` becomes the data that are put back at the end: those before the first run for an old
/// version, else those after it.
fn runs(
    session: &mut StataSession,
    call: &Call,
    run: &Repeat<'_>,
    keep: &mut Option<StataDataset>,
) -> Result<Results, SessionError> {
    let o = &call.options;
    let noisily = o.has("noisily") || o.has("trace");
    let execute = |session: &mut StataSession, command: &str| {
        session.check_cancelled()?;
        let output = session.output_enabled();
        session.set_output_enabled(output && noisily);
        let result = run(session, command);
        session.set_output_enabled(output);
        result
    };
    check_generator(session)?;
    if let Some(seed) = o.text("seed") {
        execute(session, &format!("set seed {seed}"))?;
    }
    check_generator(session)?;
    let state = session.rng_state().state_code();
    if call.old && !o.strata.is_empty() && !o.has("nodrop") {
        let full = format!("!missing({})", o.strata.join(", "));
        let full = eval_row_mask(session, Some(&full), None)?;
        session.dataset_mut().retain_rows(&full)?;
    }
    session.write_output_line(&format!("(running {} on estimation sample)", call.name));
    execute(session, &call.first)?;

    let stats = list_stats(session, &call.items, "_pm")?;
    let left = left_out(session);
    let double = o.has("double") || o.saving.as_ref().is_some_and(|file| file.double);
    let stored = |value: StataNum| match value {
        StataNum::Finite(_) if !double => value.to_packed_float().to_stata_num(),
        value => value,
    };
    let stored = |value| match stored(value) {
        StataNum::Finite(v) => v,
        StataNum::Missing(_) => f64::NAN,
    };
    let mut observed = Vec::new();
    for (stat, value) in stats.iter().zip(values(session, &stats)) {
        let value = stored(value?);
        if value.is_nan() {
            let text = format!("'{}' is missing in the full sample", stat_var_label(stat));
            return Err(fail(322, text));
        }
        // From here on Stata has the value only as a text.
        observed.push(format_macro_number(value).parse().unwrap_or(value));
    }
    let rejected = |session: &StataSession| match o.text("reject") {
        Some(exp) => eval_scalar_expr(session, exp).map(|value| value != StataScalar::Float(0.0)),
        None => Ok(false),
    };
    if rejected(session).map_err(|_| fail(198, "option reject() invalid"))? {
        return Err(fail(9, "the results of the full sample are rejected"));
    }

    let mut sample = None;
    if !o.has("nodrop") {
        let mut rows = eval_row_mask(session, call.if_expr.as_deref(), call.in_range.as_ref())?;
        let used = session.e_sample();
        match used.filter(|used| used.contains(&true) && used.len() == rows.len()) {
            Some(used) => (rows.iter_mut().zip(used)).for_each(|(row, used)| *row &= used),
            None if o.has("nowarning") => {}
            None => session.write_output_line(
                "warning: the command does not set e(sample), so no observations are excluded",
            ),
        }
        sample = Some(rows);
    }
    keep.get_or_insert_with(|| session.dataset().clone());
    if let Some(sample) = sample {
        session.dataset_mut().retain_rows(&sample)?;
    }
    let rows = session.dataset().n_obs();
    if rows == 0 {
        return Err(fail(2000, "no observations"));
    }
    let (shuffle, strata) = Shuffle::new(session, call)?;

    // The values as bits, which are the same for the same missing ones.
    let again = |session: &mut StataSession, _| {
        let good = match execute(session, &call.again) {
            Err(error) if error.ends_repetitions() => return Err(error),
            result => result.is_ok() && !rejected(session).unwrap_or(true),
        };
        if !good || !leaves_out_the_same(session, &left) {
            return Ok(vec![f64::NAN.to_bits(); stats.len()]);
        }
        let new = values(session, &stats).into_iter();
        let new = new.map(|value| value.map_or(f64::NAN, stored).to_bits());
        Ok(new.collect())
    };
    let change = |session: &mut StataSession| shuffle.next(session);
    let shuffled = Prepare {
        change: &change,
        reads: &shuffle.reads(),
    };
    shuffle.next(session)?;
    let (first, first_run) = watched_run(session, |session| again(session, 0));
    let first_run = first_run.filter(|_| !noisily);
    let mut calls: Vec<Vec<u64>> = vec![first?];
    let shuffled = Some(shuffled);
    repeat(session, first_run, o.reps, shuffled, again, &mut calls)?;

    let mut found: Vec<Vec<f64>> = vec![Vec::new(); stats.len()];
    let mut marks = String::new();
    for (i, now) in (1..).zip(calls) {
        let now: Vec<f64> = now.into_iter().map(f64::from_bits).collect();
        if o.dots > 0 && i % o.dots == 0 {
            match i / o.dots % 10 {
                0 => marks += &with_commas(i),
                _ if now.iter().any(|v| v.is_nan()) => marks.push('x'),
                _ => marks.push('.'),
            }
        }
        for (column, value) in found.iter_mut().zip(now) {
            column.push(value);
        }
    }
    if o.dots > 0 {
        let reps = with_commas(o.reps);
        session.write_output_line(&format!("\nPermutations ({reps}): {marks} done"));
    }
    // A new version counts the rows that the last run leaves.
    let last = session.dataset().n_obs();
    let rows = if call.old { rows } else { last };
    Ok(Results {
        stats,
        observed,
        values: found,
        rows,
        strata,
        state,
    })
}

fn with_commas(n: usize) -> String {
    let shown = format_display(StataNum::Finite(n as f64), "%15.0fc");
    shown.map_or_else(|| n.to_string(), |s| s.trim().to_string())
}

/// A count, its proportion, the standard error, and the bounds of the exact interval or of the
/// one of Wald.
fn proportion(count: usize, n: usize, level: f64, wald: bool) -> [f64; 5] {
    let (c, m) = (count as f64, n as f64);
    let p = if n == 0 { f64::NAN } else { c / m };
    let se = (p * (1.0 - p) / m).sqrt();
    let half = (1.0 - level / 100.0) / 2.0;
    let tail = |a: f64, b: f64| eval_inv_f_tail_pub(2.0 * a, 2.0 * b, half).unwrap_or(f64::NAN);
    let (mut low, mut high) = (0.0, 1.0);
    if n == 0 || wald && se == 0.0 {
        (low, high) = (f64::NAN, f64::NAN);
    } else if wald {
        let reach = norm_inv(1.0 - half) * se;
        (low, high) = ((p - reach).max(0.0), (p + reach).min(1.0));
    } else {
        if count > 0 {
            low = c / (c + (m - c + 1.0) * tail(m - c + 1.0, c));
        }
        if count < n {
            let f = (c + 1.0) * tail(c + 1.0, m - c);
            high = f / (m - c + f);
        }
    }
    [c, p, se, low, high]
}

pub fn exec_permute(
    session: &mut StataSession,
    rest: &str,
    run: &Repeat<'_>,
) -> Result<(), SessionError> {
    let old = session.version_num() < 17.0;
    let call = read_call(session, rest, old);
    session.r_returns_mut().clear();
    let call = call?;
    session.clear_estimation();
    let output = session.output_enabled();
    let mut keep = old.then(|| session.dataset().clone());
    let results = runs(session, &call, run, &mut keep);
    session.set_output_enabled(output);
    if let Some(data) = keep {
        session.set_dataset(data);
    }
    session.clear_estimation();
    session.r_returns_mut().clear();
    report(session, &call, &results?)
}

fn report(session: &mut StataSession, call: &Call, found: &Results) -> Result<(), SessionError> {
    let (o, stats) = (&call.options, &found.stats);
    let title = o.text("title").map(strip_enclosing_quotes);
    let title = title.filter(|title| !title.is_empty());
    let title = title.unwrap_or("Monte Carlo permutation results");
    let stripes = posted_stripes(stats);
    // For lower, upper and two-sided tests, and each statistic.
    let mut sides: [Vec<[f64; 5]>; 3] = Default::default();
    let (mut n, mut standard) = (Vec::new(), Vec::new());
    for (column, t) in found.values.iter().zip(&found.observed) {
        let seen: Vec<f64> = column.iter().copied().filter(|v| !v.is_nan()).collect();
        let lower = seen.iter().filter(|v| **v <= t + o.eps).count();
        let upper = seen.iter().filter(|v| **v >= t - o.eps).count();
        let both = (2 * lower.min(upper)).min(seen.len());
        for (k, count) in [lower, upper, both].into_iter().enumerate() {
            sides[k].push(proportion(count, seen.len(), call.level, k == 2));
        }
        let m = seen.len() as f64;
        let mean = seen.iter().sum::<f64>() / m;
        let spread = seen.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / m;
        n.push(m);
        standard.push((t - mean) / spread.sqrt());
    }

    let coefficients = stats.iter().filter(|stat| !is_expression(stat)).count();
    let expressions = stats.len() - coefficients;
    let labels: Vec<String> = stats.iter().map(stat_var_label).collect();
    let strata = o.strata.join(" ");
    let matrix = |names: &[&str], cells: Vec<f64>| {
        let cells = cells.into_iter().map(|v| match v.is_finite() {
            true => MatrixCell::Finite(v),
            false => MatrixCell::Missing(StataMissing::Dot),
        });
        let names = names.iter().map(|name| (String::new(), name.to_string()));
        let (rows, cols) = (names.len(), stripes.len());
        let (names, cells) = (names.collect(), cells.collect());
        StataMatrix::new(rows, cols, names, stripes.clone(), cells)
    };
    let one = |cells: &[f64]| matrix(&["y1"], cells.to_vec());
    let part = |k: usize, i: usize| sides[k].iter().map(|side| side[i]).collect::<Vec<f64>>();
    let mut scalars = vec![
        ("N", found.rows as f64),
        ("n_reps", o.reps as f64),
        ("N_reps", o.reps as f64),
        ("k_exp", expressions as f64),
        ("k_eexp", coefficients as f64),
        ("level", call.level),
        ("version", 2.0),
    ];
    let mut macros = vec![
        ("cmd", "permute".to_string()),
        ("command", call.shown.clone()),
        ("permvar", call.var.clone()),
        ("title", title.to_string()),
        ("rngstate", found.state.clone()),
        ("seed", found.state.clone()),
    ];
    let mut matrices = vec![
        ("b".to_string(), one(&found.observed)),
        ("n".to_string(), one(&n)),
        ("reps".to_string(), one(&n)),
    ];
    if !strata.is_empty() {
        let count = found.strata as f64;
        scalars.extend([("n_strata", count), ("N_strata", count)]);
        macros.push(("strata", strata.clone()));
    }
    if n.iter().any(|n| *n < o.reps as f64) {
        macros.push(("missing", "missing".to_string()));
    }
    if o.has("standardize") {
        matrices.push(("b_std".to_string(), one(&standard)));
    }
    let side = ["left", "right"].iter().position(|side| o.has(side));
    let names = [(0, "_lower"), (1, "_upper"), (2, "_twosided")];
    for (k, name) in names.into_iter().chain(side.map(|k| (k, ""))) {
        if k < 2 {
            matrices.push((format!("c{name}"), one(&part(k, 0))));
        }
        let bounds = matrix(&["ll", "ul"], [part(k, 3), part(k, 4)].concat());
        let p = if name.is_empty() { "" } else { "_p" };
        matrices.push((format!("p{name}"), one(&part(k, 1))));
        matrices.push((format!("se{p}{name}"), one(&part(k, 2))));
        matrices.push((format!("ci{p}{name}"), bounds));
    }
    if let Some(k) = side {
        macros.push(["left", "right"].map(|side| (side, side.to_string()))[k].clone());
        macros.push(("event", ["T <= T(obs)", "T >= T(obs)"][k].to_string()));
    }
    let r = session.r_returns_mut();
    for (name, value) in scalars {
        r.set_scalar(name, StataScalar::from_f64(value));
    }
    for (name, value) in macros {
        r.set_macro(name, value);
    }
    for (label, i) in labels.iter().zip(1..) {
        r.set_macro(format!("exp{i}"), label.clone());
    }
    for (name, value) in matrices {
        r.set_matrix(name, value);
    }

    if let Some(file) = &o.saving {
        let double = file.double || o.has("double");
        let label = format!("permute {} : {}", call.var, call.name);
        let mut data = StataDataset::new();
        data.set_obs(o.reps)?;
        data.set_dataset_label_bytes(Some(truncate_label_bytes(label.as_bytes(), 80)));
        // Each `/cut1` is an equation of its own.
        let equations = stripes.chunk_by(|a, b| a.0 == b.0 && a.0 != "/").count();
        let mut chars = vec![
            ("command", call.shown.clone()),
            ("permvar", call.var.clone()),
            ("N", found.rows.to_string()),
            ("k_eq", equations.to_string()),
            ("k_eexp", coefficients.to_string()),
            ("k_exp", expressions.to_string()),
            ("pm_version", "2".to_string()),
            ("n_reps", o.reps.to_string()),
            ("seed", found.state.clone()),
        ];
        if !call.old {
            chars.push(("permvarname", call.var.clone()));
        }
        if !strata.is_empty() {
            chars.push(("strata", strata));
            let name = if call.old { "N_strata" } else { "n_strata" };
            chars.push((name, found.strata.to_string()));
        }
        for (name, value) in chars {
            data.set_characteristic("_dta", name, value);
        }
        for (j, stat) in stats.iter().enumerate() {
            let column = found.values[j].iter().map(|v| StataNum::from_f64(*v));
            add_result(&mut data, stat, column, double, Some(&stripes[j]))?;
            let observed = format_macro_number(found.observed[j]);
            data.set_characteristic(&stat.var, "permute", observed);
        }
        save_rolling_dataset(session, file, &data)?;
    }

    let mut lines = Vec::new();
    let header = !o.has("noheader");
    if header {
        let shown = [title, &format!("Permutation variable: {}", call.var), ""];
        let mut counts = vec![("observations", found.rows), ("permutations", o.reps)];
        if !o.strata.is_empty() {
            counts.insert(1, ("strata", found.strata));
        }
        lines.push(String::new());
        for (left, (name, n)) in shown.iter().zip(counts) {
            let name = format!("Number of {name}");
            lines.push(format!("{left:<44}{name:<22} = {:>7}", with_commas(n)));
        }
    }
    if header && !o.has("nolegend") {
        lines.push(format!("\n{:>13}: {}", "Command", call.shown));
        for (stat, (eq, term)) in stats.iter().zip(&stripes) {
            if o.has("verbose") || is_expression(stat) {
                let term = match eq.as_str() {
                    "" => term.clone(),
                    eq => format!("[{eq}]{term}"),
                };
                lines.push(format!("{term:>13}: {}", stat_var_label(stat)));
            }
        }
    }
    if !o.has("notable") {
        let statistics = if o.has("standardize") {
            ("Std. T(obs)", &standard[..])
        } else {
            ("T(obs)", &found.observed[..])
        };
        table(&mut lines, call.level, statistics, &stripes, &sides, &n);
    }
    for line in lines {
        session.write_output_line(&line);
    }
    Ok(())
}

fn table(
    lines: &mut Vec<String>,
    level: f64,
    (heading, statistics): (&str, &[f64]),
    stripes: &[(String, String)],
    sides: &[Vec<[f64; 5]>; 3],
    n: &[f64],
) {
    let line = |at: char| format!("{}{at}{}", "-".repeat(13), "-".repeat(65));
    let number = |v: f64, fmt| format_display(StataNum::from_f64(v), fmt).unwrap_or_default();
    lines.push(format!("\n{}", line('-')));
    lines.push(format!("{:13}|{:>62}", "", "Monte Carlo error"));
    lines.push(format!(
        "{:>12} |{heading:>11}{:>11}{:>8}{:>8}{:>7}{:>7}  [{level}% CI(p)]",
        "T", "Test", "c", "n", "p", "SE(p)"
    ));
    lines.push(line('+'));
    let mut last = "";
    for (j, (eq, term)) in stripes.iter().enumerate() {
        if eq != last {
            lines.push(format!("{eq:<13}|"));
            last = eq;
        }
        for (k, kind) in ["lower", "upper", "two-sided"].into_iter().enumerate() {
            let [c, share @ ..] = sides[k][j];
            let (mut start, mut counts) = (format!("{:12} |{:11}", "", ""), String::new());
            if k == 0 {
                start = format!("{term:>12} |{:>11}", number(statistics[j], "%9.0g"));
            }
            if k < 2 {
                counts = format!("{c:>8}{:>8}", n[j]);
            }
            let share: String = share.map(|v| format!("{:>7}", number(v, "%6.4f"))).concat();
            lines.push(format!("{start}{kind:>11}{counts:>16}{share}"));
        }
    }
    lines.push(line('-'));
    let notes = [
        "Notes: For lower one-sided test, c = #{T <= T(obs)} and p = p_lower = c/n.",
        "       For upper one-sided test, c = #{T >= T(obs)} and p = p_upper = c/n.",
        "       For two-sided test, p = 2*min(p_lower, p_upper); SE and CI approximate.",
    ];
    lines.extend(notes.map(str::to_string));
}
