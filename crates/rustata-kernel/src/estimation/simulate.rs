//! `simulate [exp_list], reps(#) [options] : command`: call a command again and again and make a
//! data set of its results. Its first form was `simulate "command" exp_list, reps(#) [options]`.
//!
//! The names, labels and characteristics of the variables, which errors stop it and when, and
//! what stays in memory are black-box Stata 19.5. The data are not restored between the calls.

use super::bootstrap::{
    ExpItem, SavingSpec, Stat, StatSource, canonical_bootstrap_cmdname, find_top_level,
    parse_exp_list, parse_saving, posted_command, posted_stripes, quoted_list, resolve_stats,
    split_bootstrap_command, stat_var_label,
};
use super::jackknife::is_matrix;
use super::rolling::save_rolling_dataset;
use crate::byte_text::truncate_label_bytes;
use crate::commands::{
    extract_if_in, is_reserved_stata_name, is_valid_stata_name_syntax, parse_options, split_options,
};
use crate::dataset::{ColumnData, StataDataset, StataNum, StataVariable};
use crate::runtime::ado_loader::{quoted_end, strip_enclosing_quotes};
use crate::runtime::expr::eval_scalar_expr;
use crate::runtime::repetitions::{repeat, watched_run};
use crate::session::{
    PathAccess, ReturnStore, SessionError, StataMissing, StataScalar, StataSession,
};

/// Runs a command in any copy of the session, on any thread.
pub(super) type Repeat<'a> =
    dyn Fn(&mut StataSession, &str) -> Result<(), SessionError> + Sync + 'a;

fn fail(rc: i32, text: &str) -> SessionError {
    SessionError::runtime(rc, text)
}

#[derive(Default)]
struct Options {
    reps: Option<f64>,
    seed: Option<String>,
    saving: Option<SavingSpec>,
    double: bool,
    noisily: bool,
    nodots: bool,
    nolegend: bool,
}

fn read_options(raw: &str, old: bool) -> Result<Options, SessionError> {
    let mut o = Options {
        nodots: old,
        ..Options::default()
    };
    let mut replace = false;
    for opt in parse_options(raw)? {
        let name = opt.name.as_str();
        let is = |full: &str, least: usize| name.len() >= least && full.starts_with(name);
        let new = ["seed", "nolegend", "legend", "verbose"];
        if old && new.iter().any(|option| option.starts_with(name)) {
            return Err(fail(198, &format!("option {name} not allowed")));
        }
        let integer = |text: &str| match text.parse::<f64>() {
            Ok(v) if v.fract() == 0.0 && (v >= 0.0 || is("reps", 1)) => Ok(v),
            _ => Err(fail(198, &format!("option {name}() invalid"))),
        };
        match opt.arg.as_deref().map(str::trim) {
            Some(n) if is("reps", 1) && o.reps.is_none() => o.reps = Some(integer(n)?),
            Some(seed) if name == "seed" && o.seed.is_none() => o.seed = Some(seed.to_string()),
            Some("") if is("saving", 2) => {}
            Some(file) if is("saving", 2) && o.saving.is_none() && !(old && file.contains(',')) => {
                o.saving = Some(read_saving(file)?);
            }
            Some(n) if name == "dots" => o.nodots = integer(n)? == 0.0,
            Some(n) if old && is("every", 2) && integer(n)? > 0.0 => {}
            None if old && name == "replace" => replace = true,
            None if old && (is("noheader", 3) || is("nowarn", 3)) => {}
            None if old && is("dots", 3) => o.nodots = false,
            None if name == "nodots" || old && name == "nodot" => o.nodots = true,
            None if is("nolegend", 3) => o.nolegend = true,
            None if is("noisily", 3) => o.noisily = true,
            None if is("double", 4) => o.double = true,
            None if name == "dots" || is("legend", 1) || is("trace", 2) || is("verbose", 1) => {}
            _ => return Err(fail(198, &format!("option {name} not allowed"))),
        }
    }
    match &mut o.saving {
        Some(file) => file.replace |= replace,
        None if replace => return Err(fail(198, "option replace not allowed without saving()")),
        None => {}
    }
    Ok(o)
}

/// `saving()`: a file name without an extension gets `.dta`.
pub(super) fn read_saving(text: &str) -> Result<SavingSpec, SessionError> {
    let mut file = parse_saving(text)?;
    if std::path::Path::new(&file.path).extension().is_none() {
        file.path.push_str(".dta");
    }
    Ok(file)
}

/// A file that exists is an error without `replace`.
pub(super) fn check_file(session: &StataSession, file: &SavingSpec) -> Result<(), SessionError> {
    let path = session.lexical_path(&file.path);
    let path = session.authorize_path(&path, PathAccess::Write)?;
    if !file.replace && session.fs_exists(&path) {
        let text = format!("file {} already exists", path.display());
        return Err(fail(602, &text));
    }
    Ok(())
}

/// The text in quotes at the start of `text`, and what follows it.
pub(super) fn leading_quote(text: &str) -> Option<(&str, &str)> {
    let quoted = text.starts_with('"') || text.starts_with("`\"");
    let (first, rest) = text.split_at(quoted.then(|| quoted_end(text.as_bytes(), 0))?);
    Some((strip_enclosing_quotes(first).trim(), rest))
}

/// The command after the colon. Its name alone can be in quotes.
pub(super) fn typed_command(text: &str) -> Result<String, SessionError> {
    match leading_quote(text.trim()) {
        Some((name, _)) if name.contains([' ', ',']) => {
            Err(fail(111, &format!("{name} not found")))
        }
        Some((name, args)) => Ok(format!("{name}{args}")),
        None => Ok(text.trim().to_string()),
    }
}

const OPERATORS: [char; 12] = ['+', '-', '*', '/', '^', '<', '>', '&', '|', '!', '~', '='];

/// Whether there is an operator outside parentheses. Only `/` can be in a list without them.
fn has_operator(list: &str) -> bool {
    let list = list.replace("==", "~");
    let mut operators = "+-*^<>&|!~,".chars();
    operators.any(|c| find_top_level(&list, c).is_some())
}

/// Whether the text before a quote ends in an operator, as `s==`. A single `=` follows a name.
fn ends_in_operator(text: &str) -> bool {
    let text = text.trim_end();
    let text = text.strip_suffix('=').unwrap_or(text);
    text.ends_with(OPERATORS)
}

/// Whether the text behind a quote starts with an operator. A single `=` follows a name.
fn starts_with_operator(text: &str) -> bool {
    let text = text.trim_start();
    text.starts_with(OPERATORS) && (text.starts_with("==") || !text.starts_with('='))
}

/// The expression list without the quotes that can be around any piece of it.
pub(super) fn unquoted_list(list: &str) -> Result<String, SessionError> {
    let (mut out, mut rest, mut depth) = (String::new(), list, 0);
    while let Some(c) = rest.chars().next() {
        rest = match leading_quote(rest) {
            Some((piece, _)) if depth == 0 && find_top_level(piece, ',').is_some() => {
                return Err(fail(7, "',' found where expression expected"));
            }
            Some((piece, behind))
                if depth == 0
                    && (has_operator(piece)
                        || ends_in_operator(&out)
                        || starts_with_operator(behind)) =>
            {
                return Err(fail(198, "expression list invalid"));
            }
            Some((piece, rest)) if depth == 0 => {
                out.push_str(quoted_list(piece)?);
                out.push(' ');
                rest
            }
            found => {
                depth += i32::from(c == '(') - i32::from(c == ')');
                let len = found.map_or(c.len_utf8(), |(_, tail)| rest.len() - tail.len());
                out.push_str(&rest[..len]);
                &rest[len..]
            }
        };
    }
    if out.trim().is_empty() && !list.trim().is_empty() {
        return Err(fail(198, "expression list invalid"));
    }
    Ok(out)
}

/// `_dta[command]`: the parts of a multilevel command between its `||` are in parentheses, and
/// its weight, `if` and `in` follow them.
pub(super) fn shown_command(name: &str, args: &str) -> String {
    let (mut parts, mut from, mut depth) = (Vec::new(), 0, 0);
    for (i, c) in args.char_indices() {
        depth += i32::from(c == '(') - i32::from(c == ')');
        if depth == 0 && i >= from && args[i..].starts_with("||") {
            parts.push(&args[from..i]);
            from = i + 2;
        }
    }
    if parts.is_empty() {
        return posted_command(name, args);
    }
    parts.push(&args[from..]);
    let (mut out, mut weights, mut sample) = (name.to_string(), String::new(), String::new());
    for part in parts {
        let (main, options) = split_options(part);
        let (main, options) = (squeeze(main), squeeze(options));
        let at = [" if ", " in ", " ["]
            .iter()
            .filter_map(|word| main.find(word));
        let (main, mut rest) = main.split_at(at.min().unwrap_or(main.len()));
        if let Some((weight, after)) = rest.split_once(']').filter(|_| rest.starts_with(" [")) {
            let (short, exp) = weight[2..].split_once('=').unwrap_or((weight, ""));
            let types = ["fweight", "aweight", "pweight", "iweight"];
            let long = types.iter().find(|long| long.starts_with(short.trim()));
            weights += &format!(" [{}= {}]", long.unwrap_or(&short), exp.trim());
            rest = after;
        }
        sample += rest;
        let sep = if options.is_empty() { "" } else { ", " };
        out += &format!(" ({main}{sep}{options})");
    }
    out + &weights + &sample
}

pub(super) fn squeeze(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn check_names(stats: &[Stat]) -> Result<(), SessionError> {
    for (i, stat) in stats.iter().enumerate() {
        if !is_valid_stata_name_syntax(&stat.var) || is_reserved_stata_name(&stat.var) {
            let text = format!("'{}' found where name expected", stat.var);
            return Err(fail(7, &text));
        }
        if stats[..i].iter().any(|other| other.var == stat.var) {
            return Err(fail(110, &format!("{} already defined", stat.var)));
        }
    }
    Ok(())
}

/// The list of `statsby` and `rolling` without its quotes.
pub(super) fn group_list(list: &str) -> Result<String, SessionError> {
    if !list.contains('"') {
        return Ok(list.to_string());
    }
    unquoted_list(list).map_err(|_| fail(198, "expression list invalid"))
}

/// The command of the first form as the label of the results shows it.
pub(super) fn first_form_title(command: &str) -> String {
    let (main, options) = split_options(command);
    let options = squeeze(options);
    let sep = if options.is_empty() { "" } else { " , " };
    format!("{}{sep}{options}", squeeze(main))
}

/// The expression list, each expression without a name called `<prefix>_<place in its equation>`.
pub(super) fn read_list(
    session: &StataSession,
    list: &str,
    prefix: &str,
) -> Result<Vec<ExpItem>, SessionError> {
    if has_operator(list) {
        return Err(fail(198, "expression list invalid"));
    }
    let mut items = parse_exp_list(list)?;
    let mut places: Vec<Option<String>> = Vec::new();
    for item in &mut items {
        if let ExpItem::Expr { eq, name, .. } = item {
            places.push(eq.clone());
            let place = places.iter().filter(|other| *other == eq).count();
            name.get_or_insert_with(|| format!("{prefix}_{place}"));
        }
    }
    let named = |item: &&ExpItem| matches!(item, ExpItem::Expr { .. });
    let named: Vec<ExpItem> = items.iter().filter(named).cloned().collect();
    check_names(&resolve_stats(session, &named)?)?;
    Ok(items)
}

/// The variables of the first form, in the order of the list: `b_x`, `se_x`, `b_1x` for the `x`
/// of a second equation, and `<prefix>_#` for what has no name. The number says how often the name
/// is found in the terms before it, also as a part of a longer one.
pub(super) fn first_form_stats(
    session: &StataSession,
    list: &str,
    prefix: &str,
) -> Result<Vec<Stat>, SessionError> {
    let (mut stats, mut unnamed): (Vec<Stat>, usize) = (Vec::new(), 0);
    for item in parse_exp_list(list)? {
        let (named, grouped) = match &item {
            ExpItem::Expr { name, eq, .. } => (name.is_some(), eq.is_some()),
            ExpItem::Blanket { .. } => (false, false),
        };
        if grouped {
            return Err(fail(198, "expression list invalid"));
        }
        unnamed += usize::from(!named);
        let found = resolve_stats(session, &[item])?;
        for (j, stat) in found.iter().enumerate() {
            let term = &stat.stripe.1;
            let kind = match stat.source {
                StatSource::Coef(_) => "b",
                StatSource::Se(_) => "se",
                StatSource::Expr(_) => "",
            };
            let var = if named {
                stat.var.clone()
            } else if kind.is_empty() {
                format!("{prefix}_{unnamed}")
            } else if !is_valid_stata_name_syntax(term) {
                format!("{prefix}_{}", stats.len() + 1)
            } else {
                let bare = |term| if term == "_cons" { "cons" } else { term };
                let term = bare(term.as_str());
                let before = found[..j].iter();
                let before = before.map(|s| bare(s.stripe.1.as_str()).matches(term).count());
                let again = Some(before.sum::<usize>()).filter(|n| *n > 0);
                let again = again.map(|n| n.to_string());
                let name = format!("{kind}_{}{term}", again.unwrap_or_default());
                name.chars().take(32).collect()
            };
            let mut stat = stat.clone();
            if stat.stripe.0 == "/" {
                stat.source = StatSource::Expr(format!("_{kind}[/{term}]"));
            }
            stats.push(Stat { var, ..stat });
        }
    }
    check_names(&stats)?;
    Ok(stats)
}

/// What to keep of a command called without an expression list: `_b`, or else all `r()` scalars.
fn all_results(session: &StataSession) -> Result<Vec<ExpItem>, SessionError> {
    if session.e_returns().get_matrix("b").is_some() {
        return Ok(vec![ExpItem::Blanket {
            se: false,
            eq: None,
        }]);
    }
    all_scalars(session)
}

/// `return list` of commands built into Stata: it starts with the scalar they set first.
/// This and all of the orders below are black-box Stata 19.5.
const BUILT_IN_ORDERS: [&str; 10] = [
    "N rho",
    "N cov_12 Var_2 Var_1",
    "N sum_w sum mean min max",
    "N sum_w mean Var sd min max sum",
    "N sum_w mean Var sd skewness kurtosis sum min max p1 p5 p10 p25 p50 p75 p90 p95 p99",
    "N r c p_exact p1_exact",
    "N r c chi2 p chi2_lr p_lr CramersV gamma ase_gam taub ase_taub p_exact p1_exact",
    "N mss df_m rss df_r F chi2bart df_bart",
    "N_neg N_negint N_0 N_pos N_posint N N_unique N_undoc",
    "r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 r13 r14 r15 r16 r17 r18 r19 r20",
];

/// `return list` of commands that are programs in Stata and set their scalars in another order
/// here. It starts with the last one, as it does for any program.
const PROGRAM_ORDERS: [&str; 23] = [
    "N mean se lb ub level",
    "mean N proportion se lb ub level",
    "Var_se N Var sd lb ub level",
    "ub_h lb_h Var_h mean_h ub_g lb_g Var_g mean_g N_pos ub lb Var mean N level",
    "P_1 N_1 N P se ub lb z p_l p p_u level",
    "N_1 N_2 P_1 P_2 N1 N2 P1 P2 P_diff se1 se2 se_diff0 se_diff lb1 ub1 lb2 ub2 lb_diff ub_diff \
     z p_l p p_u level",
    "p p_l p_u sd chi2 df N",
    "sd p p_l p_u sd_2 sd_1 F df_2 df_1 N",
    "N rho p p_l p_u p_tdist skewness kurtosis",
    "N p_skew p_kurt chi2 p_chi2 P_chi2 P_kurt P_skew",
    "p_adj p chi2_adj df chi2",
    "p_2 p_pos p_neg N N_pos N_neg N_tie p p_l p_u",
    "N N_pos N_neg N_tie sum_pos sum_neg Var_a z p p_l p_u p_exact p_l_exact p_u_exact",
    "porder N N_1 N_2 group1 sum_obs sum_exp Var_a z p p_l p_u p_exact p_l_exact p_u_exact",
    "N groups chi2 p chi2_cc p_cc p_exact p1_exact",
    "p_cor p D p_2 p_1 D_2 D_1",
    "N w10 p_w10 w50 p_w50 w0 p_w0 df_1 df_2",
    "k_opp p k P_p N p_l p_u",
    "d lb_d ub_d g lb_g ub_g delta1 lb_delta1 ub_delta1 delta2 lb_delta2 ub_delta2 r_pb lb_r_pb \
     ub_r_pb N_1 N_2 level",
    "se z kappa prop_e prop_o N",
    "alpha k cov",
    "lb ub se sd_w sd_b rho_t rho N",
    "afp afe ub_afe lb_afe ub_or lb_or or chi2 p",
];

/// Entry of [`ReturnStore::scalar_order`] of results that `return` in a program of the user set. It
/// is never a scalar name, so [`ReturnStore::scalar_names_in_posting_order`] skips it.
const OF_PROGRAM: &str = "\u{1}of-program";

/// Notes that `return` in a program of the user sets these results.
pub(crate) fn mark_program_results(store: &mut ReturnStore) {
    if store.scalar_order.iter().all(|name| name != OF_PROGRAM) {
        store.scalar_order.push(OF_PROGRAM.to_string());
    }
}

/// The names of the scalars in `r()` in the order in which Stata set them, and whether a built-in
/// command did: `return list` starts with the first one then, and else with the last. The
/// shortest order with all of the names counts, but none for a program of the user.
pub(crate) fn scalars_as_set(store: &ReturnStore) -> (Vec<&str>, bool) {
    let mut names = store.scalar_names_in_posting_order();
    let is_of_program = store.scalar_order.iter().any(|name| name == OF_PROGRAM);
    let built_in = BUILT_IN_ORDERS.iter().map(|order| (order, true));
    let programs = PROGRAM_ORDERS.iter().map(|order| (order, false));
    let found = built_in.chain(programs).filter_map(|(order, built_in)| {
        let place = |name: &&str| order.split(' ').position(|other| other == *name);
        let places: Option<Vec<_>> = names.iter().map(place).collect();
        Some((order.len(), places?, built_in))
    });
    let Some((_, places, built_in)) = found.min_by_key(|found| found.0).filter(|_| !is_of_program)
    else {
        return (names, false);
    };
    let mut placed: Vec<_> = places.into_iter().zip(names).collect();
    placed.sort_unstable();
    names = placed.into_iter().map(|(_, name)| name).collect();
    if !built_in {
        names.reverse();
    }
    (names, built_in)
}

/// What `statsby` and `rolling` keep after a run of the command: `items`, or without a list `_b`,
/// else all `r()` scalars unless Stata would take the coefficients of an older model (`old_model`).
/// `first_form` is the list of `statsby "command" list`. An expression that has no value even here
/// stops them.
pub(super) fn group_stats(
    session: &StataSession,
    items: &[ExpItem],
    old_model: bool,
    first_form: Option<&str>,
) -> Result<Vec<Stat>, SessionError> {
    let stats = if let Some(list) = first_form {
        first_form_stats(session, list, "_stat")?
    } else if items.is_empty() {
        let items = all_results(session)?;
        if old_model && matches!(items[..], [ExpItem::Expr { .. }, ..]) {
            let text = "expression list required: a model from before this command is in memory";
            return Err(fail(198, text));
        }
        list_stats(session, &items, "_stat")?
    } else {
        list_stats(session, items, "_stat")?
    };
    check_names(&stats)?;
    let expression = |stat: &&Stat| matches!(stat.source, StatSource::Expr(_));
    let expressions: Vec<Stat> = stats.iter().filter(expression).cloned().collect();
    for value in values(session, &expressions) {
        value?;
    }
    Ok(stats)
}

/// All `r()` scalars that a command left, in the order of Stata's `return list`.
fn all_scalars(session: &StataSession) -> Result<Vec<ExpItem>, SessionError> {
    let (mut names, built_in) = scalars_as_set(session.r_returns());
    if names.is_empty() {
        return Err(fail(100, "expression list required"));
    }
    if !built_in {
        names.reverse();
    }
    let item = |name: &str| ExpItem::Expr {
        eq: None,
        name: Some(name.to_string()),
        text: format!("r({name})"),
    };
    Ok(names.into_iter().map(item).collect())
}

/// Every statistic is an expression: `_b[o.x]` is missing in a run that does not omit `x`.
pub(super) fn values(
    session: &StataSession,
    stats: &[Stat],
) -> Vec<Result<StataNum, SessionError>> {
    let value = |stat: &Stat| match eval_scalar_expr(session, &stat_var_label(stat))? {
        _ if is_matrix(session, &stat_var_label(stat)) => {
            Err(SessionError::type_mismatch("type mismatch"))
        }
        StataScalar::Float(v) => Ok(StataNum::from_f64(v)),
        StataScalar::Missing(kind) => Ok(StataNum::Missing(kind)),
        StataScalar::String(_) => Err(SessionError::type_mismatch("type mismatch")),
    };
    stats.iter().map(value).collect()
}

/// The statistics of the list after the first call; coefficients are called `<prefix>_<place>`
/// where their own names are not possible.
pub(super) fn list_stats(
    session: &StataSession,
    items: &[ExpItem],
    prefix: &str,
) -> Result<Vec<Stat>, SessionError> {
    let blanket = |item: &ExpItem| matches!(item, ExpItem::Blanket { .. });
    if items.iter().any(blanket) && session.e_returns().get_matrix("b").is_none() {
        return Err(fail(198, "the command did not leave e(b)"));
    }
    let mut stats = resolve_stats(session, items)?;
    for stat in &mut stats {
        let coefficient = !matches!(stat.source, StatSource::Expr(_));
        if let (Some(place), true) = (stat.var.strip_prefix("_bs_"), coefficient) {
            stat.var = format!("{prefix}_{place}");
        }
    }
    Ok(stats)
}

/// A variable with the values of a statistic, and with its label and, if asked, characteristics.
pub(super) fn add_result(
    data: &mut StataDataset,
    stat: &Stat,
    column: impl Iterator<Item = StataNum>,
    double: bool,
    stripe: Option<&(String, String)>,
) -> Result<(), SessionError> {
    let column = if double {
        ColumnData::Double(column.map(StataNum::to_packed_double).collect())
    } else {
        ColumnData::Float(column.map(StataNum::to_packed_float).collect())
    };
    let expression = stat_var_label(stat);
    let mut variable = StataVariable::new(stat.var.clone(), column);
    variable.set_label_bytes(Some(truncate_label_bytes(expression.as_bytes(), 80)));
    data.add_variable(variable)?;
    let Some((eq, term)) = stripe else {
        return Ok(());
    };
    if !matches!(stat.source, StatSource::Expr(_)) {
        data.set_characteristic(&stat.var, "is_eexp", "1");
    }
    let eq = if eq.is_empty() { "_" } else { eq };
    for (key, value) in [
        ("colname", &**term),
        ("coleq", eq),
        ("expression", &expression),
    ] {
        data.set_characteristic(&stat.var, key, value);
    }
    Ok(())
}

pub fn exec_simulate(
    session: &mut StataSession,
    rest: &str,
    run: &Repeat<'_>,
) -> Result<(), SessionError> {
    let colon = find_top_level(rest, ':');
    let old = colon.is_none();
    let (head, command) = match (leading_quote(rest.trim_start()), colon) {
        (Some((command, list)), None) => (list, command.to_string()),
        (_, Some(colon)) => {
            let command = typed_command(&rest[colon + 1..])?;
            (&rest[..colon], command)
        }
        (None, None) => return Err(fail(198, "command required")),
    };
    let command = &*command;
    if command.is_empty() || command.starts_with(':') {
        return Err(fail(198, "command required"));
    }
    let (list, options) = split_options(head);
    let (_, if_expr, in_range) = extract_if_in(list)?;
    if if_expr.is_some() || in_range.is_some() {
        let what = "simulate with if or in before the colon";
        return Err(SessionError::not_implemented(what));
    }
    let options = read_options(options, old)?;
    let list = unquoted_list(list)?;
    if old && find_top_level(&list, '/').is_some() {
        return Err(fail(198, "expression list invalid"));
    }
    let mut items = read_list(session, &list, "_sim")?;
    if old && items.is_empty() {
        return Err(fail(198, "expression list required"));
    }
    let (word, args) = split_bootstrap_command(command);
    let mut refused = "xi by bys byso bysor bysort simul simulate nestreg stepwise sw".split(' ');
    if !old && refused.any(|prefix| prefix == word) {
        let text = format!("{word} may not be combined with simulate");
        return Err(fail(199, &text));
    }
    let name = canonical_bootstrap_cmdname(&word);
    let (title, shown) = match args {
        _ if old => (first_form_title(command), String::new()),
        Some(args) => (name.clone(), shown_command(&name, args)),
        None => (name.clone(), command.to_string()),
    };

    if let Some(seed) = options.seed.filter(|seed| !seed.is_empty()) {
        run(session, &format!("set seed {seed}"))?;
    }
    let state = session.rng_state().state_code();
    session.clear_estimation();
    session.r_returns_mut().clear();
    let call = |session: &mut StataSession| {
        session.check_cancelled()?;
        let output = session.output_enabled();
        session.set_output_enabled(output && options.noisily);
        let result = run(session, command);
        session.set_output_enabled(output);
        result
    };
    // Stata looks at `reps()`, the file, and the values only after the first call.
    let (first_call, first_run) = watched_run(session, call);
    first_call?;
    let reps = options.reps.filter(|reps| *reps >= 1.0);
    let reps = reps.ok_or_else(|| fail(198, "reps() must be a positive integer"))? as usize;
    if items.is_empty() {
        items = all_results(session)?;
    }
    let mut stats = list_stats(session, &items, "_sim")?;
    if old {
        stats = first_form_stats(session, &list, "_sim")?;
    }
    let first: Result<Vec<StataNum>, SessionError> = values(session, &stats).into_iter().collect();
    let mut rows = vec![first?];
    if let Some(file) = &options.saving {
        check_file(session, file)?;
    }
    const NONE: StataNum = StataNum::Missing(StataMissing::Dot);
    let mut marks = String::from(".");
    let first_run = first_run.filter(|_| !options.noisily);
    let again = |session: &mut StataSession, _| match call(session) {
        Err(error) if error.ends_repetitions() => Err(error),
        Err(_) => {
            session.r_returns_mut().clear();
            Ok((false, vec![NONE; stats.len()]))
        }
        Ok(()) => {
            let values = values(session, &stats).into_iter();
            let values = values.map(|value| value.unwrap_or(NONE)).collect();
            Ok((true, values))
        }
    };
    let mut calls = Vec::with_capacity(reps - 1);
    repeat(session, first_run, reps - 1, None, again, &mut calls)?;
    for (i, (good, values)) in (2..).zip(calls) {
        rows.push(values);
        match i % 10 {
            0 => marks.push_str(&i.to_string()),
            _ => marks.push(if good { '.' } else { 'x' }),
        }
    }

    let double = options.double || options.saving.as_ref().is_some_and(|file| file.double);
    let mut data = StataDataset::new();
    data.set_obs(rows.len())?;
    let label = format!("simulate: {title}");
    data.set_dataset_label_bytes(Some(truncate_label_bytes(label.as_bytes(), 80)));
    if old {
        session.write_output_line(&format!("\ncommand:      {title}"));
    } else {
        if !options.nolegend {
            session.write_output_line(&format!("\n{:>13}: {}", "Command", command));
        }
        data.set_characteristic("_dta", "rngstate", state);
        data.set_characteristic("_dta", "command", shown.trim_end());
    }
    let stripes = if old {
        Vec::new()
    } else {
        posted_stripes(&stats)
    };
    for (j, stat) in stats.iter().enumerate() {
        let column = rows.iter().map(|row| row[j]);
        add_result(&mut data, stat, column, double, stripes.get(j))?;
        let expression = stat_var_label(stat);
        if old {
            let head = if j == 0 { "statistics:" } else { "" };
            let line = format!("{head:<13} {:<10} = {expression}", stat.var);
            session.write_output_line(&line);
        } else if matches!(stat.source, StatSource::Expr(_)) && !options.nolegend {
            let name = match stripes.get(j) {
                Some((eq, term)) if !eq.is_empty() => format!("[{eq}]{term}"),
                _ => stat.var.clone(),
            };
            session.write_output_line(&format!("{name:>13}: {expression}"));
        }
    }
    if !options.nodots {
        session.write_output_line(&format!("\nSimulations ({reps}): {marks} done"));
    }
    if let Some(file) = &options.saving {
        save_rolling_dataset(session, file, &data)?;
        data.set_source_path(Some(file.path.clone()));
    }
    data.mark_clean();
    session.set_dataset(data);
    Ok(())
}
