//! `mi impute`: `mvn` by data augmentation, `chained` by one model per variable in turn, and these
//! models (`regress`, `pmm`, `logit`, `ologit`, `mlogit`) for a single variable.
//!
//! The random numbers are drawn in the order of black-box Stata 19.5, so the same seed gives the same
//! imputations. Other methods and options are r(199).

use super::super::bootstrap::{bits, from_bits};
use super::super::ivregress::cholesky;
use super::super::ml_common::sym_invsym_pivoted;
use super::super::postest::{read_numbers, score_rows};
use super::super::rolling::f64_to_column;
use super::*;
use crate::dataset::cast_column;
use crate::runtime::expr::{Expr, checked_draw, expr_mentions_ident, parse_expr};
use StataStorageType::{Byte, Double, Float, Int, Long};
use donors::Donors;
use normal::{Normal, distinct};
use regression::{Kept, Regression, Sample};

mod donors;
mod normal;
mod regression;

/// The variables that a run needs in its copy of the data.
const USE: &str = "__mi_use";
const SCORE: &str = "__mi_xb";
const VARIES: &str = "an imputation sample that varies across imputations";
const COMMON: &str = "add/3 replace/3 rseed/5 force/5 double/6 noisily/3 dots/3";

type Settings = HashMap<&'static str, String>;

/// The options with their arguments, by their full names in `lists`.
fn settings(text: &str, lists: [&'static str; 2]) -> Outcome<Settings> {
    let mut found = HashMap::new();
    for option in parse_options(text)? {
        let raw = &option.raw_name;
        let name = lists.iter().find_map(|list| full_name(list, raw));
        let name = name.ok_or_else(|| absent(format!("mi impute, {raw}")))?;
        let arg = option.arg.unwrap_or_default().trim().to_string();
        let fits = match name {
            "add" | "knn" | "burnin" | "burnbetween" => arg.parse::<usize>().is_ok(),
            "prior" if arg != "uniform" => return Err(absent("mi impute, prior()")),
            "prior" | "rseed" => !arg.is_empty(),
            _ => arg.is_empty(),
        };
        if !fits || found.insert(name, arg).is_some() {
            return Err(fail(198, format!("option {name} invalid")));
        }
    }
    Ok(found)
}

fn number(o: &Settings, name: &str) -> Option<usize> {
    o.get(name)?.parse().ok()
}

fn model(name: &str) -> Outcome<&'static str> {
    let full = full_name("regress/3 pmm/3 logit/4 ologit/4 mlogit/4", name);
    full.ok_or_else(|| absent(format!("mi impute {name}")))
}

/// One variable to impute, with the rows in use where it has a value and those where it gets one.
struct Target {
    name: String,
    model: &'static str,
    donors: usize,
    known: Vec<usize>,
    missing: Vec<usize>,
    /// The types for the original data and for each imputation.
    kinds: Vec<StataStorageType>,
}

/// Values by imputation, variable and observation.
type Filled = Vec<Vec<Vec<f64>>>;

struct Job {
    /// From the fewest missing values to the most.
    targets: Vec<Target>,
    covariates: String,
    /// The observations in the sample.
    used: Vec<f64>,
    first: usize,
    count: usize,
    burnin: usize,
    between: usize,
    /// Whether each variable is missing wherever the one before it is.
    nested: bool,
    chained: bool,
    /// The covariates of the old imputations.
    own: Vec<Vec<(String, Arc<ColumnData>)>>,
    force: bool,
    augment: bool,
}

pub(super) fn impute(session: &mut StataSession, args: &str, run: &Repeat<'_>) -> Outcome {
    // The condition does not see the results of the command before.
    session.r_returns_mut().clear();
    let mut mi = Mi::of(session.dataset())?;
    let (main, options) = split_options(args);
    let (method, rest) = main.split_once(char::is_whitespace).unwrap_or((main, ""));
    let method = full_name("mvn/3 chained/7", method).map_or_else(|| model(method), Ok)?;
    let (joint, chained) = (method == "mvn", method == "chained");
    let own = match method {
        "mvn" => "burnin/6 burnbetween/5 prior/5 nolog/5",
        "chained" => "burnin/6 augment/3",
        "pmm" => "knn/3",
        "regress" => "",
        _ => "augment/3",
    };
    let o = settings(options, [COMMON, own])?;
    let (body, weight) = extract_raw_weight_clause(rest);
    let (body, condition, range) = extract_if_in(&body)?;
    if range.is_some() || joint && weight.is_some() {
        return Err(fail(101, "weights and in range not allowed"));
    } else if weight.is_some() {
        return Err(absent("mi impute with weights"));
    }
    let body = body.trim();
    let equal = find_top_level(body, '=').map(|at| (&body[..at], &body[at + 1..]));
    let (left, covariates) = equal.unwrap_or(match joint || chained {
        true => (body, ""),
        false => body.split_once(char::is_whitespace).unwrap_or((body, "")),
    });
    let data = session.dataset().clone();
    let mut sets = mi.sets(&data)?;
    // Stata would run `mi update` first. Data that it changes are refused, and stay as they are.
    let new = unregister(session, &[], false)
        .and_then(|()| Mi::of(session.dataset())?.sets(session.dataset()));
    session.set_dataset(data.clone());
    let fresh = |(old, new): (&StataDataset, &StataDataset)| {
        old.variables().iter().all(|var| {
            let (old, new) = (var.data_arc(), new.variable(&var.name));
            // In another type the numbers can be the same.
            let same = |new: &ColumnData| (0..old.len()).all(|row| new.get(row) == old.get(row));
            let same = |new: Arc<ColumnData>| Arc::ptr_eq(&new, &old) || new == old || same(&new);
            new.is_some_and(|new| same(new.data_arc()))
        })
    };
    if !sets.iter().zip(&new?).all(fresh) {
        return Err(absent("mi impute with data that need mi update"));
    }
    // The variables with their models and numbers of donors.
    let mut plan = Vec::new();
    let mut left = left.trim();
    if !chained {
        let single = if joint { "regress" } else { method };
        plan.push((left, single, number(&o, "knn").unwrap_or(0)));
    }
    while chained && !left.is_empty() {
        let closes = |at: &usize| {
            let part = &left[..=*at];
            part.matches('(').count() == part.matches(')').count()
        };
        let mut ends = left.match_indices(')').map(|(at, _)| at);
        let close = ends.find(closes).filter(|_| left.starts_with('('));
        let close = close.ok_or_else(|| fail(198, "(method) variables expected"))?;
        let next = left[close..].find('(').map_or(left.len(), |at| close + at);
        let (name, options) = split_options(&left[1..close]);
        let name = model(name.trim())?;
        let own = settings(options, ["", if name == "pmm" { "knn/3" } else { "" }])?;
        let donors = number(&own, "knn").unwrap_or(0);
        plan.push((&left[close + 1..next], name, donors));
        left = &left[next..];
    }
    let condition = condition.unwrap_or_else(|| "1".to_string());
    // Stata evaluates it again after commands of its own, which replace the results of the last one.
    if !joint && parse_expr(&format!("({condition})")).is_ok_and(|expr| of_results(&expr)) {
        return Err(absent("mi impute with e() or r() in the condition"));
    }
    let mut work = marked(session, run, &sets[0], &condition)?;
    let mut used = column_of(&work, USE);
    // An observation with `.a` in one of the variables does not count for their order, and is not in
    // the sample of `mvn`.
    let mut hard = vec![false; used.len()];
    for (list, ..) in &plan {
        for name in resolve_varlist(&sets[0], list, false)? {
            let (values, var) = (column_of(&sets[0], &name), sets[0].variable(&name));
            let soft = |row| var.is_some_and(|var| is_dot(var, row));
            (0..used.len()).for_each(|row| hard[row] |= values[row].is_nan() && !soft(row));
        }
    }
    let out = (0..used.len()).filter(|row| joint && hard[*row]);
    out.for_each(|row| used[row] = 0.0);
    work.replace_variable_data(USE, f64_to_column(Byte, &used))?;
    if !used.contains(&1.0) {
        return Err(fail(2000, "no observations"));
    }
    let (old, add) = (mi.count, number(&o, "add").unwrap_or(0));
    let mut targets = Vec::new();
    for (list, model, donors) in plan {
        if model == "pmm" && donors == 0 {
            return Err(fail(198, "pmm needs the option knn()"));
        }
        for name in resolve_varlist(&sets[0], list, false)? {
            let values = column_of(&sets[0], &name);
            let var = sets[0].variable(&name);
            let Some(var) = var.filter(|_| mi.lists[0].contains(&name)) else {
                return Err(fail(198, format!("{name} is not registered as imputed")));
            };
            let rows = || (0..values.len()).filter(|row| used[*row] == 1.0);
            let small = kind_of(&values, var.storage_type());
            let missing: Vec<usize> = rows().filter(|row| is_dot(var, *row)).collect();
            // `mvn` makes a variable `float`, if that keeps every digit. In the long styles it has the
            // imputations too.
            let fits = |x: &f64| x.is_nan() || f64::from(*x as f32) == *x;
            let exact = |set| column_of(set, &name).iter().all(fits);
            let exact = joint && (mi.wide() && exact(&sets[0]) || sets.iter().all(exact));
            let double = o.contains_key("double");
            let [base, new] = match (model, if exact { small } else { var.storage_type() }) {
                _ if double && joint && missing.is_empty() => [Double; 2],
                _ if double => [kind_of(&values, Double), Double],
                (_, Long | Double) if exact => [Float, Float],
                (_, Long | Double) if joint && missing.is_empty() => [var.storage_type(); 2],
                (_, own) if missing.is_empty() && own != Double => [Float, Float],
                ("regress", Double | Long) => [small, Double],
                ("regress", _) => [small, Float],
                (_, own) => [small, own],
            };
            let mut kinds = vec![new; 1 + old + add.min(1000)];
            kinds[0] = base;
            // In the wide style an old copy keeps the digits for which it has room.
            let copies = mi.wide() && !double;
            for (kind, set) in kinds.iter_mut().zip(&sets).skip(1).filter(|_| copies) {
                let own = set.variable(&name).map(StataVariable::storage_type);
                *kind = if matches!(own, Some(Long | Double)) {
                    Double
                } else {
                    Float
                };
            }
            targets.push(Target {
                known: rows().filter(|row| values[*row].is_finite()).collect(),
                missing,
                name,
                model,
                donors,
                kinds,
            });
        }
    }
    let names: Vec<String> = targets.iter().map(|target| target.name.clone()).collect();
    let mut words = Vec::new();
    if !covariates.trim().is_empty() {
        run(session, &format!("fvrevar {covariates}, list"))?;
        let list = session.r_returns().get_macro("varlist").unwrap_or_default();
        words.extend(list.split_whitespace().map(str::to_string));
        session.r_returns_mut().clear();
    }
    let once: HashSet<&String> = names.iter().collect();
    let fine = joint || chained || names.len() == 1;
    let fine = fine && !names.is_empty() && names.len() == once.len();
    if !fine || words.iter().any(|word| once.contains(word)) {
        return Err(fail(198, "too many variables, or one more than once"));
    }
    let first = 1 + if o.contains_key("replace") { 0 } else { old };
    let burnin = number(&o, "burnin").unwrap_or(if joint { 100 } else { 10 });
    let between = number(&o, "burnbetween").unwrap_or(100);
    if first > old + add || old + add > 1000 {
        return Err(fail(198, "add() or replace required"));
    } else if joint && burnin.min(between) == 0 {
        return Err(fail(198, "burnin() and burnbetween() must be positive"));
    }
    let lacks = |target: &Target| -> Vec<usize> {
        let missing = target.missing.iter().copied();
        missing.filter(|row| !hard[*row]).collect()
    };
    // Without missing values nothing is added.
    let some = targets.iter().any(|target| !target.missing.is_empty());
    // Stata tests this in the order of the command, and without the covariates.
    if joint && some {
        let of = |target: &Target| column_of(&sets[0], &target.name);
        let values: Vec<Vec<f64>> = targets.iter().map(of).collect();
        let whole = |row: &usize| used[*row] == 1.0 && values.iter().all(|x| x[*row].is_finite());
        let whole: Vec<usize> = (0..used.len()).filter(whole).collect();
        let sum = |a: &[f64], b: &[f64]| whole.iter().map(|row| a[*row] * b[*row]).sum();
        let cross = values.iter().flat_map(|a| values.iter().map(|b| sum(a, b)));
        let cross: Vec<f64> = cross.collect();
        if whole.len() > 1 && distinct(&cross, values.len()).is_none() {
            return Err(fail(498, "the variables are collinear"));
        }
    }
    targets.sort_by_key(|target| lacks(target).len());
    let nested = |pair: &[Target]| {
        let more = lacks(&pair[1]);
        (lacks(&pair[0]).iter()).all(|row| more.binary_search(row).is_ok())
    };
    let nested = !joint && targets.windows(2).all(nested);
    let total = if some { old + add } else { old };
    // Stata evaluates the condition again in the chain. So it cannot name what the chain changes.
    if chained {
        let mut others = sets[0].clone();
        for Target { name, .. } in targets.iter().filter(|target| !target.missing.is_empty()) {
            others.remove_variable(name)?;
            // An abbreviation names it too, before a scalar with that name.
            let named = |expr| {
                let words = (1..=name.len()).filter_map(|end| name.get(..end));
                let mut free = words.filter(|word| others.variable(word).is_none());
                free.any(|word| expr_mentions_ident(&expr, word))
            };
            if parse_expr(&condition).is_ok_and(named) {
                return Err(absent(VARIES));
            }
        }
        marked(session, run, &others, &condition).map_err(|_| absent(VARIES))?;
    }
    // The condition can give other observations when it is evaluated again, and with the values of an
    // imputation that is replaced. One that leaves gets no value, one that enters keeps its own.
    let replaced = sets[..=old].iter().skip(first).filter(|_| !joint);
    let (var, force) = (sets[0].variable(&names[0]), o.contains_key("force"));
    for set in sets[..1].iter().chain(replaced).filter(|_| some) {
        // A single variable to impute has no values yet when the condition is evaluated.
        let (values, mut set) = (column_of(set, &names[0]), set.clone());
        if let Some(own) = var.filter(|_| !chained) {
            set.replace_variable_data(&own.name, own.data().clone())?;
        }
        let now = column_of(&marked(session, run, &set, &condition)?, USE);
        let other = |row: &usize| now[*row] != used[*row] && !(joint && hard[*row]);
        for row in (0..used.len()).filter(other) {
            let gone = var.is_some_and(|var| is_dot(var, row));
            let leaves = gone && used[row] == 1.0;
            if chained || method == "pmm" && !gone || leaves && force {
                return Err(absent(VARIES));
            } else if leaves || gone && values[row].is_nan() && !force {
                return Err(fail(498, VARIES));
            }
        }
    }
    // The imputations that are replaced have their own values of the covariates.
    let own = |set: &StataDataset| -> Vec<_> {
        let column = |name: &String| Some((name.clone(), set.variable(name)?.data_arc()));
        words.iter().filter_map(column).collect()
    };
    // The first imputation of `mvn` has the covariates of the original data.
    let olds = (first..=total).map(|at| sets.get(at).filter(|_| !joint || at > first));
    let job = Job {
        targets,
        covariates: covariates.to_string(),
        used,
        first,
        count: if some { total + 1 - first } else { 0 },
        // Nested missing values need only the first pass.
        burnin: if nested { 0 } else { burnin },
        between,
        nested,
        chained,
        own: olds.map(|set| own(set.unwrap_or(&sets[0]))).collect(),
        force: o.contains_key("force"),
        augment: o.contains_key("augment"),
    };
    if let Some(seed) = o.get("rseed") {
        run(session, &format!("set seed {seed}"))?;
    }
    if some {
        session.check_rng()?;
    }

    let mut order = mi.refresh(session, &sets[0])?;
    let before = session.estimation_snapshot();
    let output = session.output_enabled();
    session.set_output_enabled(false);
    session.set_dataset(work);
    let filled = job.fill(session, run, joint);
    session.set_dataset(data.clone());
    session.restore_estimation_snapshot(before);
    session.set_output_enabled(output);
    session.r_returns_mut().clear();
    let filled = filled?;

    sets.resize(total + 1, sets[0].clone());
    let uses_all = job.used.iter().all(|used| *used == 1.0);
    for (at, target) in job.targets.iter().enumerate() {
        // A complete variable keeps its type, but not beside others in `mvn`.
        let whole = target.missing.is_empty();
        if !some || whole && !joint {
            continue;
        }
        if let Some(var) = sets[0].variable(&target.name) {
            let data = cast_column(var.data(), target.kinds[0])?;
            sets[0].replace_variable_data(&target.name, data)?;
        }
        // In the long styles the old imputations get the type too. In the wide style the old copies
        // of a complete variable stay as they are.
        let from = match (mi.wide(), whole) {
            (true, true) => old + 1,
            (true, false) => first,
            _ => 1,
        };
        for (m, set) in sets.iter_mut().enumerate().skip(from) {
            // The observations that are left out keep the imputations that they have.
            let new = m.checked_sub(first).map(|new| &filled[new][at]);
            let mut values = column_of(set, &target.name);
            for (row, new) in new.into_iter().flatten().enumerate() {
                if job.used[row] == 1.0 {
                    values[row] = *new;
                }
            }
            let kind = target.kinds[m];
            let kind = if whole { kind } else { kind_of(&values, kind) };
            set.replace_variable_data(&target.name, f64_to_column(kind, &values))?;
            if new.is_some() && uses_all {
                continue;
            }
            // A value that this command does not draw never changes.
            let now = column_of(set, &target.name);
            let is_new = |row: usize| new.is_some() && job.used[row] == 1.0;
            let kept = |row: usize| values[row].is_nan() || now[row] == values[row];
            if !(0..now.len()).all(|row| is_new(row) || kept(row)) {
                return Err(absent("an imputation that loses digits"));
            }
        }
    }
    if mi.style == "flong" && total > old {
        renew(session.dataset_mut(), &mut order, "_mi_m")?;
    }
    mi.count = total;
    let copies = mi.copies(&sets[0]);
    mi.write(session, sets, &order, true)?;
    if mi.wide() {
        let out = session.dataset_mut();
        out.set_sort_keys(Vec::new());
        // New copies have nothing of the variable but the values.
        for name in copies {
            let (old, new) = (data.variable(&name), out.variable(&name));
            let format = new.map(|new| new.data().storage_type().default_format());
            let format = old.map(|old| old.display_format.clone()).or(format);
            out.set_variable_format(&name, format.unwrap_or_default())?;
            out.set_variable_value_label(&name, old.and_then(|old| old.value_label_name.clone()))?;
            out.set_variable_label(&name, old.and_then(|old| old.label.clone()))?;
        }
    }

    let title = ["Univariate imputation", "Multivariate imputation"][usize::from(joint || chained)];
    session.write_output_line(&format!("\n{title}: {method}, m={first} through m={total}"));
    let head = "          Variable |      Total     Complete   Incomplete      Imputed";
    session.write_output_line(head);
    let mut sizes = Vec::new();
    for name in &names {
        let of = |target: &Target| target.name == *name;
        let at = job.targets.iter().position(of).unwrap_or(0);
        let Target { known, missing, .. } = &job.targets[at];
        let new = |set: &Vec<Vec<f64>>| missing.iter().filter(|x| set[at][**x].is_finite()).count();
        let new = filled.iter().map(new).min().unwrap_or(0);
        let size = [known.len() + missing.len(), known.len(), missing.len(), new];
        let cells = size.map(|size| format!("{size:>13}")).concat();
        session.write_output_line(&format!("{name:>18} |{}", &cells[2..]));
        sizes.push(size);
    }

    let r = session.r_returns_mut();
    let new = total - old;
    let mut scalars = vec![("N_g", 1), ("M", total), ("M_add", new)];
    scalars.extend([("M_update", job.count - new), ("k_ivars", names.len())]);
    scalars.extend((joint || chained).then_some(("burnin", job.burnin)));
    scalars.extend(joint.then_some(("burnbetween", between)));
    for (name, value) in scalars {
        r.set_scalar(name, StataScalar::from_f64(value as f64));
    }
    let stripe = |name: &str| (String::new(), name.to_string());
    for (at, name) in "N N_complete N_incomplete N_imputed".split(' ').enumerate() {
        let values = sizes.iter().map(|size| cell(size[at] as f64)).collect();
        let columns = names.iter().map(|name| stripe(name)).collect();
        let row = vec![stripe("r1")];
        r.set_matrix(name, StataMatrix::new(1, names.len(), row, columns, values));
    }
    r.set_macro("title", title);
    r.set_macro("method", method);
    r.set_macro("ivars", names.join(" "));
    if joint {
        let sorted: Vec<&str> = job.targets.iter().map(|target| &*target.name).collect();
        r.set_macro("ivarsorder", sorted.join(" "));
    }
    Ok(())
}

/// `set` with the variable `USE`, which is 1 where the condition holds.
fn marked(
    session: &mut StataSession,
    run: &Repeat<'_>,
    set: &StataDataset,
    condition: &str,
) -> Outcome<StataDataset> {
    let command = format!("generate byte {USE} = ({condition}) != 0");
    let mut work = set.clone();
    std::mem::swap(session.dataset_mut(), &mut work);
    let done = run(session, &command);
    std::mem::swap(session.dataset_mut(), &mut work);
    done.map(|()| work)
}

/// Whether an expression reads the results of a command.
fn of_results(expr: &Expr) -> bool {
    match expr {
        // `e(b)[1, 2]`, but not `M[1, 2]`.
        Expr::Call { name, args } if name == "__stata_matrix_element" => {
            let own = |arg: &Expr| matches!(arg, Expr::Coef(name) if !name.contains('('));
            !args.first().is_some_and(own) || args[1..].iter().any(of_results)
        }
        // `"text":label`
        Expr::Call { name, .. } if name == "__stata_label_code" => false,
        Expr::Call { name, args } => {
            ["e", "r", "return"].contains(&&**name) || args.iter().any(of_results)
        }
        Expr::Subscript { index: expr, .. } | Expr::Unary { expr, .. } => of_results(expr),
        Expr::Binary { left, right, .. } => of_results(left) || of_results(right),
        // `_b[x]`, `_se[x]`
        Expr::Coef(_) => true,
        Expr::Num(_) | Expr::Str(_) | Expr::Ident(_) | Expr::TsVar { .. } => false,
    }
}

/// The numbers of a variable, NaN for a missing value.
fn column_of(data: &StataDataset, name: &str) -> Vec<f64> {
    let Some(var) = data.variable(name) else {
        return Vec::new();
    };
    let mut values = vec![0.0; data.n_obs()];
    read_numbers(var.data(), None, 0, &mut values);
    values
}

fn same_bits(a: &[Vec<f64>], b: &[Vec<f64>]) -> bool {
    let bits = |x: &f64| x.to_bits();
    (a.iter().map(Vec::len)).eq(b.iter().map(Vec::len))
        && (a.iter().flatten().map(bits)).eq(b.iter().flatten().map(bits))
}

/// The smallest integer type that holds the known `values`, or `kind`.
fn kind_of(values: &[f64], kind: StataStorageType) -> StataStorageType {
    let known = || values.iter().filter(|value| value.is_finite());
    let within = |least: f64, most: f64| known().all(|x| *x >= least && *x <= most);
    match known().all(|x| x.fract() == 0.0) {
        true if within(-127.0, 100.0) => Byte,
        true if within(-32_767.0, 32_740.0) => Int,
        true if within(-2_147_483_647.0, 2_147_483_620.0) => Long,
        _ => kind,
    }
}

/// `x b` in the observations `rows` for each equation of `b`, NaN with a missing value. An ordered
/// model without covariates has only cut points, and no equation.
fn scores(
    session: &mut StataSession,
    run: &Repeat<'_>,
    names: &[(String, String)],
    b: &[f64],
    rows: &[usize],
) -> Outcome<Vec<Vec<f64>>> {
    let mut found = Vec::new();
    for (number, equation) in equations(names).into_iter().enumerate() {
        let scores = score_rows(session.dataset(), names, b, equation, Some(rows));
        found.push(match scores {
            Some(scores) => scores,
            None => scores_by_command(session, run, (names, b), number + 1, rows)?,
        });
    }
    Ok(found)
}

fn equations(names: &[(String, String)]) -> Vec<&str> {
    let mut equations: Vec<&str> = names.iter().map(|(name, _)| &**name).collect();
    equations.retain(|name| *name != "/");
    equations.dedup();
    equations
}

fn scores_by_command(
    session: &mut StataSession,
    run: &Repeat<'_>,
    (names, b): (&[(String, String)], &[f64]),
    number: usize,
    rows: &[usize],
) -> Outcome<Vec<f64>> {
    let row = vec![(String::new(), "y1".to_string())];
    let values = b.iter().map(|x| cell(*x)).collect();
    let b = StataMatrix::new(1, b.len(), row, names.to_vec(), values);
    session.set_matrix(SCORE, b);
    let command = format!("matrix score double {SCORE} = {SCORE}, equation(#{number})");
    let result = run(session, &command);
    session.remove_matrix(SCORE);
    result?;
    let mut scores = vec![f64::NAN; rows.len()];
    if let Some(var) = session.dataset().variable(SCORE) {
        read_numbers(var.data(), Some(rows), 0, &mut scores);
    }
    session.dataset_mut().remove_variable(SCORE)?;
    Ok(scores)
}

/// The probabilities of the categories up to each one but the last, from the scores of an observation
/// by equation and the cut points.
fn shares(model: &str, scores: &[f64], cuts: &[f64], shares: &mut Vec<f64>) {
    let logistic = |x: f64| 1.0 / (1.0 + (-x).exp());
    let x = scores.first().map_or(0.0, |score| *score);
    shares.clear();
    match model {
        "logit" => shares.push(1.0 - logistic(x)),
        "ologit" => shares.extend(cuts.iter().map(|cut| logistic(cut - x))),
        _ => {
            let mut up_to = -0.0;
            for score in scores {
                up_to += score.exp();
                shares.push(up_to);
            }
            shares.pop();
            shares.iter_mut().for_each(|share| *share /= up_to);
        }
    }
}

/// Puts `new` in the `rows` of a column of the same type.
fn put_cells(column: &mut ColumnData, rows: &[usize], new: &ColumnData) -> Outcome {
    fn put<P: PackedNum>(cells: &mut PackedCol<P>, rows: &[usize], new: &[P]) {
        (rows.iter().zip(new)).for_each(|(row, new)| cells.set(*row, *new));
    }
    match (column, new) {
        (ColumnData::Byte(cells), ColumnData::Byte(new)) => put(cells, rows, new),
        (ColumnData::Int(cells), ColumnData::Int(new)) => put(cells, rows, new),
        (ColumnData::Long(cells), ColumnData::Long(new)) => put(cells, rows, new),
        (ColumnData::Float(cells), ColumnData::Float(new)) => put(cells, rows, new),
        (ColumnData::Double(cells), ColumnData::Double(new)) => put(cells, rows, new),
        _ => return Err(fail(109, "type mismatch")),
    }
    Ok(())
}

/// The model of a variable, fitted where that is known.
struct Model {
    /// The equations and the names of the coefficients.
    names: Vec<(String, String)>,
    b: Vec<f64>,
    /// The degrees of freedom and the root mean squared error of a regression.
    df: f64,
    rmse: f64,
    /// The places of the coefficients with a variance.
    live: Vec<usize>,
    /// The Cholesky factor of their variances, divided by `rmse`. None if they have none.
    root: Option<Vec<f64>>,
    /// The places of the cut points.
    cuts: Vec<usize>,
    /// The categories.
    levels: Vec<f64>,
}

impl Model {
    fn cuts(&self, b: &[f64]) -> Vec<f64> {
        self.cuts.iter().map(|j| b[*j]).collect()
    }
}

/// What the imputation of a chain keeps from one draw to the next.
#[derive(Default)]
struct Chain {
    /// By target, and by whether it is one on all others. None if it needs the command.
    regressions: HashMap<(usize, bool), Option<Regression>>,
    kept: Kept,
    donors: Donors,
    /// The targets that have the type of their imputations.
    written: HashSet<usize>,
}

impl Job {
    /// The imputations from the data of the session, which have the variable `USE`.
    fn fill(&self, session: &mut StataSession, run: &Repeat<'_>, joint: bool) -> Outcome<Filled> {
        if joint && self.count > 0 {
            return self.augmentation(session, run);
        }
        let work = SharedData::new(session.dataset().clone());
        // Every imputation of a single variable comes from the fit to the original data.
        let is_single = !self.chained && self.count > 0 && !self.targets[0].missing.is_empty();
        let single = is_single.then(|| self.model(session, run, &mut Chain::default(), 0, false));
        let single = single.transpose()?.map(|(model, _)| model);
        let fill = |session: &mut StataSession, number: usize| {
            session.set_dataset(work.copy());
            if self.chained {
                self.complete(session, number)?;
            }
            let mut chain = Chain::default();
            // Each variable on those before it, and then in each cycle on all others.
            for cycle in 0..=self.burnin {
                for at in 0..self.targets.len() {
                    session.check_cancelled()?;
                    if self.targets[at].missing.is_empty() {
                        continue;
                    } else if let Some(model) = &single {
                        self.draw(session, run, &mut chain, at, model, None, number)?;
                        continue;
                    }
                    let (model, sample) = self.model(session, run, &mut chain, at, cycle > 0)?;
                    self.draw(
                        session,
                        run,
                        &mut chain,
                        at,
                        &model,
                        sample.as_ref(),
                        number,
                    )?;
                    // In the next cycle the regression is the same, but not after the first pass.
                    if let Some(sample) = sample.filter(|_| cycle > 0) {
                        chain.kept.put(at, sample, session.dataset());
                    }
                }
            }
            let of = |target: &Target| column_of(session.dataset(), &target.name);
            let columns = self
                .targets
                .iter()
                .map(|target| bits(of(target).into_iter()));
            Ok(columns.collect::<Vec<_>>())
        };
        let mut filled = Vec::with_capacity(self.count);
        repeat_all(session, self.count, false, fill, &mut filled)?;
        let set = |columns: Vec<_>| columns.into_iter().map(from_bits).collect();
        Ok(filled.into_iter().map(set).collect())
    }

    /// Give the covariates the values that they have in an old imputation.
    fn complete(&self, session: &mut StataSession, number: usize) -> Outcome {
        for (name, own) in self.own.get(number).into_iter().flatten() {
            (session.dataset_mut()).replace_variable_shared(name, Arc::clone(own))?;
        }
        Ok(())
    }

    /// The imputations of `mvn` by data augmentation.
    fn augmentation(&self, session: &mut StataSession, run: &Repeat<'_>) -> Outcome<Filled> {
        let singular = || fail(498, "the variables or the covariates are collinear");
        run(session, &format!("generate byte {SCORE} = 1"))?;
        let used = column_of(session.dataset(), USE);
        let of = |target: &Target| column_of(session.dataset(), &target.name);
        let old: Vec<Vec<f64>> = self.targets.iter().map(of).collect();
        let (work, mut filled, mut kept) = (session.dataset().clone(), Vec::new(), Vec::new());
        let mut before: Option<Normal> = None;
        // Its covariates and its rows.
        let mut last = (Vec::new(), Vec::new());
        for number in 0..self.count {
            session.set_dataset(work.clone());
            self.complete(session, number)?;
            // The covariates with a dummy for each level of a factor, and the constant.
            let command = format!("fvrevar {} {SCORE} if {USE} == 1", self.covariates);
            run(session, &command)?;
            let list = session.r_returns().get_macro("varlist").unwrap_or(SCORE);
            let values = |name| column_of(session.dataset(), name);
            let mut x: Vec<Vec<f64>> = list.split(' ').map(values).collect();
            let (mut rows, mut all) = (Vec::new(), Vec::new());
            for row in (0..used.len()).filter(|row| used[*row] == 1.0) {
                let gone = |target: &Target| target.missing.binary_search(&row).is_ok();
                let covered = x.iter().all(|x| x[row].is_finite());
                if !covered && !self.force && self.targets.iter().any(gone) {
                    return Err(fail(498, "missing imputed values produced"));
                }
                rows.extend(covered.then_some(row));
                all.push(row);
            }
            if number == 0 {
                // Of collinear ones those stay that `invsym()` keeps, even without the constant.
                let sum = |a: &[f64], b: &[f64]| rows.iter().map(|row| a[*row] * b[*row]).sum();
                let squares = x.iter().flat_map(|a| x.iter().map(|b| sum(a, b)));
                let (inverse, _) = sym_invsym_pivoted(&squares.collect::<Vec<f64>>(), x.len());
                kept = inverse.into_iter().step_by(x.len() + 1).collect();
                // The factors must have as many levels in the fit, and later in each imputation.
                let mut fit = vec![0; used.len()];
                rows.iter().for_each(|row| fit[*row] = 1);
                (session.dataset_mut()).replace_variable_data(USE, column(Byte, &fit))?;
                run(session, &command)?;
                let list = session.r_returns().get_macro("varlist").unwrap_or(SCORE);
                kept.truncate(list.split(' ').count());
            }
            if x.len() != kept.len() {
                return Err(fail(3200, "the levels of a factor vary"));
            }
            let mut own = kept.iter();
            x.retain(|_| own.next().is_some_and(|own| *own > 0.0));
            let seen = |row: &&usize| old.iter().any(|old| old[**row].is_finite());
            if x.is_empty() || rows.iter().filter(seen).count() < x.len() + 2 * old.len() + 1 {
                return Err(fail(498, "too few observations"));
            }
            let model = match before {
                Some(model) => {
                    let same = last.1 == rows && same_bits(&last.0, &x);
                    model.next(&x, &old, (&rows, &all), same)
                }
                None => Normal::start(&x, &old, &rows, &all),
            };
            let mut model = model.ok_or_else(singular)?;
            for _ in 0..[self.burnin, self.between][number.min(1)] {
                session.check_cancelled()?;
                model.fill(Some(session)).ok_or_else(singular)?;
                model.draw(session).ok_or_else(singular)?;
            }
            let mut columns = old.clone();
            for (j, column) in columns.iter_mut().enumerate() {
                let values = rows.iter().zip(model.values(j));
                values.for_each(|(row, y)| column[*row] = y);
            }
            filled.push(columns);
            (before, last) = (Some(model), (x, rows));
        }
        Ok(filled)
    }

    /// The model of target `at` where it is known, on the targets before it or on `all` others. A
    /// regression without a command comes with its sample.
    fn model(
        &self,
        session: &mut StataSession,
        run: &Repeat<'_>,
        chain: &mut Chain,
        at: usize,
        all: bool,
    ) -> Outcome<(Model, Option<Sample>)> {
        let target = &self.targets[at];
        let is_linear = |model| ["regress", "pmm"].contains(&model);
        let linear = is_linear(target.model);
        let mut others: Vec<_> = self.targets.iter().enumerate().collect();
        others.retain(|(other, _)| *other < at || all && *other != at);
        if self.nested {
            others.reverse();
        }
        let mut text = target.name.clone();
        for (_, other) in &others {
            text += if is_linear(other.model) { " " } else { " i." };
            text += &other.name;
        }
        text += &format!(" {} if {USE} == 1", self.covariates);
        let mut values = Vec::new();
        if !linear {
            values.resize(target.known.len(), 0.0);
            if let Some(var) = session.dataset().variable(&target.name) {
                read_numbers(var.data(), Some(&target.known), 0, &mut values);
            }
        }
        if target.model == "logit" && values.iter().any(|x| *x < 0.0) {
            return Err(fail(2000, "outcome does not vary"));
        }

        let mut used = None;
        if linear {
            let own = || Regression::new(session, &text, [USE, SCORE]);
            let regression = chain.regressions.entry((at, all)).or_insert_with(own);
            if let Some(regression) = regression {
                let kept = chain.kept.take(at, session.dataset())?;
                let changing = |(_, other): &(usize, &Target)| !other.missing.is_empty();
                let changing = others.iter().copied().filter(changing);
                let changing: Vec<(&str, &[usize])> =
                    changing.map(|(_, x)| (&*x.name, &*x.missing)).collect();
                let new = || Sample::new(session.dataset(), regression, &target.known, &changing);
                let sample = kept.map_or_else(new, Ok)?;
                used = Some((regression.estimates(session, &sample)?, sample));
            }
        }
        let (names, b, v, scalars, sample);
        if let Some((found, own)) = used {
            let number = |x: f64| if x.is_finite() { x } else { f64::NAN };
            let of = |name| match found.scalars.get(name) {
                Some(StataScalar::Float(x)) if x.is_finite() => *x,
                _ => 0.0,
            };
            scalars = ["N", "df_r", "rss", "mss"].map(of);
            b = found.b.into_iter().map(number).collect::<Vec<_>>();
            v = found.v.into_iter().map(number).collect::<Vec<_>>();
            (names, sample) = (found.stripes, Some(own));
        } else {
            let mut inside = vec![0; session.dataset().n_obs()];
            target.known.iter().for_each(|row| inside[*row] = 1);
            let inside = column(Byte, &inside);
            session.dataset_mut().replace_variable_data(USE, inside)?;
            let command = if linear { "regress" } else { target.model };
            run(session, &format!("{command} {text}"))?;
            let e = session.e_returns();
            let none = || fail(498, "the model has no estimates");
            let found = e.get_matrix("b").zip(e.get_matrix("V").map(floats));
            let (estimates, variances) = found.ok_or_else(none)?;
            scalars = ["N", "df_r", "rss", "mss"].map(|name| scalar(e, name).unwrap_or(0.0));
            (b, v) = (floats(estimates), variances);
            (names, sample) = (estimates.col_stripes.clone(), None);
        }
        let [size, df, rss, mss] = scalars;
        let mut rmse = 1.0;
        if linear {
            if df < 1.0 || rss <= 1e-14 * (rss + mss) {
                return Err(fail(498, "too few observations, or a perfect fit"));
            }
            rmse = (rss / df).sqrt();
        }
        let k = b.len();
        let cut = |(equation, name): &(String, String)| equation == "/" || name.starts_with("/cut");
        let cuts: Vec<usize> = (0..k).filter(|j| cut(&names[*j])).collect();
        let live: Vec<usize> = (0..k).filter(|j| v[j * (k + 1)] > 0.0).collect();
        let cells = (live.iter()).flat_map(|i| live.iter().map(move |j| i * k + j));
        let mut model = Model {
            root: cholesky(&cells.map(|at| v[at]).collect::<Vec<_>>(), live.len()),
            names,
            b,
            df,
            rmse,
            live,
            cuts,
            levels: vec![0.0, 1.0],
        };
        if let Some(root) = &mut model.root {
            root.iter_mut().for_each(|x| *x /= rmse);
        }
        if !linear {
            let e = session.e_returns();
            let [cdf, cds] = ["N_cdf", "N_cds"].map(|name| scalar(e, name).unwrap_or(0.0));
            self.check(session, run, target, &mut model, &values, [size, cdf + cds])?;
        }
        Ok((model, sample))
    }

    /// The variables of a model for categories predict perfectly if it leaves out observations or
    /// determines all, or if a category is almost certain or almost impossible. `values` are the
    /// known ones, `size` and `determined` are numbers of observations.
    fn check(
        &self,
        session: &mut StataSession,
        run: &Repeat<'_>,
        target: &Target,
        model: &mut Model,
        values: &[f64],
        [size, determined]: [f64; 2],
    ) -> Outcome {
        let scores = scores(session, run, &model.names, &model.b, &target.known)?;
        let (cuts, mut own, mut up_to) = (model.cuts(&model.b), Vec::new(), Vec::new());
        let (mut count, mut is_sure, mut levels) = (0, false, Vec::new());
        for (at, value) in values.iter().enumerate() {
            own.clear();
            own.extend(scores.iter().map(|score| score[at]));
            if !own.iter().all(|score: &f64| score.is_finite()) {
                continue;
            }
            count += 1;
            if target.model == "logit" {
                continue;
            }
            if let Err(place) = levels.binary_search_by(|old: &f64| old.total_cmp(value)) {
                levels.insert(place, *value);
            }
            shares(target.model, &own, &cuts, &mut up_to);
            let ends = up_to.iter().copied().chain([1.0]);
            is_sure |= ends
                .scan(0.0, |before, end| {
                    Some(end - std::mem::replace(before, end))
                })
                .any(|share| match target.model {
                    "ologit" => share > 1.0 - 1e-6,
                    _ => share < 1e-7,
                });
        }
        if target.model != "logit" {
            levels.dedup();
            model.levels = levels;
        }
        if f64::from(count) != size || determined == size || is_sure {
            return Err(match self.augment {
                true => absent("mi impute, augment with perfect predictors"),
                false => fail(498, format!("{}: perfect predictors", target.name)),
            });
        }
        Ok(())
    }

    /// Draws the coefficients of the `model` of target `at`, and the values that are missing in the
    /// imputation `number`.
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        session: &mut StataSession,
        run: &Repeat<'_>,
        chain: &mut Chain,
        at: usize,
        model: &Model,
        sample: Option<&Sample>,
        number: usize,
    ) -> Outcome {
        let target = &self.targets[at];
        let mut sigma = 1.0;
        if ["regress", "pmm"].contains(&target.model) {
            sigma = model.rmse * (model.df / (2.0 * gamma(session, model.df / 2.0)?)).sqrt();
        }
        let singular = || fail(498, "the variance of the estimates is singular");
        let root = model.root.as_ref().ok_or_else(singular)?;
        let mut normals = vec![0.0; model.live.len()];
        session.rng_fill_normal(&mut normals);
        let mut b = model.b.clone();
        for (j, row) in model.live.iter().zip(root.chunks(normals.len().max(1))) {
            // In this order of operations, on which ties between the donors of `pmm` depend.
            let moves = row
                .iter()
                .zip(&normals)
                .map(|(x, normal)| sigma * x * normal);
            b[*j] += moves.sum::<f64>();
        }
        let b: Vec<f64> = b.iter().map(|x| matrix_cell_f64(&cell(*x))).collect();
        // The fit is that of the original data, the predictions are for this imputation.
        if !self.chained {
            self.complete(session, number)?;
        }
        let missing = &target.missing;
        let scores = self::scores(session, run, &model.names, &b, missing)?;
        let xb = |at| scores.iter().map(|score| score[at]).sum();
        let xb: Vec<f64> = (0..missing.len()).map(xb).collect();
        if xb.iter().any(|x| x.is_nan()) && !self.force {
            return Err(fail(498, "missing imputed values produced"));
        }
        let new = match target.model {
            "regress" => {
                let mut new = vec![0.0; missing.len()];
                session.rng_fill_normal(&mut new);
                let both = new.iter_mut().zip(&xb);
                both.for_each(|(new, x)| *new = x + sigma * *new);
                new
            }
            "pmm" => {
                let donors = &mut chain.donors;
                // In a chain the sample has all variables of the model as they are now.
                let sample = sample.filter(|_| self.chained);
                let own = sample.and_then(|sample| {
                    let data = sample.data();
                    Some((score_rows(data, &model.names, &b, "", None)?, sample.rows()))
                });
                match own {
                    Some((scores, rows)) => donors.sort(&scores, rows),
                    None => {
                        let known = &target.known;
                        let scores = self::scores(session, run, &model.names, &b, known)?;
                        let sum = |at| scores.iter().map(|score| score[at]).sum();
                        let sums: Vec<f64> = (0..known.len()).map(sum).collect();
                        donors.sort(&sums, known);
                    }
                }
                if target.donors > donors.len() {
                    return Err(fail(198, "knn() is larger than the number of donors"));
                }
                let var = session.dataset().variable(&target.name);
                let value = |row| var.and_then(|var| var.data().get_num(row)?.finite());
                let mut draw = |x: &f64| {
                    // With `force` it stays missing.
                    let row = (!x.is_nan()).then(|| donors.draw(session, *x, target.donors));
                    row.and_then(value).unwrap_or(f64::NAN)
                };
                xb.iter().map(&mut draw).collect()
            }
            name => {
                // With `force` they stay missing. Only `ologit` does not draw for them.
                let draws = |x: &&f64| name != "ologit" || !x.is_nan();
                let mut uniforms = vec![0.0; xb.iter().filter(draws).count()];
                session.rng_fill_uniform(&mut uniforms);
                let mut uniforms = uniforms.into_iter();
                let (cuts, mut own, mut up_to) = (model.cuts(&b), Vec::new(), Vec::new());
                let mut draw = |(at, x): (usize, &f64)| {
                    let u = if draws(&x) { uniforms.next() } else { None };
                    let Some(u) = u.filter(|_| !x.is_nan()) else {
                        return *x;
                    };
                    // One is the first category of `logit`.
                    let u = if name == "logit" { 1.0 - u } else { u };
                    own.clear();
                    own.extend(scores.iter().map(|score| score[at]));
                    shares(name, &own, &cuts, &mut up_to);
                    model.levels[up_to.iter().filter(|share| u > **share).count()]
                };
                xb.iter().enumerate().map(&mut draw).collect::<Vec<f64>>()
            }
        };

        let kind = target.kinds[self.first + number];
        let data = session.dataset_mut();
        if chain.written.insert(at) {
            // The type can change, and with it the digits of the known values.
            let mut values = column_of(data, &target.name);
            (missing.iter().zip(new)).for_each(|(row, x)| values[*row] = x);
            return data.replace_variable_data(&target.name, f64_to_column(kind, &values));
        }
        let new = f64_to_column(kind, &new);
        let index = data.variable_index(&target.name);
        let index = index.ok_or_else(|| fail(111, format!("{} not found", target.name)))?;
        data.mutate_column_in_place(index, |column| put_cells(column, missing, &new))
    }
}

/// A gamma draw as `rgamma(shape, 1)`.
fn gamma(session: &StataSession, shape: f64) -> Outcome<f64> {
    let drawn = session.rng_variate("rgamma", &[shape, 1.0]);
    drawn.map_or_else(|| checked_draw(f64::NAN), Ok)
}
