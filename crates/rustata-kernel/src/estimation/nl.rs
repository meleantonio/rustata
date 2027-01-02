//! `nl`: nonlinear least squares for a function that is written as an expression.
//!
//! Stata 19 brought a new `nl`; with `version` 18 or older the old one runs (`old` here). The two read
//! `{xb: x w}` differently, take other derivatives and stop at other points. Rules marked black-box
//! were read off StataNow/SE 19.5 runs of synthetic data. What is not implemented stops with r(199).

use std::collections::BTreeMap;
use std::sync::Arc;

use rustata_mata::opt_core::{EvalOutput, OptConfig, OptEvaluator, optimize_derivative};
use rustata_mata::opt_numderiv::single;

use crate::commands::{
    extract_if_in, is_valid_stata_varname, resolve_varlist, split_options, split_options_relocated,
};
use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
use crate::estimation::count_censored::try_replay_cmd;
use crate::estimation::estimates::matrix_cell_f64;
use crate::estimation::factor::ParsedTermList;
use crate::estimation::fixreg_bridge::with_interrupt_rollback;
use crate::estimation::gmm::{
    Group, Layout, Names, Piece, hac_lags, matrix, read_list, replace, values_at, with_values,
};
use crate::estimation::ivregress::{hac_meat, ts_layout_for};
use crate::estimation::ml::rows::{BLOCK, Numbers, SampleRows, TASK, are_many};
use crate::estimation::ml_common::{
    abbrev, cluster_groups, cross, embed, matmul, put, put_macros, put_weight_macros,
    sym_invsym_pivoted,
};
use crate::estimation::postest::matching_close;
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink, is_level_option,
    parse_level_option,
};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::estimation::zero_inflated::typed_number;
use crate::parallel::for_each_task;
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::runtime::expr::{BoundEvalCtx, Expr, eval_expr, parse_expr};
use crate::session::{SessionError, StataScalar, StataSession};

fn error(rc: i32, text: impl Into<String>) -> SessionError {
    SessionError::runtime(rc, text)
}

fn refused(what: &str) -> SessionError {
    SessionError::not_implemented(format!("nl {what}"))
}

/// The trimmed text before a character and after it.
fn halves(text: &str, at: char) -> (&str, Option<&str>) {
    let (left, right) = text.split_once(at).unzip();
    (left.unwrap_or(text).trim(), right.map(str::trim))
}

/// An expression with parameters in braces.
#[derive(Default)]
struct Function {
    groups: Vec<Group>,
    pieces: Vec<Piece>,
    /// `e(sexp)`.
    shown: String,
    /// The names and the texts of the linear combinations.
    combinations: Vec<(String, String)>,
}

impl Function {
    fn read(session: &StataSession, text: &str, old: bool) -> Result<Self, SessionError> {
        if text.contains(['"', '[']) {
            return Err(refused("with strings or subscripts"));
        }
        let mut out = Self::default();
        let mut shown = Vec::new();
        for (i, part) in text.split('{').enumerate() {
            let mut after = part;
            if i > 0 {
                let split = part.split_once('}');
                let (inner, rest) = split.ok_or_else(|| error(198, "unbalanced braces"))?;
                shown.push(out.add(session, inner, old)?);
                after = rest;
            }
            out.pieces.push(Piece::Text(after.to_string()));
            shown.push(after.trim().to_string());
        }
        if out.groups.is_empty() {
            return Err(error(if old { 198 } else { 498 }, "no parameters"));
        }
        let names: Vec<&str> = out.groups.iter().map(|own| own.name.as_str()).collect();
        if (1..names.len()).any(|i| names[..i].contains(&names[i])) {
            return Err(refused("with {xb} beside {xb: x w}"));
        }
        shown.retain(|part| !part.is_empty());
        out.shown = shown.join(" ");
        if !old {
            out.shown.retain(|c| !c.is_whitespace());
            out.sort();
        }
        Ok(out)
    }

    /// Add a parameter to the expression. The last starting value counts.
    fn parameter(&mut self, name: &str, start: Option<&str>) -> String {
        let same = |own: &Group| own.list.is_none() && own.name == name;
        let at = self.groups.iter().position(same);
        let at = at.unwrap_or(self.groups.len());
        if at == self.groups.len() {
            self.groups.push(Group {
                name: name.to_string(),
                ..Group::default()
            });
        }
        if let Some(start) = start {
            self.groups[at].start = Some(start.to_string());
        }
        self.pieces.push(Piece::Group(at));
        format!("{{{name}}}")
    }

    /// `{b}`, `{b = exp}` or a linear combination `{xb: x w}`.
    fn add(
        &mut self,
        session: &StataSession,
        inner: &str,
        old: bool,
    ) -> Result<String, SessionError> {
        let invalid = |rc| Err(error(rc, format!("{{{inner}}} invalid")));
        let (left, start) = halves(inner, '=');
        let (name, list) = halves(left, ':');
        let word = !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_');
        if !(is_valid_stata_varname(name) || old && word) || start.is_some_and(str::is_empty) {
            return invalid(198);
        }
        let list = match list {
            None => return Ok(self.parameter(name, start)),
            Some(list) if !old => return self.add_new(name, list, start),
            Some(list) if list.contains(['.', '#']) => return invalid(101),
            Some(list) if start.is_some() || list.is_empty() || list.contains(',') => {
                return invalid(198);
            }
            Some(list) => list,
        };
        // Black-box: the old command has it as `({xb_x}*x + {xb_w}*w)`.
        let mut terms = Vec::new();
        for variable in resolve_varlist(session.dataset(), list, false)? {
            let before = if terms.is_empty() { "(" } else { "+" };
            self.pieces.push(Piece::Text(before.to_string()));
            let own = self.parameter(&format!("{name}_{variable}"), None);
            self.pieces.push(Piece::Text(format!("*{variable}")));
            terms.push(format!("{own} *{variable}"));
        }
        self.pieces.push(Piece::Text(")".to_string()));
        Ok(format!("({})", terms.join(" + ")))
    }

    /// `{eq:b}` or a combination `{xb: x w [, xb noconstant]}`, later `{xb:}`, of the new command. It
    /// has a constant without being asked.
    fn add_new(
        &mut self,
        name: &str,
        list: &str,
        start: Option<&str>,
    ) -> Result<String, SessionError> {
        let invalid = |rc| error(rc, format!("{{{name}:{list}}} invalid"));
        let (list, options) = list.split_once(',').unwrap_or((list, ""));
        let words: Vec<&str> = list.split_whitespace().collect();
        let mut typed: Vec<&str> = options.split_whitespace().collect();
        for option in &mut typed {
            match *option {
                "xb" => {}
                _ if abbrev(option, "noconstant", 6) => *option = "noconstant",
                _ => return Err(invalid(198)),
            }
        }
        let (xb, constant) = (typed.contains(&"xb"), !typed.contains(&"noconstant"));
        let same = |own: &Group| own.list.is_some() && own.name == name;
        let known = self.groups.iter().position(same);
        // Black-box: of the lists in parentheses only those of factors are allowed.
        let bad = |word: &&str| word.contains('(') && !word.starts_with('i');
        if list.contains(['*', '?', '-', '~']) || words.iter().any(bad) {
            return Err(invalid(198));
        }
        if list.contains("##") || (1..words.len()).any(|i| words[..i].contains(&words[i])) {
            return Err(refused("with ## or a variable twice in a combination"));
        }
        if let [word] = words[..]
            && !xb
        {
            match word {
                _ if known.is_some() => return Err(refused("with the coefficient {xb:x}")),
                _ if is_valid_stata_varname(word) || *word == *"_cons" => {
                    if !constant {
                        return Err(invalid(198));
                    }
                    return Ok(self.parameter(&format!("{name}:{word}"), start));
                }
                // Black-box: the levels of a factor are a combination, a single product is not.
                _ if word.starts_with('i') => {}
                _ => return Err(invalid(119)),
            }
        }
        if start.is_some() || !constant && words.contains(&"_cons") {
            return Err(invalid(198));
        }
        let own = format!("{name}:");
        let single = |group: &Group| group.list.is_none() && group.name.starts_with(&own);
        if known.is_none() && words.is_empty() || self.groups.iter().any(single) {
            return Err(refused("with {xb:} before its list, or with {xb:x}"));
        }
        let variables = words.iter().copied().filter(|word| *word != "_cons");
        let variables: Vec<&str> = variables.collect();
        let list = variables.join(" ");
        let at = known.unwrap_or(self.groups.len());
        if let Some(own) = self.groups.get(at) {
            let again = own.list.as_ref() == Some(&list) && own.constant == constant;
            if !words.is_empty() && !again {
                return Err(refused("with two lists for a combination"));
            }
        } else {
            // Black-box: Stata writes `xb` where a single variable needs it.
            if variables.len() == 1 && !xb {
                typed.push("xb");
            }
            let comma = if typed.is_empty() { "" } else { "," };
            let text = format!("{{{name}:{list}{comma}{}}}", typed.join(" "));
            self.combinations.push((name.to_string(), text));
            self.groups.push(Group {
                name: name.to_string(),
                start: None,
                list: Some(list),
                constant,
            });
        }
        // Black-box: a single variable gets parentheses, too, which `gmm` leaves out.
        let text = |text: &str| Piece::Text(text.to_string());
        self.pieces.extend([text("("), Piece::Group(at), text(")")]);
        Ok(format!("{{{name}:}}"))
    }

    /// Black-box: the new command lists the combinations, then the parameters of equations, then
    /// the others, each by name.
    fn sort(&mut self) {
        let key = |at: &usize| {
            let own = &self.groups[*at];
            match own.name.split_once(':') {
                _ if own.list.is_some() => (0, own.name.clone()),
                Some((equation, _)) => (1, equation.to_string()),
                None => (2, own.name.clone()),
            }
        };
        let mut order: Vec<usize> = (0..self.groups.len()).collect();
        order.sort_by_key(key);
        self.groups = order.iter().map(|&at| self.groups[at].clone()).collect();
        for piece in &mut self.pieces {
            if let Piece::Group(at) = piece {
                *at = order.iter().position(|own| own == at).unwrap_or_default();
            }
        }
        self.combinations.sort();
    }
}

#[derive(Clone, PartialEq)]
enum Variance {
    Gnr,
    Robust,
    /// With the power of the leverage: 1 for `hc2`, 2 for `hc3`.
    Leverage(i32),
    Cluster(String),
    /// The name of Stata, that of [`hac_meat`], and the lags.
    Hac(&'static str, &'static str, Option<usize>),
}

#[derive(Default)]
struct Options {
    vce: Option<String>,
    robust: bool,
    cluster: Option<String>,
    variables: String,
    initial: Option<String>,
    noconstant: bool,
    hasconstant: Option<String>,
    config: OptConfig,
    delta: f64,
    title: String,
    level: f64,
    /// Whether there is an option that replaying does not have.
    model: bool,
}

/// Options of the table, which replaying has, too.
const TABLE_OPTIONS: &str = "coeflegend selegend baselevels allbaselevels noomitted noemptycells \
     nofvlabel noci nopvalues nocnsreport vsquish nolstretch cformat sformat pformat";

impl Options {
    fn read(raw: &str, old: bool, limit: usize) -> Result<Self, SessionError> {
        let mut out = Self {
            delta: if old { 4e-7 } else { f64::EPSILON.cbrt() },
            level: DEFAULT_CONFIDENCE_LEVEL,
            ..Self::default()
        };
        (out.config.maximize, out.config.max_iter) = (false, limit);
        out.config.ptol = if old { 1e-5 } else { 1e-6 };
        let mut seen = Vec::new();
        for OptionToken { name, arg, .. } in split_option_tokens(raw) {
            let word = name.as_str();
            let is = |full: &str, least: usize| abbrev(word, full, least);
            let wrong = || error(198, format!("option {word} not allowed"));
            let number = |raw: &str| typed_number(raw).filter(|v| *v >= 0.0).ok_or_else(wrong);
            let text = |raw: &str| raw.trim().trim_matches('"').to_string();
            if seen.contains(&name) {
                return Err(wrong());
            }
            let table = is_level_option(word) || TABLE_OPTIONS.split(' ').any(|own| own == word);
            out.model |= !table;
            match (word, arg.as_deref()) {
                ("vce", Some(raw)) => out.vce = Some(raw.to_string()),
                (_, None) if is("robust", 1) => out.robust = true,
                (_, Some(raw)) if is("cluster", 2) => out.cluster = Some(raw.trim().to_string()),
                (_, Some(raw)) if is("variables", 3) => out.variables = raw.to_string(),
                (_, Some(raw)) if is("initial", 2) => out.initial = Some(text(raw)),
                (_, None) if is("noconstant", 5) => out.noconstant = true,
                (_, Some(raw)) if is("hasconstant", 3) => out.hasconstant = Some(text(raw)),
                (_, Some(raw)) if is("iterate", 4) => {
                    let typed = raw.trim().parse().map_err(|_| wrong())?;
                    // Black-box: 0 is the default of the old command.
                    out.config.max_iter = if old && typed == 0 { limit } else { typed };
                }
                ("eps", Some(raw)) if old && number(raw)? == 0.0 => {}
                ("eps", Some(raw)) => out.config.ptol = number(raw)?,
                ("delta", Some(raw)) => out.delta = number(raw)?,
                ("epsilon", Some(raw)) if !old => out.delta = number(raw)?,
                (_, Some(raw)) if !old && is("tolerance", 3) => out.config.ptol = number(raw)?,
                (_, Some(raw)) if !old && is("ltolerance", 4) => out.config.vtol = number(raw)?,
                (_, Some(raw)) if !old && is("nrtolerance", 5) => out.config.nrtol = number(raw)?,
                (_, None) if !old && is("nonrtolerance", 7) => out.config.ignore_nrtol = true,
                ("title", Some(raw)) => out.title = text(raw),
                _ if is_level_option(word) => out.level = parse_level_option(arg.as_deref())?,
                (_, Some(_)) if is("lnlsq", 2) || is("define", 3) => return Err(refused(word)),
                ("hc2" | "hc3" | "minderiv" | "leave" | "title2", _) => return Err(refused(word)),
                _ if !old && (is("from", 2) || is("constraints", 5)) => return Err(refused(word)),
                ("nolo" | "nolog" | "log" | "trace", None) => {}
                ("difficult" | "gradient" | "showstep" | "hessian" | "showtolerance", None)
                    if !old => {}
                _ if table => {}
                _ => return Err(wrong()),
            }
            seen.push(name);
        }
        Ok(out)
    }

    /// How the variance is computed, `e(vce)` and `e(vcetype)`.
    fn variance(
        &self,
        old: bool,
        weight: Option<WeightKind>,
    ) -> Result<(Variance, &'static str, &'static str), SessionError> {
        let wrong = |rc| error(rc, "vce() invalid, or not allowed with these weights");
        let sampling = weight == Some(WeightKind::Probability);
        let mut kind = Variance::Gnr;
        if let Some(raw) = &self.vce {
            let words: Vec<&str> = raw.split_whitespace().collect();
            kind = match words[..] {
                _ if self.robust || self.cluster.is_some() => return Err(wrong(198)),
                ["gnr"] => kind,
                ["hc2"] => Variance::Leverage(1),
                ["hc3"] if !sampling || old => Variance::Leverage(2),
                [word] if abbrev(word, "robust", 1) => Variance::Robust,
                [word, name] if abbrev(word, "cluster", 2) => Variance::Cluster(name.to_string()),
                ["hac", kernel, ref more @ ..] if more.len() < 2 => {
                    let lags = more.first().map(|lags| lags.parse().unwrap_or(0));
                    let (name, kernel) = match kernel {
                        _ if lags == Some(0) => return Err(wrong(198)),
                        _ if abbrev(kernel, "nwest", 2) => ("Newey\u{2013}West", "bartlett"),
                        _ if abbrev(kernel, "gallant", 2) => ("Gallant", "parzen"),
                        _ if abbrev(kernel, "anderson", 2) => return Err(refused(raw)),
                        _ => return Err(wrong(198)),
                    };
                    Variance::Hac(name, kernel, lags)
                }
                [word, ..] if word.starts_with("boot") || word.starts_with("jack") => {
                    return Err(refused(raw));
                }
                _ => return Err(wrong(198)),
            };
            let allowed = match (&kind, weight) {
                (_, None) => true,
                _ if old => kind == Variance::Robust,
                (Variance::Cluster(_), Some(weight)) => weight != WeightKind::Analytic,
                _ => !matches!(kind, Variance::Hac(..)),
            };
            if !allowed {
                return Err(wrong(101));
            }
        } else if let Some(name) = &self.cluster {
            if old && weight == Some(WeightKind::Importance) {
                return Err(wrong(101));
            }
            kind = Variance::Cluster(name.clone());
        } else if self.robust || sampling {
            kind = Variance::Robust;
        }
        let (vce, vcetype) = match &kind {
            Variance::Gnr => ("gnr", ""),
            Variance::Robust => ("robust", "Robust"),
            Variance::Leverage(1) => ("hc2", "Robust HC2"),
            Variance::Leverage(_) => ("hc3", "Robust HC3"),
            Variance::Cluster(name) if !is_valid_stata_varname(name) => return Err(wrong(198)),
            Variance::Cluster(_) => ("cluster", "Robust"),
            Variance::Hac(..) => ("hac", "HAC"),
        };
        Ok((kind, vce, vcetype))
    }
}

#[derive(Default)]
struct Command {
    old: bool,
    depvar: String,
    function: Function,
    /// `[if] [in] [weight]`.
    qualifiers: String,
    options: Options,
}

impl Command {
    /// The command, or its options alone when there is no model.
    fn read(session: &StataSession, line: &str, old: bool) -> Result<Self, SessionError> {
        let (main, raw) = split_options_relocated(line)?;
        let main = main.trim();
        let bare = !main.is_empty() && !main.starts_with('(');
        if bare && (main.contains(['@', ':']) || !main.contains(['=', '{'])) {
            return Err(refused("with a program or a built-in function"));
        }
        let settings = session.set_options();
        let limit = settings.get("maxiter").and_then(|s| s.trim().parse().ok());
        // Black-box: the usual limit was another one up to Stata 16; the old command takes a step.
        let usual = [300, 16_000][usize::from(session.user_version_num() < 16.1)];
        let mut out = Self {
            old,
            options: Options::read(&raw, old, limit.unwrap_or(usual).max(usize::from(old)))?,
            ..Self::default()
        };
        if main.is_empty() {
            return Ok(out);
        }
        if bare {
            let rc = if old { 198 } else { 100 };
            return Err(error(rc, "the equation needs parentheses"));
        }
        let close = matching_close(main.as_bytes(), 0, b'(', b')');
        let close = close.ok_or_else(|| error(198, "unbalanced ()"))?;
        let parts = main[1..close].split_once('=');
        let (depvar, text) = parts.ok_or_else(|| error(198, "depvar = expression expected"))?;
        let depvar = depvar.trim();
        if !is_valid_stata_varname(depvar) || text.starts_with('=') {
            let rc = if depvar.contains('.') { 101 } else { 198 };
            return Err(error(rc, format!("{depvar} invalid")));
        }
        out.depvar = depvar.to_string();
        out.function = Function::read(session, text, old)?;
        out.qualifiers = main[close + 1..].trim().to_string();
        Ok(out)
    }
}

/// The derivative of the function in a row, from its values a step below and a step above.
///
/// Black-box: from the residuals, whose rounding may hide the constant.
fn central(y: f64, below: f64, above: f64, step: f64) -> f64 {
    ((y - below) - (y - above)) / (2.0 * step)
}

/// The function over the sample.
struct Model {
    old: bool,
    sample: SampleIndexMap,
    rows: SampleRows,
    y: Vec<f64>,
    f: Expr,
    /// The weights. Analytic and sampling weights sum to the rows.
    w: Vec<f64>,
    raw: Vec<f64>,
    /// `e(N)`.
    n: f64,
    weight: Option<WeightSpec>,
    layout: Layout,
    /// The names of the parameters as the user types them, after their equations.
    names: Names,
    /// The parameters that are not a base level.
    free: Vec<usize>,
    clusters: Option<(Vec<usize>, usize)>,
    /// The rows for HAC in the order of time, and the lags.
    times: Option<(Vec<f64>, usize)>,
    /// `e(rhs)`, with `variables()`, and `e(covariates)`.
    rhs: String,
    covariates: String,
}

impl Model {
    /// The function at some values of the parameters, NaN where it is missing.
    fn values(&self, session: &StataSession, b: &[f64]) -> Result<Vec<f64>, SessionError> {
        if session.cancel_token().is_cancelled() {
            return Err(SessionError::interrupted());
        }
        values_at(session, &self.f, b, &self.rows)
    }

    fn residuals(&self, session: &StataSession, b: &[f64]) -> Result<Vec<f64>, SessionError> {
        let f = self.values(session, b)?;
        Ok(self.y.iter().zip(f).map(|(y, f)| y - f).collect())
    }

    /// The weighted sum of squares.
    fn squares(&self, u: &[f64]) -> f64 {
        u.iter().zip(&self.w).map(|(u, w)| w * u * u).sum()
    }

    /// The derivatives of the function (columns) by the free parameters.
    ///
    /// Black-box: the old command takes a step forward, the new one a step to each side.
    fn slopes(
        &self,
        session: &StataSession,
        b: &[f64],
        delta: f64,
    ) -> Result<Vec<f64>, SessionError> {
        let (n, k) = (self.y.len(), self.free.len());
        let here = if self.old {
            self.values(session, b)?
        } else {
            Vec::new()
        };
        let mut out = vec![0.0; n * k];
        let mut sides = Vec::with_capacity(k);
        for &at in &self.free {
            let step = delta * (b[at].abs() + delta);
            let step = if self.old { step } else { single(step) };
            let moved = |by: f64| {
                let mut b = b.to_vec();
                b[at] += by;
                b
            };
            sides.push((step, moved(-step), moved(step)));
        }
        if self.slopes_in_blocks(session, &here, &sides, &mut out)? {
            return Ok(out);
        }
        for (j, (step, below, above)) in sides.iter().enumerate() {
            let above = self.values(session, above)?;
            if self.old {
                (0..n).for_each(|i| out[i * k + j] = (above[i] - here[i]) / step);
            } else {
                let below = self.values(session, below)?;
                let slope = |i: usize| central(self.y[i], below[i], above[i], *step);
                (0..n).for_each(|i| out[i * k + j] = slope(i));
            }
        }
        Ok(out)
    }

    /// Finds the derivatives in one pass over the rows: the function at all points of `sides` for a
    /// block of rows, then for the next one. False if the function needs another way.
    fn slopes_in_blocks(
        &self,
        session: &StataSession,
        here: &[f64],
        sides: &[(f64, Vec<f64>, Vec<f64>)],
        out: &mut [f64],
    ) -> Result<bool, SessionError> {
        let k = sides.len();
        if k == 0 {
            return Ok(true);
        }
        #[cfg(test)]
        if tests::ONE_BY_ONE.get() {
            return Ok(false);
        }
        let numbers = |b: &Vec<f64>| Numbers::in_blocks(session, &with_values(&self.f, b));
        let above: Option<Vec<Numbers>> = sides.iter().map(|(_, _, b)| numbers(b)).collect();
        let below = sides
            .iter()
            .filter(|_| !self.old)
            .map(|(_, b, _)| numbers(b));
        let (Some(above), Some(below)) = (above, below.collect::<Option<Vec<Numbers>>>()) else {
            return Ok(false);
        };
        #[cfg(test)]
        tests::IN_BLOCKS.set(true);
        let ctx = BoundEvalCtx::from_session(session);
        let work: usize = above.iter().chain(&below).map(Numbers::work).sum();
        let read = |own| Numbers::reader(own, &ctx, &self.rows);
        let above: Vec<_> = above.iter().map(read).collect();
        let below: Vec<_> = below.iter().map(read).collect();
        let token = session.cancel_token();
        let part = |(start, out): (usize, &mut [f64])| {
            let (mut low, mut high) = ([0.0; BLOCK], [0.0; BLOCK]);
            for (start, out) in (start..).step_by(BLOCK).zip(out.chunks_mut(BLOCK * k)) {
                if token.is_cancelled() {
                    return;
                }
                let n = out.len() / k;
                let own = start..start + n;
                for (j, (step, ..)) in sides.iter().enumerate() {
                    above[j](start, &mut high[..n]);
                    if self.old {
                        let values = here[own.clone()].iter().zip(&high);
                        for (row, (here, high)) in out.chunks_exact_mut(k).zip(values) {
                            row[j] = (high - here) / step;
                        }
                    } else {
                        below[j](start, &mut low[..n]);
                        let values = self.y[own.clone()].iter().zip(low.iter().zip(&high));
                        for (row, (y, (low, high))) in out.chunks_exact_mut(k).zip(values) {
                            row[j] = central(*y, *low, *high, *step);
                        }
                    }
                }
            }
        };
        let threads = session.processors();
        if are_many(threads, self.rows.len(), work) {
            let tasks = (0..).step_by(TASK).zip(out.chunks_mut(TASK * k));
            for_each_task(threads, tasks.collect(), part);
        } else {
            part((0, out));
        }
        if token.is_cancelled() {
            return Err(SessionError::interrupted());
        }
        Ok(true)
    }

    /// The regression of residuals on derivatives: its coefficients, `(X'WX)^-1` and the rank.
    fn regress(&self, x: &[f64], u: &[f64]) -> (Vec<f64>, Vec<f64>, usize) {
        let (n, k) = (u.len(), self.free.len());
        let (inverse, mut rank) = sym_invsym_pivoted(&cross(x, x, &self.w, n, k, k), k);
        if !self.old {
            // Black-box: here a derivative of 1e9 counts as none.
            rank = sym_invsym_pivoted(&inverse, k).1;
        }
        let product = cross(x, u, &self.w, n, k, 1);
        (matmul(&inverse, &product, k, k, 1), inverse, rank)
    }

    /// The variance from the regression of the residuals on the derivatives, that of the model with
    /// the weights as typed, and the rank of the regression.
    fn variance(&self, kind: &Variance, x: &[f64], u: &[f64]) -> (Vec<f64>, Vec<f64>, usize) {
        let (n, k) = (u.len(), self.free.len());
        let (d, mut inverse, rank) = self.regress(x, u);
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
        let e = u.iter().zip(x.chunks_exact(k)).map(|(u, x)| u - dot(x, &d));
        let e: Vec<f64> = e.collect();
        let finite = |cell: f64| if cell.is_finite() { cell } else { 0.0 };
        let times = |cells: &[f64], by: f64| cells.iter().map(|cell| finite(cell * by)).collect();
        // Black-box: importance weights count as rows, and as their sum for the plain variance.
        let weight = self.weight.as_ref().map(|weight| weight.kind);
        let is = |kind| weight == Some(kind);
        let frequency = is(WeightKind::Frequency);
        let count = if frequency { self.n } else { n as f64 };
        let typed: f64 = self.raw.iter().sum();
        let mut total = [count, typed][usize::from(is(WeightKind::Importance))];
        // Black-box: the new command also counts base levels and parameters without a derivative.
        let all = if self.old { rank } else { self.names.len() } as f64;
        let (mut rss, scale) = (self.squares(&e), self.w.iter().sum::<f64>() / typed);
        let s2 = if self.old { 1.0 } else { rss / (total - all) };
        let model = times(&inverse, scale * s2);
        if *kind == Variance::Gnr {
            if (rank as f64) < all {
                // Black-box: then the new command has no weights here, and the residuals of the model.
                inverse = sym_invsym_pivoted(&cross(x, x, &vec![1.0; n], n, k, k), k).0;
                (total, rss) = (count, self.squares(u));
            }
            return (times(&inverse, rss / (total - rank as f64)), model, rank);
        }
        let mut h = Vec::with_capacity(n * k);
        for ((e, w), x) in e.iter().zip(&self.w).zip(x.chunks_exact(k)) {
            let mut by = e * w;
            if frequency && !matches!(kind, Variance::Cluster(_)) {
                by = e * w.sqrt();
            }
            if let Variance::Leverage(power) = kind {
                let own = dot(x, &matmul(&inverse, x, k, k, 1));
                let own = if frequency { own } else { own * w };
                by /= (1.0 - own).powi(*power).sqrt();
            }
            h.extend(x.iter().map(|x| x * by));
        }
        let plain = matches!(kind, Variance::Leverage(_));
        let mut factor = if plain { 1.0 } else { count / (count - all) };
        let meat = match (kind, &self.clusters, &self.times) {
            (Variance::Cluster(_), Some((ids, groups)), _) => {
                let mut sums = vec![0.0; groups * k];
                for (id, h) in ids.iter().zip(h.chunks_exact(k)) {
                    let own = sums[id * k..].iter_mut().zip(h);
                    own.for_each(|(sum, h)| *sum += h);
                }
                let g = *groups as f64;
                factor *= g / (g - 1.0) * (count - 1.0) / count;
                cross(&sums, &sums, &vec![1.0; *groups], *groups, k, k)
            }
            (Variance::Hac(_, kernel, _), _, Some((times, lags))) => {
                hac_meat(&h, k, &vec![0; n], times, 1.0, kernel, *lags)
            }
            _ => cross(&h, &h, &vec![1.0; n], n, k, k),
        };
        let half = matmul(&inverse, &meat, k, k, k);
        let v = times(&matmul(&half, &inverse, k, k, k), factor);
        (v, model, rank)
    }

    /// Black-box: the constant is the last parameter whose derivative hardly varies. For the new
    /// command it is the last `_cons` of a combination, else the first such one (a base level, too).
    fn constant(&self, x: &[f64], most: f64) -> Option<usize> {
        let (n, k) = (self.y.len(), self.free.len());
        let flat = |at: &usize| {
            let Some(j) = self.free.iter().position(|own| own == at) else {
                return most > 0.0;
            };
            let own = || x.iter().skip(j).step_by(k);
            let mean = own().sum::<f64>() / n as f64;
            let squares: f64 = own().map(|x| (x - mean) * (x - mean)).sum();
            (squares / (n as f64 - 1.0)).sqrt() < most * (mean.abs() + 1e-3)
        };
        if self.old {
            return (0..k).rev().find(flat);
        }
        let given = |own: &(String, String)| own.1 == "_cons" && !own.0.starts_with('/');
        let given = self.names.iter().rposition(given);
        given.or_else(|| (0..self.names.len()).find(flat))
    }
}

/// The value of an expression without variables, which are r(111).
fn read_value(session: &StataSession, text: &str) -> Result<f64, SessionError> {
    let (mut parsed, mut unknown) = (parse_expr(text)?, false);
    replace(&mut parsed, &mut |name| {
        unknown |= session.scalar(name).is_none() && !name.starts_with('_');
        None
    });
    if unknown {
        return Err(error(111, format!("{text} not found")));
    }
    let value = eval_expr(&parsed, session, Some(0))?.as_num()?;
    Ok(value.finite().unwrap_or(f64::NAN))
}

/// The columns of the function, some of them for time series, with their variables, and the lists of
/// the combinations.
#[allow(clippy::type_complexity)]
fn read_names(
    session: &mut StataSession,
    command: &Command,
) -> Result<(Vec<(String, String)>, Vec<Option<ParsedTermList>>), SessionError> {
    let text = |piece: &Piece| match piece {
        Piece::Text(text) => text.clone(),
        _ => " 1 ".to_string(),
    };
    let text: String = command.function.pieces.iter().map(text).collect();
    let (mut parsed, mut names, mut out) = (parse_expr(&text)?, Vec::new(), Vec::new());
    replace(&mut parsed, &mut |name| {
        names.push(name.to_string());
        None
    });
    for name in names {
        let base = name.rsplit_once('.').map_or(&*name, |(_, base)| base);
        match resolve_varlist(session.dataset(), base, false) {
            Ok(found) if base == name => out.push((found[0].clone(), found[0].clone())),
            Ok(found) => {
                materialize_ts_columns(session, std::slice::from_ref(&name))?;
                out.push((name, found[0].clone()));
            }
            Err(_) if session.scalar(&name).is_some() || name.starts_with('_') => {}
            Err(_) => {
                let rc = if command.old { 480 } else { 111 };
                return Err(error(rc, format!("{name} not found")));
            }
        }
    }
    let mut lists = Vec::new();
    for group in &command.function.groups {
        let list = group.list.as_ref().map(|list| read_list(session, list));
        let list: Option<ParsedTermList> = list.transpose()?;
        for name in list.iter().flat_map(ParsedTermList::referenced_variables) {
            let base = name.rsplit('.').next().unwrap_or_default().to_string();
            out.push((name, base));
        }
        lists.push(list);
    }
    Ok((out, lists))
}

/// The model over its sample, and the starting values.
fn prepare(
    session: &mut StataSession,
    command: &Command,
    variance: &Variance,
    weight: Option<WeightSpec>,
    qualifiers: &str,
) -> Result<(Model, Vec<f64>), SessionError> {
    let (old, options) = (command.old, &command.options);
    let (left, if_expr, in_range) = extract_if_in(qualifiers)?;
    if !left.trim().is_empty() {
        return Err(error(101, format!("{left} not allowed")));
    }
    let depvar = resolve_varlist(session.dataset(), &command.depvar, false)?.remove(0);
    let column = session.dataset().variable(&depvar);
    if column.is_some_and(|column| !column.storage_type().is_numeric()) {
        return Err(error(7, format!("{depvar} is a string variable")));
    }

    // Black-box: the old command keeps a row with a missing value in the expression, and stops.
    let mut rhs = Vec::new();
    if options.variables.contains(['.', '#']) {
        return Err(error(101, "factor variables not allowed"));
    }
    if !options.variables.trim().is_empty() {
        rhs = resolve_varlist(session.dataset(), &options.variables, false)?;
    }
    let mut required = rhs.clone();
    let (columns, lists) = read_names(session, command)?;
    let mut covariates = Vec::new();
    if !old {
        for (column, base) in columns {
            // Black-box: `L.x` needs a value of `x` in the row, too.
            required.extend([column, base.clone()]);
            covariates.push(base);
        }
        rhs.extend(covariates.clone());
        for names in [&mut covariates, &mut rhs] {
            names.sort();
            names.dedup();
        }
    }
    required.push(depvar.clone());
    let any = match variance {
        Variance::Cluster(name) => resolve_varlist(session.dataset(), name, false)?,
        _ => Vec::new(),
    };
    let spec = SampleRoleSpec {
        if_expr,
        in_range,
        required_numeric_vars: required,
        required_any_type_vars: any.clone(),
        weight: weight.clone(),
    };
    let sample = build_estimation_sample(session, &spec)?;
    let rows: Vec<usize> = (0..sample.n_kept()).collect();
    if rows.is_empty() {
        return Err(error(if old { 2001 } else { 2000 }, "no observations"));
    }

    let raw = sample.weights().map(<[f64]>::to_vec);
    let raw = raw.unwrap_or_else(|| vec![1.0; rows.len()]);
    let kind = weight.as_ref().map(|weight| weight.kind);
    let counts = matches!(kind, Some(WeightKind::Frequency | WeightKind::Importance));
    let total: f64 = raw.iter().sum();
    let count = rows.len() as f64;
    let n = if counts { total.round() } else { count };
    let scale = if counts { 1.0 } else { count / total };
    let w: Vec<f64> = raw.iter().map(|w| w * scale).collect();
    let groups = &command.function.groups;
    let mut layout = Layout::new(session, groups, &lists, &sample, &w, true)?;
    layout.add_columns(session, sample.kept_rows())?;
    let f = layout.expression(session, &command.function.pieces)?;
    let own = SampleRows::new(Arc::new(sample.kept_rows().to_vec()));
    let y = values_at(session, &Expr::Ident(depvar), &[], &own)?;
    let mut start = vec![0.0; layout.design.columns.len()];
    if rows.len() < start.len().max(2) {
        // Black-box: a single row is not enough for one parameter, either.
        let rc = if rows.len() < start.len() { 2001 } else { 498 };
        return Err(error(rc, "insufficient observations"));
    }
    // Black-box: here the variances of Stata are 0, or have no meaning.
    if kind == Some(WeightKind::Importance) && total <= start.len() as f64 + 1.0 {
        return Err(refused("with iweights whose sum is below the parameters"));
    }
    for (group, range) in groups.iter().zip(&layout.groups) {
        if group.list.is_none() && !old {
            let (equation, name) = group.name.split_once(':').unwrap_or(("", &group.name));
            layout.design.columns[range.start].stripe = (format!("/{equation}"), name.to_string());
        }
        if let Some(text) = &group.start {
            // Black-box: the new command takes a number or a scalar only.
            if !old && typed_number(text).is_none() && session.scalar(text).is_none() {
                let rc = [198, 498][usize::from(is_valid_stata_varname(text))];
                return Err(error(rc, format!("{{{}={text}}} invalid", group.name)));
            }
            start[range.start] = read_value(session, text)?;
        }
    }
    let mut names = layout.design.stripes();
    if old {
        // `a:_cons` is its parameter `a`.
        for own in &mut names {
            own.1 = std::mem::take(&mut own.0);
        }
    }
    if let Some(raw) = &options.initial {
        read_initial(session, raw, &names, old, &mut start)?;
    }
    let group = |name: &String| cluster_groups(session, name, &sample, &rows);
    let clusters = any.first().map(group).transpose()?;
    let times = match variance {
        Variance::Hac(_, _, lags) => Some(rows_in_time(session, &sample, *lags)?),
        _ => None,
    };
    let model = Model {
        old,
        y,
        f,
        n,
        w,
        raw,
        weight,
        free: layout.design.active_col_indices(),
        layout,
        names,
        clusters,
        times,
        rhs: rhs.join(" "),
        covariates: covariates.join(" "),
        sample,
        rows: own,
    };
    Ok((model, start))
}

/// Black-box: the lags of HAC are rows of the data in the order of `tsset`, also across panels and
/// gaps in time. Each needs two pairs of rows.
fn rows_in_time(
    session: &StataSession,
    sample: &SampleIndexMap,
    lags: Option<usize>,
) -> Result<(Vec<f64>, usize), SessionError> {
    let rows = session.dataset().n_obs();
    let all = SampleIndexMap::from_kept_rows(rows, (0..rows).collect());
    let (panels, times, _) = ts_layout_for(session, &all)?;
    let mut order: Vec<_> = (0..rows)
        .map(|row| (panels[row], times[row], row))
        .collect();
    order.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut places = vec![0; rows];
    for (i, own) in order.iter().enumerate() {
        places[own.2] = i;
    }
    let mut kept = vec![false; rows];
    let mut own = Vec::new();
    for &row in sample.kept_rows() {
        kept[places[row]] = true;
        own.push(times[row]);
    }
    own.sort_by(f64::total_cmp);
    if own.windows(2).any(|own| own[0] == own[1]) {
        return Err(error(451, "repeated time values in sample"));
    }
    let lags = hac_lags(lags, own.len()).min(own.len().saturating_sub(2));
    for lag in 1..=lags {
        let both = |at: &usize| kept[*at] && kept[*at - lag];
        let pairs = (lag..rows).filter(both).take(2).count();
        if pairs < 2 {
            return Err(error(2000 + pairs as i32, "insufficient observations"));
        }
    }
    let rows = sample.kept_rows().iter();
    Ok((rows.map(|&row| places[row] as f64).collect(), lags))
}

/// The starting values of `initial()`: names with values, or a matrix.
fn read_initial(
    session: &StataSession,
    raw: &str,
    names: &Names,
    old: bool,
    b: &mut [f64],
) -> Result<(), SessionError> {
    let wrong = || error(480, format!("initial({raw}) invalid"));
    // Without an equation a name stands for the first parameter that has it, and `/b` for `{b}`, or
    // else for the only `{eq:b}`.
    let mut set = |typed: &str, value: f64| {
        let (equation, name) = match typed.trim_start_matches(':').strip_prefix('/') {
            Some(name) if !name.contains(':') => ("/", name),
            _ => typed.split_once(':').unwrap_or(("", typed)),
        };
        let same = |own: &(String, String)| ["", &own.0].contains(&equation) && own.1 == name;
        let other = |at: &usize| names[*at].0.starts_with('/') && names[*at].1 == name;
        let mut others = (0..names.len()).filter(|at| equation == "/" && other(at));
        let at = names.iter().position(same);
        let at = at.or_else(|| others.next().filter(|_| others.next().is_none()))?;
        b[at] = value;
        Some(())
    };
    let words: Vec<&str> = raw.split_whitespace().collect();
    if let [name] = words[..] {
        let row = session.matrix(name).filter(|own| own.rows == 1);
        let row = row.filter(|own| !old || own.cols == names.len());
        let row = row.ok_or_else(wrong)?;
        for (i, (cell, (equation, name))) in row.values.iter().zip(&row.col_stripes).enumerate() {
            // Black-box: the old command goes by the position, the new one by the name.
            // `matrix colnames` leaves the equation of before with a name such as `/a`.
            let own = match equation.as_str() {
                _ if old => names[i].1.clone(),
                equation if equation == "_" || name.starts_with('/') => name.clone(),
                equation => format!("{equation}:{name}"),
            };
            set(&own, matrix_cell_f64(cell));
        }
        return Ok(());
    }
    if raw.contains(',') || words.len() % 2 == 1 {
        return Err(wrong());
    }
    for pair in words.chunks(2) {
        set(pair[0], 0.0).ok_or_else(wrong)?;
        set(pair[0], read_value(session, pair[1])?);
    }
    Ok(())
}

/// The estimates, with the residuals there and the derivatives that the variance comes from.
struct Fit {
    b: Vec<f64>,
    x: Vec<f64>,
    u: Vec<f64>,
    steps: usize,
    converged: bool,
}

/// The sum of squares, with Gauss-Newton derivatives.
struct Criterion<'a> {
    session: &'a StataSession,
    model: &'a Model,
    all: Vec<f64>,
    delta: f64,
}

impl OptEvaluator<SessionError> for Criterion<'_> {
    fn dim(&self) -> usize {
        self.model.free.len()
    }

    fn eval(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, SessionError> {
        let model = self.model;
        for (&at, value) in model.free.iter().zip(b) {
            self.all[at] = *value;
        }
        let u = model.residuals(self.session, &self.all)?;
        let mut out = EvalOutput {
            value: Some(model.squares(&u)).filter(|value| value.is_finite()),
            grad: None,
            hess: None,
            scores: None,
            opg: None,
        };
        if out.value.is_some() && todo > 0 {
            let (n, k) = (u.len(), b.len());
            let x = model.slopes(self.session, &self.all, self.delta)?;
            if x.iter().any(|x| !x.is_finite()) {
                return Err(error(430, "could not calculate numerical derivatives"));
            }
            let times = |cells: Vec<f64>, by: f64| cells.into_iter().map(|v| by * v).collect();
            out.grad = Some(times(cross(&x, &u, &model.w, n, k, 1), -2.0));
            out.hess = Some(times(cross(&x, &x, &model.w, n, k, k), 2.0));
        }
        Ok(out)
    }

    fn has_grad(&self) -> bool {
        true
    }

    fn has_hess(&self) -> bool {
        true
    }
}

/// Black-box: the new command is Mata's `optimize()` with a quadratic form.
fn fit_new(
    session: &StataSession,
    options: &Options,
    model: &Model,
    start: Vec<f64>,
) -> Result<Fit, SessionError> {
    let from: Vec<f64> = model.free.iter().map(|&at| start[at]).collect();
    let mut criterion = Criterion {
        session,
        model,
        all: start,
        delta: options.delta,
    };
    let found = optimize_derivative(&mut criterion, &from, &options.config)?;
    if found.error_code != 0 {
        return Err(error(found.return_code, found.error_text));
    }
    criterion.eval(&found.params, 0)?;
    let b = criterion.all;
    Ok(Fit {
        x: model.slopes(session, &b, options.delta)?,
        u: model.residuals(session, &b)?,
        b,
        steps: found.iterations,
        converged: found.converged,
    })
}

/// Black-box: the old command adds the regression of the residuals on the derivatives, halved until
/// the sum of squares does not rise, and stops when no parameter moves by more than `eps()` of itself.
fn fit_old(
    session: &StataSession,
    options: &Options,
    model: &Model,
    start: Vec<f64>,
) -> Result<Fit, SessionError> {
    let mut fit = Fit {
        u: model.residuals(session, &start)?,
        b: start,
        x: Vec::new(),
        steps: 0,
        converged: false,
    };
    let mut rss = model.squares(&fit.u);
    if !rss.is_finite() {
        return Err(error(480, "missing values at the starting values"));
    }
    let eps = options.config.ptol;
    while !fit.converged && fit.steps < options.config.max_iter {
        fit.x = model.slopes(session, &fit.b, options.delta)?;
        let (d, ..) = model.regress(&fit.x, &fit.u);
        if fit.x.iter().chain(&d).any(|x| !x.is_finite()) {
            return Err(error(481, "cannot calculate derivatives"));
        }
        let mut share = 1.0;
        let (b, u, new) = loop {
            let mut b = fit.b.clone();
            for (&at, d) in model.free.iter().zip(&d) {
                b[at] += share * d;
            }
            let u = model.residuals(session, &b)?;
            let new = model.squares(&u);
            if new <= rss {
                break (b, u, new);
            }
            share /= 2.0;
        };
        let small = |(&at, d): (&usize, &f64)| share * d.abs() <= eps * (fit.b[at].abs() + 1e-3);
        fit.converged = model.free.iter().zip(&d).all(small);
        (fit.b, fit.u, rss) = (b, u, new);
        fit.steps += 1;
    }
    Ok(fit)
}

const ZERO: StataScalar = StataScalar::Float(0.0);

/// Execute `nl`.
pub(crate) fn exec_nl(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| {
            let command = Command::read(session, rest, session.version_num() < 19.0)?;
            if command.function.groups.is_empty() {
                let last = session.active_estimation().filter(|est| est.cmd == "nl");
                if command.options.model && last.is_some() {
                    return Err(error(198, "invalid syntax"));
                }
                let is_zero = |name| last.and_then(|est| est.scalars.get(name)) == Some(&ZERO);
                let done = !is_zero("converged") || is_zero("ic");
                let (level, display) = (command.options.level, DisplayOptions::default());
                try_replay_cmd(session, "nl", "", level, display)?;
                return finish(done);
            }
            estimate(session, &command, rest.trim())
        })
    })
}

/// Fit the model, and leave the results.
#[allow(clippy::too_many_lines)]
fn estimate(session: &mut StataSession, command: &Command, line: &str) -> Result<(), SessionError> {
    let (old, options, function) = (command.old, &command.options, &command.function);
    let (qualifiers, weight) =
        extract_weight_clause_with_default(&command.qualifiers, WeightKind::Analytic)?;
    let kind = weight.as_ref().map(|weight| weight.kind);
    let (variance, vce, vcetype) = options.variance(old, kind)?;
    let (model, start) = prepare(session, command, &variance, weight, &qualifiers)?;
    if options.noconstant && options.hasconstant.is_some() {
        let rc = if old { 198 } else { 184 };
        return Err(error(rc, "noconstant and hasconstant()"));
    }
    if model.y.iter().all(|y| *y == model.y[0]) {
        return Err(error(498, format!("{} does not vary", command.depvar)));
    }
    let find = |name: &String| {
        let mut own = (0..model.names.len()).filter(|&at| model.names[at].1 == *name);
        own.next().filter(|_| own.next().is_none())
    };
    let given = options.hasconstant.as_ref().map(find);
    if given == Some(None) {
        return Err(error(498, "parameter of hasconstant() not found"));
    }
    let fit = if old { fit_old } else { fit_new };
    let fit = fit(session, options, &model, start.clone())?;

    let (v, v_model, regressed) = model.variance(&variance, &fit.x, &fit.u);
    let rank = sym_invsym_pivoted(&v, model.free.len()).1 as f64;
    let found = model.constant(&fit.x, options.config.ptol);
    let constant = given.flatten().or(found.filter(|_| !options.noconstant));
    let has = f64::from(u8::from(constant.is_some()));

    // The sums of squares and the degrees of freedom.
    let (n, rows) = (model.n, model.y.len() as f64);
    let rss = model.squares(&fit.u);
    if rss == 0.0 && (matches!(variance, Variance::Hac(..)) || !old && variance != Variance::Gnr) {
        let rc = [504, 1400][usize::from(matches!(variance, Variance::Hac(..)))];
        return Err(error(rc, "no residuals for this variance"));
    }
    // Black-box: without a constant these weights do not sum to the observations.
    let typed = constant.is_none() && (old || kind == Some(WeightKind::Analytic));
    let w = if typed { &model.raw } else { &model.w };
    let both = || model.y.iter().zip(w);
    let mean = both().map(|(y, w)| w * y).sum::<f64>() / w.iter().sum::<f64>() * has;
    let mut tss: f64 = both().map(|(y, w)| w * (y - mean) * (y - mean)).sum();
    if constant.is_some() && kind == Some(WeightKind::Importance) {
        // Black-box: the variance of `summarize` times the rounded number of observations.
        tss *= (n - 1.0) / (model.raw.iter().sum::<f64>() - 1.0);
    }
    // Black-box: the new command has no negative one.
    let mss = [f64::NAN, tss - rss][usize::from(old || tss >= rss)];
    // Black-box: the plain variance of the old command has the rank of the regression, not of V.
    let terms = [rank, regressed as f64][usize::from(old && variance == Variance::Gnr)];
    let (mut df_m, mut left) = (terms - has, n - terms);
    if matches!(variance, Variance::Hac(..)) && !old {
        (df_m, left) = (terms, left - has);
    }
    let clusters = model.clusters.as_ref().map(|(_, groups)| *groups as f64);
    let df_r = clusters.map_or(left, |groups| groups - 1.0);
    let df_t = clusters.unwrap_or(n - has);
    let r2 = mss / tss;
    let r2_a = 1.0 - (1.0 - r2) * df_t / df_r;
    let ll = -n / 2.0 * (1.0 + (2.0 * std::f64::consts::PI * rss / n).ln());
    let total: f64 = model.raw.iter().sum();
    let logs: f64 = model.raw.iter().map(|w| (w * rows / total).ln()).sum();
    let singles = function.groups.len() - function.combinations.len();
    let place = constant.map_or(0.0, |at| at as f64 + 1.0);
    let converged = f64::from(u8::from(fit.converged));
    let new = [
        ("cons_j", place),
        ("epsilon", options.delta),
        ("k_eq", function.groups.len() as f64),
        ("k_expr", function.combinations.len() as f64),
        ("sum_w", total),
        ("version", 19.0),
    ];
    let both = [
        ("N", n),
        ("k", fit.b.len() as f64),
        ("k_aux", singles as f64),
        ("k_eq_model", 0.0),
        ("cj", place),
        ("converge", converged),
        ("converged", converged),
        ("delta", options.delta),
        ("dev", -2.0 * ll - n / rows * logs),
        ("df_m", df_m),
        ("df_r", df_r),
        ("df_t", df_t),
        ("gm_2", 1.0),
        ("ic", fit.steps as f64),
        ("ll", ll),
        ("log_t", 0.0),
        ("mms", mss / df_m),
        ("msr", rss / left),
        ("mss", mss),
        ("r2", r2),
        ("r2_a", if old || r2_a >= 0.0 { r2_a } else { f64::NAN }),
        ("rank", rank),
        ("rmse", (rss / left).sqrt()),
        ("rss", rss),
        ("tss", tss),
    ];
    let mut scalars = BTreeMap::new();
    let new = new.into_iter().filter(|_| !old);
    let groups = clusters.map(|groups| ("N_clust", groups));
    for (name, value) in both.into_iter().chain(new).chain(groups) {
        put(&mut scalars, name, value);
    }

    let mut macros = BTreeMap::new();
    let depvar = resolve_varlist(session.dataset(), &command.depvar, false)?.remove(0);
    let names = function.combinations.iter().map(|own| own.0.as_str());
    let expressions = names.collect::<Vec<_>>().join(" ");
    let params: Vec<&str> = model.names.iter().map(|own| own.1.as_str()).collect();
    let rhs = &model.rhs;
    let (mut cluster, mut kernel, mut lags) = <(String, &str, String)>::default();
    if let Variance::Hac(name, _, typed) = &variance {
        (kernel, lags) = (name, hac_lags(*typed, model.y.len()).to_string());
    } else if let Variance::Cluster(name) = &variance {
        cluster = resolve_varlist(session.dataset(), name, false)?.remove(0);
    }
    let by = |a, b| if old { a } else { b };
    let timevar = session.dataset().ts_var().unwrap_or_default().to_string();
    let covariates = by(rhs.as_str(), &model.covariates);
    let covariates = if rhs.is_empty() { "_NONE" } else { covariates };
    put_macros(
        &mut macros,
        &[
            ("cmd", "nl"),
            ("cmdline", &format!("nl {line}")),
            ("depvar", &depvar),
            ("title", &options.title),
            ("rhs", rhs),
            ("covariates", covariates),
            ("varlist", by("", rhs)),
            ("sexp", &function.shown),
            ("type", by("1", "sexpress")),
            ("params", &params.join(" ")),
            ("expressions", &expressions),
            ("vce", vce),
            ("vcetype", vcetype),
            ("clustvar", &cluster),
            ("hac_kernel", kernel),
            ("hac_lag", &lags),
            ("timevar", by("", &timevar)),
            ("predict", "nl_p"),
            ("properties", "b V"),
            ("marginsok", "default Yhat"),
            ("marginsnotok", "SCores Residuals"),
            ("marginsprop", by("noeb minus", "noeb minus allcons")),
            ("margins_prolog", by("", "nl_margins_prolog")),
            ("margins_epilog", by("", "nl_margins_epilog")),
        ],
    );
    for (name, text) in &function.combinations {
        macros.insert(format!("expr_{name}"), text.clone());
    }
    macros.retain(|_, text| !text.is_empty());
    put_weight_macros(&mut macros, model.weight.as_ref());

    let whole = |v: &[f64]| embed(&vec![0.0; model.free.len()], v, &model.free, fit.b.len()).1;
    let row = vec![(String::new(), by("r1", &depvar).to_string())];
    let init = matrix(&row, &model.names, start);
    let mut matrices = BTreeMap::from([("init".to_string(), init.clone())]);
    if !old {
        matrices.insert("from".to_string(), init);
    }
    let stripes = model.layout.design.stripes();
    // Black-box: the old command has the variance of the model with `robust` and `cluster` only.
    let sandwich = matches!(variance, Variance::Robust | Variance::Cluster(_));
    if sandwich || !old && variance != Variance::Gnr {
        let by = Some(left / rss).filter(|by| by.is_finite() && !old);
        let by = by.unwrap_or(1.0);
        let cells: Vec<f64> = v_model.iter().map(|cell| cell * by).collect();
        let model = matrix(&stripes, &stripes, whole(&cells));
        matrices.insert("V_modelbased".to_string(), model);
    }
    let result = EstimationResult {
        cmd: "nl".to_string(),
        depvar,
        title: "Nonlinear regression".to_string(),
        v: whole(&v),
        stripes,
        b: fit.b,
        scalars,
        macros,
        extra_matrices: matrices,
        esample: model.sample.kept_mask(),
        design: model.layout.design.clone(),
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Unsupported,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_owned_with_display(session, options.level, DisplayOptions::default())?;
    finish(fit.converged || options.config.max_iter == 0)
}

/// Black-box: the results are there, also when replaying, but the command stops.
fn finish(done: bool) -> Result<(), SessionError> {
    done.then_some(())
        .ok_or_else(|| error(430, "not converged"))
}

/// Execute `predict newvar [if] [in] [, yhat residuals]`.
pub(crate) fn predict_nl(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let line = est.macros.get("cmdline").map_or("", String::as_str);
    let old = est.macros.get("type").is_some_and(|text| text == "1");
    let command = Command::read(session, line.strip_prefix("nl ").unwrap_or(line), old)?;
    // A list such as `x*` may have other variables now.
    if est.macros.get("sexp") != Some(&command.function.shown) {
        return Err(refused("before predict after a change of the variables"));
    }
    let (main, raw) = split_options(rest);
    let tokens = split_option_tokens(raw);
    let names: Vec<&str> = tokens.iter().map(|token| token.name.as_str()).collect();
    let residuals = match names[..] {
        [] => false,
        [name] if abbrev(name, "yhat", 1) => false,
        [name] if abbrev(name, "residuals", 1) => true,
        ["scores" | "parameters" | "pr" | "e" | "ystar"] => return Err(refused("before predict")),
        _ => return Err(error(198, format!("option {raw} not allowed"))),
    };
    let (head, mask) = predict_head_and_mask(session, main)?;
    let vars = parse_predict_targets(session, &head, 1, session.default_numeric_type())?.vars;
    let [(name, storage)] = &vars[..] else {
        return Err(error(103, "too many variables specified"));
    };
    let layout = Layout::of(est.design.clone(), &command.function.groups);
    let kept = (0..mask.len()).filter(|&row| mask[row]).collect();
    let rows = SampleRows::new(Arc::new(kept));
    let values = with_ts_columns(session, false, |session| {
        let (columns, _) = read_names(session, &command)?;
        layout.add_columns(session, rows.rows())?;
        let f = layout.expression(session, &command.function.pieces)?;
        let mut values = values_at(session, &f, &est.b, &rows)?;
        let mut names: Vec<String> = columns.into_iter().map(|own| own.0).collect();
        names.retain(|_| !old);
        if residuals || !old {
            names.extend(resolve_varlist(session.dataset(), &est.depvar, false)?);
        }
        let mut y = Vec::new();
        for name in names {
            // Black-box: the new command has no fit where a variable is missing, y, too.
            y = values_at(session, &Expr::Ident(name), &[], &rows)?;
            values.iter_mut().zip(&y).for_each(|(f, y)| *f += 0.0 * y);
        }
        if residuals {
            values.iter_mut().zip(y).for_each(|(f, y)| *f = y - *f);
        }
        Ok(values)
    })?;
    let mut out = vec![None; mask.len()];
    for (&row, value) in rows.rows().iter().zip(values) {
        out[row] = Some(value).filter(|value| value.is_finite());
    }
    let label = ["Fitted values", "Residuals"][usize::from(residuals)];
    add_prediction_variable(session, name, *storage, &out, label).map(|_| ())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use crate::runtime::execute_source;
    use crate::session::StataSession;

    thread_local! {
        /// The derivatives are found one parameter after the other, not in blocks of rows.
        pub(super) static ONE_BY_ONE: Cell<bool> = const { Cell::new(false) };
        /// They were found in blocks of rows.
        pub(super) static IN_BLOCKS: Cell<bool> = const { Cell::new(false) };
    }

    #[test]
    fn blocks_of_rows_give_the_derivatives_of_one_parameter_after_the_other() {
        let data = "set seed 3\nset obs 20001\ngenerate x = rnormal()\ngenerate z = runiform()\n\
            generate g = mod(_n, 3)\ngenerate y = 1 + x / 2 + exp(z / 4) + rnormal()\n\
            replace x = . in 9000/9002\nreplace y = . in 1";
        for model in [
            "nl (y = {a=1} + {b=.1} * x + {c=.5} * exp({e=.3} * z)) if !missing(x, y)",
            "nl (y = exp({xb: x z}) + {c=1}) if g < 2 & !missing(x, y) [aweight = z], vce(robust)",
            "nl (y = {a} + {b=1} * ln(x)) if x > 0 & !missing(x, y), vce(cluster g)",
            "nl (y = {a} + {b=1} * L.x + {c} * z) if !missing(y, L.x)",
        ] {
            for old in ["", "version 18: "] {
                let fit = |threads: usize, one_by_one: bool| {
                    ONE_BY_ONE.set(one_by_one);
                    IN_BLOCKS.set(false);
                    let mut session = StataSession::new(".");
                    session.set_processors(threads).unwrap();
                    let source = format!(
                        "{data}\ngenerate t = _n\ntsset t\n{old}{model}\npredict double f\n\
                            matrix list e(b), format(%21x)\nmatrix list e(V), format(%21x)\n\
                            display %21x e(rss) %21x f[50] e(ic)"
                    );
                    execute_source(&mut session, "test.do", &source, None).unwrap();
                    assert_ne!(IN_BLOCKS.get(), one_by_one, "{old}{model}");
                    session.output().to_string()
                };
                let expected = fit(1, true);
                assert_eq!(fit(1, false), expected, "{old}{model}");
                assert_eq!(fit(4, false), expected, "{old}{model}");
            }
        }
    }
}
