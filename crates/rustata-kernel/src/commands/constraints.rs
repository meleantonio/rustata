//! Linear constraints: `constraint define|drop|dir|list|get|free`, `` `: constraint #' ``, and
//! `makecns`, which turns defined constraints into the `e(Cns)` matrix of the active estimation
//! results.
//!
//! Every observable (numbering rules, `r()` contents, constraint normal form, auto-constraint
//! rows for omitted / base coefficients, which malformed constraints are dropped from
//! `r(clist)`) was established by black-box differential execution against StataNow/SE 19.5
//! (`crates/rustata-stata-test/tests/mata_lang_parity/ado_spine_parity.rs`).

use crate::commands::{abbreviated_variable_index, parse_options, split_options};
use crate::dataset::StataNum;
use crate::runtime::ado_loader::ordered_ts_ops;
use crate::session::{MatrixCell, SessionError, StataMatrix, StataScalar, StataSession};

/// Highest constraint number `constraint define` accepts.
const MAX_CONSTRAINT: u32 = 2000;
/// `constraint free` searches downwards from here.
const MAX_FREE: u32 = 1999;

/// Whether `cmd_lower` is a constraint command implemented by [`exec`].
#[must_use]
pub(crate) fn handles(cmd_lower: &str) -> bool {
    is_constraint_word(cmd_lower) || cmd_lower == "makecns"
}

fn is_constraint_word(word: &str) -> bool {
    word.len() >= 4 && "constraint".starts_with(word)
}

/// Run `constraint ...` or `makecns ...`.
pub(crate) fn exec(
    session: &mut StataSession,
    cmd_lower: &str,
    rest: &str,
) -> Result<(), SessionError> {
    if cmd_lower == "makecns" {
        exec_makecns(session, rest)
    } else {
        exec_constraint(session, rest)
    }
}

fn opt_err(msg: impl Into<String>) -> SessionError {
    SessionError::runtime(198, msg)
}

fn constraints(session: &StataSession) -> &[(u32, String)] {
    session.spine_settings().constraints
}

fn constraint_text(session: &StataSession, n: u32) -> Option<&str> {
    constraints(session)
        .iter()
        .find(|(k, _)| *k == n)
        .map(|(_, t)| t.as_str())
}

/// Parse a constraint number (`1..=2000`).
fn parse_number(word: &str) -> Result<u32, SessionError> {
    word.parse::<u32>()
        .ok()
        .filter(|n| (1..=MAX_CONSTRAINT).contains(n))
        .ok_or_else(|| opt_err(format!("{word} invalid constraint number")))
}

/// Expand a constraint numlist (`1 3`, `1-3`, `1/2`) to numbers, in the order given.
fn parse_clist(text: &str) -> Result<Vec<u32>, SessionError> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    // `1-3` is a range in a constraint list.
    let text = regex::Regex::new(r"(\d+)\s*-\s*(\d+)")
        .expect("valid regex")
        .replace_all(text, "$1/$2");
    crate::runtime::ado_loader::expand_numlist(&text)?
        .into_iter()
        .map(|v| {
            if v.fract() == 0.0 && v >= 1.0 && v <= f64::from(MAX_CONSTRAINT) {
                Ok(v as u32)
            } else {
                Err(opt_err(format!("{v} invalid constraint number")))
            }
        })
        .collect()
}

fn exec_constraint(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let rest = rest.trim();
    let end = rest
        .find(|c: char| c.is_whitespace() || c == ',')
        .unwrap_or(rest.len());
    let (sub, args) = (&rest[..end], rest[end..].trim());
    let lower = sub.to_ascii_lowercase();
    match lower.as_str() {
        "def" | "defi" | "defin" | "define" => {
            let end = args.find(char::is_whitespace).unwrap_or(args.len());
            define(session, &args[..end], &args[end..])
        }
        "drop" => {
            if args == "_all" {
                session.ado_spine_mut().constraints.clear();
                return Ok(());
            }
            for n in parse_clist(args)? {
                session.ado_spine_mut().constraints.retain(|(k, _)| *k != n);
            }
            Ok(())
        }
        "dir" | "l" | "li" | "lis" | "list" => {
            let wanted = if args.is_empty() || args == "_all" {
                None
            } else {
                Some(parse_clist(args)?)
            };
            let mut list: Vec<(u32, String)> = constraints(session).to_vec();
            list.sort_by_key(|(k, _)| *k);
            for (k, text) in list {
                if wanted.as_ref().is_none_or(|w| w.contains(&k)) {
                    session.write_output_line(&format!("{k:>6}:  {text}"));
                }
            }
            Ok(())
        }
        "get" => {
            let n = parse_number(args)?;
            let text = constraint_text(session, n).map(str::to_string);
            let r = session.r_returns_mut();
            r.clear();
            r.set_scalar(
                "defined",
                StataScalar::from_f64(if text.is_some() { 1.0 } else { 0.0 }),
            );
            if let Some(text) = text {
                r.set_macro("contents", text);
            }
            Ok(())
        }
        "free" => {
            let used: Vec<u32> = constraints(session).iter().map(|(k, _)| *k).collect();
            let free = (1..=MAX_FREE).rev().find(|n| !used.contains(n));
            let Some(free) = free else {
                return Err(SessionError::runtime(412, "no free constraints"));
            };
            let r = session.r_returns_mut();
            r.clear();
            r.set_macro("free", free.to_string());
            Ok(())
        }
        _ => define(session, sub, args),
    }
}

/// `constraint [define] # text`: (re)define constraint `#` (most recently defined listed
/// first by `` `: constraint dir' ``).
fn define(session: &mut StataSession, number: &str, text: &str) -> Result<(), SessionError> {
    let n = parse_number(number.trim())?;
    let text = text.trim();
    if text.is_empty() {
        return Ok(());
    }
    let store = &mut session.ado_spine_mut().constraints;
    store.retain(|(k, _)| *k != n);
    store.push((n, text.to_string()));
    Ok(())
}

/// `` `: constraint #' `` (the text, empty when undefined) and `` `: constraint dir' `` (the
/// defined numbers, most recently defined first).
pub(crate) fn ext_constraint(session: &StataSession, rest: &str) -> Result<String, SessionError> {
    let arg = rest.trim();
    if arg == "dir" {
        return Ok(constraints(session)
            .iter()
            .rev()
            .map(|(k, _)| k.to_string())
            .collect::<Vec<_>>()
            .join(" "));
    }
    let n = parse_number(arg)?;
    Ok(constraint_text(session, n).unwrap_or_default().to_string())
}

// =============================================================================================
// makecns
// =============================================================================================

/// One part of a coefficient name: `2oL.g` of `2oL.g#c.x`.
#[derive(Clone)]
struct Part {
    level: Option<u32>,
    /// The time-series operators in Stata's order.
    series: String,
    variable: String,
    is_omitted: bool,
    is_base: bool,
}

impl Part {
    /// Black-box Stata 19.5 (some 30,000 spellings): operators stand in any order and case, with or
    /// without points. A number after a point is a level, so `L.2.g` is `2L.g` and not `L2.g`. `None`
    /// is what names no single coefficient, such as `ib2.g`, `i.2.g`, `c2.g` and `b.x`.
    fn read(text: &str) -> Option<Self> {
        let (ops, variable) = text.rsplit_once('.').unwrap_or(("", text));
        if !ops.is_ascii() || text.starts_with('.') {
            return None;
        }
        let (mut level, mut series, mut is_continuous) = (None, String::new(), false);
        let (mut is_omitted, mut is_base, mut is_last_level) = (false, false, false);
        // Behind a point the last operator can be an `i`: `2.i.g` and `2.bni.g` are `2.g`
        let ops = ops.to_ascii_lowercase();
        let factor = ops.strip_suffix('i').filter(|ops| ops.contains('.'));
        for ops in factor.unwrap_or(&ops).split('.') {
            let digits = |text: &str| text.bytes().take_while(u8::is_ascii_digit).count();
            let mut rest = ops;
            while !rest.is_empty() {
                // `i2` is a level anywhere, `2` only behind a point
                let behind = rest.strip_prefix('i').unwrap_or(rest);
                let is_level = behind.len() < rest.len() || rest.len() == ops.len();
                let (number, after) = behind.split_at(digits(behind));
                if !number.is_empty() {
                    let number = number.parse::<u32>().ok()?;
                    let is_other = level.is_some_and(|level| level != number);
                    if !is_level || is_last_level || is_other {
                        return None;
                    }
                    (level, rest) = (Some(number), after);
                    continue;
                }
                let (op, after) = rest.split_at(1 + digits(&rest[1..]));
                rest = after;
                match op {
                    "b" if after.starts_with('n') => {
                        (is_base, rest) = (false, &after[1..]);
                        is_last_level = level.is_some();
                    }
                    "b" => is_base = true,
                    "o" => is_omitted = true,
                    "c" => is_continuous = true,
                    _ => series.push_str(op),
                }
            }
        }
        let is_level = level.is_some();
        let needs_level = is_base || factor.is_some();
        let is_wrong = is_continuous && is_level || needs_level && !is_level;
        if is_wrong || is_base && is_omitted || variable.is_empty() {
            return None;
        }
        Some(Self {
            level,
            series: ordered_ts_ops(&series)?,
            variable: variable.to_string(),
            is_omitted,
            is_base,
        })
    }

    fn of_term(term: &str) -> Option<Vec<Self>> {
        term.split('#').map(Self::read).collect()
    }

    /// Whether a term is zero: that takes a flag on every part.
    fn are_zero(parts: &[Self]) -> bool {
        !parts.is_empty() && parts.iter().all(|part| part.is_omitted || part.is_base)
    }
}

/// One coefficient column of `e(b)`.
struct Column {
    eq: String,
    name: String,
    /// None for the name of a parameter such as `var(e.x)`.
    parts: Vec<Part>,
    /// Omitted (`o.`) or base (`b.`) coefficient: constrained to zero automatically.
    auto_zero: bool,
}

impl Column {
    /// Whether this is the term `typed`, with `same` to compare the variables. Black-box Stata 19.5:
    /// `2b.g` is a base only, and `2o.g` or `o.x` is omitted, but `2o.g#c.x` is also `2.g#c.x`.
    fn is_term(&self, typed: &[Part], same: fn(&str, &str) -> bool) -> bool {
        let mut left: Vec<&Part> = self.parts.iter().collect();
        let has = |typed: &Part| {
            let is_it = |own: &&Part| {
                (own.level, &own.series) == (typed.level, &typed.series)
                    && same(&own.variable, &typed.variable)
            };
            let at = left.iter().position(is_it);
            at.is_some_and(|at| left.remove(at).is_base || !typed.is_base)
        };
        typed.len() == self.parts.len()
            && typed.iter().all(has)
            && (self.auto_zero || !Part::are_zero(typed))
    }
}

/// The columns of a coefficient vector named `stripes`.
fn columns_of(stripes: &[(String, String)]) -> Vec<Column> {
    let column = |(eq, name): &(String, String)| {
        let parts = Part::of_term(name).unwrap_or_default();
        let eq = if eq == "_" { String::new() } else { eq.clone() };
        Column {
            eq,
            name: name.clone(),
            auto_zero: Part::are_zero(&parts),
            parts,
        }
    };
    stripes.iter().map(column).collect()
}

/// A linear form `sum coef_j * b_j + constant`.
#[derive(Clone)]
struct Linear {
    coefs: Vec<f64>,
    constant: f64,
}

impl Linear {
    fn constant(k: usize, c: f64) -> Self {
        Self {
            coefs: vec![0.0; k],
            constant: c,
        }
    }
    fn is_constant(&self) -> bool {
        self.coefs.iter().all(|c| *c == 0.0)
    }
    fn scale(mut self, s: f64) -> Self {
        for c in &mut self.coefs {
            *c *= s;
        }
        self.constant *= s;
        self
    }
    fn over(mut self, s: f64) -> Self {
        for c in &mut self.coefs {
            *c /= s;
        }
        self.constant /= s;
        self
    }
    fn add(mut self, other: &Self, sign: f64) -> Self {
        for (c, o) in self.coefs.iter_mut().zip(&other.coefs) {
            *c += sign * o;
        }
        self.constant += sign * other.constant;
        self
    }
}

/// Why a constraint produced no row.
enum CnsFailure {
    /// Unknown coefficient or nonlinear: dropped from `r(clist)`.
    Dropped,
    /// Malformed: kept in `r(clist)` without a row.
    Kept,
    /// Stata reads it in another way: refused.
    Unclear,
}

/// The error of a constraint that is refused.
fn refused(n: u32, text: &str) -> SessionError {
    SessionError::not_implemented(format!("constraint {n}: {text}"))
}

/// How a name with a slash is read, by `c(version)` and `c(userversion)` (black-box Stata 19.5).
#[derive(Clone, Copy)]
pub(crate) struct SlashNames {
    /// `_b[/name]` and `/:name` find the free parameter `name`.
    free: bool,
    /// If there is none, they find the constant of equation `name`.
    constant: bool,
    /// `/name` does the same, and otherwise finds nothing.
    pub(crate) bare: bool,
}

impl SlashNames {
    pub(crate) fn of(session: &StataSession) -> Self {
        let is_old = session.version_num() < 15.0;
        let bare = session.user_version_num() >= 15.0;
        Self {
            free: !is_old || bare,
            constant: is_old || bare,
            bare,
        }
    }

    /// The position of `/name`, where `at` gives that of a coefficient by equation and name.
    pub(crate) fn find(
        self,
        name: &str,
        at: impl Fn(&str, &str) -> Option<usize>,
    ) -> Option<usize> {
        let free = self.free.then(|| at("/", name)).flatten();
        free.or_else(|| self.constant.then(|| at(name, "_cons")).flatten())
    }
}

/// What the names in a constraint can stand for.
struct Names<'a> {
    columns: &'a [Column],
    slash: SlashNames,
    session: &'a StataSession,
}

impl Names<'_> {
    /// The positions of `typed` in the equations that `is_in` picks. An abbreviation has to fit one
    /// column only.
    fn matching(&self, is_in: impl Fn(&str) -> bool, typed: &str, abbreviate: bool) -> Vec<usize> {
        let parts = Part::of_term(typed).unwrap_or_default();
        let find = |same: fn(&str, &str) -> bool| -> Vec<usize> {
            let is_it = |c: &Column| {
                is_in(&c.eq) && (c.name == typed || !parts.is_empty() && c.is_term(&parts, same))
            };
            let all = 0..self.columns.len();
            all.filter(|&j| is_it(&self.columns[j])).collect()
        };
        let mut found = find(|full, typed| full == typed);
        found.dedup_by_key(|j| &self.columns[*j].eq);
        if found.is_empty() && abbreviate {
            found = find(|full, typed| full.starts_with(typed));
            if found.len() > 1 {
                found.clear();
            }
        }
        found
    }

    /// `_b[eq:name]` and `[eq]name` (black-box Stata 19.5: they abbreviate by the columns).
    fn at(&self, eq: &str, name: &str) -> Option<usize> {
        let found = self.matching(|own| own == eq, name, self.session.varabbrev());
        found.first().copied()
    }

    /// The first coefficient of `name` in `name = 0`. Black-box Stata 19.5: its variables are those of
    /// the data, so one that is not there or fits two is no coefficient. `o.x` is `x`.
    fn bare(&self, name: &str) -> Option<usize> {
        let mut parts = Part::of_term(name)?;
        let data = self.session.dataset();
        for part in parts.iter_mut().filter(|_| name != "_cons") {
            let at = abbreviated_variable_index(data, &part.variable).ok()?;
            part.variable.clone_from(&data.variables()[at].name);
        }
        if let [part] = &mut parts[..] {
            part.is_omitted &= part.level.is_some();
        }
        let is_it = |c: &Column| c.eq != "/" && c.is_term(&parts, |full, typed| full == typed);
        self.columns.iter().position(is_it)
    }

    /// The coefficients of `name` in a list without `=`: one in each equation that has it, or else the
    /// only one that begins so (black-box Stata 19.5, whatever the data and `set varabbrev` say).
    fn listed(&self, name: &str) -> Result<Vec<usize>, CnsFailure> {
        let parm = name.strip_prefix("[/]");
        let typed = parm.or(name.strip_prefix('/')).unwrap_or(name);
        let is_name = |c: char| c.is_alphanumeric() || c == '_';
        let is_plain = |c: char| is_name(c) || matches!(c, '.' | '#');
        if !(typed.starts_with(is_name) && typed.ends_with(is_name) && typed.chars().all(is_plain))
        {
            return Err(CnsFailure::Unclear);
        }
        let is_in = |eq: &str| eq == "/" || parm.is_none();
        let mut found = self.matching(is_in, typed, true);
        // Black-box Stata 19.5: `o.x`, omitted in one equation, is `x` in the others
        let mut parts = found
            .first()
            .map_or(Vec::new(), |&at| self.columns[at].parts.clone());
        if !parts.is_empty() {
            for part in &mut parts {
                (part.is_omitted, part.is_base) = (false, false);
            }
            for (at, column) in self.columns.iter().enumerate() {
                let is_new = found.iter().all(|&j| self.columns[j].eq != column.eq);
                if is_new && is_in(&column.eq) && column.is_term(&parts, |own, typed| own == typed)
                {
                    found.push(at);
                }
            }
            found.sort_unstable();
        }
        // Stata reads `/name` as two names, and `/` is the first free parameter
        let first = self.columns.iter().position(|c| c.eq == "/");
        match found[..] {
            [] => Err(CnsFailure::Dropped),
            [at] if self.slash.free && Some(at) == first => Ok(found),
            _ if name.starts_with('/') => Err(CnsFailure::Unclear),
            _ => Ok(found),
        }
    }

    /// The name of equation `eq`, which can be a number such as `#1`.
    fn equation<'b>(&'b self, eq: &'b str) -> Option<&'b str> {
        let Some(number) = eq.strip_prefix('#') else {
            return Some(eq);
        };
        let mut names: Vec<&str> = self.columns.iter().map(|c| &c.eq[..]).collect();
        names.dedup();
        let at = number.trim().parse::<usize>().ok()?.checked_sub(1)?;
        names.get(at).copied()
    }
}

/// The number at the start of `text`, and its length. `1d2` is 100.
fn number_at(text: &str) -> Option<(f64, usize)> {
    let digits = |at: usize| text[at..].bytes().take_while(u8::is_ascii_digit).count();
    let mut end = digits(0);
    if text[end..].starts_with('.') {
        end += 1 + digits(end + 1);
    }
    if text[end..].starts_with(['e', 'E', 'd', 'D']) {
        let at = end + 1 + usize::from(text[end + 1..].starts_with(['+', '-']));
        if digits(at) > 0 {
            end = at + digits(at);
        }
    }
    let number = text[..end].replace(['d', 'D'], "e").parse().ok()?;
    Some((number, end))
}

struct CnsParser<'a> {
    text: &'a [u8],
    src: &'a str,
    pos: usize,
    names: &'a Names<'a>,
}

impl CnsParser<'_> {
    fn skip_ws(&mut self) {
        while self.pos < self.text.len() && self.text[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.text.get(self.pos).copied()
    }

    /// Whether the next character is `sign`, which is read then.
    fn next_is(&mut self, sign: u8) -> bool {
        let found = self.peek() == Some(sign);
        self.pos += usize::from(found);
        found
    }

    /// As in every expression, `-` binds tighter than `+` and `/` tighter than `*`.
    fn expr(&mut self) -> Result<Linear, CnsFailure> {
        let mut acc = self.difference()?;
        while self.next_is(b'+') {
            acc = acc.add(&self.difference()?, 1.0);
        }
        Ok(acc)
    }

    fn difference(&mut self) -> Result<Linear, CnsFailure> {
        let mut acc = self.product()?;
        while self.next_is(b'-') {
            acc = acc.add(&self.product()?, -1.0);
        }
        Ok(acc)
    }

    fn product(&mut self) -> Result<Linear, CnsFailure> {
        let mut acc = self.quotient()?;
        while self.next_is(b'*') {
            let rhs = self.quotient()?;
            acc = if rhs.is_constant() {
                acc.scale(rhs.constant)
            } else if acc.is_constant() {
                rhs.scale(acc.constant)
            } else {
                return Err(CnsFailure::Dropped);
            };
        }
        Ok(acc)
    }

    fn quotient(&mut self) -> Result<Linear, CnsFailure> {
        let mut acc = self.unary()?;
        while self.next_is(b'/') {
            let rhs = self.unary()?;
            if !rhs.is_constant() || rhs.constant == 0.0 {
                return Err(CnsFailure::Dropped);
            }
            acc = acc.over(rhs.constant);
        }
        Ok(acc)
    }

    fn unary(&mut self) -> Result<Linear, CnsFailure> {
        match self.peek() {
            // Black-box Stata 19.5: `x1 = +x2`, `x1 = 2 + +1` and a sign in front of `/name` void the
            // constraint, but `x1 = +1` does not.
            Some(b'-') => {
                self.pos += 1;
                if self.peek() == Some(b'/') {
                    return Err(CnsFailure::Unclear);
                }
                Ok(self.unary()?.scale(-1.0))
            }
            Some(b'+') => {
                let before = self.src[..self.pos].trim_end().bytes().last();
                self.pos += 1;
                self.skip_ws();
                let at = self.pos;
                let number = self.primary()?;
                let is_number = number.is_constant() && self.text[at] != b'(';
                (is_number && before != Some(b'+'))
                    .then_some(number)
                    .ok_or(CnsFailure::Unclear)
            }
            _ => self.primary(),
        }
    }

    fn primary(&mut self) -> Result<Linear, CnsFailure> {
        match self.peek() {
            None => Err(CnsFailure::Kept),
            Some(b'(') => {
                self.pos += 1;
                let inner = self.expr()?;
                if self.peek() != Some(b')') {
                    return Err(CnsFailure::Kept);
                }
                self.pos += 1;
                Ok(inner)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.pos;
                let name = self.name_token();
                // Black-box Stata 19.5: `2.e1` is a level of `e1` if the data has such a variable, but
                // `2.e-1` is always a number
                let data = self.names.session.dataset();
                let is_level = name.split_once('.').is_some_and(|(_, variable)| {
                    variable.starts_with(|c: char| c.is_ascii_alphabetic())
                        && abbreviated_variable_index(data, variable).is_ok()
                });
                match number_at(&self.src[start..]).map(|(number, len)| (number, start + len)) {
                    Some((number, _)) if number.is_infinite() => Err(CnsFailure::Unclear),
                    Some((number, end)) if end > self.pos || end == self.pos && !is_level => {
                        self.pos = end;
                        Ok(Linear::constant(self.names.columns.len(), number))
                    }
                    _ if name.starts_with('.') => Err(CnsFailure::Unclear), // a missing value
                    _ => self.coef(self.names.bare(&name)),
                }
            }
            Some(b'[') => {
                let close = self.src[self.pos..].find(']').ok_or(CnsFailure::Kept)? + self.pos;
                let eq = self.src[self.pos + 1..close].trim().to_string();
                self.pos = close + 1;
                let is_glued = self.peek() == self.text.get(close + 1).copied();
                let name = self.name_token();
                // `[eq] x`, `[eq]_b[x]`, `[eq]` alone, `[]x` and `[eq]L.`
                let is_name = !matches!(name.as_str(), "" | "_b" | "_coef") && !name.ends_with('.');
                if !is_glued || eq.is_empty() || !is_name {
                    return Err(CnsFailure::Unclear);
                }
                let eq = self.names.equation(&eq);
                self.coef(eq.and_then(|eq| self.names.at(eq, &name)))
            }
            Some(b'/') => {
                self.pos += 1;
                let name = self.name_token();
                if name.is_empty() {
                    return Err(CnsFailure::Kept);
                }
                if !self.names.slash.bare {
                    return Err(CnsFailure::Dropped);
                }
                let names = self.names;
                self.coef(names.slash.find(&name, |eq, name| names.at(eq, name)))
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' || !c.is_ascii() => {
                let name = self.name_token();
                if self.text.get(self.pos) == Some(&b'[') {
                    if !matches!(name.as_str(), "_b" | "_coef") {
                        return Err(CnsFailure::Unclear);
                    }
                    let close = self.src[self.pos..].find(']').ok_or(CnsFailure::Kept)? + self.pos;
                    let inner = self.src[self.pos + 1..close].replace(char::is_whitespace, "");
                    self.pos = close + 1;
                    if inner.ends_with('.') {
                        return Err(CnsFailure::Unclear);
                    }
                    let names = self.names;
                    if let Some(parm) = inner.strip_prefix('/').filter(|_| !inner.contains(':')) {
                        return self.coef(names.slash.find(parm, |eq, name| names.at(eq, name)));
                    }
                    let (eq, name) = inner.split_once(':').unwrap_or(("", &inner));
                    // Black-box Stata 19.5: `_b[#1:x]` needs an equation with a name
                    if eq.starts_with('#') && names.columns.iter().all(|c| c.eq.is_empty()) {
                        return Err(CnsFailure::Dropped);
                    }
                    let eq = names.equation(if eq.is_empty() { "#1" } else { eq });
                    return self.coef(eq.and_then(|eq| names.at(eq, name)));
                }
                // Black-box Stata 19.5: `c.x1#x2 = 0` and `_b[x1#x2] = 0` name `c.x1#c.x2`
                if name.contains('#') && !name.contains('.') {
                    return Err(CnsFailure::Dropped);
                }
                self.coef(self.names.bare(&name))
            }
            Some(_) => Err(CnsFailure::Kept),
        }
    }

    fn name_token(&mut self) -> String {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.text.len()
            && (self.text[self.pos].is_ascii_alphanumeric()
                || matches!(self.text[self.pos], b'_' | b'.' | b'#')
                || !self.text[self.pos].is_ascii())
        {
            self.pos += 1;
        }
        self.src[start..self.pos].to_string()
    }

    fn coef(&self, at: Option<usize>) -> Result<Linear, CnsFailure> {
        let at = at.ok_or(CnsFailure::Dropped)?;
        let mut lin = Linear::constant(self.names.columns.len(), 0.0);
        lin.coefs[at] = 1.0;
        Ok(lin)
    }
}

/// Parse one constraint into rows `(coefs, rhs)`: `lhs = rhs` is one row.
///
/// Black-box Stata 19.5: without `=` it is a list of names, each of which is zero in all equations
/// (`constraint 1 x1`, as boottest writes its null hypotheses). There `/name` is a free parameter only.
fn parse_constraint(text: &str, names: &Names<'_>) -> Result<Vec<(Vec<f64>, f64)>, CnsFailure> {
    let text = text.replace("==", "=");
    match text.split('=').collect::<Vec<_>>()[..] {
        [list] if !list.trim().is_empty() => {
            let mut rows = Vec::new();
            for name in list.split_whitespace() {
                for j in names.listed(name)? {
                    let mut row = vec![0.0; names.columns.len()];
                    row[j] = 1.0;
                    if !rows.contains(&(row.clone(), 0.0)) {
                        rows.push((row, 0.0));
                    }
                }
            }
            Ok(rows)
        }
        [lhs, rhs] => Ok(vec![parse_equation(lhs, rhs, names)?]),
        _ => Err(CnsFailure::Kept),
    }
}

fn parse_equation(lhs: &str, rhs: &str, names: &Names<'_>) -> Result<(Vec<f64>, f64), CnsFailure> {
    let side = |s: &str| -> Result<Linear, CnsFailure> {
        let s = &s.split('#').map(str::trim).collect::<Vec<_>>().join("#");
        let mut p = CnsParser {
            text: s.as_bytes(),
            src: s,
            pos: 0,
            names,
        };
        let lin = p.expr()?;
        if p.peek().is_some() {
            return Err(CnsFailure::Kept);
        }
        Ok(lin)
    };
    let diff = side(lhs)?.add(&side(rhs)?, -1.0);
    // Of `1e200 * 1e200 * x / 1e200 / 1e200 = 1` a row of zeros and a missing value are left.
    if diff.is_constant() && !diff.constant.is_nan() {
        return Err(CnsFailure::Kept);
    }
    // `+ 0.0` normalizes a negated zero constant to Stata's 0.
    Ok((diff.coefs.clone(), -diff.constant + 0.0))
}

/// A number as Stata writes it in a constraint's normal form (`%18.0g`, no leading zero).
fn cns_number(v: f64) -> String {
    let v = if v == 0.0 { 0.0 } else { v };
    crate::runtime::expr_ext::format_display(StataNum::Finite(v), "%18.0g")
        .map_or_else(|| v.to_string(), |s| s.trim().to_string())
}

/// The normal form of a constraint row (`2*x1 - .5*x2 = 3`).
fn cns_text(coefs: &[f64], rhs: f64, columns: &[Column], multi_eq: bool) -> String {
    let mut out = String::new();
    for (j, &c) in coefs.iter().enumerate() {
        if c == 0.0 {
            continue;
        }
        let col = &columns[j];
        let name = if multi_eq {
            format!("[{}]{}", col.eq, col.name)
        } else {
            col.name.clone()
        };
        let mag = c.abs();
        let term = if mag == 1.0 {
            name
        } else {
            format!("{}*{name}", cns_number(mag))
        };
        if out.is_empty() {
            if c < 0.0 {
                out.push_str("- ");
            }
        } else {
            out.push_str(if c < 0.0 { " - " } else { " + " });
        }
        out.push_str(&term);
    }
    format!("{out} = {}", cns_number(rhs))
}

/// `makecns [clist] [, r displaycns nocnsnotes]`: build `e(Cns)` from the listed constraints
/// (automatic zero rows for omitted / base coefficients first). Saves `r(clist)` (the usable
/// constraint numbers), `r(k_autoCns)`, and with `r` also `r(k)` and `r(cns#)`.
fn exec_makecns(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    let mut want_r = false;
    let mut display = false;
    for opt in parse_options(opts)? {
        match opt.name.to_ascii_lowercase().as_str() {
            "r" => want_r = true,
            "displaycns" => display = true,
            "nocnsnotes" => {}
            other => return Err(opt_err(format!("option {other} not allowed"))),
        }
    }
    let clist = parse_clist(main)?;
    let Some(b) = session.e_returns().get_matrix("b").cloned() else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    let columns = columns_of(&b.col_stripes);
    let multi_eq = columns.iter().any(|c| !c.eq.is_empty());
    let k = columns.len();

    let mut kept: Vec<u32> = Vec::new();
    let mut user_rows: Vec<(Vec<f64>, f64, u32)> = Vec::new();
    let mut malformed = false;
    let requested = !clist.is_empty();
    for n in clist {
        let Some(text) = constraint_text(session, n).map(str::to_string) else {
            kept.push(n);
            continue;
        };
        let names = Names {
            columns: &columns,
            slash: SlashNames::of(session),
            session,
        };
        match parse_constraint(&text, &names) {
            Ok(rows) => {
                kept.push(n);
                user_rows.extend(rows.into_iter().map(|(coefs, rhs)| (coefs, rhs, n)));
            }
            Err(CnsFailure::Unclear) => return Err(refused(n, &text)),
            Err(CnsFailure::Kept) => {
                malformed = true;
                kept.push(n);
            }
            Err(CnsFailure::Dropped) => {
                session.write_output_line(&format!("note: constraint number {n} caused error"));
            }
        }
    }
    let auto_rows: Vec<usize> = columns
        .iter()
        .enumerate()
        .filter(|(_, c)| c.auto_zero)
        .map(|(j, _)| j)
        .collect();
    let k_auto = auto_rows.len();
    let texts: Vec<String> = user_rows
        .iter()
        .map(|(coefs, rhs, _)| cns_text(coefs, *rhs, &columns, multi_eq))
        .collect();

    if !user_rows.is_empty() {
        let n_rows = k_auto + user_rows.len();
        let mut values = Vec::with_capacity(n_rows * (k + 1));
        for &j in &auto_rows {
            for col in 0..k {
                values.push(MatrixCell::Finite(if col == j { 1.0 } else { 0.0 }));
            }
            values.push(MatrixCell::Finite(0.0));
        }
        for (coefs, rhs, _) in &user_rows {
            values.extend(coefs.iter().map(|c| MatrixCell::Finite(*c)));
            values.push(MatrixCell::Finite(*rhs));
        }
        let mut col_stripes = b.col_stripes.clone();
        col_stripes.push(if multi_eq {
            ("_Cns".to_string(), "_r".to_string())
        } else {
            (String::new(), "_r".to_string())
        });
        let cns = StataMatrix {
            rows: n_rows,
            cols: k + 1,
            row_stripes: (1..=n_rows)
                .map(|i| (String::new(), format!("r{i}")))
                .collect(),
            col_stripes,
            values,
            notes: Default::default(),
        };
        let e = session.e_returns_mut();
        e.set_matrix("Cns", cns);
        if k_auto > 0 {
            e.set_scalar("k_autoCns", StataScalar::from_f64(k_auto as f64));
        }
    } else if requested && !malformed {
        // Black-box verified: a clist whose constraints are all undefined, nonlinear, or name
        // unknown coefficients removes a previously posted `e(Cns)`; an empty clist with no
        // constraints defined, or a malformed constraint, leaves it in place.
        session.e_returns_mut().matrices.remove("Cns");
    }
    if display {
        for ((_, _, n), text) in user_rows.iter().zip(&texts) {
            session.write_output_line(&format!(" ({n})  {text}"));
        }
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_macro(
        "clist",
        kept.iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" "),
    );
    r.set_scalar("k_autoCns", StataScalar::from_f64(k_auto as f64));
    if want_r {
        r.set_scalar("k", StataScalar::from_f64(user_rows.len() as f64));
        for (i, text) in texts.into_iter().enumerate() {
            r.set_macro(format!("cns{}", i + 1), text);
        }
    }
    Ok(())
}

/// Build a Stata constraint matrix `Cns` (`n_rows x (k + 1)`) for the given constraint numlist
/// `clist_raw` against coefficient column stripes `col_stripes` (including automatic zero rows
/// for omitted/base coefficients when user constraints are present), along with diagnostic notes
/// for undefined or invalid constraints.
#[allow(clippy::type_complexity)]
pub(crate) fn build_cns_matrix(
    session: &StataSession,
    clist_raw: &str,
    col_stripes: &[(String, String)],
) -> Result<(Option<(StataMatrix, usize)>, Vec<String>), SessionError> {
    let clist = parse_clist(clist_raw)?;
    if clist.is_empty() {
        return Ok((None, Vec::new()));
    }
    let columns = columns_of(col_stripes);
    let multi_eq = columns.iter().any(|c| !c.eq.is_empty());
    let k = columns.len();
    let mut user_rows: Vec<(Vec<f64>, f64)> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    for n in clist {
        let Some(text) = constraint_text(session, n).map(str::to_string) else {
            notes.push(format!("(note: constraint number {n} not found)"));
            continue;
        };
        let names = Names {
            columns: &columns,
            slash: SlashNames::of(session),
            session,
        };
        match parse_constraint(&text, &names) {
            Ok(rows) => user_rows.extend(rows),
            Err(CnsFailure::Dropped) => {
                notes.push(format!("(note: constraint number {n} caused error r(131))"));
            }
            Err(CnsFailure::Kept | CnsFailure::Unclear) => return Err(refused(n, &text)),
        }
    }
    if user_rows.is_empty() {
        return Ok((None, notes));
    }
    let auto_rows: Vec<usize> = columns
        .iter()
        .enumerate()
        .filter(|(_, c)| c.auto_zero)
        .map(|(j, _)| j)
        .collect();
    let k_auto = auto_rows.len();
    let n_rows = k_auto + user_rows.len();
    let mut values = Vec::with_capacity(n_rows * (k + 1));
    for &j in &auto_rows {
        for col in 0..k {
            values.push(MatrixCell::Finite(if col == j { 1.0 } else { 0.0 }));
        }
        values.push(MatrixCell::Finite(0.0));
    }
    for (coefs, rhs) in &user_rows {
        values.extend(coefs.iter().map(|c| MatrixCell::Finite(*c)));
        values.push(MatrixCell::Finite(*rhs));
    }
    let mut out_stripes = col_stripes.to_vec();
    out_stripes.push(if multi_eq {
        ("_Cns".to_string(), "_r".to_string())
    } else {
        (String::new(), "_r".to_string())
    });
    Ok((
        Some((
            StataMatrix {
                rows: n_rows,
                cols: k + 1,
                row_stripes: (1..=n_rows)
                    .map(|i| (String::new(), format!("r{i}")))
                    .collect(),
                col_stripes: out_stripes,
                values,
                notes: Default::default(),
            },
            k_auto,
        )),
        notes,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constraint_normal_form_numbers() {
        assert_eq!(cns_number(0.5), ".5");
        assert_eq!(cns_number(3.0), "3");
        assert_eq!(cns_number(1.25), "1.25");
        assert_eq!(cns_number(-2.0), "-2");
        assert_eq!(cns_number(1e10), "10000000000");
        assert_eq!(cns_number(0.000_001), "1.00000000000e-06");
    }
}
