//! Factor-variable and time-series varlist utilities that `.ado` wrappers call: `fvexpand`,
//! `fvunab`, `tsunab`, `fvrevar`, `tsrevar`, `unopvarlist`, `_rmcoll`, and `_iv_parse`.
//!
//! The expansion rules (level sets, base and omitted flags, structural and empty-cell
//! omission, `##` ordering, merging of repeated factor main effects) and every `r()` result
//! were established by black-box differential execution against StataNow/SE 19.5
//! (`crates/rustata-stata-test/tests/mata_lang_parity/ado_spine_parity.rs`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::commands::{
    eval_row_mask, extract_if_in, for_each_row_of_mask, parse_options, split_options,
};
use crate::dataset::ts_ops::{
    TsVarRef, dot_number_lists, parse_op_chunk, resolve_layout, ts_column,
};
use crate::dataset::{
    ColumnData, PackedByte, PackedCol, PackedDouble, PackedNum, StataDataset, StataNum,
    StataStorageType, StataValue, StataVariable,
};
use crate::estimation::ml_common::screen_place;
use crate::runtime::ado_loader::{VarlistRules, expand_varlist, resolve_var_abbrev};
use crate::session::{SessionError, StataScalar, StataSession};

mod collinear;

/// Whether `cmd_lower` is a varlist utility implemented by [`exec`].
#[must_use]
pub(crate) fn handles(cmd_lower: &str) -> bool {
    matches!(
        cmd_lower,
        "fvexpand"
            | "fvunab"
            | "tsunab"
            | "fvrevar"
            | "tsrevar"
            | "_rmcoll"
            | "_rmdcoll"
            | "_iv_parse"
    ) || is_unopvarlist(cmd_lower)
}

#[inline]
fn is_unopvarlist(cmd_lower: &str) -> bool {
    cmd_lower.len() >= 7 && "unopvarlist".starts_with(cmd_lower)
}

/// Run varlist utility `cmd_lower` (see [`handles`]).
pub(crate) fn exec(
    session: &mut StataSession,
    cmd_lower: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match cmd_lower {
        "fvexpand" => exec_fvexpand(session, rest),
        "fvunab" => exec_unab(session, rest, true),
        "tsunab" => exec_unab(session, rest, false),
        "fvrevar" => exec_revar(session, rest, true),
        "tsrevar" => exec_revar(session, rest, false),
        "_rmcoll" => exec_rmcoll(session, rest),
        "_rmdcoll" => exec_rmdcoll(session, rest),
        "_iv_parse" => exec_iv_parse(session, rest),
        other if is_unopvarlist(other) => exec_unopvarlist(session, rest),
        other => Err(SessionError::not_implemented(other.to_string())),
    }
}

fn syntax_err(msg: impl Into<String>) -> SessionError {
    SessionError::runtime(198, msg)
}

// =============================================================================================
// Parsed varlist
// =============================================================================================

#[derive(Debug, Clone, PartialEq)]
enum Base {
    Default,
    Level(f64),
    First,
    Last,
    Freq,
    /// `ib(#k)`: the k-th level of the data.
    Nth(usize),
    Bn,
}

#[derive(Debug, Clone, PartialEq)]
enum AtomKind {
    Cont,
    FacAll {
        base: Base,
        only: Option<Vec<f64>>,
        omit: Vec<f64>,
    },
    FacLevel {
        level: f64,
        base: bool,
        nobase: bool,
        omit: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct Atom {
    var: String,
    /// Canonical time-series operator prefix (`L`, `L2`, `LD`; empty for none).
    ts: String,
    kind: AtomKind,
    /// Explicit `c.` operator on a continuous atom (prevents outer `i.`/`ib*.`/`1.`/`o#.` in
    /// `prefix.(...)` from overriding it).
    explicit_c: bool,
    /// `o.` on a continuous atom.
    omit: bool,
}

impl Atom {
    fn is_factor(&self) -> bool {
        !matches!(self.kind, AtomKind::Cont)
    }
}

type Term = Vec<Atom>;

/// Items of a varlist: the words outside parentheses.
///
/// Black-box Stata 19.5: a parenthesized group is an item of its own even without blanks around
/// it (`x1(x2)`, `(x1)x2`), unless `.` or `#` ties it to what follows (`L(1/2).x`) or an operator
/// to what precedes it (`i.(a b)`). A `)` that closes nothing is a word.
fn split_items(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    // Whether `cur` is a group right behind a name; a second group may not follow it.
    let mut glued = false;
    // Whether the last group of `cur` is the argument of an operator.
    let mut argument = false;
    let mut depth = 0usize;
    for (at, c) in text.char_indices() {
        if depth == 0 && !cur.is_empty() {
            let behind_name = is_glued(&cur);
            let ends = match c {
                '(' if behind_name => {
                    let role = group_role(text, at);
                    argument = role == GroupRole::Argument;
                    if role == GroupRole::Operand {
                        cur.push('.');
                    }
                    role == GroupRole::Item
                }
                '(' => cur.ends_with(')') && !glued,
                _ if glued && cur.ends_with(')') => !opens_group(&text[at..]) && c != '#',
                '.' | '#' => false,
                _ => c == ')' || cur.ends_with(')') && !argument || c.is_whitespace(),
            };
            if ends {
                argument = false;
                out.push(std::mem::take(&mut cur));
                glued = behind_name && c == '(';
            }
        }
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth > 0 || !c.is_whitespace() {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Whether `text` starts with a group, or with the operators of one (`L.(x)`).
fn opens_group(text: &str) -> bool {
    let operand = text.trim_start_matches(char::is_alphanumeric);
    operand.strip_prefix('.').unwrap_or(text).starts_with('(')
}

/// Whether what follows `text` is glued to a name.
fn is_glued(text: &str) -> bool {
    text.ends_with(|c: char| c.is_alphanumeric() || "_*?~".contains(c))
}

/// What a group right behind a name is to that name.
#[derive(PartialEq)]
enum GroupRole {
    /// An item of its own: `x1(x2)`.
    Item,
    /// The argument of an operator (`L(1/2).x`, `D(1/2)L.x`), or one that Stata refuses (`pol()`).
    Argument,
    /// What the name operates on: `d(x)` is `D.x`.
    Operand,
}

/// The role of the group that opens at `open`, behind a name.
///
/// Black-box Stata 19.5: a name made only of the letters below reads as a chain of operators
/// here, even if it is a variable. It then needs a group that is not blank, and when it ends in a
/// time-series operator, all of it has to be such operators: `lag()`, `pol(x)` and `gd(x)` are
/// r(198), `lag(x)` is two items.
fn group_role(text: &str, open: usize) -> GroupRole {
    let is_operator = |c: char| c.is_ascii_digit() || ".LFDSCIBNO".contains(c.to_ascii_uppercase());
    let Some((inner, rest)) = split_group(&text[open..]) else {
        return GroupRole::Item;
    };
    let is_edge = |c: char| c.is_whitespace() || "()#".contains(c);
    let word = text[..open].rsplit(is_edge).next().unwrap_or("");
    // More operators may follow a list of numbers or the base of `ib()`, with arguments of their
    // own. The last one ends in a dot, which may stand in front of a group of names.
    let mut chain = rest;
    let is_chain = loop {
        let end = chain.find(|c| !is_operator(c)).unwrap_or(chain.len());
        let (operators, rest) = chain.split_at(end);
        match split_group(rest) {
            Some((_, rest)) if !operators.ends_with('.') => chain = rest,
            _ => break operators.contains('.'),
        }
    };
    let is_argument = match word.ends_with(['b', 'B']) {
        true => op_base(inner).is_ok() || inner.trim() == "#",
        false => inner
            .trim_start()
            .starts_with(|c: char| c.is_ascii_digit() || c == '-'),
    };
    match word.chars().all(is_operator) {
        true if is_argument && is_chain => return GroupRole::Argument,
        // `ib(x1).g` is three items.
        true if !is_argument && word.ends_with(['b', 'B', 'i', 'I', 'o', 'O']) => {}
        _ if rest.starts_with('.') => return GroupRole::Argument,
        _ => {}
    }
    let name = word.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let letters = name.trim_start_matches(['b', 'c']);
    let is_chain = !letters.is_empty() && letters.chars().all(|c| "adfghijlopqrsu".contains(c));
    let is_time_series = |c: char| "lfds".contains(c);
    match is_chain {
        true if inner.trim().is_empty() => GroupRole::Argument,
        true if name.chars().all(is_time_series) => GroupRole::Operand,
        true if name.ends_with(is_time_series) => GroupRole::Argument,
        _ => GroupRole::Item,
    }
}

/// The text inside of the group that `text` starts with, and the text behind it.
fn split_group(text: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    for (at, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            _ if depth == 0 => return None,
            ')' if depth == 1 => return Some((&text[1..at], &text[at + 1..])),
            ')' => depth -= 1,
            _ => {}
        }
    }
    None
}

/// Whether an item of [`split_items`] is two groups in a row, which only happens behind a name.
/// Black-box Stata 19.5: `x1(x2)(x3)` and `x1(x2)L.(x3)` are r(198), whatever the names.
pub(crate) fn has_second_group(item: &str) -> bool {
    let mut depth = 0usize;
    item.starts_with('(')
        && item.char_indices().any(|(at, c)| {
            match c {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                _ => {}
            }
            c == ')' && depth == 0 && opens_group(&item[at + 1..])
        })
}

/// Whether `word` starts with the word `if`, `in` or `using`. Black-box Stata 19.5: such a word
/// ends a varlist, also inside a group, which then lacks its `)`: r(132) for `(in)`, `(in-x)` and
/// `(in#x)`; `(in*)`, `(x-in)` and `(i.in)` stand for variables.
pub(crate) fn is_reserved_word(word: &str) -> bool {
    let end = word.find(|c: char| !(c.is_alphanumeric() || "_.*?~".contains(c)));
    matches!(&word[..end.unwrap_or(word.len())], "if" | "in" | "using")
}

/// `text` without blanks around the `-` of a range, also inside a group (`(x1 - x3)`), but not in
/// front of a number (`L(1 -1).x`).
pub(crate) fn join_range_spacing(text: &str) -> String {
    let joined = crate::commands::join_range_spacing(text);
    let is_name = |c: char| c.is_alphanumeric() || "_*?~".contains(c);
    let mut out = String::with_capacity(joined.len());
    let mut rest = joined.as_str();
    while let Some(at) = rest.find('-') {
        let (before, after) = (rest[..at].trim_end(), rest[at + 1..].trim_start());
        let names = before.ends_with(is_name)
            && after.starts_with(is_name)
            && !after.starts_with(|c: char| c.is_ascii_digit());
        out.push_str(if names { before } else { &rest[..at] });
        out.push('-');
        rest = if names { after } else { &rest[at + 1..] };
    }
    out + rest
}

/// `text` with blanks between its items.
pub(crate) fn separate_groups(text: &str) -> String {
    split_items(text).join(" ")
}

/// Split `text` at top-level occurrences of `sep`.
fn split_top(text: &str, sep: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        // Bytes, not `str` slices: `i` also stops inside the characters of a non-ASCII name.
        let rest = &bytes[i..];
        if depth == 0 && rest.starts_with(sep.as_bytes()) {
            // `#` must not match the first half of `##`.
            if sep == "#" && (rest.starts_with(b"##") || (i > 0 && bytes[i - 1] == b'#')) {
                i += 1;
                continue;
            }
            out.push(text[start..i].to_string());
            i += sep.len();
            start = i;
            continue;
        }
        i += 1;
    }
    out.push(text[start..].to_string());
    out
}

/// Position of the last top-level `.` in `text`.
fn last_top_dot(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut found = None;
    for (i, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => found = Some(i),
            _ => {}
        }
    }
    found
}

/// Parsed operator prefix (`ib2`, `i(0 2)`, `io1`, `1bn`, `co`, `L2`, `cL`, `L(1/2)`).
#[derive(Debug, Default)]
struct Ops {
    factor_all: bool,
    level: Option<f64>,
    only: Option<Vec<f64>>,
    base: Option<Base>,
    level_base: bool,
    nobase: bool,
    omit: bool,
    omit_levels: Vec<f64>,
    continuous: bool,
    /// Alternative time-series chains (`L(1/2)` gives two); empty means none.
    ts: Vec<String>,
}

/// Integers of a parenthesized operator argument (`i(1/3)`, `io(2)`, `L(-1/1)`), whose operator
/// letter is `op`.
///
/// Black-box Stata 19.5: a word where the numbers belong is an unknown name, r(111) (for `o`
/// anywhere in the argument, else at its start). Anything else that is not a list of integers is
/// r(198), and so is a negative one, except that `L` and `F` read it as the other direction.
fn op_numlist(op: char, inner: &str) -> Result<Vec<f64>, SessionError> {
    let foreign = |c: char| !(c.is_ascii_digit() || c.is_whitespace() || ",/().-".contains(c));
    let word = |c: char| c.is_alphabetic() || c == '_';
    let is_name = if op == 'o' {
        inner.contains(foreign)
    } else {
        inner.trim_start().starts_with(word)
            // `1 2 to 4` and `1[1]4` are lists elsewhere, but not here.
            || (inner.contains(['[', ':']) || inner.split_whitespace().any(|w| w == "to"))
    };
    if is_name {
        return Err(SessionError::runtime(111, format!("{inner} not found")));
    }
    let bad = || syntax_err(format!("{op}({inner}): invalid numlist in operator"));
    if inner.contains(foreign) {
        return Err(bad());
    }
    let numbers = crate::runtime::ado_loader::expand_numlist(inner).map_err(|_| bad())?;
    let valid = |v: &f64| v.fract() == 0.0 && (*v >= 0.0 || matches!(op, 'L' | 'F'));
    if numbers.is_empty() || !numbers.iter().all(valid) {
        return Err(bad());
    }
    Ok(numbers)
}

/// The argument of `ib()`: a level, `#k`, `first`, `last`, `freq` or `none`. Black-box: any other
/// word is an unknown name.
fn op_base(inner: &str) -> Result<Base, SessionError> {
    let digits = |text: &str| {
        let text = Some(text).filter(|t| t.bytes().all(|b| b.is_ascii_digit()))?;
        text.parse::<u32>().ok()
    };
    let inner = inner.trim();
    match inner {
        "first" => return Ok(Base::First),
        "last" => return Ok(Base::Last),
        "freq" | "frequent" => return Ok(Base::Freq),
        "none" => return Ok(Base::Bn),
        _ => {}
    }
    let is_word = inner.starts_with(|c: char| c.is_alphabetic() || c == '_');
    match inner.strip_prefix('#') {
        Some(nth) => digits(nth).map(|k| Base::Nth(k as usize)),
        None => digits(inner).map(|level| Base::Level(f64::from(level))),
    }
    .ok_or_else(|| match is_word {
        true => SessionError::runtime(111, format!("{inner} not found")),
        false => syntax_err(format!("({inner}): invalid base level")),
    })
}

/// Read a parenthesized group starting at `bytes[i] == '('`; returns (inner, next index).
fn paren_group(ops: &str, i: usize) -> Result<(&str, usize), SessionError> {
    let mut depth = 0_usize;
    for (at, b) in ops.bytes().enumerate().skip(i) {
        match b {
            b'(' => depth += 1,
            b')' if depth == 1 => return Ok((&ops[i + 1..at], at + 1)),
            b')' => depth -= 1,
            _ => {}
        }
    }
    Err(syntax_err(format!("{ops}: unmatched parenthesis")))
}

fn parse_ops(ops: &str) -> Result<Ops, SessionError> {
    let bytes = ops.as_bytes();
    let mut out = Ops::default();
    let mut ts_ops: Vec<Vec<String>> = Vec::new();
    let mut has_ts_list = false;
    let mut levels: Vec<f64> = Vec::new();
    let mut i = 0usize;
    let bad = || syntax_err(format!("{ops}: invalid operator"));
    // Black-box: `L-1.x` and `ib-1.g` are r(111), other stray characters r(198).
    let signed = |i: usize| matches!(bytes.get(i), Some(b'-' | b'+'));
    let not_found = || SessionError::runtime(111, format!("{ops} not found"));
    while i < bytes.len() {
        let c = bytes[i];
        match c {
            b'0'..=b'9' if i == 0 || bytes[i - 1] == b'.' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                levels.push(ops[start..i].parse().map_err(|_| bad())?);
            }
            b'.' => {
                i += 1;
            }
            b'i' | b'I' => {
                out.factor_all = true;
                i += 1;
                if bytes.get(i) == Some(&b'(') {
                    let (inner, next) = paren_group(ops, i)?;
                    out.only = Some(op_numlist('i', inner)?);
                    i = next;
                } else if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    levels.push(ops[start..i].parse().map_err(|_| bad())?);
                }
            }
            b'b' | b'B' => {
                i += 1;
                let mut replaces = false;
                let base = match bytes.get(i) {
                    Some(b'n' | b'N') => {
                        i += 1;
                        replaces = matches!(out.base, Some(Base::First | Base::Last | Base::Freq));
                        Base::Bn
                    }
                    Some(b'(') => {
                        let (inner, next) = paren_group(ops, i)?;
                        if bytes.get(next).is_some_and(u8::is_ascii_digit) {
                            // The chain in front is a name then, which numbers may not start.
                            let digit = |c: char| c.is_ascii_digit() || c == '-';
                            let name = ops[..i].rsplit('.').next().unwrap_or("");
                            let mut groups = ops[..i].split('(').skip(1);
                            let has_numbers = groups.any(|group| group.starts_with(digit));
                            return Err(match has_numbers || name.starts_with(digit) {
                                true => bad(),
                                false => not_found(),
                            });
                        }
                        i = next;
                        op_base(inner)?
                    }
                    Some(d) if d.is_ascii_digit() => {
                        let start = i;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        Base::Level(ops[start..i].parse().map_err(|_| bad())?)
                    }
                    _ if signed(i) => return Err(not_found()),
                    _ => {
                        out.level_base = true;
                        continue;
                    }
                };
                // Black-box: two bases have to agree, but `bn` takes the place of a named one.
                let before = match out.nobase {
                    true => Some(Base::Bn),
                    false => out.base.take(),
                };
                if !replaces && before.is_some_and(|before| before != base) {
                    return Err(bad());
                }
                out.nobase = base == Base::Bn;
                out.base = Some(base).filter(|_| !out.nobase);
            }
            b'o' | b'O' => {
                i += 1;
                match bytes.get(i) {
                    Some(b'(') => {
                        let (inner, next) = paren_group(ops, i)?;
                        out.omit_levels.extend(op_numlist('o', inner)?);
                        i = next;
                    }
                    Some(d) if d.is_ascii_digit() => {
                        let start = i;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        out.omit_levels
                            .push(ops[start..i].parse().map_err(|_| bad())?);
                    }
                    _ => out.omit = true,
                }
            }
            b'c' | b'C' => {
                out.continuous = true;
                i += 1;
            }
            b'L' | b'l' | b'F' | b'f' | b'D' | b'd' | b'S' | b's' => {
                let letter = c.to_ascii_uppercase() as char;
                i += 1;
                if bytes.get(i) == Some(&b'(') {
                    let (inner, next) = paren_group(ops, i)?;
                    let orders = op_numlist(letter, inner)?;
                    // Black-box: one list of lags per term, even if each has a single one.
                    if std::mem::replace(&mut has_ts_list, true) {
                        return Err(bad());
                    }
                    ts_ops.push(
                        orders
                            .iter()
                            .map(|order| {
                                let direction = match letter {
                                    'L' if *order < 0.0 => 'F',
                                    'F' if *order < 0.0 => 'L',
                                    other => other,
                                };
                                format!("{direction}{}", order.abs() as i64)
                            })
                            .collect(),
                    );
                    i = next;
                } else if signed(i) {
                    return Err(not_found());
                } else {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    ts_ops.push(vec![format!("{letter}{}", &ops[start..i])]);
                }
            }
            _ => return Err(bad()),
        }
    }
    // `ic.g`, `c.1.g`, `io.g` and `cb1.g` contradict themselves, but not `i(1 2)o.g`.
    let is_factor = out.factor_all || out.base.is_some() || out.nobase;
    let is_listed = !levels.is_empty() || out.only.is_some() || !out.omit_levels.is_empty();
    if out.continuous && (is_factor || is_listed) || is_factor && out.omit && !is_listed {
        return Err(bad());
    }
    // Black-box: several levels in a chain (`1.2.g`, `1.o2.g`) are a list, one keeps its flags.
    let typed = levels.last().copied();
    levels.extend(out.only.iter().flatten().chain(&out.omit_levels));
    let has_base = out.base.is_some() || out.nobase;
    if out.level_base && !has_base && levels.iter().any(|level| *level != levels[0]) {
        return Err(bad());
    }
    // `1b.g` flags one level; `ib.g` lacks its level.
    if out.level_base && !has_base && levels.is_empty() {
        return Err(bad());
    }
    if typed.is_some() {
        if let Some(Base::Level(base)) = out.base {
            levels.push(base);
        }
        levels.sort_by(f64::total_cmp);
        levels.dedup();
        if levels.len() > 1 {
            out.factor_all = true;
            out.only = Some(levels);
        } else {
            out.level = typed;
            out.level_base = match &out.base {
                Some(base) => matches!(base, Base::Level(_)),
                None => out.level_base,
            };
            out.omit |= !out.omit_levels.is_empty() && !out.level_base;
        }
    }
    // Cartesian product of the operator alternatives, each normalized through TsChain.
    if !ts_ops.is_empty() {
        let mut chains: Vec<String> = vec![String::new()];
        for alts in ts_ops {
            let mut next = Vec::new();
            for prefix in &chains {
                for alt in &alts {
                    next.push(format!("{prefix}{alt}"));
                }
            }
            chains = next;
        }
        for chunk in chains {
            let parsed = parse_op_chunk(&chunk).ok_or_else(bad)?;
            out.ts
                .push(crate::dataset::ts_ops::TsChain::from_ops(&parsed).prefix());
        }
    }
    Ok(out)
}

/// The kind of atom an operator prefix gives (`force_factor` for bare names in interactions).
fn atom_kind(ops: &Ops, force_factor: bool) -> AtomKind {
    if let Some(level) = ops.level {
        return AtomKind::FacLevel {
            level,
            base: ops.level_base,
            nobase: ops.nobase,
            omit: ops.omit,
        };
    }
    let factor = ops.factor_all
        || ops.base.is_some()
        || ops.nobase
        || ops.level_base
        || !ops.omit_levels.is_empty()
        || (force_factor && !ops.continuous && !ops.omit);
    if factor {
        let base = if ops.nobase {
            Base::Bn
        } else {
            ops.base.clone().unwrap_or(Base::Default)
        };
        AtomKind::FacAll {
            base,
            only: ops.only.clone(),
            omit: ops.omit_levels.clone(),
        }
    } else {
        AtomKind::Cont
    }
}

/// Compose an outer TS prefix string (`"L"`, `"L2"`, `"D"`) ahead of an existing canonical TS
/// prefix on an atom, rejecting `D`/`S` on factor atoms.
fn compose_fvcmd_ts(
    outer_ts: &str,
    inner_ts: &str,
    is_factor: bool,
    comp: &str,
) -> Result<String, SessionError> {
    if is_factor && (outer_ts.contains('D') || outer_ts.contains('S')) {
        return Err(syntax_err(format!(
            "{comp}: time-series difference or seasonal operator not allowed on factor variable"
        )));
    }
    if outer_ts.is_empty() {
        return Ok(inner_ts.to_string());
    }
    if inner_ts.is_empty() {
        return Ok(outer_ts.to_string());
    }
    let mut ops =
        parse_op_chunk(outer_ts).ok_or_else(|| syntax_err(format!("invalid operator `{comp}`")))?;
    ops.extend(
        parse_op_chunk(inner_ts).ok_or_else(|| syntax_err(format!("invalid operator `{comp}`")))?,
    );
    Ok(crate::dataset::ts_ops::TsChain::from_ops(&ops).prefix())
}

/// Apply an outer `<prefix>.` operator (plus one expanded TS chain) to an inner term inside
/// `<prefix>.(<terms>)`, matching black-box Stata 19.5 `fvexpand` / `_rmcoll` rules.
fn apply_fvcmd_prefix(
    ops: &Ops,
    outer_ts: &str,
    term: &Term,
    in_interaction_ctx: bool,
    comp: &str,
) -> Result<Vec<Term>, SessionError> {
    let has_factor_op = ops.factor_all
        || ops.base.is_some()
        || ops.nobase
        || ops.level_base
        || !ops.omit_levels.is_empty()
        || ops.level.is_some();
    let pfx_base = if ops.nobase {
        Some(Base::Bn)
    } else {
        ops.base.clone()
    };

    let term_all_cont = term.iter().all(|a| matches!(a.kind, AtomKind::Cont));

    let mut branches: Vec<Term> = vec![Vec::with_capacity(term.len())];
    for atom in term {
        match &atom.kind {
            AtomKind::Cont => {
                if atom.explicit_c {
                    let ts = compose_fvcmd_ts(outer_ts, &atom.ts, false, comp)?;
                    let next = Atom {
                        var: atom.var.clone(),
                        ts,
                        kind: AtomKind::Cont,
                        explicit_c: true,
                        omit: atom.omit || (ops.omit && in_interaction_ctx && term_all_cont),
                    };
                    for b in &mut branches {
                        b.push(next.clone());
                    }
                } else if atom.omit {
                    let ts = compose_fvcmd_ts(outer_ts, &atom.ts, false, comp)?;
                    let next = Atom {
                        var: atom.var.clone(),
                        ts,
                        kind: AtomKind::Cont,
                        explicit_c: has_factor_op || ops.continuous,
                        omit: if has_factor_op { false } else { atom.omit },
                    };
                    for b in &mut branches {
                        b.push(next.clone());
                    }
                } else {
                    let ts = compose_fvcmd_ts(outer_ts, &atom.ts, has_factor_op, comp)?;
                    let next_kind = if has_factor_op {
                        atom_kind(ops, in_interaction_ctx)
                    } else {
                        AtomKind::Cont
                    };
                    let next = Atom {
                        var: atom.var.clone(),
                        ts,
                        kind: next_kind,
                        explicit_c: ops.continuous,
                        omit: ops.omit && in_interaction_ctx,
                    };
                    for b in &mut branches {
                        b.push(next.clone());
                    }
                }
            }
            AtomKind::FacAll { base, only, omit } => {
                let ts = compose_fvcmd_ts(outer_ts, &atom.ts, true, comp)?;
                let next_kind = if let Some(lvl) = ops.level {
                    AtomKind::FacLevel {
                        level: lvl,
                        base: ops.level_base,
                        nobase: ops.nobase,
                        omit: ops.omit,
                    }
                } else {
                    let merged_base = match &pfx_base {
                        Some(pb) if *base != Base::Default && base != pb => {
                            return Err(syntax_err(format!(
                                "conflicting factor base specifications in `{comp}`"
                            )));
                        }
                        Some(pb) => pb.clone(),
                        None => base.clone(),
                    };
                    let merged_omit = if in_interaction_ctx && !omit.is_empty() {
                        omit.clone()
                    } else {
                        let mut m = omit.clone();
                        for &l in &ops.omit_levels {
                            if !m.iter().any(|x| (x - l).abs() < f64::EPSILON) {
                                m.push(l);
                            }
                        }
                        m
                    };
                    AtomKind::FacAll {
                        base: merged_base,
                        only: only.clone().or_else(|| ops.only.clone()),
                        omit: merged_omit,
                    }
                };
                let next = Atom {
                    var: atom.var.clone(),
                    ts,
                    kind: next_kind,
                    explicit_c: false,
                    omit: false,
                };
                for b in &mut branches {
                    b.push(next.clone());
                }
            }
            AtomKind::FacLevel {
                level,
                base,
                nobase,
                omit,
            } => {
                let ts = compose_fvcmd_ts(outer_ts, &atom.ts, true, comp)?;
                let mut extra_atoms: Vec<Atom> = Vec::new();
                let mut self_base = *base;
                let mut self_nobase = *nobase;
                let mut self_omit = *omit;

                if let Some(pl) = ops.level {
                    if (pl - *level).abs() > f64::EPSILON {
                        extra_atoms.push(Atom {
                            var: atom.var.clone(),
                            ts: ts.clone(),
                            kind: AtomKind::FacLevel {
                                level: pl,
                                base: !in_interaction_ctx,
                                nobase: false,
                                omit: ops.omit,
                            },
                            explicit_c: false,
                            omit: false,
                        });
                    } else {
                        self_base |= ops.level_base;
                        self_nobase |= ops.nobase;
                        self_omit |= ops.omit;
                    }
                } else if let Some(Base::Level(bl)) = pfx_base {
                    if (bl - *level).abs() > f64::EPSILON {
                        extra_atoms.push(Atom {
                            var: atom.var.clone(),
                            ts: ts.clone(),
                            kind: AtomKind::FacLevel {
                                level: bl,
                                base: !in_interaction_ctx,
                                nobase: false,
                                omit: false,
                            },
                            explicit_c: false,
                            omit: false,
                        });
                    } else if !*nobase {
                        self_base = true;
                    }
                }
                for &ol in &ops.omit_levels {
                    if (ol - *level).abs() > f64::EPSILON {
                        extra_atoms.push(Atom {
                            var: atom.var.clone(),
                            ts: ts.clone(),
                            kind: AtomKind::FacLevel {
                                level: ol,
                                base: !in_interaction_ctx,
                                nobase: false,
                                omit: in_interaction_ctx,
                            },
                            explicit_c: false,
                            omit: false,
                        });
                    } else {
                        self_omit = true;
                    }
                }

                let second_atom = Atom {
                    var: atom.var.clone(),
                    ts,
                    kind: AtomKind::FacLevel {
                        level: *level,
                        base: self_base,
                        nobase: self_nobase,
                        omit: self_omit,
                    },
                    explicit_c: false,
                    omit: false,
                };
                if !extra_atoms.is_empty() {
                    let mut next_branches =
                        Vec::with_capacity(branches.len() * (extra_atoms.len() + 1));
                    for b in branches {
                        for extra in &extra_atoms {
                            let mut b1 = b.clone();
                            b1.push(extra.clone());
                            next_branches.push(b1);
                        }
                        let mut b2 = b;
                        b2.push(second_atom.clone());
                        next_branches.push(b2);
                    }
                    branches = next_branches;
                } else {
                    for b in &mut branches {
                        b.push(second_atom.clone());
                    }
                }
            }
        }
    }
    Ok(branches)
}

/// `text` with every name that contains `~` replaced by the variable it stands for.
///
/// Black-box Stata 19.5: `~` matches any number of characters, none included, but exactly one
/// variable has to match, else r(111). Beside `*` or `?`, or at an end of a range, it is r(198).
pub(crate) fn expand_tildes(ds: &StataDataset, text: &str) -> Result<String, SessionError> {
    let in_word = |c: char| c.is_alphanumeric() || matches!(c, '_' | '~' | '*' | '?' | '-');
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(in_word) {
        let len = rest[start..].find(|c| !in_word(c));
        let end = len.map_or(rest.len(), |len| start + len);
        let word = &rest[start..end];
        out.push_str(&rest[..start]);
        rest = &rest[end..];
        if !word.contains('~') {
            out.push_str(word);
            continue;
        }
        if word.contains(['*', '?', '-']) {
            return Err(syntax_err(format!("{word} invalid name")));
        }
        let mut found = ds.variables().iter().filter(|v| tilde_match(word, &v.name));
        match (found.next(), found.next()) {
            (Some(var), None) => out.push_str(&var.name),
            (one, _) => {
                let problem = one.map_or("not found", |_| "ambiguous abbreviation");
                return Err(SessionError::runtime(111, format!("{word} {problem}")));
            }
        }
    }
    out.push_str(rest);
    Ok(out)
}

fn tilde_match(pattern: &str, name: &str) -> bool {
    let mut parts = pattern.split('~');
    let first = parts.next().unwrap_or("");
    let last = parts.next_back().unwrap_or("");
    let Some(mut inner) = name
        .strip_prefix(first)
        .and_then(|rest| rest.strip_suffix(last))
    else {
        return false;
    };
    for part in parts {
        let Some(at) = inner.find(part) else {
            return false;
        };
        inner = &inner[at + part.len()..];
    }
    true
}

struct ParseCtx<'a> {
    session: &'a StataSession,
    allow_fv: bool,
    allow_ts: bool,
}

/// Whether `text` is wrapped in one matching outer `(...)` pair (so `(a b)#(c d)` is `false`).
fn is_wrapped_in_parens(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
        return false;
    }
    let mut depth = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && idx + 1 < bytes.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

/// Whether `text` opens with a parenthesis that is never closed.
fn is_unclosed_group(text: &str) -> bool {
    text.starts_with('(') && text.matches('(').count() > text.matches(')').count()
}

impl ParseCtx<'_> {
    /// Resolve variable names of a bare name / range / wildcard / `(a b)` group.
    fn resolve_names(&self, text: &str) -> Result<Vec<String>, SessionError> {
        let unclosed = is_unclosed_group(text);
        let inner = if is_wrapped_in_parens(text) {
            &text[1..text.len() - 1]
        } else if unclosed {
            &text[1..]
        } else {
            text
        };
        let grouped = inner.len() < text.len();
        let mut out = Vec::new();
        for tok in split_items(inner) {
            if grouped {
                self.check_group_word(&tok)?;
            }
            let names = self.resolve_word(&tok);
            out.extend(names.map_err(|err| self.word_error(&tok, err))?);
        }
        if unclosed {
            return Err(self.unclosed_error());
        }
        Ok(out)
    }

    fn resolve_word(&self, word: &str) -> Result<Vec<String>, SessionError> {
        let word = if word == "_all" { "*" } else { word };
        if word.contains(['-', '*', '?', '~']) {
            expand_varlist(self.session, word, VarlistRules::default())
        } else {
            Ok(vec![resolve_var_abbrev(self.session, word)?])
        }
    }

    /// The failure of a word that names no variables. Black-box Stata 19.5: the name in front of a
    /// character that no name has is looked up first, r(111), and only then is the character
    /// wrong: r(101) for `[` and `=`, r(198) for the rest and for a `-` without a name.
    fn word_error(&self, word: &str, not_found: SessionError) -> SessionError {
        let in_name = |c: char| c.is_alphanumeric() || "_*?~-".contains(c);
        let (name, rest) = word.split_at(word.find(|c| !in_name(c)).unwrap_or(word.len()));
        // A name keeps only a group that it may not have (`pol()`).
        if rest.starts_with('(') {
            return syntax_err(format!("{word} invalid name"));
        }
        let first = name.split('-').next().unwrap_or("");
        let dangling = name.split('-').any(str::is_empty);
        let known = |name: &str| self.resolve_word(name).is_ok();
        if !first.is_empty()
            && !first.starts_with(|c: char| c.is_ascii_digit())
            && !(known(first) && (dangling || known(name)))
        {
            // A range that runs backwards does not find its last variable either.
            return match not_found.rc() {
                198 => SessionError::runtime(111, format!("variable {name} not found")),
                _ => not_found,
            };
        }
        match rest.starts_with(['[', '=']) {
            true => SessionError::runtime(101, format!("{rest} not allowed")),
            false => syntax_err(format!("{word} invalid name")),
        }
    }

    fn check_group_word(&self, word: &str) -> Result<(), SessionError> {
        match is_reserved_word(word) {
            true => Err(self.unclosed_error()),
            false => Ok(()),
        }
    }

    fn unclosed_error(&self) -> SessionError {
        let code = if self.allow_fv { 132 } else { 198 };
        SessionError::runtime(code, "too many '(' or '['")
    }

    fn operand(&self, comp: &str, in_interaction: bool) -> Result<Vec<Term>, SessionError> {
        let comp = comp.trim();
        if comp.is_empty() {
            return Err(syntax_err("invalid varlist"));
        }
        // `(i.a i.b)`, `(c.x h#c.z)`, `((h g))`: parenthesized group of arbitrary nested terms.
        if is_wrapped_in_parens(comp) && last_top_dot(comp).is_none() {
            let mut out = Vec::new();
            for tok in split_items(&comp[1..comp.len() - 1]) {
                self.check_group_word(&tok)?;
                out.extend(self.item_in(&tok, in_interaction)?);
            }
            return Ok(out);
        }
        if is_unclosed_group(comp) {
            for tok in split_items(&comp[1..]) {
                self.item_in(&tok, in_interaction)?;
            }
            return Err(self.unclosed_error());
        }
        let (ops_text, names_text) = match last_top_dot(comp) {
            Some(dot) => (&comp[..dot], &comp[dot + 1..]),
            None => ("", comp),
        };
        if comp.starts_with('.') || names_text.starts_with(|c: char| c.is_ascii_digit()) {
            return Err(syntax_err(format!("{comp} invalid name")));
        }
        let ops = parse_ops(ops_text)?;
        let kind = atom_kind(&ops, in_interaction);
        if (!matches!(kind, AtomKind::Cont)
            || ops.omit && !ops_text.is_empty() && ops.ts.is_empty())
            && !self.allow_fv
            && (!matches!(kind, AtomKind::Cont) || ops.continuous || ops.omit)
        {
            return Err(SessionError::runtime(
                101,
                "factor-variable operators not allowed",
            ));
        }
        if !self.allow_fv && (ops.continuous || ops.omit || in_interaction) {
            return Err(SessionError::runtime(
                101,
                "factor-variable operators not allowed",
            ));
        }
        if !ops.ts.is_empty() {
            if !self.allow_ts {
                return Err(SessionError::runtime(
                    101,
                    "time-series operators not allowed",
                ));
            }
            resolve_layout(self.session.dataset())?;
        }
        // `<prefix>.(<terms>)` when `<terms>` contains interactions, nested groups, or inner
        // operators (e.g. `i.(g#h)`, `i.(g#c.x)`, `L.(g#h)`, `L(1/2).(c.x#c.z)`, `ib1.(g#h)`).
        if !ops_text.is_empty()
            && is_wrapped_in_parens(names_text)
            && names_text[1..names_text.len() - 1].contains(['#', '(', '.'])
        {
            let inner = &names_text[1..names_text.len() - 1];
            let chains = if ops.ts.is_empty() {
                vec![String::new()]
            } else {
                ops.ts.clone()
            };
            let mut out = Vec::new();
            for tok in split_items(inner) {
                self.check_group_word(&tok)?;
                let inner_in_interaction = if !tok.contains('#') && (ops.continuous || ops.omit) {
                    false
                } else {
                    in_interaction
                };
                let sub_terms = self.item_in_with_flags(&tok, inner_in_interaction)?;
                // Emit in term-major order across TS numlist chains (matching Stata 19.5
                // `L(1/2).(g##c.x)`).
                for (term, is_double_main) in &sub_terms {
                    let term_in_interaction = if *is_double_main {
                        in_interaction
                    } else {
                        in_interaction || term.len() > 1
                    };
                    for chain in &chains {
                        let applied =
                            apply_fvcmd_prefix(&ops, chain, term, term_in_interaction, comp)?;
                        for t in applied {
                            if *is_double_main {
                                out.push(strip_fvcmd_explicit_omits(&t));
                            } else {
                                out.push(t);
                            }
                        }
                    }
                }
            }
            return Ok(out);
        }
        if !ops.ts.is_empty()
            && !matches!(kind, AtomKind::Cont)
            && ops.ts.iter().any(|p| p.contains('D') || p.contains('S'))
        {
            return Err(syntax_err(format!(
                "{comp}: time-series difference or seasonal operator not allowed on factor variable"
            )));
        }
        let names = self.resolve_names(names_text)?;
        let chains = if ops.ts.is_empty() {
            vec![String::new()]
        } else {
            ops.ts.clone()
        };
        let mut out = Vec::new();
        for name in names {
            for chain in &chains {
                out.push(vec![Atom {
                    var: name.clone(),
                    ts: chain.clone(),
                    kind: kind.clone(),
                    explicit_c: ops.continuous,
                    omit: ops.omit && matches!(kind, AtomKind::Cont),
                }]);
            }
        }
        Ok(out)
    }

    /// One `#`-chain: the cartesian product of its operands (first outermost).
    fn part(&self, part: &str, force_factor: bool) -> Result<Vec<Term>, SessionError> {
        let comps = split_top(part, "#");
        let interaction = comps.len() > 1 || force_factor;
        let mut terms: Vec<Term> = vec![Vec::new()];
        for comp in comps {
            let sub_terms = self.operand(&comp, interaction)?;
            let mut next = Vec::new();
            for t in &terms {
                for sub in &sub_terms {
                    let mut t2 = t.clone();
                    t2.extend(sub.iter().cloned());
                    next.push(t2);
                }
            }
            terms = next;
        }
        Ok(terms)
    }

    fn item(&self, item: &str) -> Result<Vec<Term>, SessionError> {
        self.item_in(item, false)
    }

    fn item_in(&self, item: &str, in_interaction: bool) -> Result<Vec<Term>, SessionError> {
        Ok(self
            .item_in_with_flags(item, in_interaction)?
            .into_iter()
            .map(|(t, _)| t)
            .collect())
    }

    fn item_in_with_flags(
        &self,
        item: &str,
        in_interaction: bool,
    ) -> Result<Vec<(Term, bool)>, SessionError> {
        let parts = split_top(item, "##");
        if parts.len() == 1 {
            return Ok(self
                .part(item, in_interaction)?
                .into_iter()
                .map(|t| (t, false))
                .collect());
        }
        if !self.allow_fv {
            return Err(SessionError::runtime(
                101,
                "factor-variable operators not allowed",
            ));
        }
        let mut raw_list: Vec<Term> = Vec::new();
        let mut emitted: Vec<(Term, bool)> = Vec::new();
        for part in parts {
            let prev = raw_list.clone();
            for t in self.part(&part, true)? {
                raw_list.push(t.clone());
                emitted.push((strip_fvcmd_explicit_omits(&t), true));
                for e in &prev {
                    let mut joined = e.clone();
                    joined.extend(t.iter().cloned());
                    raw_list.push(joined.clone());
                    emitted.push((joined, false));
                }
            }
        }
        Ok(emitted)
    }

    fn parse(&self, text: &str) -> Result<Vec<Term>, SessionError> {
        let text = join_range_spacing(text);
        let text = expand_tildes(self.session.dataset(), &text)?;
        let items = split_items(&text);
        if let Some(item) = items.iter().find(|item| has_second_group(item)) {
            return Err(syntax_err(format!("{item} invalid name")));
        }
        let mut out = Vec::new();
        for item in items {
            out.extend(self.item_in(&item, false)?);
        }
        Ok(out)
    }
}

// =============================================================================================
// Expansion
// =============================================================================================

/// One component of an expanded term.
#[derive(Debug, Clone, PartialEq)]
struct Comp {
    var: String,
    ts: String,
    /// Factor level (`None`: continuous).
    level: Option<f64>,
    base: bool,
    bn: bool,
    omit: bool,
}

impl Comp {
    fn render(&self, interaction: bool) -> String {
        match self.level {
            Some(level) => {
                let mut flags = String::new();
                if self.base {
                    flags.push('b');
                }
                if self.bn {
                    flags.push_str(if self.base { "n" } else { "bn" });
                }
                if self.omit {
                    flags.push('o');
                }
                format!("{}{flags}{}.{}", fmt_level(level), self.ts, self.var)
            }
            None => {
                let o = if self.omit { "o" } else { "" };
                if interaction {
                    format!("c{o}{}.{}", self.ts, self.var)
                } else if o.is_empty() && self.ts.is_empty() {
                    self.var.clone()
                } else {
                    format!("{o}{}.{}", self.ts, self.var)
                }
            }
        }
    }
}

fn fmt_level(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// An expanded term (`1.a#c.x`).
#[derive(Debug, Clone)]
struct ExpTerm {
    comps: Vec<Comp>,
    /// Index of the factor main-effect group the term belongs to (`_rmcoll` compact form).
    group: Option<usize>,
}

impl ExpTerm {
    fn render(&self) -> String {
        let interaction = self.comps.len() > 1;
        self.comps
            .iter()
            .map(|c| c.render(interaction))
            .collect::<Vec<_>>()
            .join("#")
    }

    fn is_plain_var(&self) -> bool {
        self.comps.len() == 1
            && self.comps[0].level.is_none()
            && self.comps[0].ts.is_empty()
            && !self.comps[0].omit
    }

    /// `true` for a term that is omitted or a base (all-factor, all-base) term.
    fn is_omitted(&self) -> bool {
        self.comps.iter().any(|c| c.omit)
            || (self.comps.iter().all(|c| c.level.is_some())
                && self.comps.iter().all(|c| c.base && !c.bn))
    }

    fn mark_omitted(&mut self) {
        for c in &mut self.comps {
            if !c.base {
                c.omit = true;
            }
        }
    }
}

/// The cells of a column (`None` = missing, or not a number).
fn finite_values(column: &ColumnData) -> Vec<Option<f64>> {
    fn of<P: PackedNum>(cells: &PackedCol<P>) -> Vec<Option<f64>> {
        cells.iter().map(|cell| cell.finite_f64()).collect()
    }
    match column {
        ColumnData::Byte(cells) => of(cells),
        ColumnData::Int(cells) => of(cells),
        ColumnData::Long(cells) => of(cells),
        ColumnData::Float(cells) => of(cells),
        ColumnData::Double(cells) => of(cells),
        ColumnData::Str(_) | ColumnData::StrL(_) => vec![None; column.len()],
    }
}

/// Per-variable (or TS-operated variable) values over all observations (`None` = missing).
fn atom_numeric_values(
    session: &StataSession,
    var: &str,
    ts: &str,
) -> Result<Vec<Option<f64>>, SessionError> {
    Ok(finite_values(&*atom_column(session, var, ts)?))
}

/// The column of a numeric variable, or its values under the time-series operators `ts`.
fn atom_column<'a>(
    session: &'a StataSession,
    var: &str,
    ts: &str,
) -> Result<Cow<'a, ColumnData>, SessionError> {
    let ds = session.dataset();
    let v = ds
        .variable(var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?;
    if v.storage_type().is_string() {
        return Err(SessionError::runtime(
            109,
            format!("{var}: string variable"),
        ));
    }
    if ts.is_empty() {
        return Ok(Cow::Borrowed(v.data()));
    }
    let parsed = crate::dataset::ts_ops::parse_ts_varname(&format!("{ts}.{var}"))
        .ok_or_else(|| syntax_err(format!("{ts}.{var}: invalid")))?;
    Ok(Cow::Owned(ts_column(ds, &parsed)?))
}

/// The number of rows with each factor level.
#[derive(Default)]
struct LevelCounts {
    /// The counts of the levels 0, 1, 2, ...
    small: Vec<usize>,
    /// The counts of the levels from [`Self::SMALL`] on.
    large: BTreeMap<i64, usize>,
}

impl LevelCounts {
    /// Levels below this number are counted in a table.
    const SMALL: usize = 65_536;

    /// Counts the cells in the sample. False if one is negative or not a whole number.
    fn add<P: PackedNum>(&mut self, cells: &[P], sample: &[bool]) -> bool {
        const BLOCK: usize = 64;
        for (cells, sample) in cells.chunks(BLOCK).zip(sample.chunks(BLOCK)) {
            // One group of many leaves most blocks empty.
            if !sample.iter().fold(false, |any, &used| any | used) {
                continue;
            }
            for (cell, _) in cells.iter().zip(sample).filter(|(_, used)| **used) {
                let Some(x) = cell.finite_f64() else {
                    continue;
                };
                let level = x as usize;
                if level < Self::SMALL && level as f64 == x {
                    if level >= self.small.len() {
                        self.small.resize(level + 1, 0);
                    }
                    self.small[level] += 1;
                } else if x < 0.0 || x.fract() != 0.0 {
                    return false;
                } else {
                    *self.large.entry(x as i64).or_default() += 1;
                }
            }
        }
        true
    }
}

/// Sorted distinct factor levels of `var` (with optional TS prefix `ts`) over `sample`
/// (`r(452)` for negative / noninteger).
fn factor_levels(
    session: &StataSession,
    var: &str,
    ts: &str,
    sample: &[bool],
) -> Result<(Vec<f64>, Vec<usize>), SessionError> {
    let mut counts = LevelCounts::default();
    let are_levels = match &*atom_column(session, var, ts)? {
        ColumnData::Byte(cells) => counts.add(cells, sample),
        ColumnData::Int(cells) => counts.add(cells, sample),
        ColumnData::Long(cells) => counts.add(cells, sample),
        ColumnData::Float(cells) => counts.add(cells, sample),
        ColumnData::Double(cells) => counts.add(cells, sample),
        ColumnData::Str(_) | ColumnData::StrL(_) => true,
    };
    if !are_levels {
        return Err(SessionError::runtime(
            452,
            format!("factor variables may not contain noninteger or negative values: {var}"),
        ));
    }
    let small = counts.small.into_iter().enumerate();
    let small = small.filter(|&(_, count)| count > 0);
    let levels = small.map(|(level, count)| (level as f64, count));
    let large = counts.large.into_iter();
    let levels = levels.chain(large.map(|(level, count)| (level as f64, count)));
    Ok(levels.unzip())
}

/// Strip explicit omission marks from a `##` main-effect term (`o1.g` -> `i.g`, `co.x` -> `c.x`),
/// matching Stata 19.5 (`o1.g##o1.h` and `o1.(g##h)` keep `1.g` and `1.h` un-omitted).
fn strip_fvcmd_explicit_omits(term: &Term) -> Term {
    term.iter()
        .map(|a| {
            let kind = match &a.kind {
                AtomKind::Cont => AtomKind::Cont,
                AtomKind::FacAll { base, only, .. } => AtomKind::FacAll {
                    base: base.clone(),
                    only: only.clone(),
                    omit: Vec::new(),
                },
                AtomKind::FacLevel {
                    level,
                    base,
                    nobase,
                    ..
                } => AtomKind::FacLevel {
                    level: *level,
                    base: *base,
                    nobase: *nobase,
                    omit: false,
                },
            };
            Atom {
                var: a.var.clone(),
                ts: a.ts.clone(),
                kind,
                explicit_c: a.explicit_c,
                omit: false,
            }
        })
        .collect()
}

/// `(level, base, bn, display_omit, explicit_omit)` for one factor level of an atom.
type AtomLevelInfo = (f64, bool, bool, bool, bool);

/// Factor levels of one atom with their `(level, base, bn, display_omit, explicit_omit)` flags.
fn atom_levels(
    session: &StataSession,
    atom: &Atom,
    sample: &[bool],
) -> Result<Vec<AtomLevelInfo>, SessionError> {
    match &atom.kind {
        AtomKind::Cont => Ok(Vec::new()),
        AtomKind::FacLevel {
            level,
            base,
            nobase,
            omit,
        } => {
            factor_levels(session, &atom.var, &atom.ts, sample)?;
            let is_base = *base && !*nobase;
            Ok(vec![(*level, is_base, *nobase, *omit, *omit || is_base)])
        }
        AtomKind::FacAll { base, only, omit } => {
            let (mut levels, mut counts) = factor_levels(session, &atom.var, &atom.ts, sample)?;
            if let Some(only) = only {
                let keep: Vec<bool> = levels.iter().map(|l| only.contains(l)).collect();
                let mut i = 0;
                levels.retain(|_| {
                    i += 1;
                    keep[i - 1]
                });
                let mut j = 0;
                counts.retain(|_| {
                    j += 1;
                    keep[j - 1]
                });
            }
            if levels.is_empty() {
                return Ok(vec![(0.0, false, false, false, false)]);
            }
            let base_level = match base {
                Base::Bn => None,
                Base::Level(v) => {
                    if !levels.contains(v) {
                        let pos = levels.partition_point(|l| l < v);
                        levels.insert(pos, *v);
                    }
                    Some(*v)
                }
                _ if levels.len() == 1 => None,
                Base::Default | Base::First => Some(levels[0]),
                Base::Nth(k) => Some(*k.checked_sub(1).and_then(|k| levels.get(k)).ok_or_else(
                    || SessionError::runtime(175, format!("factor level #{k} out of range")),
                )?),
                Base::Last => levels.last().copied(),
                Base::Freq => {
                    let mut best = 0usize;
                    for (i, c) in counts.iter().enumerate() {
                        if *c > counts[best] {
                            best = i;
                        }
                    }
                    Some(levels[best])
                }
            };
            Ok(levels
                .iter()
                .enumerate()
                .map(|(i, &l)| {
                    let is_base = base_level == Some(l);
                    let bn = matches!(base, Base::Bn) && i == 0;
                    let explicit_omit = omit.contains(&l);
                    (l, is_base, bn, explicit_omit && !is_base, explicit_omit)
                })
                .collect())
        }
    }
}

/// Signature of a term for structural omission: sorted `(var, ts, factor)`.
fn signature(comps: &[(String, String, bool)]) -> Vec<(String, String, bool)> {
    let mut s = comps.to_vec();
    s.sort();
    s.dedup();
    s
}

/// The cells of an interaction that have an observation in the sample. The rows are read once, and
/// only as far as an answer needs them.
struct FilledCells<'a> {
    /// The values of each factor variable, in the order of the interaction.
    values: Vec<Vec<Option<f64>>>,
    sample: &'a [bool],
    seen: HashSet<Vec<u64>>,
    next_row: usize,
}

impl<'a> FilledCells<'a> {
    fn new(values: Vec<Vec<Option<f64>>>, sample: &'a [bool]) -> Self {
        Self {
            values,
            sample,
            seen: HashSet::new(),
            next_row: 0,
        }
    }

    /// Whether some row has these levels, one for each factor variable.
    fn contains(&mut self, levels: &[f64]) -> bool {
        let wanted: Vec<u64> = levels.iter().map(|&level| level_key(level)).collect();
        if self.seen.contains(&wanted) {
            return true;
        }
        let mut cell = Vec::with_capacity(wanted.len());
        while self.next_row < self.sample.len() {
            let row = self.next_row;
            self.next_row += 1;
            if !self.sample[row] {
                continue;
            }
            cell.clear();
            cell.extend(self.values.iter().map_while(|v| v[row].map(level_key)));
            if cell.len() < self.values.len() || self.seen.contains(&cell) {
                continue;
            }
            self.seen.insert(cell.clone());
            if cell == wanted {
                return true;
            }
        }
        false
    }
}

/// Equal numbers have equal keys.
fn level_key(level: f64) -> u64 {
    (level + 0.0).to_bits()
}

struct Expansion {
    terms: Vec<ExpTerm>,
    fvops: bool,
    tsops: bool,
}

/// Expand parsed terms over `sample` (fvexpand semantics).
fn expand_terms(
    session: &StataSession,
    terms: Vec<Term>,
    sample: &[bool],
) -> Result<Expansion, SessionError> {
    let mut fvops = false;
    let mut tsops = false;
    for t in &terms {
        if t.len() > 1 {
            fvops = true;
        }
        for a in t {
            if a.is_factor() || a.omit {
                fvops = true;
            }
            if !a.ts.is_empty() {
                tsops = true;
            }
        }
    }

    // Collapse repeated factor variables inside an interaction (`i.a#i.a` is `i.a`) and put the
    // factor components first.
    let terms: Vec<Term> = terms
        .into_iter()
        .map(|t| {
            let mut out: Term = Vec::new();
            for a in t {
                if a.is_factor()
                    && out
                        .iter()
                        .any(|b: &Atom| b.is_factor() && b.var == a.var && b.ts == a.ts)
                {
                    continue;
                }
                out.push(a);
            }
            let (mut f, c): (Vec<Atom>, Vec<Atom>) = out.into_iter().partition(Atom::is_factor);
            f.extend(c);
            f
        })
        .collect();

    // Merge factor main effects of the same variable (first occurrence keeps the position).
    enum Entry {
        Main {
            key: (String, String),
            atoms: Vec<Atom>,
        },
        Other(Term),
    }
    let mut entries: Vec<Entry> = Vec::new();
    for t in terms {
        if t.len() == 1 && t[0].is_factor() {
            let key = (t[0].var.clone(), t[0].ts.clone());
            if let Some(Entry::Main { atoms, .. }) = entries
                .iter_mut()
                .find(|e| matches!(e, Entry::Main { key: k, .. } if *k == key))
            {
                atoms.push(t[0].clone());
                continue;
            }
            entries.push(Entry::Main {
                key,
                atoms: vec![t[0].clone()],
            });
        } else {
            entries.push(Entry::Other(t));
        }
    }

    // Presence signatures of every written term.
    let mut present: BTreeSet<Vec<(String, String, bool)>> = BTreeSet::new();
    for e in &entries {
        let sig: Vec<(String, String, bool)> = match e {
            Entry::Main { key, .. } => vec![(key.0.clone(), key.1.clone(), true)],
            Entry::Other(t) => t
                .iter()
                .map(|a| (a.var.clone(), a.ts.clone(), a.is_factor()))
                .collect(),
        };
        present.insert(signature(&sig));
    }

    let mut out: Vec<ExpTerm> = Vec::new();
    let mut group_id = 0usize;
    for e in entries {
        match e {
            Entry::Main { key, atoms } => {
                let explicit: Vec<&Atom> = atoms
                    .iter()
                    .filter(|a| matches!(a.kind, AtomKind::FacLevel { .. }))
                    .collect();
                let levels: Vec<AtomLevelInfo> = if explicit.is_empty() {
                    atom_levels(session, &atoms[0], sample)?
                } else {
                    let mut lv: Vec<AtomLevelInfo> = Vec::new();
                    for a in &explicit {
                        for l in atom_levels(session, a, sample)? {
                            if !lv.iter().any(|x| x.0 == l.0) {
                                lv.push(l);
                            }
                        }
                    }
                    lv.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let any_flag = lv.iter().any(|l| l.1 || l.2);
                    if lv.len() >= 2 && !any_flag {
                        lv[0].1 = true;
                    }
                    lv
                };
                let (data_levels, _) = factor_levels(session, &key.0, &key.1, sample)?;
                for (level, base, bn, omit, _) in levels {
                    let empty = !explicit.is_empty() && !data_levels.contains(&level);
                    let mut comp = Comp {
                        var: key.0.clone(),
                        ts: key.1.clone(),
                        level: Some(level),
                        base,
                        bn,
                        omit,
                    };
                    if empty && !base {
                        comp.omit = true;
                    }
                    out.push(ExpTerm {
                        comps: vec![comp],
                        group: Some(group_id),
                    });
                }
                group_id += 1;
            }
            Entry::Other(t) => {
                let has_factor_atom = t.iter().any(Atom::is_factor);
                let mut cells: Vec<Vec<(Comp, bool, bool)>> = vec![Vec::new()];
                for a in &t {
                    let is_fl = matches!(a.kind, AtomKind::FacLevel { .. });
                    let options: Vec<(Comp, bool, bool)> = if a.is_factor() {
                        atom_levels(session, a, sample)?
                            .into_iter()
                            .map(|(level, base, bn, omit, explicit_omit)| {
                                (
                                    Comp {
                                        var: a.var.clone(),
                                        ts: a.ts.clone(),
                                        level: Some(level),
                                        base,
                                        bn,
                                        omit,
                                    },
                                    explicit_omit,
                                    is_fl,
                                )
                            })
                            .collect()
                    } else {
                        if session.dataset().variable(&a.var).is_none() {
                            return Err(SessionError::runtime(
                                111,
                                format!("variable {} not found", a.var),
                            ));
                        }
                        vec![(
                            Comp {
                                var: a.var.clone(),
                                ts: a.ts.clone(),
                                level: None,
                                base: false,
                                bn: false,
                                omit: a.omit,
                            },
                            a.omit,
                            false,
                        )]
                    };
                    let mut next = Vec::new();
                    for cell in &cells {
                        for o in &options {
                            let mut c2 = cell.clone();
                            c2.push(o.clone());
                            next.push(c2);
                        }
                    }
                    cells = next;
                }
                let factor_values: Vec<Vec<Option<f64>>> = t
                    .iter()
                    .filter(|a| a.is_factor())
                    .map(|a| atom_numeric_values(session, &a.var, &a.ts))
                    .collect::<Result<_, SessionError>>()?;
                let mut filled = FilledCells::new(factor_values, sample);
                for mut raw_cell in cells {
                    if raw_cell.len() > 1 && has_factor_atom {
                        // Black-box Stata 19.5: inside a factor interaction, an explicit omit
                        // (`o#.`, `1o.`, `0b.`, `co.`) omits a cell ONLY when EVERY component in
                        // the cell is explicitly omitted (e.g. `o1.(g#h)` omits only `1o.g#1o.h`,
                        // `o1.g#i.h` omits none, `0b.(g#h)` omits `0o.g#0o.h`).
                        let all_explicit_omitted = raw_cell.iter().all(|(_, eo, _)| *eo);
                        if all_explicit_omitted {
                            for (c, _, is_fl) in &mut raw_cell {
                                if *is_fl && c.base {
                                    c.base = false;
                                    c.omit = true;
                                } else if !c.base {
                                    c.omit = true;
                                }
                            }
                        } else {
                            for (c, _, is_fl) in &mut raw_cell {
                                c.omit = false;
                                if *is_fl
                                    && c.base
                                    && !present.contains(&vec![(c.var.clone(), c.ts.clone(), true)])
                                {
                                    c.base = false;
                                }
                            }
                        }
                    }
                    let comps: Vec<Comp> = raw_cell.into_iter().map(|(c, _, _)| c).collect();
                    let mut term = ExpTerm { comps, group: None };
                    if term.comps.len() > 1 {
                        // Structural omission: dropping the base components leaves a term
                        // that is itself in the varlist.
                        let rest: Vec<(String, String, bool)> = term
                            .comps
                            .iter()
                            .filter(|c| !(c.level.is_some() && c.base && !c.bn))
                            .map(|c| (c.var.clone(), c.ts.clone(), c.level.is_some()))
                            .collect();
                        let has_base = rest.len() < term.comps.len();
                        if has_base && !rest.is_empty() && present.contains(&signature(&rest)) {
                            term.mark_omitted();
                        }
                        // Empty cells.
                        let levels: Vec<f64> = term.comps.iter().filter_map(|c| c.level).collect();
                        if levels.len() >= 2 && !filled.contains(&levels) {
                            term.mark_omitted();
                        }
                    }
                    out.push(term);
                }
            }
        }
    }
    Ok(Expansion {
        terms: out,
        fvops,
        tsops,
    })
}

/// Parse `varlist [if] [in] [weight]` with options, returning the varlist text, sample mask,
/// and options text.
fn varlist_and_sample(
    session: &StataSession,
    rest: &str,
) -> Result<
    (
        String,
        Vec<bool>,
        String,
        Option<crate::estimation::sample::WeightSpec>,
    ),
    SessionError,
> {
    let (main, opts) = split_options(rest);
    let (main, weight) = crate::estimation::sample::extract_weight_clause(main)?;
    let (vars, if_expr, in_range) = extract_if_in(&main)?;
    let n = session.dataset().n_obs();
    let sample = if n == 0 {
        Vec::new()
    } else {
        eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?
    };
    Ok((vars, sample, opts.to_string(), weight))
}

// =============================================================================================
// fvexpand
// =============================================================================================

/// `rest` with the ranges of its list joined, up to a qualifier, a weight or an option.
fn join_list_ranges(rest: &str) -> String {
    let mut end = 0;
    let mut dangling = false;
    for word in rest.split_inclusive(char::is_whitespace) {
        let text = word.trim_end();
        if !dangling && is_reserved_word(text) || text.contains(['[', ',', '"']) {
            break;
        }
        if !text.is_empty() {
            dangling = text.ends_with('-');
        }
        end += word.len();
    }
    join_range_spacing(&rest[..end]) + &rest[end..]
}

/// Check the list in front of the first word that starts with `if`, `in` or `using`, and that word.
///
/// Black-box Stata 19.5: the list ends there and is looked up first, r(111) for `nosuch in`. What
/// follows has to be a qualifier: r(198) for `in-x` and `in#x`, r(101) for any `using`. Behind the
/// `-` of a range the word is a name.
fn check_reserved_words(ctx: &ParseCtx, rest: &str) -> Result<(), SessionError> {
    let items = split_items(rest);
    let found = items.iter().enumerate().find(|(at, item)| {
        is_reserved_word(item) && !(*at > 0 && items[at - 1].ends_with('-') || item.contains(','))
    });
    let Some((at, word)) = found else {
        return Ok(());
    };
    let list = items[..at].join(" ");
    if list.contains(['[', ',', '"']) {
        return Ok(());
    }
    ctx.parse(&list)?;
    if word.starts_with("using") {
        return Err(SessionError::runtime(101, "using not allowed"));
    }
    if word.starts_with("in") && word.len() > 2 {
        return Err(syntax_err("invalid 'in'"));
    }
    Ok(())
}

fn exec_fvexpand(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let ctx = ParseCtx {
        session,
        allow_fv: true,
        allow_ts: true,
    };
    check_reserved_words(&ctx, rest)?;
    // The `in` of `x - in` is the end of a range.
    let (vars, sample, opts, _) = varlist_and_sample(session, &join_list_ranges(rest))?;
    if !opts.trim().is_empty() {
        return Err(syntax_err("options not allowed"));
    }
    let terms = ctx.parse(&vars)?;
    let exp = expand_terms(session, terms, &sample)?;
    let list = exp
        .terms
        .iter()
        .map(ExpTerm::render)
        .collect::<Vec<_>>()
        .join(" ");
    let r = session.r_returns_mut();
    r.clear();
    r.set_macro("varlist", list);
    if exp.fvops {
        r.set_macro("fvops", "true");
    }
    if exp.tsops {
        r.set_macro("tsops", "true");
    }
    Ok(())
}

// =============================================================================================
// _iv_parse
// =============================================================================================

/// The `fvexpand` rendering of `text` over every observation (empty for empty `text`).
fn fv_expand_text(session: &StataSession, text: &str) -> Result<String, SessionError> {
    if text.trim().is_empty() {
        return Ok(String::new());
    }
    let sample = vec![true; session.dataset().n_obs()];
    let ctx = ParseCtx {
        session,
        allow_fv: true,
        allow_ts: true,
    };
    let terms = ctx.parse(text)?;
    let exp = expand_terms(session, terms, &sample)?;
    Ok(exp
        .terms
        .iter()
        .map(ExpTerm::render)
        .collect::<Vec<_>>()
        .join(" "))
}

/// `_iv_parse depvar [varlist] (endog = inst) [varlist] [if] [in] [weight] [, options]`: split
/// an IV command line into `s(lhs)`, `s(endog)`, `s(exog)` (every regressor outside the
/// parentheses) and `s(inst)`, each expanded like `fvexpand` (abbreviations, wildcards, factor
/// levels), and `s(zero)`, the qualifiers and options. Black-box Stata 19.5: `s(zero)` is the
/// rest of the line from its first `if` / `in` / `[` / `,` token, re-joined as that token, a
/// blank, and the original text after it (`,  ranks(5)`, `if  x>0`, `[ aw=w]`); a line without
/// a parenthesized group has every regressor exogenous; a missing dependent variable is r(101),
/// an empty side of `=` r(102), and a group without `=` or a second group r(198).
fn exec_iv_parse(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let text = rest.trim();
    // The varlist part ends at the first top-level `if` / `in` word, `[`, or `,`.
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut quoted = false;
    let mut cut = text.len();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'"' => quoted = !quoted,
            b'(' if !quoted => depth += 1,
            b')' if !quoted => depth = depth.saturating_sub(1),
            b',' | b'[' if !quoted && depth == 0 => {
                cut = i;
                break;
            }
            _ if !quoted
                && depth == 0
                && (i == 0 || bytes[i - 1].is_ascii_whitespace())
                && (text[i..].starts_with("if") || text[i..].starts_with("in"))
                && bytes.get(i + 2).is_none_or(|c| c.is_ascii_whitespace()) =>
            {
                cut = i;
                break;
            }
            _ => {}
        }
        i += 1;
    }
    let (varpart, remainder) = (&text[..cut], &text[cut..]);
    let mut lhs: Option<String> = None;
    let mut exog: Vec<String> = Vec::new();
    let mut groups: Vec<(String, String)> = Vec::new();
    let mut chars = varpart.char_indices().peekable();
    while let Some(&(start, c)) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if c == '(' {
            let mut level = 0usize;
            let mut end = varpart.len();
            for (j, ch) in varpart[start..].char_indices() {
                match ch {
                    '(' => level += 1,
                    ')' => {
                        level -= 1;
                        if level == 0 {
                            end = start + j;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if lhs.is_none() {
                return Err(SessionError::runtime(101, "varlist required"));
            }
            let inner = &varpart[(start + 1).min(end)..end];
            let Some((endog, inst)) = inner.split_once('=') else {
                return Err(syntax_err("equals sign required"));
            };
            groups.push((endog.trim().to_string(), inst.trim().to_string()));
            while let Some(&(j, _)) = chars.peek() {
                if j > end {
                    break;
                }
                chars.next();
            }
            continue;
        }
        let end = varpart[start..]
            .find(|ch: char| ch.is_whitespace() || ch == '(')
            .map_or(varpart.len(), |k| start + k);
        let word = varpart[start..end].to_string();
        if lhs.is_none() {
            lhs = Some(word);
        } else {
            exog.push(word);
        }
        while let Some(&(j, _)) = chars.peek() {
            if j >= end {
                break;
            }
            chars.next();
        }
    }
    let Some(lhs) = lhs else {
        return Err(SessionError::runtime(101, "varlist required"));
    };
    // Black-box Stata 19.5: `s()` is cleared once the depvar and the `=` are found, so the
    // later errors (a second group, an empty side) leave it empty.
    session.s_returns_mut().clear();
    if groups.len() > 1 {
        return Err(syntax_err("only one parenthesized varlist allowed"));
    }
    let group = groups.pop();
    if group
        .as_ref()
        .is_some_and(|(endog, inst)| endog.is_empty() || inst.is_empty())
    {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    let lhs = fv_expand_text(session, &lhs)?;
    let exog = fv_expand_text(session, &exog.join(" "))?;
    let (endog, inst) = match &group {
        Some((endog, inst)) => (
            fv_expand_text(session, endog)?,
            fv_expand_text(session, inst)?,
        ),
        None => (String::new(), String::new()),
    };
    let zero = if remainder.is_empty() {
        String::new()
    } else {
        let head = match remainder.as_bytes()[0] {
            b',' | b'[' => 1,
            _ => 2,
        };
        format!("{} {}", &remainder[..head], &remainder[head..])
    };
    let s = session.s_returns_mut();
    s.clear();
    s.set_macro("lhs", lhs);
    s.set_macro("endog", endog);
    s.set_macro("exog", exog);
    s.set_macro("inst", inst);
    s.set_macro("zero", zero);
    Ok(())
}

// =============================================================================================
// fvunab / tsunab
// =============================================================================================

fn exec_unab(session: &mut StataSession, rest: &str, fv: bool) -> Result<(), SessionError> {
    let Some((target, list)) = rest.split_once(':') else {
        return Err(syntax_err("colon required"));
    };
    let target = target.trim();
    if target.is_empty() || target.contains(char::is_whitespace) {
        return Err(syntax_err("one local macro name required"));
    }
    let (list, opts) = split_options(list);
    let mut min: Option<usize> = None;
    let mut max: Option<usize> = None;
    for opt in parse_options(opts)? {
        let value = || {
            opt.arg
                .as_deref()
                .and_then(|a| a.trim().parse::<usize>().ok())
                .ok_or_else(|| syntax_err(format!("option {}() invalid", opt.name)))
        };
        match opt.name.as_str() {
            "min" => min = Some(value()?),
            "max" => max = Some(value()?),
            "name" => {}
            other => return Err(syntax_err(format!("option {other} not allowed"))),
        }
    }
    let out = unabbreviated_terms(session, list, fv)?;
    if min.is_some_and(|m| out.len() < m) || out.is_empty() && !list.trim().is_empty() {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    if max.is_some_and(|m| out.len() > m) {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    session.set_local_macro(target, out.join(" "));
    Ok(())
}

/// The terms of a list as `fvunab` (with `fv`) or `tsunab` writes them.
pub(crate) fn unabbreviated_terms(
    session: &StataSession,
    list: &str,
    fv: bool,
) -> Result<Vec<String>, SessionError> {
    let ctx = ParseCtx {
        session,
        allow_fv: fv,
        allow_ts: true,
    };
    check_raw_blanks(list)?;
    let text = crate::commands::join_range_spacing(list);
    let dotted = dot_number_lists(&text);
    if !fv && is_name_behind_numbers(&text, &dotted) {
        return Err(syntax_err(format!("{list} invalid name")));
    }
    let text = expand_tildes(ctx.session.dataset(), &dotted)?;
    list_terms(&ctx, &text, false)
}

/// Whether a name directly follows a number list, as in `L(1/2)x`, so that `dotted` has a dot there
/// that `text` lacks. Black-box Stata 19.5: `tsunab` wants it, but not in `L(1/2)(x y)`.
fn is_name_behind_numbers(text: &str, dotted: &str) -> bool {
    let typed = |byte: &u8| !byte.is_ascii_whitespace();
    let mut rest = text.bytes().filter(typed).peekable();
    let mut added = dotted.bytes().filter(typed);
    added.any(|byte| rest.next_if_eq(&byte).is_none() && rest.peek() != Some(&b'('))
}

/// Refuses a tab or line break in a list. Black-box Stata 19.5: one typed in a do-file is a blank
/// by now, and one that came out of a macro is part of a word.
pub(crate) fn check_raw_blanks(list: &str) -> Result<(), SessionError> {
    let Some(at) = list.find(|c: char| c.is_ascii_control() && c.is_whitespace()) else {
        return Ok(());
    };
    let group = list[..at].rsplit_once('(').map(|(_, inner)| inner);
    let is_number = |c: char| c.is_ascii_digit() || c == '-';
    let in_numbers = group.is_some_and(|inner| {
        !inner.contains(')') && (inner.trim().is_empty() || inner.trim().starts_with(is_number))
    });
    if in_numbers {
        return Err(syntax_err(format!("{list} invalid name")));
    }
    let message = format!("variable {list} not found");
    Err(SessionError::runtime(111, message))
}

/// Black-box Stata 19.5: behind an operator, `tsunab` reads `_all` as the abbreviation of one
/// variable such as `_all1`, not as all of them.
fn all_as_abbreviation(ds: &StataDataset, names: &str) -> Result<String, SessionError> {
    let mut out = String::new();
    let mut rest = names;
    while let Some(c) = rest.chars().next() {
        let in_word = |c: char| c.is_alphanumeric() || c == '_';
        let end = rest.find(|c| !in_word(c)).unwrap_or(rest.len());
        let (word, behind) = rest.split_at(end.max(c.len_utf8()));
        if word == "_all" && !behind.starts_with('.') {
            let index = crate::commands::abbreviated_variable_index(ds, word)?;
            out.push_str(&ds.variables()[index].name);
        } else {
            out.push_str(word);
        }
        rest = behind;
    }
    Ok(out)
}

/// Whether a word goes on behind the group of names of an operator, as in `L.(x)y`.
fn goes_on_behind_names(text: &str) -> bool {
    text.match_indices(".(").any(|(at, _)| {
        let rest = split_group(&text[at + 1..]).map_or("", |(_, rest)| rest);
        !rest.is_empty() && !rest.starts_with(|c: char| c.is_whitespace() || c == ')')
    })
}

/// The terms of `text` for [`unabbreviated_terms`]; `in_group` inside parentheses of its own.
fn list_terms(ctx: &ParseCtx<'_>, text: &str, in_group: bool) -> Result<Vec<String>, SessionError> {
    let fv = ctx.allow_fv;
    let mut groups = text.match_indices('(');
    let is_item = |at: usize| {
        let before = &text[..at];
        let nested = before.matches('(').count() > before.matches(')').count();
        !nested && is_glued(before) && group_role(text, at) == GroupRole::Item
    };
    if !fv && (groups.any(|(at, _)| is_item(at)) || goes_on_behind_names(text)) {
        return Err(syntax_err("invalid varlist"));
    }
    let mut out: Vec<String> = Vec::new();
    for mut item in split_items(text) {
        // Black-box Stata 19.5: `tsunab` takes no range, wildcard or second number list behind an
        // operator, and no group in a group.
        if !fv && let Some(dot) = last_top_dot(&item) {
            let names = &item[dot + 1..];
            if names.contains(['-', '*', '?']) || names.matches('(').count() > 1 {
                return Err(syntax_err("invalid varlist"));
            }
            let names = all_as_abbreviation(ctx.session.dataset(), names)?;
            item.replace_range(dot + 1.., &names);
        } else if !fv && is_wrapped_in_parens(&item) {
            if in_group {
                return Err(SessionError::runtime(101, "( not allowed"));
            }
            out.extend(list_terms(ctx, &item[1..item.len() - 1], true)?);
            continue;
        }
        // Validate (resolves names, checks operators / tsset).
        let parsed = ctx.item(&item)?;
        if item.contains('#') {
            if item.contains('(') {
                for term in &parsed {
                    out.push(render_unab_term(term));
                }
            } else {
                let rebuilt = rebuild_interaction(ctx, &item)?;
                out.push(rebuilt);
            }
            continue;
        }
        if is_wrapped_in_parens(&item) && last_top_dot(&item).is_none() {
            for term in &parsed {
                out.push(render_unab_term(term));
            }
            continue;
        }
        let (ops, names) = match last_top_dot(&item) {
            Some(dot) => (&item[..dot], &item[dot + 1..]),
            None => ("", item.as_str()),
        };
        // Black-box Stata 19.5: time-series operators are written out, `L(1/2).x` as `L.x L2.x`,
        // and `c.x` is `x`.
        let has_ts = parsed.iter().flatten().any(|atom| !atom.ts.is_empty());
        if has_ts || !parsed.iter().flatten().any(Atom::is_factor) {
            out.extend(parsed.iter().map(render_unab_term));
            continue;
        }
        for name in ctx.resolve_names(names)? {
            out.push(if ops.is_empty() {
                name
            } else {
                format!("{ops}.{name}")
            });
        }
    }
    Ok(out)
}

/// Render a parsed interaction `Term` in `fvunab` form (expanding parenthesized groups).
fn render_unab_term(term: &Term) -> String {
    let in_interaction = term.len() > 1;
    term.iter()
        .map(|a| render_unab_atom(a, in_interaction))
        .collect::<Vec<_>>()
        .join("#")
}

fn render_unab_atom(a: &Atom, in_interaction: bool) -> String {
    match &a.kind {
        AtomKind::Cont => {
            let o = if a.omit { "o" } else { "" };
            if in_interaction {
                format!("c{o}{}.{}", a.ts, a.var)
            } else if o.is_empty() && a.ts.is_empty() {
                a.var.clone()
            } else {
                format!("{o}{}.{}", a.ts, a.var)
            }
        }
        AtomKind::FacLevel {
            level,
            base,
            nobase,
            omit,
        } => {
            let mut flags = String::new();
            if *base {
                flags.push('b');
            }
            if *nobase {
                flags.push_str(if *base { "n" } else { "bn" });
            }
            if *omit {
                flags.push('o');
            }
            format!("{}{flags}{}.{}", fmt_level(*level), a.ts, a.var)
        }
        AtomKind::FacAll { base, only, omit } => {
            let mut prefix = String::from("i");
            if let Some(only) = only {
                if only.len() == 1 {
                    prefix.push_str(&fmt_level(only[0]));
                } else {
                    let s: Vec<String> = only.iter().map(|v| fmt_level(*v)).collect();
                    prefix.push_str(&format!("({})", s.join(" ")));
                }
            }
            match base {
                Base::Default => {}
                Base::Level(v) => prefix.push_str(&format!("b{}", fmt_level(*v))),
                Base::First => prefix.push_str("b(first)"),
                Base::Last => prefix.push_str("b(last)"),
                Base::Freq => prefix.push_str("b(freq)"),
                Base::Nth(k) => prefix.push_str(&format!("b(#{k})")),
                Base::Bn => prefix.push_str("bn"),
            }
            match omit.len() {
                0 => {}
                1 => prefix.push_str(&format!("o{}", fmt_level(omit[0]))),
                _ => {
                    let s: Vec<String> = omit.iter().map(|v| fmt_level(*v)).collect();
                    prefix.push_str(&format!("o({})", s.join(" ")));
                }
            }
            format!("{prefix}{}.{}", a.ts, a.var)
        }
    }
}

/// An interaction item with its variable names resolved (operators and `#`/`##` kept).
fn rebuild_interaction(ctx: &ParseCtx<'_>, item: &str) -> Result<String, SessionError> {
    let parts = split_top(item, "##");
    let mut rebuilt_parts = Vec::new();
    for part in parts {
        let mut comps = Vec::new();
        for comp in split_top(&part, "#") {
            let (ops, names) = match last_top_dot(&comp) {
                Some(dot) => (&comp[..dot], &comp[dot + 1..]),
                None => ("", comp.as_str()),
            };
            let resolved = ctx.resolve_names(names)?;
            let names_text = if names.starts_with('(') {
                format!("({})", resolved.join(" "))
            } else {
                resolved.join(" ")
            };
            comps.push(if ops.is_empty() {
                names_text
            } else {
                format!("{ops}.{names_text}")
            });
        }
        rebuilt_parts.push(comps.join("#"));
    }
    Ok(rebuilt_parts.join("##"))
}

// =============================================================================================
// fvrevar / tsrevar
// =============================================================================================

/// Values of the variable of a component, before a factor level is compared with them.
fn comp_values(session: &StataSession, c: &Comp) -> Result<Vec<Option<f64>>, SessionError> {
    Ok(finite_values(&*comp_column(session, c)?))
}

/// The column of [`comp_values`].
fn comp_column<'a>(
    session: &'a StataSession,
    c: &Comp,
) -> Result<Cow<'a, ColumnData>, SessionError> {
    if c.ts.is_empty() {
        return atom_column(session, &c.var, "");
    }
    let chain = crate::dataset::ts_ops::parse_ts_varname(&format!("{}.{}", c.ts, c.var))
        .ok_or_else(|| syntax_err(format!("{}.{}: invalid", c.ts, c.var)))?;
    let col = ts_column(
        session.dataset(),
        &TsVarRef {
            chain: chain.chain,
            var: c.var.clone(),
        },
    )?;
    Ok(Cow::Owned(col))
}

/// What [`comp_values`] has for these `rows`.
fn comp_values_at(
    session: &StataSession,
    c: &Comp,
    rows: &[usize],
) -> Result<Vec<Option<f64>>, SessionError> {
    fn of<P: PackedNum>(cells: &PackedCol<P>, rows: &[usize]) -> Vec<Option<f64>> {
        rows.iter().map(|&row| cells[row].finite_f64()).collect()
    }
    Ok(match &*comp_column(session, c)? {
        ColumnData::Byte(cells) => of(cells, rows),
        ColumnData::Int(cells) => of(cells, rows),
        ColumnData::Long(cells) => of(cells, rows),
        ColumnData::Float(cells) => of(cells, rows),
        ColumnData::Double(cells) => of(cells, rows),
        ColumnData::Str(_) | ColumnData::StrL(_) => vec![None; rows.len()],
    })
}

/// The rows of each level of a factor variable, and those where it is missing, in ascending order.
struct LevelRows {
    rows: Vec<u32>,
    /// Where `rows` has those of a level ([`level_key`]).
    spans: HashMap<u64, (usize, usize)>,
    missing: Vec<u32>,
}

impl LevelRows {
    fn new(values: &[Option<f64>]) -> Self {
        let mut number_of: HashMap<u64, u32> = HashMap::new();
        let mut counts: Vec<usize> = Vec::new();
        let mut numbers: Vec<u32> = Vec::with_capacity(values.len());
        let mut missing = Vec::new();
        let mut last = None;
        for (row, value) in values.iter().enumerate() {
            let Some(key) = value.map(level_key) else {
                missing.push(row as u32);
                continue;
            };
            let number = match last {
                Some((last_key, number)) if last_key == key => number,
                _ => *number_of.entry(key).or_insert_with(|| {
                    counts.push(0);
                    counts.len() as u32 - 1
                }),
            };
            last = Some((key, number));
            counts[number as usize] += 1;
            numbers.push(number);
        }
        let mut ends = counts;
        let mut total = 0;
        for end in &mut ends {
            total += *end;
            *end = total;
        }
        let begins: Vec<usize> = std::iter::once(0).chain(ends.iter().copied()).collect();
        let mut next = begins.clone();
        let mut rows = vec![0; total];
        let known = values
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_some());
        for ((row, _), number) in known.zip(numbers) {
            let place = &mut next[number as usize];
            rows[*place] = row as u32;
            *place += 1;
        }
        let span = |number: u32| (begins[number as usize], ends[number as usize]);
        let spans = number_of
            .into_iter()
            .map(|(key, number)| (key, span(number)));
        Self {
            rows,
            spans: spans.collect(),
            missing,
        }
    }

    fn of(&self, level: f64) -> &[u32] {
        let span = self.spans.get(&level_key(level));
        span.map_or(&[], |&(begin, end)| &self.rows[begin..end])
    }
}

/// The rows that are in both ascending lists.
fn common_rows(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut b = b.iter().copied().peekable();
    let is_in_b = |row: &u32| {
        while b.next_if(|other| other < row).is_some() {}
        b.peek() == Some(row)
    };
    a.iter().copied().filter(is_in_b).collect()
}

/// A component without its level and flags: the variable and the time-series operator.
type Source = (String, String);

fn source_of(c: &Comp) -> Source {
    (c.var.clone(), c.ts.clone())
}

/// Makes the variables of terms with factor levels. Such a variable is zero but for the rows of one
/// cell, so the rows of the levels are looked up once and serve all terms with the same factors.
#[derive(Default)]
struct TermColumns {
    factors: Vec<(Source, LevelRows)>,
    /// The continuous variables of the last term, their product in each row, and the rows without
    /// one.
    product: Option<(Vec<Source>, Vec<PackedDouble>, Vec<u32>)>,
}

impl TermColumns {
    /// What [`term_values`] gives for `term`, as `byte` if all components are factor levels and as
    /// `double` if not. `None` if the term does not begin with a factor level.
    fn column(
        &mut self,
        session: &StataSession,
        term: &ExpTerm,
    ) -> Result<Option<ColumnData>, SessionError> {
        let n = session.dataset().n_obs();
        let levels: Vec<f64> = term.comps.iter().map_while(|c| c.level).collect();
        let (factors, others) = term.comps.split_at(levels.len());
        if levels.is_empty()
            || others.iter().any(|c| c.level.is_some())
            || u32::try_from(n).is_err()
        {
            return Ok(None);
        }
        self.factors
            .retain(|(source, _)| factors.iter().any(|c| source_of(c) == *source));
        for c in factors {
            let source = source_of(c);
            if !self.factors.iter().any(|(known, _)| *known == source) {
                let rows = LevelRows::new(&comp_values(session, c)?);
                self.factors.push((source, rows));
            }
        }
        let others: Vec<Source> = others.iter().map(source_of).collect();
        if !others.is_empty() && self.product.as_ref().is_none_or(|p| p.0 != others) {
            self.product = None;
            let continuous = ExpTerm {
                comps: term.comps[levels.len()..].to_vec(),
                group: None,
            };
            let mut missing = Vec::new();
            let mut cells = Vec::with_capacity(n);
            let values = products(&continuous, n, |c| comp_values(session, c))?;
            for (row, value) in values.into_iter().enumerate() {
                if value.is_none() {
                    missing.push(row as u32);
                }
                cells.push(value.map_or(PackedDouble::MISSING_DOT, PackedDouble::from_f64_lossy));
            }
            self.product = Some((others.clone(), cells, missing));
        }
        let lists: Vec<&LevelRows> = factors
            .iter()
            .filter_map(|c| {
                let source = source_of(c);
                let known = self.factors.iter().find(|(known, _)| *known == source);
                known.map(|(_, rows)| rows)
            })
            .collect();
        let mut missing: Vec<&[u32]> = lists.iter().map(|rows| &rows.missing[..]).collect();
        let mut cell: Vec<u32> = Vec::new();
        if !term.is_omitted() {
            cell = lists[0].of(levels[0]).to_vec();
            for (rows, &level) in lists.iter().zip(&levels).skip(1) {
                cell = common_rows(&cell, rows.of(level));
            }
        }
        if others.is_empty() {
            let ones = cell.iter().map(|&row| (row, PackedByte::finite(1)));
            let column = mostly_zero(n, PackedByte::finite(0), ones, &missing);
            return Ok(Some(ColumnData::Byte(column)));
        }
        let Some((_, products, without)) = &self.product else {
            return Ok(None);
        };
        missing.push(without);
        let cells = cell.iter().map(|&row| (row, products[row as usize]));
        let column = mostly_zero(n, PackedDouble::finite(0.0), cells, &missing);
        Ok(Some(ColumnData::Double(column)))
    }
}

/// A column of zeros with some other cells and with missing values in the rows of `missing`.
fn mostly_zero<P: PackedNum>(
    n: usize,
    zero: P,
    cells: impl Iterator<Item = (u32, P)>,
    missing: &[&[u32]],
) -> PackedCol<P> {
    let mut column = vec![zero; n];
    let mut has_missing = missing.iter().any(|rows| !rows.is_empty());
    for (row, value) in cells {
        has_missing |= value.is_missing();
        column[row as usize] = value;
    }
    for &row in missing.iter().copied().flatten() {
        column[row as usize] = P::MISSING_DOT;
    }
    PackedCol::from_vec_with_hint(column, Some(has_missing))
}

/// Values of one expanded term over every observation (product of its components).
fn term_values(session: &StataSession, term: &ExpTerm) -> Result<Vec<Option<f64>>, SessionError> {
    let count = session.dataset().n_obs();
    products(term, count, |c| comp_values(session, c)).map(|values| zero_if_omitted(term, values))
}

/// What [`term_values`] has for these `rows`.
fn term_values_at(
    session: &StataSession,
    term: &ExpTerm,
    rows: &[usize],
) -> Result<Vec<Option<f64>>, SessionError> {
    let values = products(term, rows.len(), |c| comp_values_at(session, c, rows));
    values.map(|values| zero_if_omitted(term, values))
}

/// Omitted terms and all-base factor terms are identically zero.
fn zero_if_omitted(term: &ExpTerm, mut values: Vec<Option<f64>>) -> Vec<Option<f64>> {
    if term.is_omitted() {
        values.iter_mut().flatten().for_each(|value| *value = 0.0);
    }
    values
}

/// The product of the components of a term in each of `count` rows. `values_of` a component has as
/// many.
fn products(
    term: &ExpTerm,
    count: usize,
    values_of: impl Fn(&Comp) -> Result<Vec<Option<f64>>, SessionError>,
) -> Result<Vec<Option<f64>>, SessionError> {
    let mut out = vec![Some(1.0); count];
    for c in &term.comps {
        for (slot, v) in out.iter_mut().zip(values_of(c)?) {
            *slot = match (*slot, v) {
                (Some(acc), Some(x)) => Some(match c.level {
                    Some(level) => acc * if x == level { 1.0 } else { 0.0 },
                    None => acc * x,
                }),
                _ => None,
            };
        }
    }
    Ok(out)
}

/// Collect the underlying unoperated variable names of `terms` (black-box verified against
/// Stata 19.5):
/// - factor or time-series operators on a string variable are `r(109)` (plain / `c.` / `o.`
///   string variables are accepted, and factor levels are not required to be integers);
/// - for `unopvarlist` and `fvrevar, list` (`fv == true`), continuous and factor atoms are each
///   deduplicated by `(canonical_ts, var)` in first-seen order and emitted continuous-first, then
///   factor (without cross-bucket dedup: `c.g i.g` -> `g g`, `L.x x` -> `x x`);
/// - for `tsrevar, list` (`fv == false`), variables are deduplicated by base `var` alone
///   (`tsrevar L.x D.y x, list` -> `x y`).
fn collect_unop_list(
    session: &StataSession,
    terms: &[Term],
    fv: bool,
) -> Result<Vec<String>, SessionError> {
    let ds = session.dataset();
    let mut cont_keys: Vec<(String, String)> = Vec::new();
    let mut factor_keys: Vec<(String, String)> = Vec::new();
    for term in terms {
        for atom in term {
            let is_str = ds
                .variable(&atom.var)
                .is_some_and(|v| v.storage_type().is_string());
            if is_str && (atom.is_factor() || !atom.ts.is_empty()) {
                return Err(SessionError::runtime(
                    109,
                    format!("{}: string variable", atom.var),
                ));
            }
            let ts_key = if fv { atom.ts.clone() } else { String::new() };
            let key = (ts_key, atom.var.clone());
            let bucket = if atom.is_factor() {
                &mut factor_keys
            } else {
                &mut cont_keys
            };
            if !bucket.contains(&key) {
                bucket.push(key);
            }
        }
    }
    Ok(cont_keys
        .into_iter()
        .chain(factor_keys)
        .map(|(_, var)| var)
        .collect())
}

/// `unopvarlist [varlist] [in]`: strip factor and time-series operators and return underlying
/// variable names in `r(varlist)` (black-box verified against StataNow/SE 19.5).
fn exec_unopvarlist(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    if !opts.trim().is_empty() {
        return Err(syntax_err(format!("option {} not allowed", opts.trim())));
    }
    let (body, weight) = crate::estimation::sample::extract_weight_clause(main)?;
    if weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (vars, if_expr, in_range) = extract_if_in(&body)?;
    if if_expr.is_some() {
        return Err(SessionError::runtime(101, "if not allowed"));
    }
    if let Some(in_r) = in_range.as_ref() {
        let _ = eval_row_mask(session, None, Some(in_r))?;
    }
    if vars.trim().is_empty() {
        session.r_returns_mut().clear();
        return Ok(());
    }
    let ctx = ParseCtx {
        session,
        allow_fv: true,
        allow_ts: true,
    };
    let terms = ctx.parse(&vars)?;
    let names = collect_unop_list(session, &terms, true)?;
    let r = session.r_returns_mut();
    r.clear();
    if !names.is_empty() {
        r.set_macro("varlist", names.join(" "));
    }
    Ok(())
}

fn exec_revar(session: &mut StataSession, rest: &str, fv: bool) -> Result<(), SessionError> {
    let (vars, sample, opts, _) = varlist_and_sample(session, rest)?;
    let (mut list, mut substitute) = (false, false);
    for opt in parse_options(&opts)? {
        let short = |full: &str, least: usize| {
            opt.arg.is_none() && opt.name.len() >= least && full.starts_with(&opt.raw_name)
        };
        match opt.name.to_ascii_lowercase().as_str() {
            _ if short("list", 1) => list = true,
            _ if short("substitute", 3) => substitute = true,
            "tsonly" => {}
            "stub" if fv => {}
            other => return Err(syntax_err(format!("option {other} not allowed"))),
        }
    }
    if list && substitute {
        return Err(syntax_err(
            "options list and substitute not allowed together",
        ));
    }
    let ctx = ParseCtx {
        session,
        allow_fv: fv,
        allow_ts: true,
    };
    let terms = ctx.parse(&vars)?;
    if list {
        let names = collect_unop_list(session, &terms, fv)?;
        let r = session.r_returns_mut();
        r.clear();
        if !names.is_empty() {
            r.set_macro("varlist", names.join(" "));
        }
        return Ok(());
    }
    let exp = expand_terms(session, terms, &sample)?;
    let char_name = if fv { "fvrevar" } else { "tsrevar" };
    let mut names = Vec::new();
    let mut columns = TermColumns::default();
    let mut made: Option<HashMap<(&str, String), String>> = None;
    for term in &exp.terms {
        if term.is_plain_var() {
            names.push(term.comps[0].var.clone());
            continue;
        }
        let label = term.render();
        let ts_only = term.comps.len() == 1 && term.comps[0].level.is_none();
        let key = if ts_only { "tsrevar" } else { char_name };
        let made = made.get_or_insert_with(|| labelled_variables(session.dataset(), char_name));
        let entry = (key, label);
        if let Some(name) = made.get(&entry) {
            names.push(name.clone());
            continue;
        }
        let col = match columns.column(session, term)? {
            Some(col) => col,
            None => column_by_rows(session, term, ts_only)?,
        };
        let name = session.allocate_tempvar();
        session
            .dataset_mut()
            .add_variable(StataVariable::new(&name, col))?;
        session
            .dataset_mut()
            .set_characteristic(&name, key, &entry.1);
        made.insert(entry, name.clone());
        names.push(name);
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_macro("varlist", names.join(" "));
    Ok(())
}

/// The first variable that `fvrevar` or `tsrevar` has made for each term, by the characteristic
/// (`char_name`, or `tsrevar`) and its text.
fn labelled_variables<'a>(
    ds: &StataDataset,
    char_name: &'a str,
) -> HashMap<(&'a str, String), String> {
    let mut made = HashMap::new();
    for v in ds.variables().iter().filter(|v| v.name.starts_with("__")) {
        for key in ["tsrevar", char_name] {
            if let Some(label) = ds.characteristic(&v.name, key) {
                let entry = made.entry((key, label.to_string()));
                entry.or_insert_with(|| v.name.clone());
            }
        }
    }
    made
}

/// The variable for any term, made row by row.
fn column_by_rows(
    session: &StataSession,
    term: &ExpTerm,
    ts_only: bool,
) -> Result<ColumnData, SessionError> {
    let values = term_values(session, term)?;
    let storage = if term.comps.iter().all(|c| c.level.is_some()) {
        StataStorageType::Byte
    } else if ts_only {
        let src = session
            .dataset()
            .variable(&term.comps[0].var)
            .map(|v| v.storage_type());
        match src {
            Some(StataStorageType::Double | StataStorageType::Long) => StataStorageType::Double,
            _ => StataStorageType::Float,
        }
    } else {
        StataStorageType::Double
    };
    let mut col = ColumnData::empty_of_type(storage, session.dataset().n_obs());
    for (row, v) in values.into_iter().enumerate() {
        let value = match v {
            Some(x) => StataNum::Finite(if storage == StataStorageType::Float {
                f64::from(x as f32)
            } else {
                x
            }),
            None => StataNum::Missing(crate::session::StataMissing::Dot),
        };
        col.set_value(row, StataValue::Numeric(value))?;
    }
    Ok(col)
}

// =============================================================================================
// _rmcoll
// =============================================================================================

/// One `forcedrop` sweep candidate: term index, (centered) residual column, original norm.
struct SweepColumn {
    idx: usize,
    resid: Vec<f64>,
    orig: f64,
}

/// Relative residual threshold matching StataNow/SE 19.5 `_rmcoll` collinearity cutoff (`sqrt(1e-9)`).
pub(super) const RMCOLL_TOL: f64 = 3.162_277_660_168_379_5e-5;

/// `_rmcoll ..., forcedrop` / `force`: sweep the column with the largest remaining residual first;
/// the columns never swept are collinear and dropped.
fn forcedrop_sweep(
    session: &StataSession,
    exp: &mut Expansion,
    rows: &[usize],
    weights: &[f64],
    noconstant: bool,
) -> Result<(), SessionError> {
    let wsum: f64 = weights.iter().sum();
    let wsqrt = wsum.sqrt();
    let mut cand: Vec<SweepColumn> = Vec::new();
    for (idx, term) in exp.terms.iter().enumerate() {
        if term.is_omitted() {
            continue;
        }
        let values = term_values_at(session, term, rows)?;
        let raw: Vec<f64> = values.into_iter().map(|x| x.unwrap_or(0.0)).collect();
        let orig = weights
            .iter()
            .zip(&raw)
            .map(|(&w, &x)| w * x * x)
            .sum::<f64>()
            .sqrt();
        let mean = if noconstant || wsum <= 0.0 {
            0.0
        } else {
            weights.iter().zip(&raw).map(|(&w, &x)| w * x).sum::<f64>() / wsum
        };
        let resid: Vec<f64> = weights
            .iter()
            .zip(&raw)
            .map(|(&w, &x)| w.sqrt() * (x - mean))
            .collect();
        cand.push(SweepColumn { idx, resid, orig });
    }
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut kept: Vec<usize> = Vec::new();
    loop {
        let mut best: Option<(usize, f64)> = None;
        for (pos, c) in cand.iter().enumerate() {
            if kept.contains(&c.idx) {
                continue;
            }
            if c.orig == 0.0 || (wsqrt > 0.0 && c.orig / wsqrt <= 1e-11) {
                continue;
            }
            let n = norm(&c.resid);
            if n <= RMCOLL_TOL * c.orig {
                continue;
            }
            if best.is_none_or(|(_, b)| n > b) {
                best = Some((pos, n));
            }
        }
        let Some((pos, n)) = best else { break };
        kept.push(cand[pos].idx);
        let q: Vec<f64> = cand[pos].resid.iter().map(|x| x / n).collect();
        for c in &mut cand {
            if kept.contains(&c.idx) {
                continue;
            }
            let dot: f64 = c.resid.iter().zip(&q).map(|(a, b)| a * b).sum();
            for (a, b) in c.resid.iter_mut().zip(&q) {
                *a -= dot * b;
            }
        }
    }
    for c in &cand {
        if !kept.contains(&c.idx) {
            exp.terms[c.idx].mark_omitted();
        }
    }
    Ok(())
}

/// Compact `_rmcoll` form of one factor main-effect group (`i(0 1 2)b0.a`, `i2.a`,
/// `i(1 2)bno2.b`, `i1o1.a`).
fn compact_group(terms: &[ExpTerm]) -> String {
    let comp0 = &terms[0].comps[0];
    let levels: Vec<String> = terms
        .iter()
        .map(|t| fmt_level(t.comps[0].level.unwrap_or(0.0)))
        .collect();
    let mut out = if levels.len() == 1 {
        format!("i{}", levels[0])
    } else {
        format!("i({})", levels.join(" "))
    };
    if let Some(b) = terms.iter().find(|t| t.comps[0].base && !t.comps[0].bn) {
        out.push_str(&format!("b{}", fmt_level(b.comps[0].level.unwrap_or(0.0))));
    } else if terms.iter().any(|t| t.comps[0].bn) {
        out.push_str("bn");
    }
    let omitted: Vec<String> = terms
        .iter()
        .filter(|t| t.comps[0].omit)
        .map(|t| fmt_level(t.comps[0].level.unwrap_or(0.0)))
        .collect();
    match omitted.len() {
        0 => {}
        1 => out.push_str(&format!("o{}", omitted[0])),
        _ => out.push_str(&format!("o({})", omitted.join(" "))),
    }
    format!("{out}{}.{}", comp0.ts, comp0.var)
}

/// The order in which `_rmcoll` and the estimators test the terms.
fn screen_order(terms: &[ExpTerm]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..terms.len()).collect();
    order.sort_by_key(|&at| screen_place(terms[at].comps.iter().map(|c| c.level.is_some())));
    order
}

/// The variable of an atom with its time-series operator, as a component.
fn variable_of(atom: &Atom) -> Comp {
    Comp {
        var: atom.var.clone(),
        ts: atom.ts.clone(),
        level: None,
        base: false,
        bn: false,
        omit: false,
    }
}

/// The rows of the sample and the weight of each. Rows without a positive weight are taken out of
/// `sample`.
fn weighted_rows(
    session: &StataSession,
    sample: &mut [bool],
    weight: Option<crate::estimation::sample::WeightSpec>,
) -> Result<(Vec<usize>, Vec<f64>), SessionError> {
    use crate::estimation::sample::WeightKind;
    let mut rows = Vec::new();
    for_each_row_of_mask(sample, |row| rows.push(row));
    let mut weights = Vec::with_capacity(rows.len());
    let kind = weight.as_ref().map(|weight| weight.kind);
    if let Some(weight) = weight {
        let ast = crate::runtime::expr::parse_expr(&weight.expr)?;
        for &row in &rows {
            match crate::runtime::expr::eval_expr(&ast, session, Some(row))?.as_num()? {
                StataNum::Finite(w) if w > 0.0 => {
                    if kind == Some(WeightKind::Frequency) && (w - w.round()).abs() > 1e-9 {
                        return Err(SessionError::runtime(
                            401,
                            "may not use noninteger frequency weights",
                        ));
                    }
                    weights.push(w);
                }
                _ => sample[row] = false,
            }
        }
        rows.retain(|&row| sample[row]);
    } else {
        weights.resize(rows.len(), 1.0);
    }
    if rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if kind != Some(WeightKind::Importance) && rows.len() < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    Ok((rows, weights))
}

/// Takes the rows out of `sample` where a variable of `terms` is missing.
fn drop_missing_rows(
    session: &StataSession,
    terms: &[Term],
    sample: &mut [bool],
) -> Result<(), SessionError> {
    let mut seen: HashSet<(&str, &str)> = HashSet::new();
    for atom in terms.iter().flatten() {
        if !seen.insert((&atom.var, &atom.ts)) {
            continue;
        }
        drop_missing(&*comp_column(session, &variable_of(atom))?, sample);
    }
    Ok(())
}

/// Takes the rows out of `sample` where `column` has no number.
fn drop_missing(column: &ColumnData, sample: &mut [bool]) {
    if column.storage_type().is_string() {
        sample.fill(false);
    } else {
        column.unselect_missing(sample);
    }
}

/// The terms that are tested for collinearity, in that order.
fn tested_terms(terms: &[ExpTerm]) -> Vec<usize> {
    let mut order = screen_order(terms);
    order.retain(|&at| !terms[at].is_omitted());
    order
}

/// Marks those of the `tested` terms as omitted that are collinear by `answers`.
fn mark_collinear(terms: &mut [ExpTerm], tested: &[usize], answers: &[bool]) {
    for (&at, _) in tested.iter().zip(answers).filter(|(_, is)| **is) {
        let term = &mut terms[at];
        if term.comps.iter().all(|c| c.level.is_some()) {
            // A factor level: flag the non-base level omitted.
            for c in &mut term.comps {
                if !c.base || c.bn {
                    c.omit = true;
                }
            }
        } else {
            term.mark_omitted();
        }
    }
}

fn exec_rmcoll(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let (vars, mut sample, opts, weight) = varlist_and_sample(session, rest)?;
    let legacy_pre_fv = session.version_num() < 11.0;
    let mut noconstant = false;
    let mut collinear = false;
    let mut expand = false;
    let mut forcedrop = false;
    let mut force = false;
    let mut noskipline = false;
    let check_dup = |flag: &mut bool, name: &str, has_arg: bool| -> Result<(), SessionError> {
        if has_arg {
            return Err(syntax_err(format!("option {name} takes no argument")));
        }
        if *flag {
            return Err(syntax_err(format!(
                "option {name} specified more than once"
            )));
        }
        *flag = true;
        Ok(())
    };
    // Black-box Stata 19.5: `syntax` parses the varlist (including `allow_fv` under `version < 11`)
    // before validating options, so `version 10: _rmcoll i.g x1, noskip` returns r(101), not r(198).
    let ctx = ParseCtx {
        session,
        allow_fv: !legacy_pre_fv,
        allow_ts: true,
    };
    let terms = ctx.parse(&vars)?;
    for opt in parse_options(&opts)? {
        let raw = opt.raw_name.as_str();
        let has_arg = opt.arg.is_some();
        match raw {
            n if n.len() >= 5 && "noconstant".starts_with(n) => {
                check_dup(&mut noconstant, raw, has_arg)?;
            }
            n if n.len() >= 3 && "collinear".starts_with(n) => {
                check_dup(&mut collinear, raw, has_arg)?;
            }
            n if !legacy_pre_fv && n.len() >= 3 && "expand".starts_with(n) => {
                check_dup(&mut expand, raw, has_arg)?;
            }
            n if !legacy_pre_fv && n.len() >= 6 && "forcedrop".starts_with(n) => {
                check_dup(&mut forcedrop, raw, has_arg)?;
            }
            "force" if !legacy_pre_fv => {
                check_dup(&mut force, raw, has_arg)?;
            }
            n if !legacy_pre_fv && n.len() >= 6 && "noskipline".starts_with(n) => {
                check_dup(&mut noskipline, raw, has_arg)?;
            }
            other => return Err(syntax_err(format!("option {other} not allowed"))),
        }
    }
    if force && forcedrop {
        return Err(syntax_err(
            "options force and forcedrop may not be combined",
        ));
    }
    let drop_mode = forcedrop || force || legacy_pre_fv;
    if expand && (forcedrop || force) {
        return Err(syntax_err(
            "options expand and forcedrop may not be combined",
        ));
    }
    if drop_mode
        && terms
            .iter()
            .any(|t| t.len() > 1 || t.iter().any(Atom::is_factor))
    {
        return Err(SessionError::runtime(
            101,
            "factor variables not allowed with forcedrop",
        ));
    }
    let r_clear = |session: &mut StataSession| session.r_returns_mut().clear();
    if terms.is_empty() {
        r_clear(session);
        session.r_returns_mut().set_macro("varlist", "");
        if !legacy_pre_fv {
            session
                .r_returns_mut()
                .set_scalar("k_omitted", StataScalar::from_f64(0.0));
        }
        return Ok(());
    }
    // Listwise sample: every underlying variable (with its operators) nonmissing, positive weight.
    drop_missing_rows(session, &terms, &mut sample)?;
    let (rows, weights) = weighted_rows(session, &mut sample, weight)?;
    let mut exp = expand_terms(session, terms, &sample)?;

    // Black-box Stata 19.5: under `force` / `forcedrop` (and pre-FV `version < 11`), explicit
    // `o.x` prefixes on continuous variables are stripped before the collinearity sweep.
    if drop_mode {
        for term in &mut exp.terms {
            for c in &mut term.comps {
                c.omit = false;
            }
        }
    }

    // `forcedrop` / `force`: pivoted sweep (largest remaining residual first); the variables left
    // unswept are dropped.
    if drop_mode && !collinear {
        forcedrop_sweep(session, &mut exp, &rows, &weights, noconstant)?;
    }

    // Numerical collinearity, constant first.
    if !collinear && !drop_mode {
        let screen = collinear::Screen {
            session,
            rows: &rows,
            weights: &weights,
            wsum: weights.iter().sum(),
            noconstant,
        };
        let tested = tested_terms(&exp.terms);
        let terms: Vec<&ExpTerm> = tested.iter().map(|&at| &exp.terms[at]).collect();
        let answers = screen.collinear(&terms, false)?;
        mark_collinear(&mut exp.terms, &tested, &answers);
    }

    let k_omitted = exp.terms.iter().filter(|t| t.is_omitted()).count();
    let rendered: Vec<String> = if drop_mode {
        exp.terms
            .iter()
            .filter(|t| !t.is_omitted())
            .map(ExpTerm::render)
            .collect()
    } else if expand {
        exp.terms.iter().map(ExpTerm::render).collect()
    } else {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < exp.terms.len() {
            if let Some(g) = exp.terms[i].group {
                let mut j = i;
                while j < exp.terms.len() && exp.terms[j].group == Some(g) {
                    j += 1;
                }
                out.push(compact_group(&exp.terms[i..j]));
                i = j;
            } else {
                out.push(exp.terms[i].render());
                i += 1;
            }
        }
        out
    };
    r_clear(session);
    let r = session.r_returns_mut();
    r.set_macro("varlist", rendered.join(" "));
    if !legacy_pre_fv {
        r.set_scalar("k_omitted", StataScalar::from_f64(k_omitted as f64));
    }
    Ok(())
}

// =============================================================================================
// _rmdcoll
// =============================================================================================

/// `_rmdcoll depvar [indepvars] [if] [in] [weight] [, noconstant collinear expand normcoll]`:
/// remove collinear independent variables (like `_rmcoll`, unless `normcoll`) and verify that
/// `depvar` is not collinear with the remaining predictors (error `r(459)` unless `collinear`).
fn exec_rmdcoll(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let (vars, mut sample, opts, weight) = varlist_and_sample(session, rest)?;
    let trimmed_vars = vars.trim();
    if trimmed_vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (dep_raw, indep_raw) = match trimmed_vars.find(char::is_whitespace) {
        Some(idx) => (&trimmed_vars[..idx], trimmed_vars[idx..].trim_start()),
        None => (trimmed_vars, ""),
    };
    let legacy_pre_fv = session.version_num() < 11.0;

    // `depvar` allows time-series operators (`L.y`) but never factor operators (`i.g` -> r(198)).
    let dep_ctx = ParseCtx {
        session,
        allow_fv: false,
        allow_ts: true,
    };
    let dep_terms = dep_ctx.parse(dep_raw).map_err(|err| {
        if err.rc() == 101 {
            syntax_err(format!(
                "factor variables not allowed in depvar `{dep_raw}`"
            ))
        } else {
            err
        }
    })?;
    if dep_terms.len() != 1 || dep_terms[0].len() != 1 || dep_terms[0][0].is_factor() {
        return Err(syntax_err(format!("invalid depvar `{dep_raw}`")));
    }
    let dep_atom = &dep_terms[0][0];

    let indep_ctx = ParseCtx {
        session,
        allow_fv: !legacy_pre_fv,
        allow_ts: true,
    };
    let indep_terms = indep_ctx.parse(indep_raw)?;

    let mut noconstant = false;
    let mut collinear = false;
    let mut expand = false;
    let mut normcoll = false;
    let check_dup = |flag: &mut bool, name: &str, has_arg: bool| -> Result<(), SessionError> {
        if has_arg {
            return Err(syntax_err(format!("option {name} takes no argument")));
        }
        if *flag {
            return Err(syntax_err(format!(
                "option {name} specified more than once"
            )));
        }
        *flag = true;
        Ok(())
    };
    for opt in parse_options(&opts)? {
        let raw = opt.raw_name.as_str();
        let has_arg = opt.arg.is_some();
        match raw {
            n if n.len() >= 3 && "noconstant".starts_with(n) => {
                check_dup(&mut noconstant, raw, has_arg)?;
            }
            n if n.len() >= 4 && "collinear".starts_with(n) => {
                check_dup(&mut collinear, raw, has_arg)?;
            }
            n if !legacy_pre_fv && n.len() >= 3 && "expand".starts_with(n) => {
                check_dup(&mut expand, raw, has_arg)?;
            }
            "normcoll" => {
                check_dup(&mut normcoll, raw, has_arg)?;
            }
            other => return Err(syntax_err(format!("option {other} not allowed"))),
        }
    }

    // Black-box Stata 19.5: `_rmdcoll depvar` with no indepvars succeeds with empty `r()`.
    if indep_terms.is_empty() {
        return Ok(());
    }

    // String depvar leaves zero numeric observations (Stata 19.5 returns r(2000)).
    if session
        .dataset()
        .variable(&dep_atom.var)
        .is_some_and(|v| v.storage_type().is_string())
    {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let dep_probe = ExpTerm {
        comps: vec![variable_of(dep_atom)],
        group: None,
    };
    drop_missing(&*comp_column(session, &dep_probe.comps[0])?, &mut sample);
    drop_missing_rows(session, &indep_terms, &mut sample)?;
    let (rows, weights) = weighted_rows(session, &mut sample, weight)?;

    // Black-box Stata 19.5: `_rmdcoll depvar indepvars, normcoll` rejects unexpanded `i.` factor
    // terms and standalone factor main effects (`1.g`, `0b.g`, `i.g`, `c.x#i.g`) with `r(459)`.
    if normcoll
        && indep_terms.iter().any(|t| {
            t.iter().any(|a| matches!(a.kind, AtomKind::FacAll { .. }))
                || (t.len() == 1 && t[0].is_factor())
        })
    {
        return Err(SessionError::runtime(
            459,
            format!("{} collinear with indepvars", dep_probe.render()),
        ));
    }

    let mut exp = expand_terms(session, indep_terms, &sample)?;
    let screen = collinear::Screen {
        session,
        rows: &rows,
        weights: &weights,
        wsum: weights.iter().sum(),
        noconstant,
    };
    let mut is_dep_collinear = false;

    let drop_mode = legacy_pre_fv && !normcoll;
    if drop_mode {
        for term in &mut exp.terms {
            for c in &mut term.comps {
                c.omit = false;
            }
        }
        if !collinear {
            forcedrop_sweep(session, &mut exp, &rows, &weights, noconstant)?;
            let mut basis = screen.constant();
            for term in &exp.terms {
                if term.is_omitted() {
                    continue;
                }
                let mut v = screen.column(&term_values_at(session, term, &rows)?);
                collinear::take_out(&basis, &mut v);
                let norm = collinear::norm(&v);
                if norm > 0.0 {
                    basis.push(v.into_iter().map(|x| x / norm).collect());
                }
            }
            let mut v = screen.column(&term_values_at(session, &dep_probe, &rows)?);
            let orig = collinear::norm(&v);
            collinear::take_out(&basis, &mut v);
            is_dep_collinear = screen.is_collinear(orig, collinear::norm(&v));
        }
    } else if !collinear {
        // The dependent variable is tested like one more term.
        let tested = tested_terms(&exp.terms);
        let terms = tested.iter().map(|&at| &exp.terms[at]);
        let terms: Vec<&ExpTerm> = terms.chain([&dep_probe]).collect();
        let answers = screen.collinear(&terms, normcoll)?;
        is_dep_collinear = if normcoll {
            // No term may be collinear, and the error is the same for all.
            answers.contains(&true)
        } else {
            answers.last() == Some(&true)
        };
        mark_collinear(&mut exp.terms, &tested, &answers);
    }

    if !normcoll {
        let _ = expand; // Stata 19.5 `_rmdcoll` always returns expanded FV terms in `r(varlist)`.
        let k_omitted = exp.terms.iter().filter(|t| t.is_omitted()).count();
        let rendered: Vec<String> = if drop_mode {
            exp.terms
                .iter()
                .filter(|t| !t.is_omitted())
                .map(ExpTerm::render)
                .collect()
        } else {
            exp.terms.iter().map(ExpTerm::render).collect()
        };
        let r = session.r_returns_mut();
        r.set_macro("varlist", rendered.join(" "));
        if !legacy_pre_fv {
            r.set_scalar("k_omitted", StataScalar::from_f64(k_omitted as f64));
        }
    }

    if is_dep_collinear {
        return Err(SessionError::runtime(
            459,
            format!("{} collinear with indepvars", dep_probe.render()),
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> StataSession {
        let mut s = StataSession::new(std::env::temp_dir());
        for line in [
            "set obs 12",
            "gen a = mod(_n,3)",
            "gen b = mod(_n,2) + 1",
            "gen x = _n",
            "gen y = _n^2",
        ] {
            s.eval(line).unwrap();
        }
        s
    }

    fn fvexpand(s: &mut StataSession, text: &str) -> String {
        s.eval(&format!("fvexpand {text}")).unwrap();
        s.r_returns().get_macro("varlist").unwrap_or("").to_string()
    }

    #[test]
    fn fvexpand_core_rules() {
        let mut s = session();
        assert_eq!(fvexpand(&mut s, "i.a"), "0b.a 1.a 2.a");
        assert_eq!(
            fvexpand(&mut s, "i.a##i.b"),
            "0b.a 1.a 2.a 1b.b 2.b 0b.a#1b.b 0b.a#2o.b 1o.a#1b.b 1.a#2.b 2o.a#1b.b 2.a#2.b"
        );
        assert_eq!(
            fvexpand(&mut s, "i.a##c.x"),
            "0b.a 1.a 2.a x 0b.a#co.x 1.a#c.x 2.a#c.x"
        );
        assert_eq!(fvexpand(&mut s, "c.x#i.a"), "0b.a#c.x 1.a#c.x 2.a#c.x");
        assert_eq!(fvexpand(&mut s, "ib(last).a"), "0.a 1.a 2b.a");
        assert_eq!(fvexpand(&mut s, "ib5.a"), "0.a 1.a 2.a 5b.a");
        assert_eq!(fvexpand(&mut s, "ibn.a"), "0bn.a 1.a 2.a");
        assert_eq!(fvexpand(&mut s, "i(0 2).a"), "0b.a 2.a");
        assert_eq!(fvexpand(&mut s, "io1.a"), "0b.a 1o.a 2.a");
        assert_eq!(fvexpand(&mut s, "1.a 0.a"), "0b.a 1.a");
        assert_eq!(fvexpand(&mut s, "3.a"), "3o.a");
        assert_eq!(fvexpand(&mut s, "x x"), "x x");
        assert_eq!(fvexpand(&mut s, "c.x##c.y"), "x y c.x#c.y");
        assert_eq!(fvexpand(&mut s, "i.a#i.a"), "0b.a 1.a 2.a");
    }

    /// Raw cells of a column, so that zeros of either sign and all missing values are told apart.
    fn bits(column: &ColumnData) -> Vec<u64> {
        match column {
            ColumnData::Byte(cells) => cells.iter().map(|c| c.raw() as u64).collect(),
            ColumnData::Double(cells) => cells.iter().map(|c| c.raw().to_bits()).collect(),
            other => panic!("unexpected type {:?}", other.storage_type()),
        }
    }

    #[test]
    fn variables_of_a_cell_are_the_products_of_each_row() {
        let mut s = StataSession::new(std::env::temp_dir());
        for line in [
            "set obs 60",
            "gen g = mod(_n * 7, 5)",
            "replace g = . in 3",
            "replace g = .b in 4",
            "gen byte h = mod(_n, 3) + 1",
            "replace h = . in 4/5",
            // Not a factor variable outside rows 11-60, and with a level far from the others
            "gen double k = cond(_n < 11, -_n / 4, 70000 * mod(_n, 2))",
            "gen double x = -mod(_n, 4) * 1e200",
            "replace x = . in 20",
            "gen double z = mod(_n * 11, 7) * 1e150",
            "replace z = .a in 21/22",
            "gen t = _n + (_n > 30)",
            "tsset t",
        ] {
            s.eval(line).unwrap();
        }
        let all = vec![true; 60];
        let late: Vec<bool> = (0..60).map(|row| row >= 10).collect();
        let mut tried = 0;
        for (text, sample) in [
            ("i.g i.h", &all),
            ("ibn.g#i.h i.g#c.x", &all),
            ("i.g##i.h##c.x", &all),
            ("i.h#c.x#c.z i.g#c.x#c.z i.h#c.z", &all),
            ("i.k i.k#i.h i.k##c.z", &late),
            ("L.i.h iL(1/2).h#i.g i.h#cL.x i.g#cD.z", &all),
            ("9.g 9.g#2.h io2.g o2.g#o1.h i.h#i.h", &all),
        ] {
            let ctx = ParseCtx {
                session: &s,
                allow_fv: true,
                allow_ts: true,
            };
            let terms = ctx.parse(text).unwrap();
            let mut columns = TermColumns::default();
            for term in expand_terms(&s, terms, sample).unwrap().terms {
                if term.comps[0].level.is_none() {
                    continue;
                }
                let made = columns.column(&s, &term).unwrap().unwrap();
                let expected = column_by_rows(&s, &term, false).unwrap();
                assert_eq!(made.storage_type(), expected.storage_type());
                assert_eq!(bits(&made), bits(&expected), "{}", term.render());
                tried += 1;
            }
        }
        assert!(tried > 100, "{tried}");
    }

    #[test]
    fn empty_cells_are_found_in_any_order_of_questions() {
        let g = [Some(1.0), Some(2.0), None, Some(1.0), Some(3.0), Some(2.0)];
        let h = [Some(0.0), Some(5.0), Some(5.0), Some(0.0), None, Some(0.0)];
        let sample = [true, true, true, true, true, false];
        let questions = [(1.0, 5.0), (2.0, 5.0), (1.0, 0.0), (2.0, 0.0), (3.0, 5.0)];
        for first in 0..questions.len() {
            let mut filled = FilledCells::new(vec![g.to_vec(), h.to_vec()], &sample);
            for i in 0..questions.len() {
                let (a, b) = questions[(first + i) % questions.len()];
                let expected = (a, b) == (2.0, 5.0) || (a, b) == (1.0, 0.0);
                assert_eq!(filled.contains(&[a, b]), expected, "{a} {b}");
            }
        }
    }

    #[test]
    fn fvrevar_uses_the_first_variable_of_a_term_again() {
        let mut s = session();
        let mut revar = |text: &str| -> Vec<String> {
            s.eval(text).unwrap();
            let names = s.r_returns().get_macro("varlist").unwrap_or("");
            names.split_whitespace().map(str::to_string).collect()
        };
        let first = revar("fvrevar i.a i.a#c.x x");
        assert_eq!(first.len(), 7);
        assert_eq!(first[6], "x");
        // The base cell is another term without `i.a`: `0b.a#c.x`, not `0b.a#co.x`
        assert_eq!(revar("fvrevar i.a#c.x")[1..], first[4..6]);
        let more = revar("fvrevar i.a i.b");
        assert_eq!(more[..3], first[..3]);
        assert!(!first.contains(&more[3]));
    }
}
