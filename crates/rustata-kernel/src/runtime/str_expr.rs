//! String expressions over many rows: pre-bound, infallible and without a value per step.
//!
//! [`BoundStrExpr`] and [`BoundStrNum`] are to strings what [`BoundNumExpr`] is to numbers.
//! `compile` resolves names and functions once and returns `None` for everything that could fail
//! or that is not covered (mixed types, a wrong number of arguments, random draws, `sum()`,
//! most regular expressions, see [`matches`]): the caller then evaluates row by row with
//! [`eval_expr`](super::expr::eval_expr), which reports the error. Both ways share the functions of
//! bytes at the top of this file.

use std::cell::Cell;
use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;

use super::expr::{
    BinaryOp, BoundEvalCtx, BoundNumExpr, Expr, FLAT_BLOCK_LEN, abbreviated_variable_idx,
    col_str_bytes, eval_expr,
};
use super::expr_ext::{
    DisplayFormat, NewMask, date_mask, parse_display_format, parse_stata_real, write_parsed,
};
use crate::byte_text::{bytes_to_text, text_to_bytes};
use crate::commands::RowSelection;
use crate::commands::inspect::{abbreviated_name, fit_cell};
use crate::dataset::{
    ColumnData, FixedStrColumn, MAX_FIXED_STR_WIDTH, StataDataset, StataNum, StataStorageType,
    StataValue, StrLValue,
};
use crate::parallel::CHUNK_SIZE;
#[cfg(not(target_arch = "wasm32"))]
use crate::parallel::{PARALLEL_EXPR_THRESHOLD, try_run_in_pool};
use crate::session::{SessionError, StataMissing, StataScalar, StataSession};
use rustata_mata::stdlib::{DateMask, name_byte};

pub(crate) mod matches;

use matches::{Replaced, RowFlags, RowTexts};

// ===========================================================================
// Functions of bytes
// ===========================================================================

/// An integer argument: the number without its fraction, `None` when it is missing.
pub(crate) fn whole_number(n: StataNum) -> Option<i64> {
    match n {
        StataNum::Finite(v) => Some(v.trunc().clamp(-1e15, 1e15) as i64),
        StataNum::Missing(_) => None,
    }
}

/// How often a function is to replace something: always with a missing `n`, never from 2^31 on.
fn replacements(n: StataNum) -> i64 {
    match whole_number(n) {
        Some(n) if n.unsigned_abs() >= 1 << 31 => 0,
        Some(n) => n,
        None => i64::MAX,
    }
}

/// The bytes before the first zero byte, where `abbrev()`, `real()`, `regexr()`, `strtoname()` and
/// the dates end; `substr()`, `lower()`, `upper()`, `trim()` and the others go on.
pub(crate) fn before_nul(s: &[u8]) -> Range<usize> {
    0..s.iter().position(|&b| b == 0).unwrap_or(s.len())
}

/// `substr(s, from, count)`. Black-box Stata 19.5: nothing is at position 0 (nor at 0.5, whose
/// fraction is cut), a negative position counts from the end, and a missing count means the rest.
pub(crate) fn substr(s: &[u8], from: StataNum, count: StataNum) -> Range<usize> {
    let StataNum::Finite(from) = from else {
        return 0..0;
    };
    let start = match from.trunc() as i64 {
        0 => return 0..0,
        from @ 1.. => from - 1,
        from => s.len() as i64 + from,
    };
    if start < 0 || start >= s.len() as i64 {
        return 0..0;
    }
    let start = start as usize;
    let end = match count {
        StataNum::Missing(_) => s.len(),
        StataNum::Finite(count) => start
            .saturating_add(count.trunc().max(0.0) as usize)
            .min(s.len()),
    };
    start..end
}

/// `s` without its leading and/or trailing blanks (and nothing else than blanks).
pub(crate) fn trim(s: &[u8], leading: bool, trailing: bool) -> Range<usize> {
    let start = if leading {
        s.iter().position(|&b| b != b' ').unwrap_or(s.len())
    } else {
        0
    };
    let end = if trailing {
        s.iter().rposition(|&b| b != b' ').map_or(start, |i| i + 1)
    } else {
        s.len()
    };
    start..end
}

/// `stritrim(s)`: one blank for every run of them inside `s`; those at its ends stay. Returns the
/// new length.
pub(crate) fn squeeze_blanks(s: &mut [u8]) -> usize {
    let inside = trim(s, true, true);
    let mut to = inside.start;
    for from in inside.start..s.len() {
        if from >= inside.end || s[from] != b' ' || s[from - 1] != b' ' {
            s[to] = s[from];
            to += 1;
        }
    }
    to
}

/// The words of `s`, which blanks separate.
fn words(s: &[u8]) -> impl DoubleEndedIterator<Item = &[u8]> {
    s.split(|&b| b == b' ').filter(|word| !word.is_empty())
}

pub(crate) fn word_count(s: &[u8]) -> usize {
    words(s).count()
}

/// `word(s, n)`: a negative `n` counts from the last word.
pub(crate) fn word(s: &[u8], n: StataNum) -> Range<usize> {
    let found = match whole_number(n) {
        Some(n) if n > 0 => words(s).nth(n as usize - 1),
        Some(n) if n < 0 => words(s).nth_back(n.unsigned_abs() as usize - 1),
        _ => None,
    };
    found.map_or(0..0, |word| {
        let start = word.as_ptr() as usize - s.as_ptr() as usize;
        start..start + word.len()
    })
}

/// Where a nonempty `needle` first stands in `hay`.
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let (&first, rest) = needle.split_first()?;
    let last_start = hay.len().checked_sub(needle.len())?;
    let mut from = 0;
    while let Some(skip) = hay[from..=last_start].iter().position(|&b| b == first) {
        let at = from + skip;
        if hay[at + 1..].starts_with(rest) {
            return Some(at);
        }
        from = at + 1;
        if from > last_start {
            break;
        }
    }
    None
}

/// `strpos(hay, needle)`.
pub(crate) fn strpos(hay: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() {
        return usize::from(!hay.is_empty());
    }
    find(hay, needle).map_or(0, |at| at + 1)
}

/// `strrpos(hay, needle)`.
pub(crate) fn strrpos(hay: &[u8], needle: &[u8]) -> usize {
    if hay.is_empty() || needle.is_empty() {
        return hay.len();
    }
    hay.windows(needle.len())
        .rposition(|w| w == needle)
        .map_or(0, |at| at + 1)
}

/// `indexnot(s, set)`.
pub(crate) fn index_not(s: &[u8], set: &[u8]) -> usize {
    s.iter()
        .position(|b| !set.contains(b))
        .map_or(0, |at| at + 1)
}

/// `strmatch(s, pattern)`: `*` any run of characters, `?` one character.
pub(crate) fn strmatch(s: &[u8], pattern: &[u8]) -> bool {
    use crate::commands::{glob_match, wildcard_match};
    // Every character of an ASCII text is one byte, and no byte of another character equals it.
    if s.is_ascii() {
        return glob_match(pattern, s);
    }
    wildcard_match(
        &String::from_utf8_lossy(pattern),
        &String::from_utf8_lossy(s),
    )
}

/// `usubstr(s, from, count)`: characters, and position 0 is none.
pub(crate) fn usubstr(s: &str, from: StataNum, count: StataNum) -> Range<usize> {
    let from = match whole_number(from) {
        None | Some(0) => return 0..0,
        Some(n) if n > 0 => n - 1,
        Some(n) => s.chars().count() as i64 + n,
    };
    let count = whole_number(count);
    if from < 0 || count.is_some_and(|n| n <= 0) {
        return 0..0;
    }
    let mut starts = s.char_indices().map(|(at, _)| at).skip(from as usize);
    let Some(start) = starts.next() else {
        return 0..0;
    };
    let end = count.and_then(|n| starts.nth(n as usize - 1));
    start..end.unwrap_or(s.len())
}

/// `strproper(s)`: a letter is uppercase unless another letter stands before it.
pub(crate) fn proper(s: &mut [u8]) {
    let mut after_letter = false;
    let end = before_nul(s);
    for b in &mut s[end] {
        if after_letter {
            b.make_ascii_lowercase();
        } else {
            b.make_ascii_uppercase();
        }
        after_letter = b.is_ascii_alphabetic();
    }
}

// ===========================================================================
// Bound string expressions
// ===========================================================================

/// A function that writes a text of its own, from up to three texts and at most one number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Made {
    Char,
    Uchar,
    Abbrev,
    Reverse,
    ReverseCharacters,
    Name,
    Plural,
    Subinword,
}

impl Made {
    /// `name()` of `count` arguments, and the place of its number among them.
    fn named(name: &str, count: usize) -> Option<(Self, Option<usize>)> {
        Some(match (name, count) {
            ("char", 1) => (Self::Char, Some(0)),
            ("uchar", 1) => (Self::Uchar, Some(0)),
            ("abbrev", 2) => (Self::Abbrev, Some(1)),
            ("strreverse" | "reverse", 1) => (Self::Reverse, None),
            ("ustrreverse", 1) => (Self::ReverseCharacters, None),
            ("strtoname", 1) => (Self::Name, None),
            ("strtoname", 2) => (Self::Name, Some(1)),
            ("plural", 2 | 3) => (Self::Plural, Some(0)),
            ("subinword", 4) => (Self::Subinword, Some(3)),
            _ => return None,
        })
    }

    /// Append the function of `texts`, which are parts of `stack`, and of `number` to `stack`.
    fn write(self, texts: &[Range<usize>], number: Option<StataNum>, stack: &mut Vec<u8>) {
        let start = stack.len();
        let text = texts.first().cloned().unwrap_or_default();
        match self {
            Self::Char => {
                // Black-box Stata: `char(0)` is a zero byte, `char(0.5)` and `char(256)` are no text.
                match number {
                    Some(StataNum::Finite(0.0)) => stack.push(0),
                    Some(StataNum::Finite(n)) if (1.0..256.0).contains(&n) => stack.push(n as u8),
                    _ => {}
                }
            }
            Self::Uchar => {
                let code = number.and_then(whole_number).map(u32::try_from);
                let code = code.and_then(Result::ok);
                if let Some(c) = code.and_then(char::from_u32) {
                    stack.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
            }
            Self::Abbrev => abbrev(text, number, stack),
            Self::Reverse => {
                stack.extend_from_within(text);
                stack[start..].reverse();
            }
            Self::ReverseCharacters => {
                let characters = String::from_utf8_lossy(&stack[text])
                    .chars()
                    .rev()
                    .collect();
                let characters: String = characters;
                stack.extend_from_slice(characters.as_bytes());
            }
            Self::Name => {
                let is_yes = |n| matches!(n, StataNum::Finite(_)) && replacements(n) != 0;
                let prefix = number.is_none_or(is_yes);
                strtoname(text, prefix, stack);
            }
            Self::Plural => {
                stack.extend_from_within(text.clone());
                if matches!(number, Some(StataNum::Finite(n)) if n.abs() == 1.0) {
                    return;
                }
                let Some(other) = texts.get(1).cloned() else {
                    stack.push(b's');
                    return;
                };
                match stack[other.clone()].first() {
                    Some(b'+') => stack.extend_from_within(other.start + 1..other.end),
                    Some(b'-') => {
                        if stack[text].ends_with(&stack[other.start + 1..other.end]) {
                            stack.truncate(stack.len() - (other.len() - 1));
                        }
                    }
                    _ => {
                        stack.truncate(start);
                        stack.extend_from_within(other);
                    }
                }
            }
            Self::Subinword => {
                let limit = number.map_or(i64::MAX, replacements).max(0) as usize;
                subinword(text, &texts[1..], limit, stack);
            }
        }
    }
}

/// `abbrev(s, n)`: the first 32 characters of `s` as a name in `n` columns (at least 5), see
/// `abbreviated_name()`. What stands before the first `.` (`L2.`, `1b.`) is cut to end in `..`
/// above 20 characters, and above `n - 5` unless all fits; `n` is then at least 7, or it is 8.
/// A missing `n` keeps `s` whole, up to a zero byte and without the blanks around it.
fn abbrev(s: Range<usize>, n: Option<StataNum>, stack: &mut Vec<u8>) {
    let s = s.start..s.start + before_nul(&stack[s.clone()]).end;
    let inside = trim(&stack[s.clone()], true, true);
    let inside = s.start + inside.start..s.start + inside.end;
    let Some(StataNum::Finite(n)) = n else {
        stack.extend_from_within(inside);
        return;
    };
    let n = n.round().max(0.0) as usize;
    let name = &stack[inside.clone()];
    if name.len() <= n.clamp(5, 32) && name.is_ascii() && !name.contains(&b'.') {
        stack.extend_from_within(inside);
        return;
    }
    // A byte that is no UTF-8 is one character.
    let text = bytes_to_text(&stack[inside]).into_owned();
    let mut push = |text: &str| stack.extend_from_slice(&text_to_bytes(text));
    let text = text.as_str();
    let (prefix, name) = text.split_at(text.find('.').map_or(0, |dot| dot + 1));
    let name = name.char_indices().nth(32).map_or(name, |c| &name[..c.0]);
    if prefix.len() <= 1 {
        push(&abbreviated_name(name, n.min(32)));
        return;
    }
    let n = if n < 7 { 8 } else { n };
    let prefix = fit_cell(prefix, 20, true);
    let whole = format!("{}{name}", prefix.trim_end());
    if abbreviated_name(&whole, n.max(8)) == whole {
        push(&whole);
        return;
    }
    let prefix = fit_cell(prefix.trim_end(), (n - 5).clamp(3, 20), true);
    let prefix = prefix.trim_end();
    let left = n.saturating_sub(prefix.chars().count());
    push(prefix);
    push(&abbreviated_name(name, left.min(32)));
}

/// `strtoname(s, p)`, see [`rustata_mata::stdlib::name_byte`]: a digit in front gets a `_` before
/// it with `prefix`, and the result has at most 32 bytes.
fn strtoname(s: Range<usize>, prefix: bool, stack: &mut Vec<u8>) {
    let start = stack.len();
    if prefix && stack[s.clone()].first().is_some_and(u8::is_ascii_digit) {
        stack.push(b'_');
    }
    let len = before_nul(&stack[s.clone()])
        .len()
        .min(32 - (stack.len() - start));
    stack.extend_from_within(s.start..s.start + len);
    for b in &mut stack[start..] {
        *b = name_byte(*b);
    }
}

/// `subinword(s, from, to, limit)`: the first `limit` places where `from`, one word or more,
/// stands between blanks or the ends of `s` become `to`. Black-box Stata: the blank behind such a
/// place is not looked at, which matters if `from` is a blank itself.
fn subinword(s: Range<usize>, change: &[Range<usize>], limit: usize, stack: &mut Vec<u8>) {
    let [from, to] = change else {
        return;
    };
    let (mut at, mut left) = (s.start, limit);
    while at < s.end {
        // `at` is behind a blank or at the start.
        let end = at + from.len();
        let found = left > 0
            && !from.is_empty()
            && end <= s.end
            && (end == s.end || stack[end] == b' ')
            && stack[at..end] == stack[from.clone()];
        let copied = if found {
            stack.extend_from_within(to.clone());
            left -= 1;
            end
        } else {
            at
        };
        let next = (copied..s.end).find(|&i| stack[i] == b' ');
        at = next.map_or(s.end, |blank| blank + 1);
        stack.extend_from_within(copied..at);
    }
}

/// `name(vals)` of a function in [`Made`], whose number of arguments is right.
pub(crate) fn made(name: &str, vals: &[StataValue]) -> Result<StataValue, SessionError> {
    let (function, number_at) = Made::named(name, vals.len())
        .ok_or_else(|| SessionError::syntax(format!("{name}(): wrong number of arguments")))?;
    let (mut texts, mut number, mut stack) = (Vec::new(), None, Vec::new());
    for (i, val) in vals.iter().enumerate() {
        if Some(i) == number_at {
            number = Some(val.as_num()?);
        } else {
            let start = stack.len();
            let text = val.as_bytes_if_string();
            stack.extend_from_slice(
                text.ok_or_else(|| SessionError::type_mismatch("type mismatch"))?,
            );
            texts.push(start..stack.len());
        }
    }
    let start = stack.len();
    function.write(&texts, number, &mut stack);
    let text = stack.split_off(start);
    if text.contains(&0) {
        return Ok(StataValue::StrL(StrLValue::Binary(text)));
    }
    Ok(match String::from_utf8(text) {
        Ok(text) => StataValue::Str(text),
        Err(err) => StataValue::StrBytes(err.into_bytes()),
    })
}

/// The text of one row: bytes of a column or a literal, or a part of the stack the evaluation
/// writes new text to.
#[derive(Clone, Copy)]
enum Piece<'a> {
    Slice(&'a [u8]),
    Stack(usize, usize),
}

impl<'a> Piece<'a> {
    fn bytes<'s>(self, stack: &'s [u8]) -> &'s [u8]
    where
        'a: 's,
    {
        match self {
            Self::Slice(bytes) => bytes,
            Self::Stack(start, end) => &stack[start..end],
        }
    }

    fn part(self, range: Range<usize>) -> Self {
        match self {
            Self::Slice(bytes) => Self::Slice(&bytes[range]),
            Self::Stack(start, _) => Self::Stack(start + range.start, start + range.end),
        }
    }

    fn push_to(self, stack: &mut Vec<u8>) {
        match self {
            Self::Slice(bytes) => stack.extend_from_slice(bytes),
            Self::Stack(start, end) => stack.extend_from_within(start..end),
        }
    }
}

/// A function whose text is a part of its argument.
#[derive(Debug, Clone)]
pub(crate) enum PartOf {
    Substr(BoundNumExpr, BoundNumExpr),
    Trim { leading: bool, trailing: bool },
    Word(BoundNumExpr),
}

/// A function that changes its argument in place.
#[derive(Debug, Clone, Copy)]
pub(crate) enum MapTo {
    Lower,
    Upper,
    Proper,
    SqueezeBlanks,
}

/// The row that `s[index]` reads.
#[derive(Debug, Clone)]
pub(crate) enum OtherRow {
    /// `_n - 1` or `_n + 1`, so many rows away.
    Away(isize),
    At(BoundNumExpr),
}

impl OtherRow {
    fn compile(index: &Expr, session: &StataSession, forbid: Option<usize>) -> Option<Self> {
        if let Expr::Binary { op, left, right } = index
            && let (Expr::Ident(name), Expr::Num(StataNum::Finite(by))) = (&**left, &**right)
            && name == "_n"
            && by.fract() == 0.0
            && by.abs() < 1e9
        {
            match op {
                BinaryOp::Add => return Some(Self::Away(*by as isize)),
                BinaryOp::Sub => return Some(Self::Away(-(*by as isize))),
                _ => {}
            }
        }
        number(index, session, forbid).map(Self::At)
    }

    /// `None` where the group or the dataset has no such row.
    #[inline]
    fn of(&self, ctx: &BoundEvalCtx<'_>, row: usize) -> Option<usize> {
        match self {
            Self::Away(by) => {
                let (start, end) = ctx.group_bounds(row).unwrap_or((0, ctx.n_obs));
                (row.checked_add_signed(*by)).filter(|from| (start..end).contains(from))
            }
            Self::At(index) => ctx.subscript_row(row, index.at(ctx, row)),
        }
    }
}

/// Pre-bound, infallible per-row string expression.
#[derive(Debug, Clone)]
pub(crate) enum BoundStrExpr {
    Const(Vec<u8>),
    Col(usize),
    /// `s[index]`: the text in another row, empty where there is no such row.
    Element(usize, OtherRow),
    Part(PartOf, Box<BoundStrExpr>),
    Map(MapTo, Box<BoundStrExpr>),
    Usubstr(Box<BoundStrExpr>, BoundNumExpr, BoundNumExpr),
    /// `subinstr(s, from, to, limit)`.
    Subinstr(Box<[BoundStrExpr; 3]>, BoundNumExpr),
    /// `string(x[, "format"])`.
    Number(BoundNumExpr, Option<DisplayFormat>),
    /// Its texts and its number.
    Made(Made, Vec<BoundStrExpr>, Option<BoundNumExpr>),
    Concat(Vec<BoundStrExpr>),
    /// `s * 2`: the text so many times. Only as a part of a whole text, see
    /// [`Self::compile_whole`].
    Repeat(Box<BoundStrExpr>, BoundNumExpr),
    Cond {
        cond: BoundNumExpr,
        if_true: Box<BoundStrExpr>,
        if_false: Box<BoundStrExpr>,
        if_missing: Option<Box<BoundStrExpr>>,
    },
    /// `regexs(n)`, looked up for the rows of one command.
    Group(Arc<RowTexts>),
    Replaced(Box<Replaced>),
}

pub(super) fn string_column(name: &str, session: &StataSession) -> Option<usize> {
    if matches!(name, "_rc" | "_pi" | "_cons" | "_N" | "_n") {
        return None;
    }
    let ds = session.dataset();
    let col = abbreviated_variable_idx(ds, name).ok()??;
    ds.variables()[col]
        .storage_type()
        .is_string()
        .then_some(col)
}

fn string_scalar(name: &str, session: &StataSession) -> Option<Vec<u8>> {
    if matches!(name, "_rc" | "_pi" | "_cons" | "_N" | "_n")
        || abbreviated_variable_idx(session.dataset(), name)
            .ok()?
            .is_some()
    {
        return None;
    }
    match session.scalar(name)? {
        StataScalar::String(text) => Some(literal_bytes(text)),
        _ => None,
    }
}

fn literal_bytes(text: &str) -> Vec<u8> {
    crate::byte_text::text_to_bytes(text).into_owned()
}

/// Whether [`BoundStrExpr::compile`] is the one to ask about `expr`, told from its head alone.
pub(crate) fn is_string(expr: &Expr, session: &StataSession) -> bool {
    match expr {
        Expr::Str(_) => true,
        Expr::Ident(name) => {
            string_column(name, session).is_some() || string_scalar(name, session).is_some()
        }
        Expr::Subscript { name, .. } => string_column(name, session).is_some(),
        Expr::Binary {
            op: BinaryOp::Add,
            left,
            ..
        } => is_string(left, session),
        Expr::Binary {
            op: BinaryOp::Mul,
            left,
            right,
        } => is_string(left, session) || is_string(right, session),
        Expr::Call { name, args } => match name.to_ascii_lowercase().as_str() {
            "cond" => args.get(1).is_some_and(|arg| is_string(arg, session)),
            "substr" | "trim" | "strtrim" | "ltrim" | "strltrim" | "rtrim" | "strrtrim"
            | "itrim" | "stritrim" | "word" | "lower" | "upper" | "strlower" | "strupper"
            | "proper" | "strproper" | "usubstr" | "subinstr" | "string" | "strofreal"
            | "regexs" | "ustrregexs" | "regexr" | "ustrregexrf" | "ustrregexra" => true,
            name => Made::named(name, args.len()).is_some(),
        },
        _ => false,
    }
}

/// A numeric argument in a form whose columns [`BoundNumExpr::for_each_col`] can list.
fn number(expr: &Expr, session: &StataSession, forbid: Option<usize>) -> Option<BoundNumExpr> {
    BoundNumExpr::compile(expr, session, forbid, false).filter(|num| {
        matches!(
            num,
            BoundNumExpr::Const(_) | BoundNumExpr::Col(_) | BoundNumExpr::Flat(_)
        )
    })
}

impl BoundStrExpr {
    /// Bind `expr` against `session`. A subscript on column `forbid` gives `None`, as in
    /// [`BoundNumExpr::compile`].
    pub(crate) fn compile(
        expr: &Expr,
        session: &StataSession,
        forbid: Option<usize>,
    ) -> Option<Self> {
        let text = |arg: &Expr| Self::compile(arg, session, forbid);
        let boxed = |arg: &Expr| text(arg).map(Box::new);
        let num = |arg: &Expr| number(arg, session, forbid);
        match expr {
            Expr::Str(literal) => Some(Self::Const(literal_bytes(literal))),
            Expr::Ident(name) => match string_column(name, session) {
                Some(col) => Some(Self::Col(col)),
                None => string_scalar(name, session).map(Self::Const),
            },
            Expr::Subscript { name, index } => {
                let col = string_column(name, session).filter(|&col| Some(col) != forbid)?;
                Some(Self::Element(
                    col,
                    OtherRow::compile(index, session, forbid)?,
                ))
            }
            Expr::Binary {
                op: BinaryOp::Add,
                left,
                right,
            } => {
                let mut parts = match text(left)? {
                    Self::Concat(parts) => parts,
                    left => vec![left],
                };
                parts.push(text(right)?);
                Some(Self::Concat(parts))
            }
            Expr::Call { name, args } => {
                let map = |to: MapTo, s: &Expr| Some(Self::Map(to, boxed(s)?));
                let part = |of: PartOf, s: &Expr| Some(Self::Part(of, boxed(s)?));
                let trim = |leading, trailing, s| part(PartOf::Trim { leading, trailing }, s);
                match (name.to_ascii_lowercase().as_str(), args.as_slice()) {
                    ("substr", [s, from, count]) => {
                        part(PartOf::Substr(num(from)?, num(count)?), s)
                    }
                    ("trim" | "strtrim", [s]) => trim(true, true, s),
                    ("ltrim" | "strltrim", [s]) => trim(true, false, s),
                    ("rtrim" | "strrtrim", [s]) => trim(false, true, s),
                    ("word", [s, n]) => part(PartOf::Word(num(n)?), s),
                    ("lower" | "strlower", [s]) => map(MapTo::Lower, s),
                    ("upper" | "strupper", [s]) => map(MapTo::Upper, s),
                    ("proper" | "strproper", [s]) => map(MapTo::Proper, s),
                    ("itrim" | "stritrim", [s]) => map(MapTo::SqueezeBlanks, s),
                    ("usubstr", [s, from, count]) => {
                        Some(Self::Usubstr(boxed(s)?, num(from)?, num(count)?))
                    }
                    ("subinstr", [s, from, to, limit]) => Some(Self::Subinstr(
                        Box::new([text(s)?, text(from)?, text(to)?]),
                        num(limit)?,
                    )),
                    ("string" | "strofreal", [x]) => {
                        Some(Self::Number(num(x)?, parse_display_format("%9.0g")))
                    }
                    ("string" | "strofreal", [x, format]) => {
                        let Self::Const(format) = text(format)? else {
                            return None;
                        };
                        let format = String::from_utf8_lossy(&format[before_nul(&format)]);
                        let format = parse_display_format(&format);
                        Some(Self::Number(num(x)?, format))
                    }
                    ("cond", [cond, a, b, rest @ ..]) if rest.len() <= 1 => Some(Self::Cond {
                        cond: num(cond)?,
                        if_true: boxed(a)?,
                        if_false: boxed(b)?,
                        if_missing: match rest {
                            [c] => Some(boxed(c)?),
                            _ => None,
                        },
                    }),
                    ("regexs" | "ustrregexs", args) => matches::held_texts(args),
                    (name @ ("regexr" | "ustrregexrf" | "ustrregexra"), args) => {
                        Replaced::compile(name, args, session, forbid)
                            .map(|replaced| Self::Replaced(Box::new(replaced)))
                    }
                    (name, args) => {
                        let (function, number_at) = Made::named(name, args.len())?;
                        let (mut texts, mut number) = (Vec::new(), None);
                        for (i, arg) in args.iter().enumerate() {
                            if Some(i) == number_at {
                                number = Some(num(arg)?);
                            } else {
                                texts.push(text(arg)?);
                            }
                        }
                        // `char(34)` is as good as a literal.
                        if matches!(number, None | Some(BoundNumExpr::Const(_)))
                            && texts.iter().all(|text| matches!(text, Self::Const(_)))
                        {
                            let value = eval_expr(expr, session, None).ok()?;
                            return Some(Self::Const(value.as_bytes_if_string()?.to_vec()));
                        }
                        Some(Self::Made(function, texts, number))
                    }
                }
            }
            _ => None,
        }
    }

    /// As [`Self::compile`], for a text that is stored as it is. A part of it can then be repeated,
    /// as in `"0" * (5 - strlen(s)) + s`: [`Texts::compute`] sees when it gets too long. Anywhere
    /// else, a repeated `strL` could become longer than any text can be, which is an error.
    fn compile_whole(expr: &Expr, session: &StataSession, forbid: Option<usize>) -> Option<Self> {
        match expr {
            Expr::Binary {
                op: BinaryOp::Add,
                left,
                right,
            } if is_string(left, session) => {
                let mut parts = match Self::compile_whole(left, session, forbid)? {
                    Self::Concat(parts) => parts,
                    left => vec![left],
                };
                parts.push(Self::compile_whole(right, session, forbid)?);
                Some(Self::Concat(parts))
            }
            Expr::Binary {
                op: BinaryOp::Mul,
                left,
                right,
            } => {
                let (repeated, times) = match is_string(left, session) {
                    true => (left, right),
                    false => (right, left),
                };
                let repeated = Box::new(Self::compile(repeated, session, forbid)?);
                Some(Self::Repeat(repeated, number(times, session, forbid)?))
            }
            expr => Self::compile(expr, session, forbid),
        }
    }

    fn eval<'a>(&'a self, ctx: &BoundEvalCtx<'a>, row: usize, stack: &mut Vec<u8>) -> Piece<'a> {
        match self {
            Self::Const(bytes) => Piece::Slice(bytes),
            Self::Col(col) => Piece::Slice(col_str_bytes(ctx.cols.col(*col), row)),
            Self::Element(col, index) => {
                let from = index.of(ctx, row);
                Piece::Slice(from.map_or(&[], |row| col_str_bytes(ctx.cols.col(*col), row)))
            }
            Self::Part(of, s) => {
                let s = s.eval(ctx, row, stack);
                match of {
                    PartOf::Substr(from, count) => {
                        let (from, count) = (from.at(ctx, row), count.at(ctx, row));
                        s.part(substr(s.bytes(stack), from, count))
                    }
                    PartOf::Trim { leading, trailing } => {
                        s.part(trim(s.bytes(stack), *leading, *trailing))
                    }
                    PartOf::Word(n) => s.part(word(s.bytes(stack), n.at(ctx, row))),
                }
            }
            Self::Map(to, s) => {
                let start = stack.len();
                s.write(ctx, row, stack);
                let s = &mut stack[start..];
                match to {
                    MapTo::Lower => s.make_ascii_lowercase(),
                    MapTo::Upper => s.make_ascii_uppercase(),
                    MapTo::Proper => proper(s),
                    MapTo::SqueezeBlanks => {
                        let len = squeeze_blanks(s);
                        stack.truncate(start + len);
                    }
                }
                Piece::Stack(start, stack.len())
            }
            Self::Usubstr(s, from, count) => {
                let mut s = s.eval(ctx, row, stack);
                if let Err(_invalid) = std::str::from_utf8(s.bytes(stack)) {
                    let text = String::from_utf8_lossy(s.bytes(stack)).into_owned();
                    let start = stack.len();
                    stack.extend_from_slice(text.as_bytes());
                    s = Piece::Stack(start, stack.len());
                }
                let text = std::str::from_utf8(s.bytes(stack)).unwrap_or_default();
                s.part(usubstr(text, from.at(ctx, row), count.at(ctx, row)))
            }
            Self::Subinstr(args, limit) => {
                let [s, from, to] = args.as_ref();
                let s = s.eval(ctx, row, stack);
                let from = from.eval(ctx, row, stack);
                let to = to.eval(ctx, row, stack);
                subinstr(s, from, to, limit.at(ctx, row), stack)
            }
            Self::Number(x, format) => {
                let start = stack.len();
                if let Some(format) = format {
                    write_parsed(stack, x.at(ctx, row), format);
                }
                Piece::Stack(start, stack.len())
            }
            Self::Made(function, texts, number) => {
                let mut ranges: [Range<usize>; 3] = Default::default();
                for (range, text) in ranges.iter_mut().zip(texts) {
                    let start = stack.len();
                    text.write(ctx, row, stack);
                    *range = start..stack.len();
                }
                let start = stack.len();
                let number = number.as_ref().map(|number| number.at(ctx, row));
                function.write(&ranges[..texts.len()], number, stack);
                Piece::Stack(start, stack.len())
            }
            Self::Concat(parts) => {
                let start = stack.len();
                for part in parts {
                    part.write(ctx, row, stack);
                }
                Piece::Stack(start, stack.len())
            }
            Self::Repeat(s, times) => {
                let times = match times.at(ctx, row) {
                    StataNum::Finite(times) if times >= 1.0 => times as usize,
                    _ => 0,
                };
                let s = s.eval(ctx, row, stack);
                let start = stack.len();
                // One byte more than fits is enough to see that the text is too long.
                let most = usize::from(MAX_FIXED_STR_WIDTH) + 1;
                for _ in 0..times.min(most) {
                    if stack.len() - start >= most {
                        break;
                    }
                    s.push_to(stack);
                }
                Piece::Stack(start, stack.len())
            }
            Self::Cond {
                cond,
                if_true,
                if_false,
                if_missing,
            } => {
                let chosen = match cond.at(ctx, row) {
                    StataNum::Missing(_) => if_missing.as_ref().unwrap_or(if_true),
                    StataNum::Finite(0.0) => if_false,
                    StataNum::Finite(_) => if_true,
                };
                chosen.eval(ctx, row, stack)
            }
            Self::Group(texts) => Piece::Slice(texts.at(row)),
            Self::Replaced(replaced) => replaced.eval(ctx, row, stack),
        }
    }

    /// Append the text of `row` to `stack`, and nothing else.
    fn write<'a>(&'a self, ctx: &BoundEvalCtx<'a>, row: usize, stack: &mut Vec<u8>) {
        let start = stack.len();
        match self.eval(ctx, row, stack) {
            Piece::Slice(bytes) => {
                stack.truncate(start);
                stack.extend_from_slice(bytes);
            }
            Piece::Stack(from, to) => {
                stack.copy_within(from..to, start);
                stack.truncate(start + to - from);
            }
        }
    }

    /// Call `found(column, whether other rows of it are read)` for every column in `self`.
    fn for_each_col(&self, found: &mut dyn FnMut(usize, bool)) {
        match self {
            Self::Const(_) | Self::Group(_) => {}
            Self::Replaced(replaced) => replaced.for_each_col(found),
            Self::Col(col) => found(*col, false),
            Self::Element(col, index) => {
                found(*col, true);
                if let OtherRow::At(index) = index {
                    index.for_each_col(found);
                }
            }
            Self::Part(of, s) => {
                match of {
                    PartOf::Substr(from, count) => {
                        from.for_each_col(found);
                        count.for_each_col(found);
                    }
                    PartOf::Word(n) => n.for_each_col(found),
                    PartOf::Trim { .. } => {}
                }
                s.for_each_col(found);
            }
            Self::Map(_, s) => s.for_each_col(found),
            Self::Repeat(s, times) => {
                s.for_each_col(found);
                times.for_each_col(found);
            }
            Self::Usubstr(s, from, count) => {
                s.for_each_col(found);
                from.for_each_col(found);
                count.for_each_col(found);
            }
            Self::Subinstr(args, limit) => {
                args.iter().for_each(|arg| arg.for_each_col(found));
                limit.for_each_col(found);
            }
            Self::Number(x, _) => x.for_each_col(found),
            Self::Made(_, texts, number) => {
                texts.iter().for_each(|text| text.for_each_col(found));
                if let Some(number) = number {
                    number.for_each_col(found);
                }
            }
            Self::Concat(parts) => parts.iter().for_each(|part| part.for_each_col(found)),
            Self::Cond {
                cond,
                if_true,
                if_false,
                if_missing,
            } => {
                cond.for_each_col(found);
                if_true.for_each_col(found);
                if_false.for_each_col(found);
                if let Some(if_missing) = if_missing {
                    if_missing.for_each_col(found);
                }
            }
        }
    }
}

/// `subinstr(s, from, to, limit)`: `s` itself when nothing is replaced.
fn subinstr<'a>(
    s: Piece<'a>,
    from: Piece<'a>,
    to: Piece<'a>,
    limit: StataNum,
    stack: &mut Vec<u8>,
) -> Piece<'a> {
    let limit = replacements(limit);
    let (len, from_len) = (s.bytes(stack).len(), from.bytes(stack).len());
    let (start, mut done, mut replaced) = (stack.len(), 0, 0);
    while replaced < limit {
        let Some(skip) = find(&s.bytes(stack)[done..], from.bytes(stack)) else {
            break;
        };
        s.part(done..done + skip).push_to(stack);
        to.push_to(stack);
        done += skip + from_len;
        replaced += 1;
    }
    if replaced == 0 {
        return s;
    }
    s.part(done..len).push_to(stack);
    Piece::Stack(start, stack.len())
}

/// [`subinstr`] of plain texts.
pub(crate) fn subinstr_bytes(s: &[u8], from: &[u8], to: &[u8], limit: StataNum) -> Vec<u8> {
    let mut stack = Vec::new();
    let [s, from, to] = [s, from, to].map(Piece::Slice);
    let text = subinstr(s, from, to, limit, &mut stack);
    text.bytes(&stack).to_vec()
}

// ===========================================================================
// Numbers from strings
// ===========================================================================

/// Reads a text with a mask and a top year: days or milliseconds since 1960.
type ReadDate = fn(&DateMask, &[u8], Option<f64>) -> Option<i64>;

/// The mask of a date.
#[derive(Debug, Clone)]
pub(crate) enum Mask {
    /// The same in every row; `None` if no text fits it.
    Known(Option<DateMask>),
    Each(BoundStrExpr, NewMask),
}

/// Pre-bound, infallible number that is computed from strings.
#[derive(Debug, Clone)]
pub(crate) enum BoundStrNum {
    Len(BoundStrExpr),
    CharCount(BoundStrExpr),
    WordCount(BoundStrExpr),
    IsEmpty(BoundStrExpr),
    Real(BoundStrExpr),
    /// A function of two texts, such as `strpos()`.
    OfTwo(fn(&[u8], &[u8]) -> usize, BoundStrExpr, BoundStrExpr),
    Compare(BinaryOp, BoundStrExpr, BoundStrExpr),
    InList(BoundStrExpr, Vec<BoundStrExpr>),
    InRange(Box<[BoundStrExpr; 3]>),
    /// `date()` or `clock()`.
    Date {
        parse: ReadDate,
        text: BoundStrExpr,
        mask: Mask,
        top_year: Option<BoundNumExpr>,
    },
    /// `regexm()`, searched for in the rows of one command.
    Found(Arc<RowFlags>),
}

thread_local! {
    /// The stack of the last evaluation, kept for its memory unless a long text made it large.
    static STACK: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

impl BoundStrNum {
    /// `left op right` for two strings.
    pub(crate) fn compile_comparison(
        op: BinaryOp,
        left: &Expr,
        right: &Expr,
        session: &StataSession,
        forbid: Option<usize>,
    ) -> Option<Self> {
        let left = BoundStrExpr::compile(left, session, forbid)?;
        let right = BoundStrExpr::compile(right, session, forbid)?;
        Some(Self::Compare(op, left, right))
    }

    /// The function called `lower` with at least one string among `args`.
    pub(crate) fn compile_call(
        lower: &str,
        args: &[Expr],
        session: &StataSession,
        forbid: Option<usize>,
    ) -> Option<Self> {
        let text = |arg: &Expr| BoundStrExpr::compile(arg, session, forbid);
        let of_two = |value: fn(&[u8], &[u8]) -> usize, a: &Expr, b: &Expr| {
            Some(Self::OfTwo(value, text(a)?, text(b)?))
        };
        match (lower, args) {
            ("strlen" | "length", [s]) => Some(Self::Len(text(s)?)),
            ("ustrlen", [s]) => Some(Self::CharCount(text(s)?)),
            ("wordcount", [s]) => Some(Self::WordCount(text(s)?)),
            ("real", [s]) => Some(Self::Real(text(s)?)),
            ("strpos" | "index", [a, b]) => of_two(strpos, a, b),
            ("strrpos", [a, b]) => of_two(strrpos, a, b),
            ("indexnot", [a, b]) => of_two(index_not, a, b),
            ("strmatch", [a, b]) => of_two(|s, pattern| usize::from(strmatch(s, pattern)), a, b),
            ("inlist", [s, items @ ..]) if !items.is_empty() => Some(Self::InList(
                text(s)?,
                items.iter().map(text).collect::<Option<_>>()?,
            )),
            ("inrange", [s, low, high]) => {
                Some(Self::InRange(Box::new([text(s)?, text(low)?, text(high)?])))
            }
            ("regexm" | "ustrregexm", args) => matches::held_flags(args),
            ("date" | "daily" | "clock", [s, mask, rest @ ..]) if rest.len() <= 1 => {
                let new_mask = match lower {
                    "clock" => DateMask::new,
                    _ => date_mask(session),
                };
                Some(Self::Date {
                    parse: match lower {
                        "clock" => DateMask::clock,
                        _ => DateMask::date,
                    },
                    text: text(s)?,
                    mask: match text(mask)? {
                        BoundStrExpr::Const(mask) => Mask::Known(new_mask(&mask)),
                        mask => Mask::Each(mask, new_mask),
                    },
                    top_year: match rest {
                        [year] => Some(number(year, session, forbid)?),
                        _ => None,
                    },
                })
            }
            _ => None,
        }
    }

    /// The value in every row of `rows`.
    pub(crate) fn eval_into<'a>(
        &'a self,
        ctx: &BoundEvalCtx<'a>,
        rows: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        if let Self::Found(flags) = self {
            for (value, row) in out.iter_mut().zip(rows) {
                *value = f64::from(u8::from(flags.at(row)));
            }
            return;
        }
        let mut stack = STACK.take();
        for (value, row) in out.iter_mut().zip(rows) {
            stack.clear();
            *value = self.eval(ctx, row, &mut stack).to_packed_double().raw();
        }
        if stack.capacity() <= 1 << 16 {
            STACK.set(stack);
        }
    }

    /// The value in one row.
    pub(crate) fn at<'a>(&'a self, ctx: &BoundEvalCtx<'a>, row: usize) -> f64 {
        let mut value = [0.0];
        self.eval_into(ctx, std::iter::once(row), &mut value);
        value[0]
    }

    fn eval<'a>(&'a self, ctx: &BoundEvalCtx<'a>, row: usize, stack: &mut Vec<u8>) -> StataNum {
        let flag = |on: bool| StataNum::Finite(f64::from(u8::from(on)));
        match self {
            Self::Len(s) => {
                let s = s.eval(ctx, row, stack);
                StataNum::Finite(s.bytes(stack).len() as f64)
            }
            Self::CharCount(s) => {
                let s = s.eval(ctx, row, stack);
                let text = String::from_utf8_lossy(s.bytes(stack));
                StataNum::Finite(text.chars().count() as f64)
            }
            Self::WordCount(s) => {
                let s = s.eval(ctx, row, stack);
                StataNum::Finite(word_count(s.bytes(stack)) as f64)
            }
            Self::IsEmpty(s) => {
                let s = s.eval(ctx, row, stack);
                flag(s.bytes(stack).is_empty())
            }
            Self::Real(s) => {
                let s = s.eval(ctx, row, stack);
                parse_stata_real(s.bytes(stack))
            }
            Self::OfTwo(value, a, b) => {
                let (a, b) = (a.eval(ctx, row, stack), b.eval(ctx, row, stack));
                StataNum::Finite(value(a.bytes(stack), b.bytes(stack)) as f64)
            }
            Self::Compare(op, a, b) => {
                let (a, b) = (a.eval(ctx, row, stack), b.eval(ctx, row, stack));
                let (a, b) = (a.bytes(stack), b.bytes(stack));
                flag(match op {
                    BinaryOp::Eq => a == b,
                    BinaryOp::Ne => a != b,
                    BinaryOp::Lt => a.cmp(b) == Ordering::Less,
                    BinaryOp::Le => a.cmp(b) != Ordering::Greater,
                    BinaryOp::Gt => a.cmp(b) == Ordering::Greater,
                    BinaryOp::Ge => a.cmp(b) != Ordering::Less,
                    _ => unreachable!("not a comparison"),
                })
            }
            Self::InList(s, items) => {
                let s = s.eval(ctx, row, stack);
                flag(items.iter().any(|item| {
                    let item = item.eval(ctx, row, stack);
                    item.bytes(stack) == s.bytes(stack)
                }))
            }
            Self::InRange(args) => {
                let [s, low, high] = args.each_ref().map(|arg| arg.eval(ctx, row, stack));
                let s = s.bytes(stack);
                flag(s >= low.bytes(stack) && s <= high.bytes(stack))
            }
            Self::Date {
                parse,
                text,
                mask,
                top_year,
            } => {
                let text = text.eval(ctx, row, stack);
                let of_row;
                let mask = match mask {
                    Mask::Known(mask) => mask,
                    Mask::Each(mask, new_mask) => {
                        let mask = mask.eval(ctx, row, stack);
                        of_row = new_mask(mask.bytes(stack));
                        &of_row
                    }
                };
                let top_year = top_year.as_ref().and_then(|year| match year.at(ctx, row) {
                    StataNum::Finite(year) => Some(year),
                    StataNum::Missing(_) => None,
                });
                let time = mask.as_ref();
                time.and_then(|mask| parse(mask, text.bytes(stack), top_year))
                    .map_or(StataNum::Missing(StataMissing::Dot), |time| {
                        StataNum::from_f64(time as f64)
                    })
            }
            Self::Found(flags) => flag(flags.at(row)),
        }
    }

    /// Call `found(column, whether other rows of it are read)` for every column in `self`.
    pub(crate) fn for_each_col(&self, found: &mut dyn FnMut(usize, bool)) {
        match self {
            Self::Len(s)
            | Self::CharCount(s)
            | Self::WordCount(s)
            | Self::IsEmpty(s)
            | Self::Real(s) => s.for_each_col(found),
            Self::OfTwo(_, a, b) | Self::Compare(_, a, b) => {
                a.for_each_col(found);
                b.for_each_col(found);
            }
            Self::InList(s, items) => {
                s.for_each_col(found);
                items.iter().for_each(|item| item.for_each_col(found));
            }
            Self::InRange(args) => args.iter().for_each(|arg| arg.for_each_col(found)),
            Self::Found(_) => {}
            Self::Date {
                text,
                mask,
                top_year,
                ..
            } => {
                text.for_each_col(found);
                if let Mask::Each(mask, _) = mask {
                    mask.for_each_col(found);
                }
                if let Some(top_year) = top_year {
                    top_year.for_each_col(found);
                }
            }
        }
    }
}

// ===========================================================================
// Whole string columns
// ===========================================================================

/// The texts of some rows, one after the other, in chunks of [`CHUNK_SIZE`] rows.
struct Texts {
    chunks: Vec<(Vec<u8>, Vec<u16>)>,
    longest: usize,
}

impl Texts {
    /// `text` in `rows`, empty in a row past the last one. `None` when a text needs a `strL`: a
    /// zero byte, or more than [`MAX_FIXED_STR_WIDTH`] bytes.
    fn compute(
        text: &BoundStrExpr,
        ctx: &BoundEvalCtx<'_>,
        rows: &[usize],
        threads: usize,
    ) -> Option<Self> {
        let chunk_texts = |rows: &[usize]| {
            // The buffers of a regular expression serve one thread at a time.
            let text = &text.clone();
            let mut bytes = Vec::with_capacity(rows.len() * 8);
            let mut lens = Vec::with_capacity(rows.len());
            for &row in rows {
                let start = bytes.len();
                if row < ctx.n_obs {
                    text.write(ctx, row, &mut bytes);
                }
                let text = &bytes[start..];
                if text.len() > usize::from(MAX_FIXED_STR_WIDTH) || text.contains(&0) {
                    return None;
                }
                lens.push(text.len() as u16);
            }
            Some((bytes, lens))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let parallel: Option<Option<Vec<_>>> = if threads > 1
            && crate::parallel::is_worth_threads(rows.len(), PARALLEL_EXPR_THRESHOLD)
        {
            use rayon::prelude::*;
            try_run_in_pool(threads, || {
                rows.par_chunks(CHUNK_SIZE).map(chunk_texts).collect()
            })
        } else {
            None
        };
        #[cfg(target_arch = "wasm32")]
        let parallel: Option<Option<Vec<_>>> = {
            let _ = threads;
            None
        };
        let chunks: Vec<(Vec<u8>, Vec<u16>)> = match parallel {
            Some(chunks) => chunks?,
            None => rows
                .chunks(CHUNK_SIZE)
                .map(chunk_texts)
                .collect::<Option<_>>()?,
        };
        let lens = chunks.iter().flat_map(|(_, lens)| lens);
        let longest = lens.copied().max().map_or(0, usize::from);
        Some(Self { chunks, longest })
    }

    fn iter(&self) -> impl Iterator<Item = &[u8]> {
        self.chunks.iter().flat_map(|(bytes, lens)| {
            let mut rest = bytes.as_slice();
            lens.iter().map(move |&len| {
                let (text, after) = rest.split_at(usize::from(len));
                rest = after;
                text
            })
        })
    }
}

/// `text` cut to `width` bytes.
fn cut(text: &[u8], width: u16) -> &[u8] {
    &text[..text.len().min(usize::from(width))]
}

/// The new `str#` variable of `generate [type] newvar = expr` in the rows of `selection`, and how
/// many of its values are missing. `None` leaves the command to the row evaluator.
pub(crate) fn generate_text(
    session: &StataSession,
    expr: &Expr,
    storage: Option<StataStorageType>,
    selection: &RowSelection,
) -> Option<(ColumnData, usize)> {
    let width = match storage {
        None => None,
        Some(StataStorageType::Str(width)) => Some(width),
        Some(_) => return None,
    };
    let text = BoundStrExpr::compile_whole(expr, session, None)?;
    let n_obs = session.dataset().n_obs();
    let rows = selected_rows(selection);
    let ctx = BoundEvalCtx::from_session(session);
    let texts = Texts::compute(&text, &ctx, &rows, session.processors())?;
    let width = width.unwrap_or(texts.longest.max(1) as u16);
    let bytes = texts.chunks.iter().map(|(bytes, _)| bytes.len()).sum();
    let mut column = FixedStrColumn::with_capacity_and_bytes(width, n_obs, bytes);
    let mut missing = n_obs - rows.len();
    for (&row, text) in rows.iter().zip(texts.iter()) {
        column.extend_empty(row - column.len());
        column.push_clipped_bytes(cut(text, width));
        missing += usize::from(text.is_empty());
    }
    column.extend_empty(n_obs - column.len());
    Some((ColumnData::Str(column), missing))
}

/// The texts that `replace` puts into some rows of a `str#` variable.
pub(crate) struct NewTexts {
    rows: Vec<usize>,
    texts: Texts,
    /// The width the variable has to get first.
    pub(crate) wider: Option<u16>,
}

/// `replace oldvar = expr` for the `str#` variable `target`, in the rows of `selection` where
/// `condition` holds. `None` leaves the command to the row evaluator.
pub(crate) fn replace_text(
    session: &StataSession,
    target: usize,
    expr: &Expr,
    selection: &RowSelection,
    condition: Option<&Expr>,
    promote: bool,
) -> Option<NewTexts> {
    let ColumnData::Str(old) = session.dataset().variables()[target].data() else {
        return None;
    };
    // `target` is read in the row itself only, so that no row would see a new value of another.
    // In `replace s = s[index]` it may: every new value is one of the old ones.
    let (text, copied_from) = match expr {
        Expr::Subscript { name, index } if string_column(name, session) == Some(target) => {
            let index = OtherRow::compile(index, session, Some(target))?;
            (BoundStrExpr::Col(target), Some(index))
        }
        _ => (
            BoundStrExpr::compile_whole(expr, session, Some(target))?,
            None,
        ),
    };
    let ctx = BoundEvalCtx::from_session(session);
    let mut rows = selected_rows(selection);
    if let Some(condition) = condition {
        let condition = BoundNumExpr::compile(condition, session, Some(target), false)?;
        rows = rows_where(&condition, &ctx, &rows);
    }
    let sources = copied_from.map(|index| rows_copied_from(&index, &ctx, &rows));
    let read = sources.as_deref().unwrap_or(&rows);
    let texts = Texts::compute(&text, &ctx, read, session.processors())?;
    let wider = promote && texts.longest > usize::from(old.width());
    Some(NewTexts {
        wider: wider.then_some(texts.longest as u16),
        rows,
        texts,
    })
}

impl NewTexts {
    /// Put the texts into the variable `target`: how many values changed, and how many of those
    /// to missing. Without a row the dataset stays as it is.
    pub(crate) fn store(
        &self,
        dataset: &mut StataDataset,
        target: usize,
    ) -> Result<(usize, usize), SessionError> {
        if self.rows.is_empty() {
            return Ok((0, 0));
        }
        let variable = &dataset.variables()[target];
        if let (Some(width), ColumnData::Str(old)) = (self.wider, variable.data()) {
            let (name, wide) = (variable.name.clone(), old.recast_width(width));
            dataset.replace_variable_data_unchecked_valid(&name, ColumnData::Str(wide))?;
        }
        let (mut changes, mut to_missing, mut shortened) = (0, 0, 0);
        dataset.with_column_mut_and_refs(target, |_, column, _, _| {
            let ColumnData::Str(column) = column else {
                return;
            };
            for (&row, whole) in self.rows.iter().zip(self.texts.iter()) {
                let text = cut(whole, column.width());
                shortened += usize::from(text.len() < whole.len());
                if text != column.bytes_at(row) {
                    column.set_bytes(row, text);
                    changes += 1;
                    to_missing += usize::from(text.is_empty());
                }
            }
        });
        // Black-box Stata 19.5: a text that was too long counts as a change of the data, also when
        // what is left of it stood there before.
        dataset.finish_replace(target, true, changes + shortened);
        Ok((changes, to_missing))
    }
}

/// Where the texts come from that `replace s = s[index]` puts into `rows`, one after the other: a
/// row that copies an earlier one gets the text which that one got. `ctx.n_obs` stands for no row.
fn rows_copied_from(index: &OtherRow, ctx: &BoundEvalCtx<'_>, rows: &[usize]) -> Vec<usize> {
    let mut sources: Vec<usize> = (0..ctx.n_obs).collect();
    for &row in rows {
        sources[row] = index.of(ctx, row).map_or(ctx.n_obs, |from| sources[from]);
    }
    rows.iter().map(|&row| sources[row]).collect()
}

/// The rows of `rows` where `condition` holds.
fn rows_where(condition: &BoundNumExpr, ctx: &BoundEvalCtx<'_>, rows: &[usize]) -> Vec<usize> {
    let prepared = condition.prepare_cols(ctx);
    let mut values = [0.0; FLAT_BLOCK_LEN];
    let mut found = Vec::new();
    for block in rows.chunks(FLAT_BLOCK_LEN) {
        let values = &mut values[..block.len()];
        condition.eval_rows_packed_prepared(&prepared, ctx, block, values);
        let holds = block.iter().zip(values).filter(|(_, value)| **value != 0.0);
        found.extend(holds.map(|(&row, _)| row));
    }
    found
}

fn selected_rows(selection: &RowSelection) -> Vec<usize> {
    let mut rows = Vec::with_capacity(selection.count());
    selection.for_each_row(|row| rows.push(row));
    rows
}

#[cfg(test)]
mod tests {
    use super::super::expr::{ByGroupContext, eval_expr, eval_numeric_bound, parse_expr};
    use super::*;

    /// Reproducible numbers below a bound.
    struct Random(u64);

    impl Random {
        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % bound as u64) as usize
        }

        fn pick<'t>(&mut self, from: &[&'t str]) -> &'t str {
            from[self.below(from.len())]
        }

        fn bytes(&mut self, alphabet: &[u8], longest: usize) -> Vec<u8> {
            (0..self.below(longest + 1))
                .map(|_| alphabet[self.below(alphabet.len())])
                .collect()
        }
    }

    /// Strings with blanks, accents, broken UTF-8 and numbers; a long column and a `strL` one with
    /// a zero byte; numbers with missing values and fractions; days in and out of range.
    fn session() -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "clear\nset obs 90\n\
                 generate byte k = mod(_n, 7) - 3\nreplace k = .b in 12\n\
                 generate double x = (_n - 40) / 4\nreplace x = . in 5\nreplace x = .z in 6\n\
                 generate double day = (_n - 45) * 70000.3\n\
                 generate str1 a = char(96 + k)\n\
                 generate str20 s = \"id\" + string(_n)\n\
                 replace s = \"  two  Words \" + string(k) if mod(_n, 5) == 0\n\
                 replace s = \"\" if mod(_n, 11) == 0\n\
                 replace s = \"Zürich é\" if mod(_n, 13) == 0\n\
                 replace s = \"b\" + char(233) + \"d \" + char(195) if mod(_n, 17) == 0\n\
                 generate num = string(x)\nreplace num = \" -1.5d2 \" in 3\n\
                 generate when = string(mod(_n, 33)) + \"/\" + string(mod(_n, 14)) + \"/\" + string(1950 + _n)\n\
                 generate str60 lng = s + \" and \" + s + \" and more of it \" + num\n\
                 generate strL big = s + \"|\" + a\n\
                 mata: for (i = 1; i <= 90; i = i + 2) st_sstore(i, \"big\", \
                 st_sdata(i, \"a\") + st_sdata(i, \"s\") + char(0) + \"Zz 1\")\n\
                 scalar text = \"d1\"\n\
                 generate byte g = ceil(_n / 9)\n",
            )
            .expect("data");
        session
    }

    fn bits(n: StataNum) -> (u64, String) {
        let value = match n {
            StataNum::Finite(v) => v.to_bits(),
            StataNum::Missing(_) => 0,
        };
        (value, format!("{n:?}"))
    }

    /// Both ways to evaluate `source` give the same numbers; the fast one covers it.
    fn assert_same(session: &StataSession, source: &str) {
        let expr = parse_expr(source).unwrap_or_else(|err| panic!("{source}: {err:?}"));
        let fast = eval_numeric_bound(&expr, session)
            .unwrap_or_else(|| panic!("{source} is evaluated row by row"));
        let bound = BoundNumExpr::compile(&expr, session, None, false).expect("covered");
        let ctx = BoundEvalCtx::from_session(session);
        for (row, value) in fast.into_iter().enumerate() {
            let slow = eval_expr(&expr, session, Some(row))
                .and_then(|value| value.as_num())
                .unwrap_or_else(|err| panic!("{source}: {err:?}"));
            assert_eq!(bits(value), bits(slow), "{source} in row {row}");
            assert_eq!(bits(bound.at(&ctx, row)), bits(slow), "{source}, one row");
        }
    }

    const NUMBERS: &[&str] = &[
        "0",
        "1",
        "2",
        "3",
        "-1",
        "-2",
        "2.7",
        "-0.5",
        ".",
        ".a",
        "1e300",
        "-1e300",
        "5",
        "k",
        "x",
        "_n",
        "_N",
        "x[_n-1]",
        "k * 2 + 1",
        "strlen(s)",
        "strpos(s, \" \")",
        "cond(k > 0, 2, .)",
    ];

    fn string(random: &mut Random, depth: usize) -> String {
        let leaf = depth == 0 || random.below(4) == 0;
        if leaf {
            let leaves = [
                "s",
                "a",
                "num",
                "when",
                "lng",
                "big",
                "text",
                "\"\"",
                "\"id\"",
                "\"1\"",
                "\" \"",
                "\"é\"",
                "\"d\"",
                "\"Words\"",
                "s[_n-1]",
                "a[_n+1]",
                "big[_N]",
                "lng[1]",
                "s[k * 2 + _n]",
                "num[x]",
            ];
            return random.pick(&leaves).to_string();
        }
        let [s, t, u] = [(); 3].map(|()| string(random, depth - 1));
        let [n, m] = [(); 2].map(|()| number(random, depth - 1));
        match random.below(16) {
            0 | 1 => format!("substr({s}, {n}, {m})"),
            2 => {
                let f = random.pick(&["lower", "upper", "strlower", "strupper", "proper"]);
                format!("{f}({s})")
            }
            3 => {
                let f = random.pick(&[
                    "trim", "strtrim", "ltrim", "strltrim", "rtrim", "strrtrim", "itrim",
                    "stritrim",
                ]);
                format!("{f}({s})")
            }
            4 => format!("word({s}, {n})"),
            5 => format!("subinstr({s}, {t}, {u}, {n})"),
            6 => format!("usubstr({s}, {n}, {m})"),
            7 => format!("string({n})"),
            8 => {
                let format = random.pick(&["%9.2f", "%-8.0g", "%td", "%05.0f", "%9s", "%12.0gc"]);
                format!("strofreal({n}, \"{format}\")")
            }
            9 => format!("cond({n}, {s}, {t})"),
            10 => format!("cond({n}, {s}, {t}, {u})"),
            11 => {
                let code = random.pick(&["34", "65 + k", "9", "233", "0", "256", "8364", "x"]);
                let f = random.pick(&["char", "uchar"]);
                format!("{f}({code})")
            }
            12 => {
                let f = random.pick(&["strreverse", "ustrreverse", "strtoname"]);
                format!("{f}({s})")
            }
            13 => {
                let f = random.pick(&["abbrev", "strtoname"]);
                format!("{f}({s}, {n})")
            }
            14 => match random.below(3) {
                0 => format!("plural({n}, {s})"),
                1 => format!("plural({n}, {s}, {t})"),
                _ => format!("subinword({s}, {t}, {u}, {n})"),
            },
            _ => format!("({s} + {t} + {u})"),
        }
    }

    fn number(random: &mut Random, depth: usize) -> String {
        if depth == 0 || random.below(3) == 0 {
            return random.pick(NUMBERS).to_string();
        }
        let [s, t, u] = [(); 3].map(|()| string(random, depth - 1));
        let n = number(random, depth - 1);
        let op = random.pick(&["==", "!=", "<", "<=", ">", ">="]);
        match random.below(16) {
            0 => format!("strlen({s})"),
            1 => format!("ustrlen({s})"),
            2 => format!("wordcount({s})"),
            3 => format!("real({s})"),
            4 => {
                let f = random.pick(&["strpos", "index", "strrpos", "indexnot"]);
                format!("{f}({s}, {t})")
            }
            5 => {
                let pattern = random.pick(&["*", "?d*", "*1*", "*é", "??", "", "id1?", "*W?r*"]);
                format!("strmatch({s}, \"{pattern}\")")
            }
            6 => format!("strmatch({s}, {t})"),
            7 | 8 => format!("({s} {op} {t})"),
            9 => format!("inlist({s}, {t}, \"id1\", \"id2\", {u})"),
            10 => format!("inrange({s}, {t}, {u})"),
            11 => format!("missing({s}, {n}, {t}, s)"),
            12 => format!("date({s}, \"DMY\")"),
            13 => format!("cond({s} == {t}, {n}, 7)"),
            14 => format!("(strlen({s}) > {n} & {s} {op} {t})"),
            _ => format!("({n} + strlen({s}))"),
        }
    }

    #[test]
    fn numbers_from_strings_match_the_row_evaluator() {
        let mut session = session();
        for source in [
            "strlen(s)",
            "length(s) > 4",
            "substr(s, 1, 3) == \"id1\"",
            "substr(s, -2, 2) >= \"5\"",
            "\"id7\" == substr(s, 1, .)",
            "real(num)",
            "real(substr(s, 3, .))",
            "date(when, \"DMY\")",
            "daily(when, \"MDY\", 2020)",
            "date(when, \"DMY\", x)",
            "strmatch(s, \"id1*\")",
            "missing(substr(s, 3, 1))",
            "missing(x, lower(s), k, s)",
            "STRLEN(Lower(s))",
            "strlen(big)",
            "strlen(lower(big))",
            "strlen(strlower(big))",
            "strlen(trim(big)) + strlen(ltrim(big))",
            "strlen(s) + _n / _N",
            "s != s[_n-1]",
            "s[_n] == s[_N]",
            "\"\" == s[_n+1]",
            "strlen(big[_n-1]) + strlen(s[0]) + strlen(s[_N+1])",
            "s[_n - (s == s[_n-1])] < s[strlen(s)]",
            "missing(s[_n+1])",
            "inlist(s[.], a, \"\") + inrange(s[2.9], a[k], s)",
        ] {
            assert_same(&session, source);
        }
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        for i in 0..1500 {
            if i == 1200 {
                // The last fifth in groups, where `_n`, `_N` and `x[_n-1]` are those of the group.
                let context = ByGroupContext::from_contiguous_keys(&session, &["g".to_string()])
                    .expect("groups");
                session.set_by_group_context(Some(context));
            }
            assert_same(&session, &number(&mut random, 3));
        }
    }

    #[test]
    fn functions_of_dates_match_the_row_evaluator() {
        let session = session();
        for f in [
            "year",
            "month",
            "day",
            "quarter",
            "week",
            "dow",
            "doy",
            "mofd",
            "qofd",
            "yofd",
            "wofd",
            "dofm",
            "dofq",
            "dofy",
            "dofc",
            "dofC",
            "dofw",
            "halfyear",
            "hh",
            "YEAR",
            "Mofd",
            "daysinmonth",
            "cofd",
            "isleapyear",
        ] {
            for x in [
                "day",
                "x",
                "x * 100",
                "day * 86400000",
                "_n",
                "k",
                "2936549 + k / 2",
                "-679350 + k / 2",
                "96479 + _n",
                "-22321 + k",
                "1e12 + k",
                "1e300",
                "real(num) + 1960",
            ] {
                assert_same(&session, &format!("{f}({x})"));
            }
        }
        for source in [
            "mdy(k + 3, x, 1990 + k)",
            "mdy(2, 29.5, 1890 + _n)",
            "mdy(k, 1, 1e300)",
            "ym(1960 + x, k + 3)",
            "yq(1960.5 + _n, k)",
            "yw(2000, _n)",
            "nextdow(day / 100, k)",
            "hms(k + 3, _n, x)",
            "mdyhms(k + 3, _n, 2000, 1, 2, x)",
            "year(date(when, \"DMY\")) == 1990 + k",
            "(dow(day) + 1) * month(day) + cond(year(day) > 2000, 1, k)",
        ] {
            assert_same(&session, source);
        }
    }

    #[test]
    fn functions_of_numbers_match_the_row_evaluator() {
        let mut session = session();
        session
            .run_script("generate double p = _n / 91\nreplace p = . in 9\nreplace p = 1 in 10")
            .expect("probabilities");
        let of_one = "float normden normalden lnnormalden normprob invnorm lnnormal";
        let of_two = "t ttail tprob invttail invt chi2 chi2tail chiprob invchi2 invchi2tail invchi \
                      comb normalden normden lnnormalden reldif irecode atan2";
        let of_three = "F Fden Ftail fprob invF invFtail binormal binorm normalden lnnormalden \
                        irecode";
        let of_four = "autocode hypergeometric hypergeometricp irecode";
        let numbers = [
            "x", "k", "p", "_n", "x[_n-1]", "2", "0", "-3", "2.5", ".", ".b",
        ];
        for version in ["19", "12", "9"] {
            session
                .run_script(&format!("version {version}"))
                .expect("version");
            let mut random = Random(0x5851_F42D_4C95_7F2D);
            for (count, names) in [(1, of_one), (2, of_two), (3, of_three), (4, of_four)] {
                for f in names.split_whitespace() {
                    if version != "9" && f == "normden" {
                        continue;
                    }
                    for _ in 0..12 {
                        let args = [(); 4].map(|()| random.pick(&numbers));
                        assert_same(&session, &format!("{f}({})", args[..count].join(", ")));
                    }
                }
            }
        }
        for source in [
            "float(1/3) == x",
            "autocode(x, 5, -8, 10)",
            "hypergeometric(20, 8, 6, k)",
            "irecode(x, -5, -1, 0, 2, 5.5, 7, 8, 9, 10, 11)",
            "irecode(x, 1, 1)",
            "min(x, maxdouble(), minbyte() * k) + epsfloat() + smallestdouble()",
            "x * invttail(40, .025) + Ftail(2, 30, x) - float(.b)",
        ] {
            assert_same(&session, source);
        }
    }

    #[test]
    fn everything_else_is_left_to_the_row_evaluator() {
        let session = session();
        for source in [
            "strlen(x)",
            "strlen(s, s)",
            "s == x",
            "x == s",
            "s + x == s",
            "inlist(s, \"a\", 1)",
            "inlist(s)",
            "inrange(s, \"a\", 1)",
            "real(x)",
            "strpos(s, 1)",
            "substr(s, 1) == \"a\"",
            "substr(s, \"1\", 1) == \"a\"",
            "cond(s, \"a\", \"b\") == \"a\"",
            "cond(x, \"a\", 1) == \"a\"",
            "strlen(x[_n - 1])",
            "strlen(s[a])",
            "strlen(s[runiform()])",
            "strlen(nosuch[1])",
            "strlen(text[1])",
            "strlen(nosuch)",
            "strlen(substr(s, runiform(), 1))",
            "strlen(substr(s, sum(x), 1))",
            "regexm(s, \"1\")",
            "string(x, s) == \"1\"",
            "year(s)",
            "year(x, x)",
            "mdy(1, 2)",
            "float(x, 1)",
            "float(s)",
            "normden(x)",
            "irecode(x)",
            "chi2(x)",
            "AUTOCODE(x, 5, -8, 10)",
            "dofc(\"a\")",
            "DOFC(x)",
            "today()",
            "-s == s",
            "s * 2 == s",
            "s * s == s",
            "char(s) == s",
            "char(34, 1) == s",
            "strtoname(x) == s",
            "plural(s, 2) == s",
        ] {
            let expr = parse_expr(source).unwrap_or_else(|err| panic!("{source}: {err:?}"));
            assert!(eval_numeric_bound(&expr, &session).is_none(), "{source}");
        }
        for source in ["s", "substr(s, 1, 2)", "s + a", "string(x)"] {
            let expr = parse_expr(source).expect("expression");
            assert!(eval_numeric_bound(&expr, &session).is_none(), "{source}");
            assert!(BoundStrExpr::compile(&expr, &session, None).is_some());
        }
    }

    #[test]
    fn columns_and_subscripts_are_listed() {
        let session = session();
        let col = |name: &str| session.dataset().variable_index(name).expect("column");
        let expr = parse_expr("strlen(substr(s, k[_n+1], x)) + mofd(day)").expect("expression");
        let bound = BoundNumExpr::compile(&expr, &session, None, false).expect("covered");
        for name in ["s", "k", "x", "day"] {
            assert!(bound.references_col(col(name)), "{name}");
            assert_eq!(bound.has_subscript_on(col(name)), name == "k", "{name}");
        }
        assert!(!bound.references_col(col("a")));
        assert!(BoundNumExpr::compile(&expr, &session, Some(col("k")), false).is_none());
        assert!(BoundNumExpr::compile(&expr, &session, Some(col("x")), false).is_some());
    }

    /// A condition is kept between the passes of a loop while its column becomes a `strL`, which
    /// can hold zero bytes. The counts are Stata's.
    #[test]
    fn a_kept_condition_reads_a_column_that_became_strl() {
        let mut session = session();
        session
            .run_script(
                "clear\nset obs 5\ngenerate s = \"ab\" + string(_n)\n\
                 forvalues i = 1/3 {\n\
                 count if strlen(s) > 3\nlocal n`i' = r(N)\n\
                 count if strlen(substr(s, 2, 9)) > 2\nlocal m`i' = r(N)\n\
                 replace s = s + \"x\" * 2100 if _n > `i'\n\
                 mata: st_sstore(4, \"s\", \"ab\" + char(0) + \"xyz\")\n}\n",
            )
            .expect("loop");
        let counts = ["n1", "n2", "n3", "m1", "m2", "m3"].map(|n| session.local_macro(n));
        assert_eq!(counts, ["0", "4", "4", "0", "4", "4"].map(Some));
    }

    /// `normalden(z, s)` changed in version 13, `norm()` ended with version 10: a loop that changes
    /// the version must not keep what it compiled in the pass before.
    #[test]
    fn a_kept_expression_follows_the_version() {
        let mut session = session();
        session
            .run_script(
                "generate double density = 0\n\
                 foreach v in 12 19 12 {\nversion `v'\n\
                 quietly count if normalden(x, 2) > .15\nlocal counts `counts' `r(N)'\n\
                 quietly replace density = lnnormalden(x, 2)\n\
                 quietly count if density > -2\nlocal counts `counts' `r(N)'\n}\n\
                 foreach v in 9 19 9 {\nversion `v'\n\
                 capture count if norm(x) > .5\nlocal codes `codes' `=_rc'\n}\n",
            )
            .expect("loops");
        assert_eq!(session.local_macro("codes"), Some("0 133 0"));
        let counts = session.local_macro("counts").expect("counts");
        let counts: Vec<&str> = counts.split_whitespace().collect();
        assert_eq!(counts[..2], counts[4..]);
        assert!(
            counts[0] != counts[2] && counts[1] != counts[3],
            "{counts:?}"
        );
    }

    /// The functions of [`Made`] against their plainest forms.
    #[test]
    fn made_texts_match_their_definitions() {
        let text = |bytes: &[u8]| match std::str::from_utf8(bytes) {
            Ok(text) => StataValue::Str(text.to_string()),
            Err(_) => StataValue::StrBytes(bytes.to_vec()),
        };
        let whole = |n: i64| StataValue::Numeric(StataNum::Finite(n as f64));
        let made = |name: &str, vals: &[StataValue]| -> Vec<u8> {
            let value = made(name, vals).unwrap_or_else(|err| panic!("{name}: {err:?}"));
            value.as_bytes_if_string().expect("text").to_vec()
        };
        let mut random = Random(0x9E6C_63D0_876A_3F6B);
        for _ in 0..20_000 {
            let s = random.bytes(b" a_B19.-`\t \xc3\xa9", 40);
            let (from, to) = (random.bytes(b"aB", 2), random.bytes(b"-+a", 3));
            let n = random.below(40) as i64 - 3;
            let args = [text(&s), whole(n)];
            let chars: Vec<char> = String::from_utf8_lossy(&s).chars().collect();

            let mut reversed = s.clone();
            reversed.reverse();
            assert_eq!(made("strreverse", &args[..1]), reversed);
            let reversed: String = chars.iter().rev().collect();
            assert_eq!(made("ustrreverse", &args[..1]), reversed.as_bytes());

            for prefix in [true, false] {
                let digit = prefix && s.first().is_some_and(u8::is_ascii_digit);
                let kept =
                    |b: u8| b.is_ascii_alphanumeric() || !(b' '..=b'~').contains(&b) || b == b'`';
                let name = s.iter().map(|&b| if kept(b) { b } else { b'_' });
                let name: Vec<u8> = digit
                    .then_some(b'_')
                    .into_iter()
                    .chain(name)
                    .take(32)
                    .collect();
                let vals = [args[0].clone(), whole(i64::from(prefix) * 2)];
                assert_eq!(made("strtoname", &vals), name, "{s:?}");
            }

            let mut left = n.max(0);
            let words: Vec<&[u8]> = s
                .split(|&b| b == b' ')
                .map(|word| {
                    let found = !word.is_empty() && word == from && left > 0;
                    left -= i64::from(found);
                    if found { &to[..] } else { word }
                })
                .collect();
            let vals = [args[0].clone(), text(&from), text(&to), whole(n)];
            assert_eq!(
                made("subinword", &vals),
                words.join(&b' '),
                "{s:?} {from:?}"
            );

            // A byte that is no UTF-8 stays, as one character.
            let short = made("abbrev", &args);
            let inside = bytes_to_text(&s).trim_matches(' ').to_string();
            if !inside.contains('.') {
                let width = n.clamp(5, 32) as usize;
                let short = bytes_to_text(&short);
                let cut: String = inside.chars().take(32).collect();
                assert_eq!(short.chars().count(), cut.chars().count().min(width));
                assert!(short == cut || short.contains('~'), "{inside} {n} {short}");
            }

            let plural = match (n.abs(), to.first()) {
                (1, _) => s.clone(),
                (_, Some(b'+')) => [&s[..], &to[1..]].concat(),
                (_, Some(b'-')) => s.strip_suffix(&to[1..]).unwrap_or(&s).to_vec(),
                _ => to.clone(),
            };
            assert_eq!(
                made("plural", &[whole(n), args[0].clone(), text(&to)]),
                plural
            );
        }
        assert_eq!(made("char", &[whole(233)]), [233]);
        assert_eq!(made("uchar", &[whole(233)]), "é".as_bytes());
        assert_eq!(made("char", &[whole(256)]), b"");
        assert_eq!(made("char", &[whole(0)]), [0]);
        assert_eq!(made("uchar", &[whole(0)]), [0]);
        let words = |s: &[u8], from: &[u8], to: &[u8], n| {
            made("subinword", &[text(s), text(from), text(to), whole(n)])
        };
        assert_eq!(words(b"a b c", b"a b", b"x", 9), b"x c");
        assert_eq!(words(b"   ", b" ", b"X", 2), b"X X");
        assert_eq!(words(b"b   ", b" ", b"ab", 2), b"b ab ");
        assert_eq!(made("uchar", &[whole(0xD800)]), b"");
        assert_eq!(made("plural", &[whole(2), text(b"cat")]), b"cats");
    }

    /// A call of constants is a literal, so that `subinstr(s, char(9), " ", .)` is as fast.
    #[test]
    fn made_constants_are_literals() {
        let session = session();
        for (source, expected) in [
            ("char(34)", &b"\""[..]),
            ("strtoname(\"1 a\")", b"_1_a"),
            ("plural(2, \"cat\")", b"cats"),
            ("strreverse(text)", b"1d"),
        ] {
            let expr = parse_expr(source).expect("expression");
            match BoundStrExpr::compile(&expr, &session, None) {
                Some(BoundStrExpr::Const(text)) => assert_eq!(text, expected, "{source}"),
                other => panic!("{source}: {other:?}"),
            }
        }
    }

    /// The functions of bytes against their plainest forms.
    #[test]
    fn functions_of_bytes_match_their_definitions() {
        use crate::commands::wildcard_match;
        let mut random = Random(0x2545_F491_4F6C_DD1D);
        let whole = |n: i64| StataNum::Finite(n as f64);
        for _ in 0..60_000 {
            let s = random.bytes(b" aAb \xc3\xa9\0", 9);
            let t = random.bytes(b"a b\xc3\xa9", 3);
            let u = random.bytes(b"xy", 3);
            let (n, m) = (random.below(9) as i64 - 4, random.below(7) as i64 - 1);

            let places = (0..=s.len()).filter(|&at| !t.is_empty() && s[at..].starts_with(&t));
            let places: Vec<usize> = places.collect();
            if t.is_empty() {
                assert_eq!(strpos(&s, &t), usize::from(!s.is_empty()));
                assert_eq!(strrpos(&s, &t), s.len());
            } else {
                assert_eq!(strpos(&s, &t), places.first().map_or(0, |at| at + 1));
                assert_eq!(strrpos(&s, &t), places.last().map_or(0, |at| at + 1));
            }

            let (mut out, mut at, mut replaced) = (Vec::new(), 0, 0);
            while at < s.len() {
                if replaced < m && places.contains(&at) {
                    out.extend_from_slice(&u);
                    at += t.len();
                    replaced += 1;
                } else {
                    out.push(s[at]);
                    at += 1;
                }
            }
            assert_eq!(subinstr_bytes(&s, &t, &u, whole(m)), out, "{s:?} {t:?} {m}");

            let words: Vec<&[u8]> = s.split(|&b| b == b' ').filter(|w| !w.is_empty()).collect();
            let index = if n > 0 { n - 1 } else { words.len() as i64 + n };
            let expected = match usize::try_from(index) {
                Ok(index) if n != 0 => words.get(index).copied().unwrap_or_default(),
                _ => &[],
            };
            assert_eq!(&s[word(&s, whole(n))], expected, "{s:?} {n}");
            assert_eq!(word_count(&s), words.len());

            let start = if n > 0 {
                n - 1
            } else if n < 0 {
                s.len() as i64 + n
            } else {
                s.len() as i64
            };
            let expected: Vec<u8> = (start..start + m.max(0))
                .filter(|_| start >= 0)
                .filter_map(|at| s.get(at as usize).copied())
                .collect();
            assert_eq!(s[substr(&s, whole(n), whole(m))], expected, "{s:?} {n} {m}");

            let text = String::from_utf8_lossy(&s);
            let chars: Vec<char> = text.chars().collect();
            let start = if n > 0 { n - 1 } else { chars.len() as i64 + n };
            let expected: String = (start..start + m.max(0))
                .filter(|_| n != 0 && start >= 0)
                .filter_map(|at| chars.get(at as usize))
                .collect();
            assert_eq!(text[usubstr(&text, whole(n), whole(m))], expected);

            let pattern = random.bytes(b"*?a b\xc3\xa9", 5);
            assert_eq!(
                strmatch(&s, &pattern),
                wildcard_match(&String::from_utf8_lossy(&pattern), &text),
                "{s:?} {pattern:?}"
            );

            let inner = trim(&s, true, true);
            let mut squeezed = s[..inner.start].to_vec();
            for at in inner.clone() {
                if s[at] != b' ' || s[at - 1] != b' ' {
                    squeezed.push(s[at]);
                }
            }
            squeezed.extend_from_slice(&s[inner.end..]);
            let mut in_place = s.clone();
            let len = squeeze_blanks(&mut in_place);
            assert_eq!(in_place[..len], squeezed, "{s:?}");
        }
        let missing = StataNum::Missing(StataMissing::Dot);
        assert_eq!(substr(b"abc", missing, whole(1)), 0..0);
        assert_eq!(substr(b"abc", whole(2), missing), 1..3);
        assert_eq!(subinstr_bytes(b"aaa", b"a", b"bb", missing), b"bbbbbb");
        assert_eq!(usubstr("aéb", whole(2), missing), 1..4);
        assert_eq!(word(b"a b", missing), 0..0);
        let mut text = *b"o'neil and mc-DONALD 2nd";
        proper(&mut text);
        assert_eq!(&text, b"O'Neil And Mc-Donald 2Nd");
    }

    fn row_text(session: &StataSession, expr: &Expr, row: usize) -> Vec<u8> {
        let value = eval_expr(expr, session, Some(row)).expect("text");
        value.as_bytes_if_string().expect("text").to_vec()
    }

    /// Whole columns against one row at a time.
    #[test]
    fn string_columns_match_the_row_evaluator() {
        let mut session = session();
        let mut random = Random(0xD1B5_4A32_D192_ED03);
        let n_obs = session.dataset().n_obs();
        let targets = ["s", "a", "num", "lng"]
            .map(|name| session.dataset().variable_index(name).expect("column"));
        let (mut generated, mut replaced) = (0, 0);
        for i in 0..1200 {
            if i == 900 {
                let context = ByGroupContext::from_contiguous_keys(&session, &["g".to_string()])
                    .expect("groups");
                session.set_by_group_context(Some(context));
            }
            let mut source = string(&mut random, 3);
            if random.below(3) == 0 {
                let times = random.pick(&[
                    "2",
                    "0",
                    "3.7",
                    "40",
                    "k",
                    "x",
                    "(7 - strlen(a))",
                    "cond(k > 0, 2.9, .)",
                    "strpos(s, \"1\")",
                    "(300 * k)",
                ]);
                source = match random.below(4) {
                    0 => format!("{source} * {times}"),
                    1 => format!("{times} * {source}"),
                    2 => format!("\"0\" * {times} + {source}"),
                    _ => format!("{source} + {times} * s + a"),
                };
            }
            let expr = parse_expr(&source).expect("expression");
            let selection = match random.below(4) {
                0 => RowSelection::All(n_obs),
                1 => RowSelection::Range(random.below(40), 41 + random.below(50)),
                2 => RowSelection::Mask((0..n_obs).map(|_| random.below(3) == 0).collect()),
                _ => RowSelection::Vec((0..n_obs).filter(|_| random.below(5) == 0).collect()),
            };
            let rows = selected_rows(&selection);
            let expected: Vec<_> = rows.iter().map(|&r| row_text(&session, &expr, r)).collect();
            let needs_strl = expected.iter().any(|s| s.len() > 2045 || s.contains(&0));

            let explicit = match random.below(4) {
                0 => Some(StataStorageType::Str(1 + random.below(9) as u16)),
                1 => Some(StataStorageType::Str(200)),
                _ => None,
            };
            let made = generate_text(&session, &expr, explicit, &selection);
            assert_eq!(made.is_none(), needs_strl, "{source}");
            if let Some((column, missing)) = made {
                generated += 1;
                let longest = expected.iter().map(Vec::len).max().unwrap_or(0).max(1);
                let storage = explicit.unwrap_or(StataStorageType::Str(longest as u16));
                assert_eq!(column.storage_type(), storage, "{source}");
                let mut want = vec![Vec::new(); n_obs];
                for (&row, text) in rows.iter().zip(&expected) {
                    want[row] = cut(text, column_width(&column)).to_vec();
                }
                for (row, want) in want.iter().enumerate() {
                    assert_eq!(col_str_bytes(&column, row), want, "{source} in row {row}");
                }
                let empty = want.iter().filter(|s| s.is_empty()).count();
                assert_eq!(missing, empty, "{source}");
                column.validate().expect("a valid column");
            }

            let target = targets[random.below(targets.len())];
            let own_element = format!("{}[", session.dataset().variables()[target].name);
            if source.starts_with(&own_element) {
                // See `a_text_is_carried_from_row_to_row`.
                continue;
            }
            let mut reads_itself = source.contains(&own_element);
            let promote = random.below(3) > 0;
            let (condition, active): (_, Vec<bool>) = if random.below(2) == 0 {
                (None, vec![true; rows.len()])
            } else {
                let condition = number(&mut random, 1);
                reads_itself |= condition.contains(&own_element);
                let condition = parse_expr(&condition).expect("condition");
                let truth = |&row: &usize| {
                    let value = eval_expr(&condition, &session, Some(row)).expect("condition");
                    value.as_num().expect("condition").is_truthy()
                };
                let active = rows.iter().map(truth).collect();
                (Some(condition), active)
            };
            let new = replace_text(
                &session,
                target,
                &expr,
                &selection,
                condition.as_ref(),
                promote,
            );
            let mut dataset = session.dataset().clone();
            let old = session.dataset().variables()[target].data();
            let changed: Vec<_> = rows
                .iter()
                .zip(&expected)
                .zip(active)
                .filter_map(|(row, active)| active.then_some(row))
                .collect();
            let needs_strl = changed
                .iter()
                .any(|(_, s)| s.len() > 2045 || s.contains(&0));
            assert_eq!(new.is_none(), needs_strl || reads_itself, "{source}");
            let Some(new) = new else { continue };
            replaced += 1;
            let longest = changed.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
            let width = match promote {
                true => column_width(old).max(longest as u16),
                false => column_width(old),
            };
            let counts = new.store(&mut dataset, target).expect("stored");
            assert!(!changed.is_empty() || dataset == *session.dataset());
            let new = dataset.variables()[target].data();
            assert_eq!(column_width(new), width, "{source}");
            let mut want: Vec<_> = (0..n_obs).map(|r| col_str_bytes(old, r).to_vec()).collect();
            let (mut changes, mut to_missing) = (0, 0);
            for (&row, text) in changed {
                let text = cut(text, width).to_vec();
                changes += usize::from(text != want[row]);
                to_missing += usize::from(text != want[row] && text.is_empty());
                want[row] = text;
            }
            for (row, want) in want.iter().enumerate() {
                assert_eq!(col_str_bytes(new, row), want, "{source} in row {row}");
            }
            assert_eq!(counts, (changes, to_missing), "{source}");
            new.validate().expect("a valid column");
        }
        assert!(generated > 600 && replaced > 400, "{generated} {replaced}");
    }

    /// `replace s = s[index]` copies texts that the same command has put into earlier rows. With
    /// `+ ""` the row evaluator does the same.
    #[test]
    fn a_text_is_carried_from_row_to_row() {
        let mut random = Random(0x94D0_49BB_1331_11EB);
        let mut session = session();
        session
            .run_script(
                "replace s = \"\" if mod(_n, 3)\nreplace num = \"\" if mod(_n, 4) < 2\n\
                 generate row = _n\nsort g row",
            )
            .expect("gaps");
        let indices = [
            "_n-1",
            "_n+1",
            "1",
            "_N",
            "_n-2",
            "_n",
            "0",
            "_N+1",
            ".",
            "k",
            "_n-k",
            "_N-_n+1",
            "x",
            "_n - (x > 0)",
            "k[_n-1]",
            "2.7",
            "strlen(s)",
            "real(num)",
        ];
        let mut different = std::collections::HashSet::new();
        for _ in 0..500 {
            let target = random.pick(&["s", "a", "num", "lng"]);
            let index = random.pick(&indices);
            let by = random.pick(&["", "by g: "]);
            let rows = random.pick(&["", "", " in 5/60", " in 30/l"]);
            let condition = match random.below(5) {
                0 => String::new(),
                1 | 2 => format!(" if {target} == \"\""),
                3 => format!(
                    " if {}",
                    random.pick(&["k > 0", "x < 3", "s < num", "_n > 2"])
                ),
                _ => format!(" if {target}[_n-1] != \"\" & {target} != a[_n+1]"),
            };
            let rows = if by.is_empty() { rows } else { "" };
            // Both in one session: `preserve` brings the data back.
            let texts = ["", " + \"\""].map(|added| {
                session
                    .run_script(&format!(
                        "preserve\n{by}replace {target} = {target}[{index}]{added}{condition}{rows}\n\
                         mata: st_local(\"texts\", invtokens(st_sdata(., \"{target}\")', \"|\"))\n\
                         restore"
                    ))
                    .unwrap_or_else(|err| panic!("{by}{target}[{index}]{condition}: {err:?}"));
                session.local_macro("texts").expect("texts").to_string()
            });
            different.insert(texts[0].clone());
            assert_eq!(texts[0], texts[1], "{by}{target}[{index}]{condition}{rows}");
        }
        assert!(different.len() > 100, "{}", different.len());
    }

    fn column_width(column: &ColumnData) -> u16 {
        match column.storage_type() {
            StataStorageType::Str(width) => width,
            other => panic!("{other} is not a str#"),
        }
    }

    /// `replace` reads other rows of its own variable one after the other, and a numeric type or
    /// a `strL` asked for by name is not a `str#`.
    #[test]
    fn some_string_columns_are_left_to_the_row_evaluator() {
        let session = session();
        let column = |name: &str| session.dataset().variable_index(name).expect("column");
        let all = RowSelection::All(session.dataset().n_obs());
        let parse = |source: &str| parse_expr(source).expect("expression");
        for storage in [StataStorageType::StrL, StataStorageType::Byte] {
            assert!(generate_text(&session, &parse("s"), Some(storage), &all).is_none());
        }
        for source in ["x", "x[_n-1]", "s + x", "regexr(s, \"(\", \"\")", "nosuch"] {
            assert!(generate_text(&session, &parse(source), None, &all).is_none());
            assert!(
                replace_text(&session, column("s"), &parse(source), &all, None, true).is_none()
            );
        }
        for source in ["s[_n-1] + a", "substr(s[1], 1, 2)", "s[strlen(s[1])]"] {
            assert!(
                replace_text(&session, column("s"), &parse(source), &all, None, true).is_none()
            );
        }
        for target in ["big", "x"] {
            let target = column(target);
            assert!(replace_text(&session, target, &parse("s"), &all, None, true).is_none());
        }
        let condition = parse("s[_n-1] == \"id1\"");
        let new = replace_text(
            &session,
            column("s"),
            &parse("a"),
            &all,
            Some(&condition),
            true,
        );
        assert!(new.is_none());
    }

    /// Many rows in chunks, by one thread and by several.
    #[test]
    fn long_string_columns_do_not_depend_on_the_threads() {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "set processors 1\nset obs 40000\ngenerate s = \"id\" + string(mod(_n * 7919, 5003))\n\
                 replace s = \"\" if mod(_n, 9) == 0",
            )
            .expect("data");
        let expr = parse_expr("upper(s) + substr(\"abcdefgh\", 1, mod(_n, 9))").expect("text");
        let all = RowSelection::All(40_000);
        let (one, missing) = generate_text(&session, &expr, None, &all).expect("covered");
        for row in (0..40_000).step_by(97) {
            assert_eq!(col_str_bytes(&one, row), row_text(&session, &expr, row));
        }
        session
            .run_script("capture set processors 4")
            .expect("threads");
        let four = generate_text(&session, &expr, None, &all).expect("covered");
        assert!(four == (one, missing));
    }
}
