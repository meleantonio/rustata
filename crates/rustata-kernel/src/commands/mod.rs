pub(crate) mod by_group;
mod column_numbers;
pub mod community_helpers;
pub mod constraints;
pub mod data;
pub mod data_glue;
pub(crate) mod destring;
pub mod excel;
mod fisher_exact;
pub mod gis;
pub mod graphics;
pub mod gtools;
pub(crate) mod help;
pub mod ineqdeco;
pub mod input;
pub mod inspect;
pub mod io;
pub(crate) mod narrowing;
pub mod nonparam;
pub mod panel;
pub mod pkg_mirror;
mod rank_correlation;
mod replace_blocks;
pub(crate) mod result_tables;
pub mod spss;
pub mod stats;
pub mod tabdisp;
pub mod vars_egen;
pub(crate) mod weak_instrument_values;
pub(crate) mod webuse;
pub mod wrangle;
pub mod xi;

use std::borrow::Cow;
use std::cell::Cell;
use std::ops::RangeInclusive;

thread_local! {
    /// The running session's `c(varabbrev)`, mirrored at every command dispatch so the
    /// dataset-level varlist resolvers can honour `set varabbrev off`.
    static VARABBREV: Cell<bool> = const { Cell::new(true) };
}

/// Mirror the running session's `c(varabbrev)` for this thread's varlist resolution.
pub(crate) fn set_thread_varabbrev(on: bool) {
    VARABBREV.with(|v| v.set(on));
}

/// Whether varlists of the running command accept unique abbreviations (`c(varabbrev)`).
pub(crate) fn varabbrev_enabled() -> bool {
    VARABBREV.with(Cell::get)
}

use crate::dataset::{RowList, StataDataset};
use crate::runtime::by_groups::MarkedGroup;
use crate::runtime::expr::{
    BoundEvalCtx, BoundNumExpr, DenseRows, DrawnExpr, Expr, FLAT_BLOCK_LEN, PreparedCols, RowBlock,
    count_on, draws, eval_expr, parse_expr,
};
use crate::runtime::str_expr::matches;
use crate::session::{SessionError, StataSession};

/// Parsed Stata option after `,` (e.g. `replace`, `delimiter(",")`, `varnames(1)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedOption {
    pub name: String,
    /// Original-case option token as written in the Stata command (for case-sensitive options).
    pub raw_name: String,
    /// The text between the parentheses, trimmed.
    pub arg: Option<String>,
    /// The same text as written.
    pub raw_arg: Option<String>,
    /// A tab or a line end stands between the name and the parenthesis.
    pub(crate) tab_before_arg: bool,
}

impl ParsedOption {
    /// Whether something stands between the parentheses, a blank for one.
    pub(crate) fn is_given(&self) -> bool {
        self.raw_arg.as_ref().is_some_and(|arg| !arg.is_empty())
    }

    /// Whether only blanks stand between the parentheses.
    pub(crate) fn is_blank(&self) -> bool {
        self.is_given() && self.arg.as_deref() == Some("")
    }

    /// `r(198)` when an option that takes no argument has one.
    pub(crate) fn no_arg(&self) -> Result<(), SessionError> {
        if self.arg.is_some() {
            return Err(SessionError::syntax(format!(
                "option {} takes no argument",
                self.name
            )));
        }
        Ok(())
    }
}

/// Parsed Stata `in` range qualifier (e.g. `in 1/5`, `in -3/l`, `in 2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InRange {
    pub start: InBound,
    pub end: InBound,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InBound {
    First,
    Last,
    Index(isize),
}

impl InRange {
    /// Resolve this `in` range against `n_obs` into a 0-based inclusive index range.
    pub fn resolve(&self, n_obs: usize) -> Result<RangeInclusive<usize>, SessionError> {
        if n_obs == 0 {
            return Err(SessionError::runtime(198, "obs must be between 1 and 0"));
        }
        let s = resolve_in_bound(self.start, n_obs)?;
        let e = resolve_in_bound(self.end, n_obs)?;
        if s > e {
            return Err(SessionError::runtime(
                198,
                format!("invalid in range {}/{}", s + 1, e + 1),
            ));
        }
        Ok(s..=e)
    }
}

fn resolve_in_bound(bound: InBound, n_obs: usize) -> Result<usize, SessionError> {
    let n = n_obs as isize;
    let one_based = match bound {
        InBound::First => 1,
        InBound::Last => n,
        InBound::Index(i) if i > 0 => i,
        InBound::Index(i) if i < 0 => n + 1 + i,
        InBound::Index(_) => {
            return Err(SessionError::runtime(
                198,
                format!("obs must be between 1 and {n_obs}"),
            ));
        }
    };
    if one_based < 1 || one_based > n {
        return Err(SessionError::runtime(
            198,
            format!("obs must be between 1 and {n_obs}"),
        ));
    }
    Ok((one_based - 1) as usize)
}

/// Split a command's argument tail at the first top-level `,` outside quotes, parens, and brackets.
#[must_use]
pub fn split_options(input: &str) -> (&str, &str) {
    let bytes = input.as_bytes();
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'`' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i] == b'"' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            compound_depth -= 1;
            i += 2;
            continue;
        }
        if compound_depth == 0 && bytes[i] == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes && compound_depth == 0 {
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b',' if paren_depth == 0 && bracket_depth == 0 => {
                    // Black-box Stata 19.5: trailing commas at the end of an options list
                    // (`reg y x, robust,`, `reg y x, cluster(id),`, `reg y x, ,`) are ignored,
                    // while non-trailing extra commas (`reg y x, , robust`, `reg y x, r, level(90)`)
                    // remain syntax errors (`r(198)`).
                    let opts = &input[i + 1..];
                    let opts = if opts.trim_end().ends_with(',') {
                        opts.trim_end_matches(|c: char| c.is_ascii_whitespace() || c == ',')
                    } else {
                        opts
                    };
                    return (&input[..i], opts);
                }
                _ => {}
            }
        }
        i += 1;
    }
    (input, "")
}

/// Result of splitting a Stata command tail across alternating top-level `,` segments:
/// `main [, opts1 [, qualifiers [, opts2 [, qualifiers2 ...]]]]`.
pub struct SplitCommandClauses<'a> {
    /// Segment before the first top-level `,`.
    pub main: &'a str,
    /// Combined option segments (odd top-level comma segments `1, 3, 5, ...`).
    pub options: Cow<'a, str>,
    /// Whether at least one top-level `,` appeared.
    pub has_comma: bool,
    /// Non-empty qualifier segments found in even segments `2, 4, 6, ...`.
    pub post_qualifiers: Vec<&'a str>,
}

/// Whether `trimmed` begins with a Stata qualifier token valid after a second top-level comma
/// (`if ...`, `in ...`, `[weight=exp]`, and when `allow_using_exp`, `using ...` or `=exp`).
fn starts_with_post_qualifier(trimmed: &str, allow_using_exp: bool) -> bool {
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if bytes.starts_with(b"if") {
        // A plus sign belongs to a number: `if+1`, but `if+b` and `if + b` are r(198).
        let condition = trimmed[2..].trim_start().strip_prefix('+');
        let is_number = |c: &str| {
            c.trim_start()
                .starts_with(|c: char| c.is_ascii_digit() || c == '.')
        };
        if condition.is_some_and(|c| !is_number(c)) {
            return false;
        }
        return match bytes.get(2).copied() {
            None => true,
            Some(b) if b.is_ascii_whitespace() => true,
            Some(b) => matches!(b, b'(' | b'[' | b'"' | b'`' | b'!' | b'~' | b'-' | b'+'),
        };
    }
    if bytes.starts_with(b"in") {
        return bytes.get(2).is_none_or(|b| b.is_ascii_whitespace());
    }
    if bytes[0] == b'[' {
        return true;
    }
    if allow_using_exp {
        if bytes.starts_with(b"using") && bytes.get(5).is_none_or(|b| b.is_ascii_whitespace()) {
            return true;
        }
        if bytes[0] == b'=' {
            return true;
        }
    }
    false
}

/// Split a Stata command tail across alternating top-level commas (`main, opts, quals, opts2, ...`).
///
/// Black-box Stata 19.5: commas outside quotes, parentheses, and brackets alternate between
/// option clauses (odd segments `1, 3, ...`) and post-option qualifier clauses (even segments
/// `2, 4, ...`). Empty even segments are skipped (handling `, opt,`, `, ,`, `, opt, , opt2`,
/// `, , , opt2`), while non-empty even segments that do not start with a qualifier (`if`, `in`,
/// `[weight]`, or `using`/`=exp` when allowed) fail with `r(198)`.
pub fn split_command_clauses(
    input: &str,
    allow_using_exp: bool,
) -> Result<SplitCommandClauses<'_>, SessionError> {
    let bytes = input.as_bytes();
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut commas: Vec<usize> = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'`' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i] == b'"' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            compound_depth -= 1;
            i += 2;
            continue;
        }
        if compound_depth == 0 && bytes[i] == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes && compound_depth == 0 {
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b',' if paren_depth == 0 && bracket_depth == 0 => commas.push(i),
                _ => {}
            }
        }
        i += 1;
    }

    match commas.as_slice() {
        [] => Ok(SplitCommandClauses {
            main: input,
            options: Cow::Borrowed(""),
            has_comma: false,
            post_qualifiers: Vec::new(),
        }),
        [c0] => Ok(SplitCommandClauses {
            main: &input[..*c0],
            options: Cow::Borrowed(&input[*c0 + 1..]),
            has_comma: true,
            post_qualifiers: Vec::new(),
        }),
        _ => {
            let main = &input[..commas[0]];
            let mut opt_parts: Vec<&str> = Vec::new();
            let mut post_qualifiers: Vec<&str> = Vec::new();
            for seg_idx in 1..=commas.len() {
                let start = commas[seg_idx - 1] + 1;
                let end = if seg_idx < commas.len() {
                    commas[seg_idx]
                } else {
                    input.len()
                };
                let seg = input[start..end].trim();
                if seg.is_empty() {
                    continue;
                }
                if seg_idx % 2 == 1 {
                    opt_parts.push(seg);
                } else {
                    if !starts_with_post_qualifier(seg, allow_using_exp) {
                        return Err(SessionError::syntax("option , not allowed"));
                    }
                    post_qualifiers.push(seg);
                }
            }
            let options = if opt_parts.is_empty() {
                Cow::Borrowed("")
            } else if opt_parts.len() == 1 {
                Cow::Borrowed(opt_parts[0])
            } else {
                Cow::Owned(opt_parts.join(" "))
            };
            Ok(SplitCommandClauses {
                main,
                options,
                has_comma: true,
                post_qualifiers,
            })
        }
    }
}

/// Split a command tail into `(main_with_relocated_qualifiers, combined_options)` for native
/// commands that accept `if` / `in` / `[weight]` qualifiers after a second top-level comma
/// (e.g. `pca x1 x2, components(2), if g == 1`, `regress y x, robust, if g == 1, level(90)`).
pub fn split_options_relocated(input: &str) -> Result<(Cow<'_, str>, Cow<'_, str>), SessionError> {
    let clauses = split_command_clauses(input, false)?;
    let main = if clauses.post_qualifiers.is_empty() {
        Cow::Borrowed(clauses.main)
    } else if clauses.main.trim().is_empty() {
        Cow::Owned(clauses.post_qualifiers.join(" "))
    } else {
        Cow::Owned(format!(
            "{} {}",
            clauses.main.trim_end(),
            clauses.post_qualifiers.join(" ")
        ))
    };
    Ok((main, clauses.options))
}

/// Parse Stata options after `,` into a list of `name` + optional `(arg)`.
pub fn parse_options(raw: &str) -> Result<Vec<ParsedOption>, SessionError> {
    let bytes = raw.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'('
            && bytes[i] != b')'
        {
            i += 1;
        }
        if i == name_start {
            return Err(SessionError::syntax(format!(
                "invalid option syntax near {:?}",
                &raw[i..]
            )));
        }
        let raw_name = raw[name_start..i].to_string();
        let name = raw_name.to_ascii_lowercase();
        // Stata accepts blanks between an option name and its parenthesized argument
        // (`keep (a b)`).
        let mut j = i;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        let mut tab_before_arg = false;
        if j < bytes.len() && bytes[j] == b'(' {
            tab_before_arg = bytes[i..j].iter().any(|blank| *blank != b' ');
            i = j;
        }
        let raw_arg = if i < bytes.len() && bytes[i] == b'(' {
            i += 1;
            let arg_start = i;
            let mut depth = 1usize;
            let mut in_quotes = false;
            let mut compound_depth = 0usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'`' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    compound_depth += 1;
                    i += 2;
                } else if compound_depth > 0
                    && bytes[i] == b'"'
                    && i + 1 < bytes.len()
                    && bytes[i + 1] == b'\''
                {
                    compound_depth -= 1;
                    i += 2;
                } else if compound_depth == 0 && bytes[i] == b'"' {
                    in_quotes = !in_quotes;
                    i += 1;
                } else if !in_quotes && compound_depth == 0 {
                    if bytes[i] == b'(' {
                        depth += 1;
                    } else if bytes[i] == b')' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    i += 1;
                } else {
                    i += 1;
                }
            }
            if depth != 0 {
                return Err(SessionError::syntax(format!(
                    "unclosed '(' in option {name}()"
                )));
            }
            let inner = raw[arg_start..i].to_string();
            i += 1; // consume ')'
            Some(inner)
        } else {
            None
        };
        out.push(ParsedOption {
            name,
            raw_name,
            arg: raw_arg.as_ref().map(|arg| arg.trim().to_string()),
            raw_arg,
            tab_before_arg,
        });
    }
    Ok(out)
}

/// Extract trailing top-level `if <expr>` and/or `in <range>` qualifiers from a command body
/// (before `,`). Returns `(prefix_without_qualifiers, Option<if_expr>, Option<InRange>)`.
pub fn extract_if_in(
    main: &str,
) -> Result<(String, Option<String>, Option<InRange>), SessionError> {
    split_if_in(main, false)
}

/// [`extract_if_in`] behind an expression, where `~` cannot belong to a variable list:
/// `generate q = x if~b` works, `summarize x if~b` does not.
pub(crate) fn extract_if_in_after_exp(
    main: &str,
) -> Result<(String, Option<String>, Option<InRange>), SessionError> {
    split_if_in(main, true)
}

fn split_if_in(
    main: &str,
    after_exp: bool,
) -> Result<(String, Option<String>, Option<InRange>), SessionError> {
    let bytes = main.as_bytes();
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;

    let mut if_pos: Option<usize> = None;
    let mut in_pos: Option<usize> = None;
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'`' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i] == b'"' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            compound_depth -= 1;
            i += 2;
            continue;
        }
        if compound_depth == 0 && bytes[i] == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes && compound_depth == 0 {
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                _ if paren_depth == 0 && bracket_depth == 0 => {
                    // Black-box Stata 19.5: `if` / `in` may immediately follow a weight bracket
                    // (`[aw=w]if(x>0)`, `[aw=w]in 1/5`) or a closing paren when followed by
                    // whitespace (`(x = z)if y>5`), and `if` may open an expression directly
                    // without a space before `(`, `[`, `"`, `` ` ``, `!`, `-`, or `+`. `~` needs an
                    // expression, a weight or an `in` range in front, not a variable list.
                    let prev_ws_or_bracket =
                        i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b']';
                    let prev_rparen = i > 0 && bytes[i - 1] == b')';
                    if (prev_ws_or_bracket || prev_rparen) && i + 2 <= bytes.len() {
                        let next_byte = bytes.get(i + 2).copied();
                        let next_ws_or_end = next_byte.is_none_or(|b| b.is_ascii_whitespace());
                        if &bytes[i..i + 2] == b"if" {
                            let next_if_ok = next_ws_or_end
                                || (prev_ws_or_bracket
                                    && next_byte.is_some_and(|b| {
                                        matches!(b, b'(' | b'[' | b'"' | b'`' | b'!' | b'-' | b'+')
                                            || b == b'~'
                                                && if after_exp {
                                                    !main[..i].ends_with(']')
                                                } else {
                                                    in_pos.is_some()
                                                        || main[..i].trim_end().ends_with(']')
                                                }
                                    }));
                            if next_if_ok && if_pos.is_none() {
                                if_pos = Some(i);
                                i += 2;
                                continue;
                            }
                        } else if &bytes[i..i + 2] == b"in" && next_ws_or_end && in_pos.is_none() {
                            in_pos = Some(i);
                            i += 2;
                            continue;
                        }
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }

    match (if_pos, in_pos) {
        (None, None) => Ok((main.trim().to_string(), None, None)),
        (Some(if_i), None) => {
            let prefix = main[..if_i].trim().to_string();
            let cond = main[if_i + 2..].trim().to_string();
            if cond.is_empty() {
                return Err(SessionError::syntax("if qualifier requires an expression"));
            }
            Ok((prefix, Some(cond), None))
        }
        (None, Some(in_i)) => {
            let prefix = main[..in_i].trim().to_string();
            let range_str = main[in_i + 2..].trim();
            let range = parse_in_range(range_str)?;
            Ok((prefix, None, Some(range)))
        }
        (Some(if_i), Some(in_i)) => {
            if if_i < in_i {
                let prefix = main[..if_i].trim().to_string();
                let cond = main[if_i + 2..in_i].trim().to_string();
                let range_str = main[in_i + 2..].trim();
                if cond.is_empty() {
                    return Err(SessionError::syntax("if qualifier requires an expression"));
                }
                let range = parse_in_range(range_str)?;
                Ok((prefix, Some(cond), Some(range)))
            } else {
                let prefix = main[..in_i].trim().to_string();
                let range_str = main[in_i + 2..if_i].trim();
                let cond = main[if_i + 2..].trim().to_string();
                if cond.is_empty() {
                    return Err(SessionError::syntax("if qualifier requires an expression"));
                }
                let range = parse_in_range(range_str)?;
                Ok((prefix, Some(cond), Some(range)))
            }
        }
    }
}

pub fn parse_in_range(raw: &str) -> Result<InRange, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("in qualifier requires a range"));
    }
    if let Some((lhs, rhs)) = trimmed.split_once('/') {
        let start = parse_in_bound(lhs.trim())?;
        let end = parse_in_bound(rhs.trim())?;
        Ok(InRange { start, end })
    } else {
        let bound = parse_in_bound(trimmed)?;
        Ok(InRange {
            start: bound,
            end: bound,
        })
    }
}

fn parse_in_bound(tok: &str) -> Result<InBound, SessionError> {
    if tok.eq_ignore_ascii_case("f") {
        return Ok(InBound::First);
    }
    if tok.eq_ignore_ascii_case("l") {
        return Ok(InBound::Last);
    }
    let idx = tok
        .parse::<isize>()
        .map_err(|_| SessionError::syntax(format!("invalid in range bound {tok:?}")))?;
    Ok(InBound::Index(idx))
}

/// Compact representation of a selected subset of observation rows in strictly ascending order.
#[derive(Debug, Clone)]
pub(crate) enum RowSelection {
    /// Every row `0..n_obs`.
    All(usize),
    /// Contiguous half-open range `start..end` within `0..n_obs`.
    Range(usize, usize),
    /// Strictly ascending row indices shared with the prepared columns of the dataset.
    Indexed(RowList),
    /// Strictly ascending row indices materialized from a filtered index lookup.
    Vec(Vec<usize>),
    /// Dense boolean mask of length `n_obs`.
    Mask(Vec<bool>),
}

/// Calls `f` for each row of a dense mask that is on, in ascending order.
#[inline]
pub(crate) fn for_each_row_of_mask(mask: &[bool], mut f: impl FnMut(usize)) {
    let mut places = [0; FLAT_BLOCK_LEN];
    for (block, flags) in mask.chunks(FLAT_BLOCK_LEN).enumerate() {
        // The rows are collected without a branch for each: nobody can guess whether it is taken.
        let rows = RowBlock::of(block * FLAT_BLOCK_LEN, flags, usize::MAX, &mut places);
        rows.for_each_row(&mut f);
    }
}

impl RowSelection {
    /// The selection if it is no list of a few rows, for an expression that is computed
    /// [for whole blocks](BoundNumExpr::whole_from) from this number of rows on.
    pub(crate) fn dense(&self, whole_from: usize) -> Option<DenseRows<'_>> {
        let (first, end, mask) = match self {
            Self::All(n) => (0, *n, None),
            Self::Range(first, end) => (*first, *end, None),
            Self::Mask(mask) => (0, mask.len(), Some(mask.as_slice())),
            Self::Indexed(_) | Self::Vec(_) => return None,
        };
        Some(DenseRows {
            first,
            end,
            mask,
            whole_from,
        })
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::All(n) => *n == 0,
            Self::Range(lo, hi) => lo >= hi,
            Self::Indexed(rows) => rows.as_slice().is_empty(),
            Self::Vec(rows) => rows.is_empty(),
            Self::Mask(mask) => !mask.iter().any(|&b| b),
        }
    }

    #[inline]
    pub(crate) fn count(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::Range(lo, hi) => hi.saturating_sub(*lo),
            Self::Indexed(rows) => rows.as_slice().len(),
            Self::Vec(rows) => rows.len(),
            Self::Mask(mask) => mask.chunks(FLAT_BLOCK_LEN).map(count_on).sum(),
        }
    }

    /// The selected rows in ascending order.
    pub(crate) fn rows(&self) -> SelectedRows<'_> {
        match self {
            Self::All(n) => SelectedRows::Span(0..*n),
            Self::Range(lo, hi) => SelectedRows::Span(*lo..*hi),
            Self::Indexed(rows) => SelectedRows::List(rows.as_slice().iter()),
            Self::Vec(rows) => SelectedRows::List(rows.iter()),
            Self::Mask(mask) => SelectedRows::Flags(mask, 0),
        }
    }

    pub(crate) fn contains(&self, row: usize) -> bool {
        match self {
            Self::All(n) => row < *n,
            Self::Range(lo, hi) => (*lo..*hi).contains(&row),
            Self::Indexed(rows) => rows.as_slice().binary_search(&row).is_ok(),
            Self::Vec(rows) => rows.binary_search(&row).is_ok(),
            Self::Mask(mask) => mask.get(row) == Some(&true),
        }
    }

    /// The selected rows that are also marked, in ascending order. Where either are few, the others
    /// are not looked at one by one.
    pub(crate) fn rows_marked(&self, marks: &[bool]) -> Vec<usize> {
        let is_short = match self {
            Self::Range(..) | Self::Indexed(_) | Self::Vec(_) => self.count() <= marks.len() / 4,
            Self::All(_) | Self::Mask(_) => false,
        };
        if is_short {
            let is_marked = |row: &usize| marks.get(*row) == Some(&true);
            return self.rows().filter(is_marked).collect();
        }
        let mut rows = Vec::with_capacity(marks.iter().filter(|&&on| on).count());
        for_each_row_of_mask(marks, |row| {
            if self.contains(row) {
                rows.push(row);
            }
        });
        rows
    }

    #[inline]
    pub(crate) fn for_each_row(&self, mut f: impl FnMut(usize)) {
        match self {
            Self::All(n) => {
                for row in 0..*n {
                    f(row);
                }
            }
            Self::Range(lo, hi) => {
                for row in *lo..*hi {
                    f(row);
                }
            }
            Self::Indexed(rows) => {
                for &row in rows.as_slice() {
                    f(row);
                }
            }
            Self::Vec(rows) => {
                for &row in rows {
                    f(row);
                }
            }
            Self::Mask(mask) => for_each_row_of_mask(mask, f),
        }
    }

    #[inline]
    pub(crate) fn try_for_each_row<E>(
        &self,
        mut f: impl FnMut(usize) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            Self::All(n) => {
                for row in 0..*n {
                    f(row)?;
                }
            }
            Self::Range(lo, hi) => {
                for row in *lo..*hi {
                    f(row)?;
                }
            }
            Self::Indexed(rows) => {
                for &row in rows.as_slice() {
                    f(row)?;
                }
            }
            Self::Vec(rows) => {
                for &row in rows {
                    f(row)?;
                }
            }
            Self::Mask(mask) => {
                for (row, &on) in mask.iter().enumerate() {
                    if on {
                        f(row)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The selected rows in ascending order if they are at most a quarter of all `n_obs`, for
    /// commands that then read and write these rows only.
    pub(crate) fn few_rows(&self, n_obs: usize) -> Option<Vec<usize>> {
        let count = self.count();
        if n_obs == 0 || count > n_obs / 4 {
            return None;
        }
        let mut rows = Vec::with_capacity(count);
        self.for_each_row(|row| rows.push(row));
        Some(rows)
    }

    pub(crate) fn to_mask(&self, n_obs: usize) -> Vec<bool> {
        match self {
            Self::All(n) => vec![true; *n],
            Self::Range(lo, hi) => {
                let mut mask = vec![false; n_obs];
                for slot in &mut mask[*lo..*hi] {
                    *slot = true;
                }
                mask
            }
            Self::Indexed(rows) => {
                let mut mask = vec![false; n_obs];
                for &row in rows.as_slice() {
                    mask[row] = true;
                }
                mask
            }
            Self::Vec(rows) => {
                let mut mask = vec![false; n_obs];
                for &row in rows {
                    mask[row] = true;
                }
                mask
            }
            Self::Mask(mask) => mask.clone(),
        }
    }

    pub(crate) fn into_mask(self, n_obs: usize) -> Vec<bool> {
        match self {
            Self::Mask(mask) => mask,
            rows => rows.to_mask(n_obs),
        }
    }
}

/// The rows of a [`RowSelection`], see [`RowSelection::rows`].
#[derive(Debug, Clone)]
pub(crate) enum SelectedRows<'a> {
    Span(std::ops::Range<usize>),
    List(std::slice::Iter<'a, usize>),
    /// One flag for each row, and the next row to look at.
    Flags(&'a [bool], usize),
}

impl Iterator for SelectedRows<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        match self {
            Self::Span(rows) => rows.next(),
            Self::List(rows) => rows.next().copied(),
            Self::Flags(flags, next) => {
                const BLOCK: usize = 64;
                while *next < flags.len() {
                    // Few of the rows may be selected: whole blocks without any go at once.
                    if next.is_multiple_of(BLOCK)
                        && let Some(block) = flags.get(*next..*next + BLOCK)
                        && !block.iter().fold(false, |any, &on| any | on)
                    {
                        *next += BLOCK;
                        continue;
                    }
                    *next += 1;
                    if flags[*next - 1] {
                        return Some(*next - 1);
                    }
                }
                None
            }
        }
    }
}

/// Evaluate combined `if` and `in` qualifiers (plus active `by`-group row restriction) into a
/// compact [`RowSelection`], using the prepared columns of the dataset and [`BoundNumExpr`]
/// when safe.
pub(crate) fn eval_row_selection(
    session: &StataSession,
    if_expr: Option<&str>,
    in_range: Option<&InRange>,
) -> Result<RowSelection, SessionError> {
    let parsed = match if_expr {
        Some(cond) => Some(parse_expr(cond)?),
        None => None,
    };
    eval_row_selection_from_ast(session, parsed.as_ref(), in_range)
}

pub(crate) fn eval_row_selection_from_ast(
    session: &StataSession,
    if_ast: Option<&Expr>,
    in_range: Option<&InRange>,
) -> Result<RowSelection, SessionError> {
    eval_row_selection_in_group(session, if_ast, in_range, None)
}

/// Evaluate a pure `BoundNumExpr` into `m_slice` in `FLAT_BLOCK_LEN` (64-row) packed blocks.
/// Canonical packed `f64` values map `0.0` to falsy and all non-zero finite + 27 missing sentinel
/// codes to truthy (`v != 0.0`), matching `StataNum::is_truthy` bit-for-bit.
pub(crate) fn eval_bound_slice_into_mask(
    bound: &BoundNumExpr,
    prep: &PreparedCols<'_>,
    ctx: &BoundEvalCtx<'_>,
    base: usize,
    m_slice: &mut [bool],
    r_slice: Option<&[bool]>,
) {
    let mut values = [0.0; FLAT_BLOCK_LEN];
    let mut places = [0; FLAT_BLOCK_LEN];
    let whole_from = bound.whole_from();
    for (block, flags) in m_slice.chunks_mut(FLAT_BLOCK_LEN).enumerate() {
        let first = block * FLAT_BLOCK_LEN;
        let rows = match r_slice {
            Some(rest) => RowBlock::of(
                base + first,
                &rest[first..][..flags.len()],
                whole_from,
                &mut places,
            ),
            None => RowBlock::Contig(base + first, flags.len()),
        };
        let values = bound.eval_row_block(prep, ctx, None, &rows, &mut values);
        rows.zip_cells(flags, base + first, values, |flag, value, on| {
            *flag |= on & (value != 0.0);
        });
    }
}

/// The rows of `in_range` and `extra_range` inside `session.row_restriction()`: from the first to
/// the last one, and which of them count if not all do.
fn row_window<'s>(
    session: &'s StataSession,
    in_range: Option<&InRange>,
    extra_range: Option<std::ops::Range<usize>>,
) -> Result<(std::ops::Range<usize>, Option<&'s [bool]>), SessionError> {
    use crate::session::RowRestriction;

    let n_obs = session.dataset().n_obs();
    let (mut lo, mut hi) = match in_range {
        Some(range) => {
            let resolved = range.resolve(n_obs)?;
            (*resolved.start(), *resolved.end() + 1)
        }
        None => (0, n_obs),
    };
    if let Some(r) = extra_range
        && r.start <= r.end
        && r.end <= n_obs
    {
        lo = lo.max(r.start);
        hi = hi.min(r.end);
    }
    let mask = match session.row_restriction().filter(|r| r.is_valid_for(n_obs)) {
        Some(RowRestriction::Range(r)) => {
            lo = lo.max(r.start);
            hi = hi.min(r.end);
            None
        }
        Some(RowRestriction::Mask(m)) => Some(m.as_slice()),
        None => None,
    };
    Ok((lo..hi, mask))
}

/// The rows where `cond` holds, if it has regular expressions that are searched for in all rows
/// first. `None` leaves it to the row evaluator, also when it reads another row of `target`, which
/// may have changed before its turn comes.
pub(crate) fn matching_rows(
    session: &StataSession,
    cond: &Expr,
    in_range: Option<&InRange>,
    target: usize,
) -> Result<Option<RowSelection>, SessionError> {
    let (window, mask) = row_window(session, in_range, None)?;
    if window.is_empty() {
        return Ok(None);
    }
    let Some(bound) = matches::condition(session, cond, window.clone(), mask, Some(target)) else {
        return Ok(None);
    };
    let ctx = BoundEvalCtx::from_session(session);
    let prep = bound.prepare_cols(&ctx);
    let mut rows = vec![false; session.dataset().n_obs()];
    let allowed = mask.map(|mask| &mask[window.clone()]);
    let found = &mut rows[window.clone()];
    eval_bound_slice_into_mask(&bound, &prep, &ctx, window.start, found, allowed);
    Ok(Some(RowSelection::Mask(rows)))
}

/// Evaluate `if` / `in` qualifiers inside `session.row_restriction()` and the rows of a `group`,
/// if there is one (`mark` / `marksample` inside `byable(recall)`).
///
/// Intersects contiguous ranges in O(1) and evaluates `if` only inside the effective window
/// (`O(|group|)` instead of `O(N)` when restricted to a small `by:` range). Black-box Stata 19.5:
/// `sum()` and random numbers in `if` step with the rows of the group only, also if these do not
/// stand side by side.
pub(crate) fn eval_row_selection_in_group(
    session: &StataSession,
    if_ast: Option<&Expr>,
    in_range: Option<&InRange>,
    group: Option<MarkedGroup>,
) -> Result<RowSelection, SessionError> {
    let n_obs = session.dataset().n_obs();
    let (extra_range, mut group_mask) = match group {
        Some(MarkedGroup::Range(range)) => (Some(range), None),
        Some(MarkedGroup::Mask(mask)) => (None, Some(mask)),
        None => (None, None),
    };
    // Black-box Stata 19.5: an unknown name or text is an error in `if` also without observations,
    // and one that comes before those of `in`.
    if n_obs == 0
        && let Some(condition) = if_ast
    {
        data::probe_expr_side_effect_free(session, condition, None)?.as_num()?;
        crate::runtime::expr_ext::reset_running_sums();
    }
    let (
        std::ops::Range {
            start: mut lo,
            end: mut hi,
        },
        mask_restriction,
    ) = row_window(session, in_range, extra_range)?;
    if lo >= hi {
        return Ok(RowSelection::Range(0, 0));
    }
    if let (Some(group), Some(rest)) = (&mut group_mask, mask_restriction) {
        (group.iter_mut().zip(rest)).for_each(|(group, rest)| *group &= rest);
    }
    let mask_restriction = group_mask.as_deref().or(mask_restriction);

    let Some(ast) = if_ast else {
        if let Some(rest) = mask_restriction {
            let mut mask = vec![false; n_obs];
            mask[lo..hi].copy_from_slice(&rest[lo..hi]);
            return Ok(RowSelection::Mask(mask));
        }
        return Ok(if lo == 0 && hi == n_obs {
            RowSelection::All(n_obs)
        } else {
            RowSelection::Range(lo, hi)
        });
    };

    // Fast path 0: narrow `[lo, hi)` using any `marksample`/`mark` variable's verified
    // `nonzero_bound` (guaranteed finite `0` outside the bound) so `byable(recall)` commands
    // such as `count if `touse''` or `summarize x if `touse''` run in `O(|group|)` instead of
    // scanning all `N` rows or preparing a column for searches.
    let mut narrowed_by_marker = false;
    if let Some(bound) = expr_nonzero_bound(session, ast) {
        lo = lo.max(bound.start);
        hi = hi.min(bound.end);
        narrowed_by_marker = true;
        if lo >= hi {
            return Ok(RowSelection::Range(0, 0));
        }
    }

    // Fast path 1: `col == const`, alone or as a part of the condition, in a loop over groups.
    let small_marker = narrowed_by_marker && hi - lo < n_obs / 64;
    if !small_marker
        && let Some(rows) = narrowing::find_rows(session, ast, lo..hi, mask_restriction)
    {
        return Ok(rows);
    }

    let window_len = hi - lo;
    let sparse_window = window_len.saturating_mul(4) < n_obs;

    // Fast path 2: pre-bound numeric expression using 64-row packed block evaluation.
    let bound = BoundNumExpr::compile(ast, session, None, false)
        .or_else(|| matches::condition(session, ast, lo..hi, mask_restriction, None));
    if let Some(bound) = bound {
        if let BoundNumExpr::Const(v) = bound {
            if !v.is_truthy() {
                return Ok(RowSelection::Range(0, 0));
            }
            if let Some(rest) = mask_restriction {
                let mut mask = vec![false; n_obs];
                mask[lo..hi].copy_from_slice(&rest[lo..hi]);
                return Ok(RowSelection::Mask(mask));
            }
            return Ok(if lo == 0 && hi == n_obs {
                RowSelection::All(n_obs)
            } else {
                RowSelection::Range(lo, hi)
            });
        }
        let ctx = BoundEvalCtx::from_session(session);
        if sparse_window {
            let prep = bound.prepare_cols(&ctx);
            let mut kept = Vec::with_capacity(window_len);
            let mut out_buf = [0.0f64; FLAT_BLOCK_LEN];
            if let Some(rest) = mask_restriction {
                let mut row_buf = [0usize; FLAT_BLOCK_LEN];
                let mut buf_len = 0usize;
                for (row, &allowed) in rest.iter().enumerate().take(hi).skip(lo) {
                    if !allowed {
                        continue;
                    }
                    row_buf[buf_len] = row;
                    buf_len += 1;
                    if buf_len == FLAT_BLOCK_LEN {
                        bound.eval_rows_packed_prepared(&prep, &ctx, &row_buf, &mut out_buf);
                        for (&r, &v) in row_buf.iter().zip(out_buf.iter()) {
                            if v != 0.0 {
                                kept.push(r);
                            }
                        }
                        buf_len = 0;
                    }
                }
                if buf_len > 0 {
                    bound.eval_rows_packed_prepared(
                        &prep,
                        &ctx,
                        &row_buf[..buf_len],
                        &mut out_buf[..buf_len],
                    );
                    for (&r, &v) in row_buf[..buf_len].iter().zip(out_buf[..buf_len].iter()) {
                        if v != 0.0 {
                            kept.push(r);
                        }
                    }
                }
            } else {
                let mut row = lo;
                while row < hi {
                    let len = (hi - row).min(FLAT_BLOCK_LEN);
                    bound.eval_block_packed_prepared(&prep, &ctx, row, &mut out_buf[..len]);
                    for (i, &v) in out_buf[..len].iter().enumerate() {
                        if v != 0.0 {
                            kept.push(row + i);
                        }
                    }
                    row += len;
                }
            }
            return Ok(if kept.is_empty() {
                RowSelection::Range(0, 0)
            } else {
                RowSelection::Vec(kept)
            });
        }
        let mut mask = vec![false; n_obs];
        #[cfg(not(target_arch = "wasm32"))]
        let ran_parallel = {
            let threads = session.processors();
            if threads > 1
                && crate::parallel::is_worth_threads(
                    window_len,
                    crate::parallel::PARALLEL_EXPR_THRESHOLD,
                )
            {
                use rayon::prelude::*;
                let chunk = crate::parallel::CHUNK_SIZE;
                let window_mask = &mut mask[lo..hi];
                crate::parallel::try_run_in_pool(threads, || {
                    if let Some(rest) = mask_restriction {
                        let window_rest = &rest[lo..hi];
                        window_mask
                            .par_chunks_mut(chunk)
                            .zip(window_rest.par_chunks(chunk))
                            .enumerate()
                            .for_each(|(ci, (m_chunk, r_chunk))| {
                                let prep = bound.prepare_cols(&ctx);
                                eval_bound_slice_into_mask(
                                    &bound,
                                    &prep,
                                    &ctx,
                                    lo + ci * chunk,
                                    m_chunk,
                                    Some(r_chunk),
                                );
                            });
                    } else {
                        window_mask
                            .par_chunks_mut(chunk)
                            .enumerate()
                            .for_each(|(ci, m_chunk)| {
                                let prep = bound.prepare_cols(&ctx);
                                eval_bound_slice_into_mask(
                                    &bound,
                                    &prep,
                                    &ctx,
                                    lo + ci * chunk,
                                    m_chunk,
                                    None,
                                );
                            });
                    }
                })
                .is_some()
            } else {
                false
            }
        };
        #[cfg(target_arch = "wasm32")]
        let ran_parallel = false;

        if !ran_parallel {
            let prep = bound.prepare_cols(&ctx);
            eval_bound_slice_into_mask(
                &bound,
                &prep,
                &ctx,
                lo,
                &mut mask[lo..hi],
                mask_restriction.map(|r| &r[lo..hi]),
            );
        }
        return Ok(RowSelection::Mask(mask));
    }

    // The same with random numbers, which are drawn in the order of the rows.
    if draws(ast)
        && let Some(bound) = BoundNumExpr::compile(ast, session, None, true)
    {
        let drawn = DrawnExpr::new(&bound);
        if sparse_window {
            let mut kept = Vec::new();
            drawn.rows_where(session, lo..hi, mask_restriction, |rows| {
                kept.extend_from_slice(rows);
            });
            return Ok(match kept.is_empty() {
                true => RowSelection::Range(0, 0),
                false => RowSelection::Vec(kept),
            });
        }
        let mut mask = vec![false; n_obs];
        drawn.rows_where(session, lo..hi, mask_restriction, |rows| {
            for &row in rows {
                mask[row] = true;
            }
        });
        return Ok(RowSelection::Mask(mask));
    }

    // Fallback: row-by-row general AST evaluation (preserves all string/error/RNG semantics).
    crate::runtime::expr_ext::reset_running_sums();
    if sparse_window {
        let mut kept = Vec::with_capacity(window_len);
        for row in lo..hi {
            if mask_restriction.is_some_and(|r| !r[row]) {
                continue;
            }
            let val = eval_expr(ast, session, Some(row))?;
            if val.as_num()?.is_truthy() {
                kept.push(row);
            }
        }
        crate::runtime::expr_ext::reset_running_sums();
        return Ok(if kept.is_empty() {
            RowSelection::Range(0, 0)
        } else {
            RowSelection::Vec(kept)
        });
    }
    let mut mask = vec![false; n_obs];
    for row in lo..hi {
        if mask_restriction.is_some_and(|r| !r[row]) {
            continue;
        }
        let val = eval_expr(ast, session, Some(row))?;
        mask[row] = val.as_num()?.is_truthy();
    }
    crate::runtime::expr_ext::reset_running_sums();
    Ok(RowSelection::Mask(mask))
}

/// Conservative bounding range `lo..hi` outside of which `ast` is guaranteed to evaluate without
/// error to falsy (`0.0`). Used to keep `byable(recall)` commands such as `count if `touse''`,
/// `summarize x if `touse''`, or `regress y x if `touse' & z > 0` strictly `O(|group|)`.
fn expr_nonzero_bound(session: &StataSession, ast: &Expr) -> Option<std::ops::Range<usize>> {
    use crate::dataset::StataNum;
    use crate::runtime::expr::BinaryOp;
    let ds = session.dataset();
    let var_bound = |name: &str| -> Option<std::ops::Range<usize>> {
        if matches!(name, "_rc" | "_pi" | "_n" | "_N") {
            return None;
        }
        let var = ds.variable(name)?;
        var.storage_type()
            .is_numeric()
            .then(|| var.nonzero_bound())?
    };
    let finite_num = |e: &Expr| -> Option<f64> {
        match e {
            Expr::Num(StataNum::Finite(v)) if v.is_finite() => Some(*v),
            _ => None,
        }
    };
    match ast {
        Expr::Ident(name) => var_bound(name),
        Expr::Binary { op, left, right } => match op {
            BinaryOp::Eq => {
                if let (Expr::Ident(name), Some(c)) = (left.as_ref(), finite_num(right))
                    && c != 0.0
                {
                    var_bound(name)
                } else if let (Some(c), Expr::Ident(name)) = (finite_num(left), right.as_ref())
                    && c != 0.0
                {
                    var_bound(name)
                } else {
                    None
                }
            }
            BinaryOp::Ne => {
                if let (Expr::Ident(name), Some(c)) = (left.as_ref(), finite_num(right))
                    && c == 0.0
                {
                    var_bound(name)
                } else if let (Some(c), Expr::Ident(name)) = (finite_num(left), right.as_ref())
                    && c == 0.0
                {
                    var_bound(name)
                } else {
                    None
                }
            }
            BinaryOp::Gt => {
                if let (Expr::Ident(name), Some(c)) = (left.as_ref(), finite_num(right))
                    && c >= 0.0
                {
                    var_bound(name)
                } else {
                    None
                }
            }
            BinaryOp::Lt => {
                if let (Some(c), Expr::Ident(name)) = (finite_num(left), right.as_ref())
                    && c >= 0.0
                {
                    var_bound(name)
                } else {
                    None
                }
            }
            BinaryOp::And => {
                let lb = expr_nonzero_bound(session, left);
                let rb = expr_nonzero_bound(session, right);
                match (lb, rb) {
                    (Some(a), Some(b)) => {
                        let start = a.start.max(b.start);
                        let end = a.end.min(b.end).max(start);
                        Some(start..end)
                    }
                    (Some(a), None)
                        if BoundNumExpr::compile(right, session, None, false).is_some() =>
                    {
                        Some(a)
                    }
                    (None, Some(b))
                        if BoundNumExpr::compile(left, session, None, false).is_some() =>
                    {
                        Some(b)
                    }
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

/// Evaluate combined `if` and `in` qualifiers into a per-observation boolean mask of length `n_obs`.
pub fn eval_row_mask(
    session: &StataSession,
    if_expr: Option<&str>,
    in_range: Option<&InRange>,
) -> Result<Vec<bool>, SessionError> {
    let sel = eval_row_selection(session, if_expr, in_range)?;
    Ok(sel.into_mask(session.dataset().n_obs()))
}

/// Expand a Stata varlist (`v1 v2`, `_all`, `*`, `prefix*`, `v1-v5`) into ordered variable names.
pub fn resolve_varlist(
    dataset: &StataDataset,
    raw: &str,
    empty_means_all: bool,
) -> Result<Vec<String>, SessionError> {
    // Stata's varlist parser ignores grouping parentheses (`sum (x) (y)`, `sum(x y)`).
    let normalized = join_range_spacing(&raw.replace(['(', ')'], " "));
    let tokens: Vec<&str> = normalized.split_whitespace().collect();
    if tokens.is_empty() {
        if empty_means_all {
            return Ok(dataset.variables().iter().map(|v| v.name.clone()).collect());
        }
        return Err(SessionError::syntax("varlist required"));
    }

    use crate::dataset::ts_ops::{is_ts_column_name, may_stand_for};
    let vars = dataset.variables();
    let mut out: Vec<String> = Vec::new();
    let mut seen = vec![false; vars.len()];
    let mut push_idx = |idx: usize| {
        if !seen[idx] {
            seen[idx] = true;
            out.push(vars[idx].name.clone());
        }
    };

    for tok in tokens {
        if tok == "_all" || tok == "*" {
            for idx in (0..vars.len()).filter(|&idx| may_stand_for(tok, &vars[idx].name)) {
                push_idx(idx);
            }
            continue;
        }
        if let Some((start_name, end_name)) = tok.split_once('-') {
            // Black-box Stata 19.5: no range begins or ends with a lag.
            if is_ts_column_name(start_name) || is_ts_column_name(end_name) {
                return Err(SessionError::syntax(format!("{tok} invalid")));
            }
            let s_idx = abbreviated_variable_index(dataset, start_name)?;
            let e_idx = abbreviated_variable_index(dataset, end_name)?;
            if s_idx > e_idx {
                // Black-box Stata 19.5: a range never runs against the order of the data.
                return Err(SessionError::runtime(111, "variables out of order"));
            }
            for idx in s_idx..=e_idx {
                push_idx(idx);
            }
            continue;
        }
        if tok.contains(['*', '?']) && !tok.contains('~') {
            let mut matched = false;
            for (idx, var) in vars.iter().enumerate() {
                if wildcard_match(tok, &var.name) && may_stand_for(tok, &var.name) {
                    push_idx(idx);
                    matched = true;
                }
            }
            if !matched {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {tok} not found"),
                ));
            }
            continue;
        }
        let idx = abbreviated_variable_index(dataset, tok)?;
        push_idx(idx);
    }
    Ok(out)
}

/// The variables that an `export` command writes: all of them without a list, and a repeated one
/// each time.
pub(crate) fn resolve_exported_vars(
    dataset: &StataDataset,
    raw: &str,
) -> Result<Vec<String>, SessionError> {
    if raw.trim().is_empty() {
        return resolve_varlist(dataset, raw, true);
    }
    resolve_varlist_repeats(dataset, raw)
}

/// [`resolve_varlist`] without its removal of duplicates: `x x*` names `x` twice.
pub(crate) fn resolve_varlist_repeats(
    dataset: &StataDataset,
    raw: &str,
) -> Result<Vec<String>, SessionError> {
    let mut out = Vec::new();
    for word in join_range_spacing(&raw.replace(['(', ')'], " ")).split_whitespace() {
        out.extend(resolve_varlist(dataset, word, false)?);
    }
    if out.is_empty() {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    Ok(out)
}

/// The variable `name` names in a varlist: an exact match, else (under `set varabbrev on`, the
/// default) the unique variable it abbreviates. No match is `r(111)` `variable not found`,
/// several are `r(111)` `ambiguous abbreviation`.
///
/// Black-box Stata 19.5: `ab~yz` is an abbreviation too, whatever `varabbrev` says. Each `~`
/// stands for zero or more characters, and it cannot be combined with `*` or `?` (`r(198)`).
pub(crate) fn abbreviated_variable_index(
    dataset: &StataDataset,
    name: &str,
) -> Result<usize, SessionError> {
    if let Some(idx) = dataset.variable_index(name) {
        return Ok(idx);
    }
    let tilde = name.contains('~');
    if tilde && name.contains(['*', '?']) {
        return Err(SessionError::syntax(format!("{name} invalid name")));
    }
    let pattern = if tilde {
        name.replace('~', "*")
    } else {
        String::new()
    };
    let mut found: Option<usize> = None;
    if !name.is_empty() && (tilde || varabbrev_enabled()) {
        for (idx, var) in dataset.variables().iter().enumerate() {
            let is_meant =
                var.name.starts_with(name) || (tilde && wildcard_match(&pattern, &var.name));
            if is_meant && crate::dataset::ts_ops::may_stand_for(name, &var.name) {
                if found.is_some() {
                    return Err(SessionError::runtime(
                        111,
                        format!("{name} ambiguous abbreviation"),
                    ));
                }
                found = Some(idx);
            }
        }
    }
    found.ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
}

/// Stata accepts whitespace around the range dash (`a1- a3`, `a1 - a3`, `a1 -a3`).
pub(crate) fn join_range_spacing(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut depth = 0_usize;
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if ch == '-' && depth == 0 {
            while out.ends_with(char::is_whitespace) {
                out.pop();
            }
            out.push('-');
            while chars.peek().is_some_and(|c| c.is_whitespace()) {
                chars.next();
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub(crate) fn wildcard_match(pattern: &str, text: &str) -> bool {
    // Characters, not bytes: `?` stands for one letter of `région`.
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    glob_match(&p, &t)
}

/// Whether all of `text` matches `pattern`, over characters or bytes: `*` any run, `?` one unit.
pub(crate) fn glob_match<T: Copy + PartialEq + From<u8>>(pattern: &[T], text: &[T]) -> bool {
    let (star, any) = (T::from(b'*'), T::from(b'?'));
    let (mut p, mut t) = (0, 0);
    // Where the last `*` stands and how much of the text it has to leave alone.
    let mut last: Option<(usize, usize)> = None;
    while t < text.len() {
        match pattern.get(p) {
            Some(&c) if c == star => {
                last = Some((p, t));
                p += 1;
            }
            Some(&c) if c == any || c == text[t] => {
                p += 1;
                t += 1;
            }
            _ => {
                let Some((star_at, from)) = last else {
                    return false;
                };
                last = Some((star_at, from + 1));
                p = star_at + 1;
                t = from + 1;
            }
        }
    }
    pattern[p..].iter().all(|&c| c == star)
}

/// Whether `name` may name a new variable: a well-formed Stata name (see
/// [`is_valid_stata_name_syntax`]) that is not reserved.
///
/// Black-box Stata 19.5 (`rename`, `egen`, `predict`): `_b _coef _cons _n _N _pi _pred _rc`,
/// the storage types `byte int long float double strL str1..` (any width written without a
/// leading zero), and `if in using with` are rejected with `r(198)`; `_all`, `_se`, `_skip`,
/// `str`, `str0`, `str01`, `strl` and every case variant are ordinary names.
#[must_use]
pub fn is_valid_stata_varname(name: &str) -> bool {
    is_valid_stata_name_syntax(name) && !is_reserved_stata_name(name)
}

/// Whether `name` is one of Stata's reserved words (see [`is_valid_stata_varname`]).
#[must_use]
pub fn is_reserved_stata_name(name: &str) -> bool {
    match name {
        "_b" | "_coef" | "_cons" | "_n" | "_N" | "_pi" | "_pred" | "_rc" | "_uniform" | "byte"
        | "int" | "long" | "float" | "double" | "strL" | "if" | "in" | "using" | "with" => true,
        _ => name.strip_prefix("str").is_some_and(|digits| {
            !digits.is_empty()
                && !digits.starts_with('0')
                && digits.bytes().all(|b| b.is_ascii_digit())
        }),
    }
}

/// Whether `confirm name` holds for `name`. Black-box Stata 19.5: of the reserved words it takes
/// `_cons` and those like `str5`.
pub(crate) fn is_confirmed_name(name: &str) -> bool {
    let allowed = name == "_cons" || name.starts_with("str") && name != "strL";
    is_valid_stata_name_syntax(name) && (allowed || !is_reserved_stata_name(name))
}

/// Whether `name` is a syntactically well-formed Stata name (a letter or underscore, then
/// letters, digits or underscores, at most 32 characters), reserved words included. Used where
/// Stata accepts reserved words, such as `label define` and `estimates store` names.
///
/// Letters are those of any script (black-box Stata 19.5:
/// `generate région = ...`, `regress y i.région`), digits are `0-9`, and the limit counts
/// characters, not bytes.
#[must_use]
pub fn is_valid_stata_name_syntax(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_alphabetic() || first == '_') {
        return false;
    }
    name.chars().count() <= 32 && chars.all(|c| c.is_alphabetic() || c.is_ascii_digit() || c == '_')
}

/// The length of the quoted text at the start of `text` (`"..."` or `` `"..."' ``, with the compound
/// quotes nested in it), `None` when its quote is never closed.
pub(crate) fn quoted_len(text: &str) -> Option<usize> {
    if !text.starts_with("`\"") {
        return text[1..].find('"').map(|at| at + 2);
    }
    let (mut at, mut depth) = (2, 1);
    while depth > 0 {
        let rest = text.as_bytes().get(at..).filter(|rest| !rest.is_empty())?;
        if rest.starts_with(b"`\"") {
            depth += 1;
            at += 2;
        } else if rest.starts_with(b"\"'") {
            depth -= 1;
            at += 2;
        } else {
            at += 1;
        }
    }
    Some(at)
}

/// The text of a quoted argument. Black-box Stata 19.5: a quote that is never closed runs to the
/// end of the line (`label variable x "abc`, `do "file.do`, `save "f.dta, replace`).
pub fn unquote_stata_string(raw: &str) -> Result<String, SessionError> {
    let trimmed = raw.trim();
    for (open, close) in [("`\"", "\"'"), ("\"", "\"")] {
        if let Some(inner) = trimmed.strip_prefix(open) {
            if quoted_len(trimmed).is_none() {
                return Ok(inner.to_string());
            }
            if let Some(inner) = inner.strip_suffix(close) {
                return Ok(inner.to_string());
            }
        }
    }
    if trimmed.starts_with('"') || trimmed.ends_with('"') {
        return Err(SessionError::syntax("unmatched quote"));
    }
    Ok(trimmed.to_string())
}

/// Split tokens on top-level whitespace while keeping `"..."` and `` `"..."' `` intact. Black-box
/// Stata 19.5: a quote that is never closed ends with the input, and the token gets the one closing
/// quote that is missing (`: list uniq` of `a "b c` is `a "b c"`).
pub fn split_quoted_tokens(input: &str) -> Result<Vec<String>, SessionError> {
    Ok(closed(split_tokens(input, false)))
}

/// [`split_quoted_tokens`] for `merge`, where a quote ends a word (`using"a b"`).
pub(crate) fn split_file_tokens(input: &str) -> Vec<String> {
    closed(split_tokens(input, true))
}

/// The tokens with the quote that is never closed.
fn closed((mut tokens, open): (Vec<String>, bool)) -> Vec<String> {
    if let Some(last) = tokens.last_mut().filter(|_| open) {
        last.push_str(if last.starts_with('"') { "\"" } else { "\"'" });
    }
    tokens
}

/// Whether `text` starts with a quote, plain or compound.
pub(crate) fn starts_quote(text: &str) -> bool {
    text.starts_with('"') || text.starts_with("`\"")
}

/// [`split_quoted_tokens`] for the commands that refuse a quote that is never closed.
pub fn split_closed_tokens(input: &str) -> Result<Vec<String>, SessionError> {
    match split_tokens(input, false) {
        (tokens, false) => Ok(tokens),
        _ => Err(SessionError::syntax("unmatched quote")),
    }
}

/// The tokens of `input` as they stand there, and whether the quote of the last one is never closed.
/// With `quote_ends_word` a word also ends before a quote (`1"a"`).
pub(crate) fn split_tokens(input: &str, quote_ends_word: bool) -> (Vec<String>, bool) {
    let mut out = Vec::new();
    let mut open = false;
    let mut rest = input.trim_ascii_start();
    while !rest.is_empty() {
        let len = if starts_quote(rest) {
            let len = quoted_len(rest);
            open = len.is_none();
            len
        } else {
            let mut ends = rest.char_indices().map(|(at, _)| at);
            ends.find(|&at| {
                rest.as_bytes()[at].is_ascii_whitespace()
                    || quote_ends_word && starts_quote(&rest[at..])
            })
        };
        let (token, tail) = rest.split_at(len.unwrap_or(rest.len()));
        out.push(token.to_string());
        rest = tail.trim_ascii_start();
    }
    (out, open)
}

#[cfg(test)]
mod row_selection_tests {
    use super::*;

    #[test]
    fn rows_of_a_selection_that_are_marked() {
        let marks: Vec<bool> = (0..500).map(|row| row % 3 == 0 || row > 450).collect();
        let every = |step: usize| (0..500).step_by(step).collect::<Vec<usize>>();
        for selection in [
            RowSelection::All(500),
            RowSelection::Range(0, 0),
            RowSelection::Range(20, 60),
            RowSelection::Range(20, 480),
            RowSelection::Vec(every(2)),
            RowSelection::Vec(every(50)),
            RowSelection::Vec(Vec::new()),
            RowSelection::Mask((0..500).map(|row| row % 7 == 0).collect()),
        ] {
            let mask = selection.to_mask(500);
            let both: Vec<usize> = (0..500).filter(|&row| mask[row] && marks[row]).collect();
            assert_eq!(selection.rows_marked(&marks), both, "{selection:?}");
            assert!((0..501).all(|row| selection.contains(row) == (mask.get(row) == Some(&true))));
        }
    }
}

#[cfg(test)]
mod parser_helper_tests {
    use super::*;

    #[test]
    fn rows_of_a_mask_are_visited_in_order() {
        for n in [0, 1, 63, 64, 65, 300] {
            for step in [1, 7, 64, 130] {
                let mask: Vec<bool> = (0..n).map(|row| row % step == step / 2).collect();
                let expected: Vec<usize> = (0..n).filter(|&row| mask[row]).collect();
                let selection = RowSelection::Mask(mask);
                let mut found = Vec::new();
                selection.for_each_row(|row| found.push(row));
                assert_eq!(found, expected);
                let few = n > 0 && 4 * expected.len() <= n;
                assert_eq!(selection.few_rows(n), few.then_some(expected));
            }
        }
    }

    #[test]
    fn split_options_strips_only_trailing_commas() {
        assert_eq!(split_options("y x, robust"), ("y x", " robust"));
        assert_eq!(split_options("y x, robust,"), ("y x", " robust"));
        assert_eq!(
            split_options("y x, cluster(countyid),"),
            ("y x", " cluster(countyid)")
        );
        assert_eq!(split_options("y x, robust , , "), ("y x", " robust"));
        assert_eq!(split_options("y x, ,"), ("y x", ""));
        assert_eq!(split_options("y x, , robust"), ("y x", " , robust"));
        assert_eq!(
            split_options("y x, vce(robust), level(90)"),
            ("y x", " vce(robust), level(90)")
        );
        assert_eq!(
            split_options(r#"y x, title("a,"),"#),
            ("y x", r#" title("a,")"#)
        );
    }

    #[test]
    fn extract_if_in_handles_unspaced_if_and_bracket_paren_boundaries() {
        assert_eq!(
            extract_if_in("x if(x>5)").unwrap(),
            ("x".to_string(), Some("(x>5)".to_string()), None)
        );
        assert_eq!(
            extract_if_in("if!missing(x)").unwrap(),
            (String::new(), Some("!missing(x)".to_string()), None)
        );
        assert_eq!(
            extract_if_in("y [aw=w]if(x>5)").unwrap(),
            ("y [aw=w]".to_string(), Some("(x>5)".to_string()), None)
        );
        assert_eq!(
            extract_if_in("y (x = z)if y>5").unwrap(),
            ("y (x = z)".to_string(), Some("y>5".to_string()), None)
        );
        assert_eq!(
            extract_if_in("y (x = z)if(y>5)").unwrap(),
            ("y (x = z)if(y>5)".to_string(), None, None)
        );
        assert_eq!(
            extract_if_in("x if~missing(x)").unwrap(),
            ("x if~missing(x)".to_string(), None, None)
        );
        assert_eq!(
            extract_if_in("x in1/5").unwrap(),
            ("x in1/5".to_string(), None, None)
        );
    }

    #[test]
    fn selected_rows_come_in_order_from_every_form() {
        for n in [0, 1, 63, 64, 65, 128, 200, 1000] {
            for step in [1, 2, 63, 64, 70, 500, 5000] {
                let rows: Vec<usize> = (0..n).filter(|row| (row + 3) % step == 0).collect();
                let mut flags = vec![false; n];
                rows.iter().for_each(|&row| flags[row] = true);
                let mask = RowSelection::Mask(flags);
                assert_eq!(mask.rows().collect::<Vec<_>>(), rows, "{n} {step}");
                let list = RowSelection::Vec(rows.clone());
                assert_eq!(list.rows().collect::<Vec<_>>(), rows, "{n} {step}");
            }
            assert!(RowSelection::All(n).rows().eq(0..n));
            assert!(RowSelection::Range(n / 2, n).rows().eq(n / 2..n));
        }
    }

    #[test]
    fn wildcards_match_whole_names() {
        for (pattern, text) in [
            ("", ""),
            ("*", ""),
            ("*b", "*ab"), // a star in the text is an ordinary character
            ("a*b*c", "abbcbc"),
            ("r?gion", "région"),
            ("**x?", "xxé"),
        ] {
            assert!(wildcard_match(pattern, text), "{pattern} {text}");
        }
        for (pattern, text) in [
            ("", "a"),
            ("?", ""),
            ("a*b", "abc"),
            ("a?", "a"),
            ("A", "a"),
        ] {
            assert!(!wildcard_match(pattern, text), "{pattern} {text}");
        }
    }
}
