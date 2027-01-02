use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::commands::{quoted_len, split_options};
use crate::dataset::{FxBuildHasher, StataNum};
use crate::runtime::expr::{eval_inline_expr, eval_scalar_expr};
use crate::runtime::expr_ext::stata_number;
use crate::runtime::source::is_valid_stata_name;
use crate::session::{Named, SessionError, StataMatrix, StataScalar, StataSession};

/// Upper bound on macro substitutions while expanding one line; substituted contents are
/// rescanned, so a self-referencing macro would otherwise never terminate.
const MAX_SUBSTITUTIONS: usize = 100_000;

/// Expand process-scoped local/global macros on one logical Stata line while preserving
/// balanced compound quotes `` `"..."' `` intact for downstream string parsing.
///
/// Local macro lookup reads strictly from the session's active top local frame.
/// Also supports Stata's `` `=expr' ``, `` `r(name)' ``, `` `e(name)' ``, `` `s(name)' ``,
/// `` `c(name)' ``, and `` `macval(name)' `` inline macro forms. Global references `$name` /
/// `${name}` expand only when the name starts with a letter or `_` (so `$1` and `$100` stay
/// literal, as in Stata).
///
/// The line is scanned once, left to right. Substituted macro contents are rescanned in place
/// (so contents that themselves hold macro references expand, and a trailing `$g` in the
/// contents can join with the text that follows), except `` `macval(name)' `` which is inserted
/// verbatim. A run of `k` backslashes immediately before `$` or `` ` `` escapes it: `k == 1`
/// drops the backslash and keeps the character literal (no expansion); `k >= 2` drops one
/// backslash and the reference still expands. The first character of rescanned contents never
/// counts toward such a run.
pub fn expand_line(session: &StataSession, raw: &str) -> Result<String, SessionError> {
    expand_line_overlay(session, raw).map(|(text, _)| text)
}

/// [`expand_line`] for a line about to run: the inline increments `` `x++' ``, `` `++x' ``,
/// `` `x--' ``, `` `--x' `` and inline `: subinstr ..., count(...)` it holds update macros.
pub fn expand_line_mut(session: &mut StataSession, raw: &str) -> Result<String, SessionError> {
    let (text, overlay) = expand_line_overlay(session, raw)?;
    for (name, value) in overlay.locals {
        session.set_local_macro(name, value);
    }
    for (name, value) in overlay.globals {
        session.set_global_macro(name, value);
    }
    Ok(text)
}

/// Zero-allocation variant of [`expand_line_mut`]: returns `Cow::Borrowed(raw)` immediately when
/// `raw` contains neither `` ` `` nor `$`.
pub fn expand_line_mut_cow<'a>(
    session: &mut StataSession,
    raw: &'a str,
) -> Result<Cow<'a, str>, SessionError> {
    if !raw.as_bytes().iter().any(|&b| b == b'`' || b == b'$') {
        return Ok(Cow::Borrowed(raw));
    }
    expand_line_mut(session, raw).map(Cow::Owned)
}

/// Macros updated by inline increments or `: subinstr ..., count(...)` while expanding one
/// line, read back by the references to their right (black-box Stata 19.5 expands strictly
/// left to right: `` `t' `t++' `` with `t = 0` is `0 0`, `` `t++' `t' `` is `0 1`).
#[derive(Default)]
struct LocalOverlay {
    locals: std::collections::BTreeMap<String, String>,
    globals: std::collections::BTreeMap<String, String>,
}

impl LocalOverlay {
    fn new() -> Self {
        Self::default()
    }

    fn get_local<'a>(&'a self, session: &'a StataSession, name: &str) -> &'a str {
        self.locals
            .get(name)
            .map(String::as_str)
            .or_else(|| session.local_macro(name))
            .unwrap_or("")
    }

    fn get_global<'a>(&'a self, session: &'a StataSession, name: &str) -> &'a str {
        self.globals
            .get(name)
            .map(String::as_str)
            .or_else(|| session.global_macro(name))
            .unwrap_or("")
    }

    fn expand_global<'a>(
        &'a self,
        session: &'a StataSession,
        name: &str,
    ) -> std::borrow::Cow<'a, str> {
        if let Some(sys) = session.dynamic_system_global(name) {
            return std::borrow::Cow::Owned(sys);
        }
        std::borrow::Cow::Borrowed(self.get_global(session, name))
    }
}

fn expand_line_overlay(
    session: &StataSession,
    raw: &str,
) -> Result<(String, LocalOverlay), SessionError> {
    let mut overlay = LocalOverlay::new();
    if !raw.contains('`') && !raw.contains('$') {
        return Ok((raw.to_string(), overlay));
    }
    let mut budget = MAX_SUBSTITUTIONS;
    // An expansion that leaves a compound quote open (`` `"  `:word 1 of "a""' `` consumes the
    // closing `'`) is not itself an error: Stata leaves the line to the command, so a guarded
    // `if 0 di ...` stays silent while `local` rejects the unbalanced text.
    let text = expand_text(session, raw, &mut budget, &mut overlay)?.text;
    Ok((text, overlay))
}

/// `` `x++' `` / `` `x--' `` (post) and `` `++x' `` / `` `--x' `` (pre): the local name, the
/// step, and whether the old value is substituted. Black-box Stata 19.5 steps in `` `x++ 1' `` and
/// `` `x++(2)' `` too, but `` `++x 1' `` is empty and `` `x ++' `` only `` `x' ``.
fn increment_reference(reference: &str) -> Option<(&str, f64, bool)> {
    let (name, rest) = split_macro_name(reference);
    for (op, delta) in [("++", 1.0), ("--", -1.0)] {
        if let Some(name) = reference
            .strip_prefix(op)
            .filter(|n| is_plain_macro_name(n))
        {
            return Some((name, delta, false));
        }
        if !name.is_empty() && rest.starts_with(op) {
            return Some((name, delta, true));
        }
    }
    None
}

/// Substitute an inline increment and record the new value. Black-box Stata 19.5: a macro that
/// does not hold a number as it is typed (nothing, `two`, `2+2`, a variable, `.`) substitutes
/// nothing and stays as it is; `2.5` steps to `3.5`.
fn inline_increment(
    session: &StataSession,
    overlay: &mut LocalOverlay,
    name: &str,
    delta: f64,
    post: bool,
) -> String {
    let current = overlay.get_local(session, name).trim().to_string();
    let next = match stata_number(current.as_bytes()) {
        Some(StataNum::Finite(value)) => {
            crate::session::StataScalar::from_f64(value + delta).to_macro_string()
        }
        // `1e400` is a number, too, but beyond the largest one.
        Some(StataNum::Missing(tag)) if !current.starts_with('.') => tag.as_str().to_string(),
        _ => return String::new(),
    };
    overlay.locals.insert(name.to_string(), next.clone());
    if post { current } else { next }
}

/// Output buffer that tracks the run of escape-capable backslashes at its end.
struct ExpandOut {
    text: String,
    trailing_escapes: usize,
}

impl ExpandOut {
    fn push(&mut self, ch: char, escape_capable: bool) {
        self.text.push(ch);
        if ch == '\\' && escape_capable {
            self.trailing_escapes += 1;
        } else {
            self.trailing_escapes = 0;
        }
    }

    fn push_str(&mut self, text: &str) {
        for ch in text.chars() {
            self.push(ch, true);
        }
    }

    /// Add text without a backslash.
    fn push_plain(&mut self, text: &str) {
        if !text.is_empty() {
            self.text.push_str(text);
            self.trailing_escapes = 0;
        }
    }

    /// Add the contents of a macro that [`hold_no_reference`].
    fn push_contents(&mut self, contents: &str) {
        if !contents.is_empty() {
            self.text.push_str(contents);
            self.trailing_escapes = escapes_behind(contents);
        }
    }
}

/// Whether `b` belongs to a macro name. Black-box Stata 19.5: every character beyond ASCII does
/// (`local contrôles z`, `local a€ 5`).
#[inline]
pub(crate) fn is_macro_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || !b.is_ascii()
}

#[inline]
fn is_plain_macro_name(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(is_macro_name_byte)
}

/// Whether `s` may name a local macro: 1 to 31 characters, any of them first (`local 1é 5`).
pub(crate) fn is_local_macro_name(s: &str) -> bool {
    is_plain_macro_name(s) && s.chars().count() <= 31
}

/// Whether `c` is a letter (Unicode category L). `char::is_alphabetic` also takes `Ⅰ`, `Ⓐ` and
/// vowel signs, which start no name in Stata 19.5.
pub(crate) fn is_letter(c: char) -> bool {
    static LETTER: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"\p{L}").expect("a fixed pattern"));
    c.is_ascii_alphabetic()
        || !c.is_ascii() && c.is_alphabetic() && LETTER.is_match(c.encode_utf8(&mut [0; 4]))
}

/// The length of the global macro name behind a `$`, 0 when none starts there: the first character
/// is a letter or `_`, so `$1`, `$€` and `$–` are literal text.
#[inline]
pub(super) fn global_name_len(text: &str) -> usize {
    if text.starts_with(|c: char| c == '_' || is_letter(c)) {
        text.bytes().take_while(|b| is_macro_name_byte(*b)).count()
    } else {
        0
    }
}

/// What stands in `` `...' `` or `${...}` without the blanks behind it. A no-break space belongs to
/// a name, as in `local a\u{a0} 5`; behind anything else it is dropped too. Black-box Stata 19.5:
/// with a blank before it, every reference is empty (`` ` i' ``, `` ` =1+1' ``, `${ g}`).
fn reference_text(inner: &str) -> &str {
    let name = inner.trim_ascii_end();
    if is_plain_macro_name(name) {
        name
    } else {
        inner.trim_end()
    }
}

/// `text` split behind the macro name at its start, which may be empty.
fn split_macro_name(text: &str) -> (&str, &str) {
    text.split_at(text.bytes().take_while(|b| is_macro_name_byte(*b)).count())
}

/// The local macro that a reference means. Black-box Stata 19.5: the longest name at its start, and
/// what follows is ignored (`` `i-1' ``, `` `i 2' ``, `` `i.x' `` and `` `i:2' `` are all `` `i' ``).
/// A `(` or `[` right behind the name belongs to a function or a characteristic: `` `i(2)' `` and
/// `` `i[2]' `` are empty, but `` `i (2)' `` is `` `i' `` again. `` `*-1' `` is all arguments, which
/// no `++` can step.
fn local_name(reference: &str) -> &str {
    let (name, rest) = match reference.strip_prefix('*') {
        Some(rest) if rest.starts_with("++") || rest.starts_with("--") => return "",
        Some(rest) => ("*", rest),
        None => split_macro_name(reference),
    };
    if rest.starts_with(['(', '[']) {
        ""
    } else {
        name
    }
}

/// The global macro that `${reference}` means: the longest name at its start, whatever follows
/// (`${g-1}`, and here also `${g(2)}`, are `$g`).
fn global_name(reference: &str) -> &str {
    if is_plain_macro_name(reference) {
        reference
    } else {
        &reference[..global_name_len(reference)]
    }
}

/// The name in `macval(name)`; Stata ignores what follows the parenthesis, and `macval(*)` is empty.
fn macval_name(reference: &str) -> Option<&str> {
    let (name, _) = reference.strip_prefix("macval(")?.split_once(')')?;
    Some(name.trim_ascii()).map(|name| if name == "*" { "" } else { name })
}

/// Whether `s` starts with a blank beyond ASCII, such as the no-break space in text copied from a web
/// page. To Stata 19.5 that is no blank but a part of the word before it.
pub(crate) fn starts_with_wide_blank(s: &str) -> bool {
    s.starts_with(|c: char| !c.is_ascii() && c.is_whitespace())
}

/// Whether all of `s` is a name that `$` reads: a letter or `_` first.
pub(crate) fn is_global_macro_name(s: &str) -> bool {
    !s.is_empty() && global_name_len(s) == s.len()
}

/// Whether the `contents` of a macro hold no reference, so that they are copied as they are. Quotes
/// in them mean nothing here.
#[inline]
pub(super) fn hold_no_reference(contents: &str) -> bool {
    !contains_any(contents, *b"`$")
}

/// How many backslashes at the end of the `contents` of a macro may escape a `$` or backtick behind
/// them: the first character of contents never does.
pub(super) fn escapes_behind(contents: &str) -> usize {
    let run = contents.bytes().rev().take_while(|b| *b == b'\\').count();
    run.min(contents.len().saturating_sub(1))
}

/// The number of bytes before the first backtick, `$` or backslash of `text`.
fn plain_len(text: &str) -> usize {
    let is_special = |b: u8| u8::from(b == b'`') | u8::from(b == b'$') | u8::from(b == b'\\');
    let (blocks, _) = text.as_bytes().as_chunks::<64>();
    let is_plain = |block: &&[u8; 64]| block.iter().fold(0, |any, b| any | is_special(*b)) == 0;
    let start = 64 * blocks.iter().take_while(is_plain).count();
    let rest = text.as_bytes()[start..].iter();
    start + rest.take_while(|b| is_special(**b) == 0).count()
}

/// Whether `text` holds one of the `wanted` bytes. A block is compared as a whole, which compiles
/// to vector instructions: a macro can hold a list of thousands of names.
#[inline]
pub(super) fn contains_any<const N: usize>(text: &str, wanted: [u8; N]) -> bool {
    let is_wanted = |b: u8| wanted.iter().fold(0, |found, w| found | u8::from(b == *w));
    let any = |bytes: &[u8]| bytes.iter().fold(0, |found, b| found | is_wanted(*b)) != 0;
    let (blocks, rest) = text.as_bytes().as_chunks::<64>();
    blocks.iter().any(|block| any(block)) || any(rest)
}

/// Whether the `"'` that ends a compound quote stands in `text`.
pub(super) fn closes_compound_quote(text: &str) -> bool {
    let Some(behind) = text.as_bytes().get(1..) else {
        return false;
    };
    let any = |bytes: &[u8], behind: &[u8]| {
        let pairs = bytes.iter().zip(behind);
        let is_close = |(b, next): (&u8, &u8)| u8::from(*b == b'"') & u8::from(*next == b'\'');
        pairs.fold(0, |found, pair| found | is_close(pair)) != 0
    };
    let (blocks, rest) = text.as_bytes()[..behind.len()].as_chunks::<64>();
    let (blocks_behind, rest_behind) = behind.as_chunks::<64>();
    blocks.iter().zip(blocks_behind).any(|(a, b)| any(a, b)) || any(rest, rest_behind)
}

fn expand_text(
    session: &StataSession,
    source: &str,
    budget: &mut usize,
    overlay: &mut LocalOverlay,
) -> Result<ExpandOut, SessionError> {
    let mut out = ExpandOut {
        text: String::with_capacity(source.len()),
        trailing_escapes: 0,
    };
    let bytes = source.as_bytes();
    let mut index = 0usize;

    // Fast single-pass scan over borrowed `&str` (`OPT-12`): handles plain runs, simple
    // `` `name' `` locals, simple inline refs, and simple `$name` globals without allocating an
    // owned `input` buffer or shifting it with `replace_range`. Any nested reference or value
    // requiring rescanning seamlessly hands off the remaining suffix to `expand_text_rescan`.
    while index < bytes.len() {
        // Bulk-copy any plain run containing none of `` ` ``, `$` or `\`.
        let run = plain_len(&source[index..]);
        out.push_plain(&source[index..index + run]);
        index += run;
        if index >= bytes.len() {
            break;
        }

        let b = bytes[index];
        if b == b'\\' {
            out.text.push('\\');
            out.trailing_escapes += 1;
            index += 1;
            continue;
        }

        // `b` is `` ` `` or `$`.
        if out.trailing_escapes == 1 {
            out.text.pop();
            out.trailing_escapes = 0;
            out.text.push(char::from(b));
            index += 1;
            continue;
        }
        if out.trailing_escapes > 1 {
            return expand_text_rescan(session, &source[index..], out, budget, overlay);
        }

        if b == b'`' {
            if bytes.get(index + 1) == Some(&b'"') {
                out.text.push_str("`\"");
                out.trailing_escapes = 0;
                index += 2;
                continue;
            }
            let remainder = &source[index + 1..];
            let Some(end) = find_matching_local_end(remainder) else {
                out.text.push('`');
                out.trailing_escapes = 0;
                index += 1;
                continue;
            };
            let raw_inner = &remainder[..end];
            // If the reference name itself contains nested macros or escapes, use the full
            // rescan engine from `index`.
            if raw_inner
                .as_bytes()
                .iter()
                .any(|&c| c == b'`' || c == b'$' || c == b'\\')
            {
                return expand_text_rescan(session, &source[index..], out, budget, overlay);
            }
            let after = index + 1 + end + 1;
            let trimmed = reference_text(raw_inner);
            if is_plain_macro_name(trimmed) {
                let val = overlay.get_local(session, trimmed);
                if hold_no_reference(val) {
                    if *budget == 0 {
                        return Err(SessionError::MacroError {
                            message: "macro expansion depth exceeded".to_string(),
                            rc: 198,
                        });
                    }
                    *budget -= 1;
                    out.push_contents(val);
                    index = after;
                    continue;
                }
                return expand_text_rescan(session, &source[index..], out, budget, overlay);
            }
            if let Some(name) = macval_name(trimmed) {
                if let Some(val) = overlay.locals.get(name) {
                    out.push_str(&val.clone());
                } else if let Some(val) = session.local_macro(name) {
                    out.push_str(val);
                }
                index = after;
                continue;
            }
            let value = local_reference_value(session, trimmed, overlay)?;
            if hold_no_reference(&value) {
                if *budget == 0 {
                    return Err(SessionError::MacroError {
                        message: "macro expansion depth exceeded".to_string(),
                        rc: 198,
                    });
                }
                *budget -= 1;
                out.push_contents(&value);
                index = after;
                continue;
            }
            // Value itself contains macro/escape chars: splice it into rescan buffer directly so
            // side effects (like `x++`) are not evaluated twice.
            let mut input = String::with_capacity(value.len() + source.len() - after);
            input.push_str(&value);
            input.push_str(&source[after..]);
            if *budget == 0 {
                return Err(SessionError::MacroError {
                    message: "macro expansion depth exceeded".to_string(),
                    rc: 198,
                });
            }
            *budget -= 1;
            let contents_start = (!value.is_empty()).then_some(0);
            return expand_text_rescan_owned(session, input, contents_start, out, budget, overlay);
        }

        // `b == b'$'`
        let remainder = &source[index + 1..];
        let first_after = remainder.as_bytes().first().copied();
        if first_after == Some(b'`') || first_after == Some(b'{') {
            return expand_text_rescan(session, &source[index..], out, budget, overlay);
        }
        let name_len = global_name_len(remainder);
        if name_len > 0 {
            let val = overlay.expand_global(session, &remainder[..name_len]);
            if hold_no_reference(&val) {
                if *budget == 0 {
                    return Err(SessionError::MacroError {
                        message: "macro expansion depth exceeded".to_string(),
                        rc: 198,
                    });
                }
                *budget -= 1;
                out.push_contents(&val);
                index = index + 1 + name_len;
                continue;
            }
            return expand_text_rescan(session, &source[index..], out, budget, overlay);
        }
        out.text.push('$');
        out.trailing_escapes = 0;
        index += 1;
    }

    Ok(out)
}

fn expand_text_rescan(
    session: &StataSession,
    source: &str,
    out: ExpandOut,
    budget: &mut usize,
    overlay: &mut LocalOverlay,
) -> Result<ExpandOut, SessionError> {
    expand_text_rescan_owned(session, source.to_string(), None, out, budget, overlay)
}

fn expand_text_rescan_owned(
    session: &StataSession,
    mut input: String,
    mut contents_start: Option<usize>,
    mut out: ExpandOut,
    budget: &mut usize,
    overlay: &mut LocalOverlay,
) -> Result<ExpandOut, SessionError> {
    let mut index = 0usize;

    while index < input.len() {
        let run = plain_len(&input[index..]);
        out.push_plain(&input[index..index + run]);
        index += run;
        let Some(ch) = input[index..].chars().next() else {
            break;
        };

        if ch == '`' || ch == '$' {
            match out.trailing_escapes {
                0 => {}
                1 => {
                    out.text.pop();
                    out.trailing_escapes = 0;
                    out.push(ch, true);
                    index += 1;
                    continue;
                }
                _ => {
                    out.text.pop();
                    out.trailing_escapes -= 1;
                }
            }
        }

        if ch == '`' {
            // Compound quote delimiters stay intact for downstream string parsing.
            if input.as_bytes().get(index + 1) == Some(&b'"') {
                out.push('`', true);
                out.push('"', true);
                index += 2;
                continue;
            }
            let remainder = &input[index + 1..];
            let Some(end) = find_matching_local_end(remainder) else {
                // Black-box Stata 19.5: a backtick that no `'` closes stays literal
                // (`local s "a`b c"` holds `a`b c`).
                out.push('`', true);
                index += 1;
                continue;
            };
            let inner = expand_text(session, &remainder[..end], budget, overlay)?.text;
            let trimmed = reference_text(&inner);
            let after = index + 1 + end + 1;
            if let Some(name) = macval_name(trimmed) {
                if let Some(val) = overlay.locals.get(name) {
                    out.push_str(&val.clone());
                } else if let Some(val) = session.local_macro(name) {
                    out.push_str(val);
                }
                index = after;
                continue;
            }
            let value = local_reference_value(session, trimmed, overlay)?;
            contents_start = substitute_contents(&mut input, index, after, &value, budget)?;
            continue;
        }

        if ch == '$' {
            let remainder = &input[index + 1..];
            // `$` directly before a local reference: the local's contents begin the global's
            // name, which continues over the literal name characters that follow (black-box
            // Stata 19.5: `` $`n' `` with `n = g1` is `$g1`, `` $`n'2 `` is `$g12`, while
            // `` $`n'`m' `` is `$g1` followed by `m`).
            if let Some(reference) = remainder
                .strip_prefix('`')
                .filter(|rest| !rest.starts_with('"'))
            {
                let Some(end) = find_matching_local_end(reference) else {
                    return Err(SessionError::MacroError {
                        message: "unterminated local macro reference".to_string(),
                        rc: 198,
                    });
                };
                let inner = expand_text(session, &reference[..end], budget, overlay)?.text;
                let prefix = local_reference_value(session, reference_text(&inner), overlay)?;
                let after_ref = index + 2 + end + 1;
                let tail_len = input[after_ref..]
                    .bytes()
                    .take_while(|b| is_macro_name_byte(*b))
                    .count();
                let name = format!("{prefix}{}", &input[after_ref..after_ref + tail_len]);
                if is_global_macro_name(&name) {
                    let value = overlay.expand_global(session, &name).into_owned();
                    contents_start = substitute_contents(
                        &mut input,
                        index,
                        after_ref + tail_len,
                        &value,
                        budget,
                    )?;
                } else {
                    // Not a global name: a literal `$` before the local's contents.
                    contents_start =
                        substitute_contents(&mut input, index + 1, after_ref, &prefix, budget)?;
                    out.push('$', true);
                    index += 1;
                }
                continue;
            }
            if let Some(braced) = remainder.strip_prefix('{') {
                // The closing brace matches nested braces, so `${pre${k}}` expands the inner
                // reference first.
                let Some(end) = matching_close_brace(braced) else {
                    return Err(SessionError::MacroError {
                        message: "unterminated braced global macro reference".to_string(),
                        rc: 198,
                    });
                };
                let name = expand_text(session, &braced[..end], budget, overlay)?.text;
                let value = overlay
                    .expand_global(session, global_name(reference_text(&name)))
                    .into_owned();
                let after = index + 2 + end + 1;
                contents_start = substitute_contents(&mut input, index, after, &value, budget)?;
                continue;
            }
            let name_len = global_name_len(remainder);
            if name_len > 0 {
                let value = overlay
                    .expand_global(session, &remainder[..name_len])
                    .into_owned();
                let after = index + 1 + name_len;
                contents_start = substitute_contents(&mut input, index, after, &value, budget)?;
                continue;
            }
        }

        out.push(ch, contents_start != Some(index));
        index += ch.len_utf8();
    }

    Ok(out)
}

/// The contents of the local reference `` `trimmed' `` (its name already expanded): an inline
/// expression, extended function, `c()` / `r()` value, characteristic, inline increment,
/// `macval()`, or local macro.
fn local_reference_value(
    session: &StataSession,
    trimmed: &str,
    overlay: &mut LocalOverlay,
) -> Result<String, SessionError> {
    let stored = stored_reference(trimmed);
    Ok(if let Some(expr_src) = trimmed.strip_prefix('=') {
        or_nothing(inline_expression(session, expr_src))?
    } else if let Some(spec) = trimmed.strip_prefix(':') {
        or_nothing(inline_function(session, spec.trim(), overlay))?
    } else if let Some(c_val) = lookup_c_macro(session, stored) {
        c_val
    } else if let Some(r_val) = lookup_return_macro(session, stored) {
        r_val
    } else if let Some(char_val) = lookup_characteristic_ref(session, trimmed) {
        char_val
    } else if let Some(cls_val) = super::ado_spine::lookup_class_macro(session, trimmed) {
        cls_val
    } else if let Some((name, delta, post)) = increment_reference(trimmed) {
        inline_increment(session, overlay, name, delta, post)
    } else {
        let name = macval_name(trimmed).unwrap_or_else(|| local_name(trimmed));
        overlay.get_local(session, name).to_string()
    })
}

/// What a reference that fails expands to. Black-box Stata 19.5: `` `=exp' `` and `` `: function' ``
/// with an error in them expand to nothing, `_rc` stays as it was, and the line runs. Only what
/// Rustata does not implement remains an error.
fn or_nothing(value: Result<String, SessionError>) -> Result<String, SessionError> {
    match value {
        Err(err)
            if !matches!(err, SessionError::NotImplemented { .. }) && !err.is_interrupted() =>
        {
            Ok(String::new())
        }
        value => value,
    }
}

/// `` `=exp' ``. Black-box Stata 19.5: a `,` or a single `=` ends the expression, and text behind a
/// blank is ignored: `` `=1,x' ``, `` `=1 = 2' `` and `` `=1 nosuch(2)' `` are 1 (but `` `=1 ! 2' ``,
/// `` `=1 : 2' `` and `` `=1 +' `` are errors).
fn inline_expression(session: &StataSession, source: &str) -> Result<String, SessionError> {
    let value = |text: &str| eval_inline_expr(session, text).map(|v| v.to_macro_string());
    let bytes = source.as_bytes();
    let (mut depth, mut end) = (0i32, None);
    super::control_flow::visit_outside_quotes(source, |at, byte| match byte {
        b'(' | b'[' => depth += 1,
        b')' | b']' => depth -= 1,
        b',' | b'=' if depth == 0 && end.is_none() => {
            let relational = bytes[at + 1..].starts_with(b"=")
                || source[..at].trim_end().ends_with(['=', '<', '>', '!', '~']);
            end = (byte == b',' || !relational).then_some(at);
        }
        _ => {}
    });
    let source = source[..end.unwrap_or(source.len())].trim();
    value(source).or_else(|err| {
        let head = super::control_flow::expression_extent(source);
        let tail = source[head.len()..].trim_start();
        if tail.is_empty() || tail.starts_with(['!', '~', ':', '#']) {
            return Err(err);
        }
        value(head)
    })
}

/// `` `: function' ``.
fn inline_function(
    session: &StataSession,
    spec: &str,
    overlay: &mut LocalOverlay,
) -> Result<String, SessionError> {
    let ("subinstr", rest) = split_function_name(spec) else {
        return eval_extended_function_ro_with_overlay(session, Some(overlay), spec);
    };
    let (result, count_write) = ext_subinstr_eval(session, Some(overlay), rest)?;
    if let Some(write) = count_write {
        let macros = if write.is_global {
            &mut overlay.globals
        } else {
            &mut overlay.locals
        };
        macros.insert(write.target, write.count.to_string());
    }
    Ok(result)
}

/// The `e(name)` part of a reference body that starts with it. Black-box Stata 19.5 ignores what
/// follows the closing parenthesis (`` `e(N))' ``, `` `r(mean) x' ``), for `r()`, `s()` and `c()` too.
fn stored_reference(trimmed: &str) -> &str {
    let is_stored = ["r(", "e(", "s(", "c(", "return("]
        .iter()
        .any(|prefix| trimmed.starts_with(prefix));
    match trimmed.find(')') {
        Some(close) if is_stored => &trimmed[..=close],
        _ => trimmed,
    }
}

/// Byte offset of the `}` closing a `${...}` reference body (`text` starts just after the
/// opening brace), honoring nested braces.
pub(super) fn matching_close_brace(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (i, b) in text.bytes().enumerate() {
        match b {
            b'{' => depth += 1,
            b'}' if depth == 0 => return Some(i),
            b'}' => depth -= 1,
            _ => {}
        }
    }
    None
}

/// Replace `input[index..after]` (one macro reference) with `value` so the contents are
/// rescanned from `index`; returns where the (non-empty) contents start.
fn substitute_contents(
    input: &mut String,
    index: usize,
    after: usize,
    value: &str,
    budget: &mut usize,
) -> Result<Option<usize>, SessionError> {
    if *budget == 0 {
        return Err(SessionError::MacroError {
            message: "macro expansion depth exceeded".to_string(),
            rc: 198,
        });
    }
    *budget -= 1;
    input.replace_range(index..after, value);
    Ok((!value.is_empty()).then_some(index))
}

fn lookup_return_macro(session: &StataSession, trimmed: &str) -> Option<String> {
    // Black-box Stata 19.5: a matrix result expands to the word `matrix`, which ado code uses
    // to test whether a matrix was posted.
    let matrix_word = |found: bool| found.then(|| "matrix".to_string());
    if let Some(name) = trimmed.strip_prefix("r(").and_then(|s| s.strip_suffix(')')) {
        let name = name.trim();
        return session
            .r_returns()
            .get_value(name)
            .map(|v| v.to_macro_string())
            .or_else(|| matrix_word(session.r_returns().get_matrix(name).is_some()));
    }
    if let Some(name) = trimmed
        .strip_prefix("return(")
        .and_then(|s| s.strip_suffix(')'))
    {
        // Black-box Stata 19.5: inside an `rclass` program, `` `return(name)' `` reads the
        // pending `return` buffer (while `r(name)` stays untouched until program exit). Outside
        // an `rclass` program it expands to empty.
        let name = name.trim();
        return session.pending_r_returns().and_then(|pending| {
            pending
                .get_value(name)
                .map(|v| v.to_macro_string())
                .or_else(|| matrix_word(pending.get_matrix(name).is_some()))
        });
    }
    if let Some(name) = trimmed.strip_prefix("e(").and_then(|s| s.strip_suffix(')')) {
        let name = name.trim();
        return session
            .e_returns()
            .get_value(name)
            .map(|v| v.to_macro_string())
            .or_else(|| matrix_word(session.e_returns().get_matrix(name).is_some()));
    }
    if let Some(name) = trimmed.strip_prefix("s(").and_then(|s| s.strip_suffix(')')) {
        return session
            .s_returns()
            .get_value(name.trim())
            .map(|v| v.to_macro_string());
    }
    None
}

/// `` `c(name)' `` system values: every `c()` value the expression evaluator knows (`N`, `k`,
/// `pwd`, ...), and the versions in their own form.
fn lookup_c_macro(session: &StataSession, trimmed: &str) -> Option<String> {
    let name = trimmed.strip_prefix("c(")?.strip_suffix(')')?.trim();
    match name {
        // Black-box Stata 19.5: as it was set (`8.2`), where `` `=c(version)' `` has all digits.
        "version" => Some(session.version_num().to_string()),
        "userversion" => Some(session.user_version_num().to_string()),
        _ if is_valid_stata_name(name) => {
            let value = eval_scalar_expr(session, &format!("c({name})")).ok()?;
            // Black-box Stata 19.5: a setting that is missing expands to `.`, a name that is no
            // setting to nothing.
            let unknown = matches!(value, StataScalar::Missing(_))
                && !super::system_settings::is_known(session, name);
            Some(if unknown {
                String::new()
            } else {
                value.to_macro_string()
            })
        }
        _ => None,
    }
}

/// A directory as Stata shows it (no trailing separator except for the root).
pub(super) fn path_text(path: &Path) -> String {
    let text = path.display().to_string();
    if text.len() > 1 {
        text.trim_end_matches('/').to_string()
    } else {
        text
    }
}

pub(super) fn find_matching_local_end(source: &str) -> Option<usize> {
    let bytes = source.as_bytes();
    let mut depth = 0usize;
    let mut compound_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i..].starts_with(b"\"'") {
            compound_depth -= 1;
            i += 2;
            continue;
        }
        if compound_depth == 0 {
            if bytes[i] == b'`' {
                depth += 1;
            } else if bytes[i] == b'\'' {
                if depth == 0 {
                    return Some(i);
                }
                depth -= 1;
            }
        }
        i += 1;
    }
    None
}

/// Strip one outer pair of Stata compound quotes `` `"..."' `` or double quotes `"..."`.
#[must_use]
pub fn unquote_stata_literal(s: &str) -> &str {
    if let Some(inner) = s.strip_prefix("`\"").and_then(|v| v.strip_suffix("\"'")) {
        // Only strip outer compound quotes if they match each other (never split `` `"a"' `"b"' ``).
        let bytes = inner.as_bytes();
        let mut depth = 0usize;
        let mut i = 0usize;
        let mut balanced_outer = true;
        while i < bytes.len() {
            if bytes[i..].starts_with(b"`\"") {
                depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"\"'") {
                if depth == 0 {
                    balanced_outer = false;
                    break;
                }
                depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
        }
        if balanced_outer && depth == 0 {
            return inner;
        }
    }
    if let Some(inner) = s.strip_prefix('"').and_then(|v| v.strip_suffix('"'))
        && !inner.contains('"')
    {
        return inner;
    }
    s
}

// ---------------------------------------------------------------------------------------------
// Macro lists: Stata quote-aware tokens
// ---------------------------------------------------------------------------------------------

/// Split macro text into Stata tokens (whitespace-separated, `"..."` and `` `"..."' `` kept
/// intact with their quotes; a last quote left open is closed).
pub fn macro_tokens(text: &str) -> Result<Vec<String>, SessionError> {
    crate::commands::split_quoted_tokens(text)
}

/// A macro token without its outer `"..."` / `` `"..."' `` quotes.
#[must_use]
pub fn unquote_token(token: &str) -> &str {
    if let Some(inner) = token
        .strip_prefix("`\"")
        .and_then(|t| t.strip_suffix("\"'"))
    {
        return inner;
    }
    if token.len() >= 2
        && let Some(inner) = token.strip_prefix('"').and_then(|t| t.strip_suffix('"'))
    {
        return inner;
    }
    token
}

/// Elements of a `foreach ... in` list or a macro list, with outer quotes removed.
pub fn unquoted_elements(text: &str) -> Result<Vec<String>, SessionError> {
    let elements = Elements { rest: text };
    Ok(elements
        .map(|element| element.unquoted().to_string())
        .collect())
}

/// The elements of a list one after the other: the tokens of [`macro_tokens`] without a copy of
/// each.
#[derive(Clone)]
struct Elements<'a> {
    rest: &'a str,
}

#[derive(Clone, Copy)]
struct Element<'a> {
    /// The element as it stands in the list.
    text: &'a str,
    /// Its quote is never closed.
    open: bool,
}

impl<'a> Iterator for Elements<'a> {
    type Item = Element<'a>;

    fn next(&mut self) -> Option<Element<'a>> {
        let rest = self.rest.trim_ascii_start();
        let quoted = rest.starts_with('"') || rest.starts_with("`\"");
        let len = if quoted {
            quoted_len(rest)
        } else {
            rest.bytes().position(|b| b.is_ascii_whitespace())
        };
        let (text, tail) = rest.split_at(len.unwrap_or(rest.len()));
        self.rest = tail;
        let open = quoted && len.is_none();
        (!text.is_empty()).then_some(Element { text, open })
    }
}

impl<'a> Element<'a> {
    /// The element without its outer quotes.
    fn unquoted(self) -> &'a str {
        if self.open {
            let quote = if self.text.starts_with('"') { 1 } else { 2 };
            return &self.text[quote..];
        }
        unquote_token(self.text)
    }

    /// Append the element to `out`, with its last quote closed.
    fn push_to(self, out: &mut String) {
        out.push_str(self.text);
        if self.open {
            out.push_str(if self.text.starts_with('"') {
                "\""
            } else {
                "\"'"
            });
        }
    }
}

fn join_elements<'a>(elements: impl IntoIterator<Item = Element<'a>>) -> String {
    let mut out = String::new();
    for element in elements {
        if !out.is_empty() {
            out.push(' ');
        }
        element.push_to(&mut out);
    }
    out
}

/// How often each element occurs in a list.
#[derive(Default)]
struct Counts<'a>(HashMap<&'a str, usize, FxBuildHasher>);

impl<'a> Counts<'a> {
    fn new(list: Elements<'a>) -> Self {
        let mut counts = Self::default();
        for element in list {
            *counts.0.entry(element.unquoted()).or_default() += 1;
        }
        counts
    }

    /// Take one occurrence of `element` away. `false` if there is none left.
    fn take(&mut self, element: Element<'_>) -> bool {
        match self.0.get_mut(element.unquoted()) {
            Some(left) if *left > 0 => {
                *left -= 1;
                true
            }
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// tempvar / tempname / tempfile
// ---------------------------------------------------------------------------------------------

/// Kind of frame-scoped temporary resource allocated by `tempvar`, `tempname`, `tempfile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TempKind {
    Var,
    Name,
    File,
}

/// Execute `tempvar`/`tempname`/`tempfile lname [lname ...]`: each local macro receives a unique
/// frame-scoped name (`__000000`, ... or a path under `TMPDIR`), released when the frame exits.
pub fn exec_temp_command(
    session: &mut StataSession,
    kind: TempKind,
    rest: &str,
) -> Result<(), SessionError> {
    let names: Vec<&str> = rest.split_whitespace().collect();
    // Black-box Stata 19.5: bare `tempfile`, `tempname`, `tempvar` with no names is a no-op (rc 0).
    if names.is_empty() {
        return Ok(());
    }
    for name in &names {
        // Black-box Stata 19.5: these are names of local macros, which may start with a digit.
        let starts_with_digit = |name: &str| {
            let rest = name.trim_start_matches(|c: char| c.is_ascii_digit());
            rest.len() < name.len() && (rest.is_empty() || is_valid_stata_name(rest))
        };
        if !(is_valid_stata_name(name) || starts_with_digit(name)) || name.len() > 31 {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
    }
    for name in names {
        let value = match kind {
            TempKind::Var => session.allocate_tempvar(),
            TempKind::Name => session.allocate_tempname(),
            TempKind::File => session.allocate_tempfile().display().to_string(),
        };
        session.set_local_macro(name, value);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Extended macro functions (`local name : ...`)
// ---------------------------------------------------------------------------------------------

/// Evaluate an extended macro function (the text after `local name :` / `global name :`).
///
/// Supported: `list` (`uniq`, `dups`, `sort`, `retokenize`, `clean`, `sizeof`, `posof`, `in`,
/// `&`, `|`, `-`, `==`, `===`), `word count`, `word # of`, `length local|global`, `subinstr`,
/// `display`, `format`, `type`, `variable label`, `value label`, and `dir`.
pub fn eval_extended_function(
    session: &mut StataSession,
    spec: &str,
) -> Result<String, SessionError> {
    match split_function_name(spec) {
        ("subinstr", rest) => ext_subinstr(session, rest),
        _ => eval_extended_function_ro(session, spec),
    }
}

/// Extended macro functions that only read session state (usable inline as `` `: ...' ``).
pub fn eval_extended_function_ro(
    session: &StataSession,
    spec: &str,
) -> Result<String, SessionError> {
    eval_extended_function_ro_with_overlay(session, None, spec)
}

/// The function that `spec` names, and its arguments. Black-box Stata 19.5: the name ends at any
/// other character (`di"text"`, `type(price)`, `log,x`).
pub(super) fn split_function_name(spec: &str) -> (&str, &str) {
    let spec = spec.trim();
    let end = spec
        .find(|c: char| c.is_ascii() && !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        .unwrap_or(spec.len());
    (&spec[..end], spec[end..].trim_start())
}

/// The macro `name`, where `scope` is `local`, `global` or an abbreviation of one.
fn macro_value<'a>(
    session: &'a StataSession,
    overlay: Option<&'a LocalOverlay>,
    scope: &str,
    name: &str,
) -> Result<&'a str, SessionError> {
    let is_local = "local".starts_with(scope);
    if !is_local && !"global".starts_with(scope) {
        return Err(SessionError::syntax(format!(
            "expected `local` or `global`, found `{scope}`"
        )));
    }
    Ok(match overlay {
        Some(overlay) if is_local => overlay.get_local(session, name),
        Some(overlay) => overlay.get_global(session, name),
        None if is_local => session.local_macro(name).unwrap_or(""),
        None => session.global_macro(name).unwrap_or(""),
    })
}

fn eval_extended_function_ro_with_overlay(
    session: &StataSession,
    overlay: Option<&LocalOverlay>,
    spec: &str,
) -> Result<String, SessionError> {
    let (func, rest) = split_function_name(spec);
    if matches!(func, "di" | "dis" | "disp" | "displ" | "displa" | "display") {
        // Inline too: `` `: di %3.2fc r(p_1)' ``.
        return super::render_display(session, rest);
    }
    if matches!(func, "e" | "r" | "s") {
        return ext_return_names(session, func, rest).ok_or_else(|| {
            SessionError::syntax(format!("invalid extended macro function `{spec}`"))
        });
    }
    // Black-box Stata 19.5: `: rowsof(M)` / `: colsof M` give the matrix dimension.
    if matches!(func, "rowsof" | "colsof") {
        let m = named_matrix(session, rest)?.0;
        return Ok(if func == "rowsof" { m.rows } else { m.cols }.to_string());
    }
    // The macro of `: copy local name` and the length functions.
    let named_macro = || match rest.split_whitespace().collect::<Vec<_>>()[..] {
        [scope, name] => macro_value(session, overlay, scope, name),
        _ => Err(SessionError::syntax("one local or global macro required")),
    };
    // The variable of `: type name` and `: format name`.
    let named_variable = || lookup_variable(session, one_name(rest)?);
    match func {
        // `: copy local name` / `: copy global name`: the macro's contents verbatim.
        "copy" => named_macro().map(str::to_string),
        "sysdir" => ext_sysdir(session, rest),
        "constraint" => crate::commands::constraints::ext_constraint(session, rest),
        "list" => ext_list(session, rest),
        "word" => ext_word(rest),
        "set" => ext_set(session, rest),
        _ if func.len() >= 3 && "environment".starts_with(func) => ext_environment(rest),
        "length" | "strlen" => Ok(crate::byte_text::text_to_bytes(named_macro()?)
            .len()
            .to_string()),
        "ustrlen" => Ok(named_macro()?.chars().count().to_string()),
        "permname" => ext_permname(session, rest),
        _ if is_matrix_names_function(func) => ext_matrix_names(session, func, rest),
        "label" | "lab" | "labe" => ext_value_label(session, rest),
        "f" | "fo" | "for" | "form" | "forma" | "format" => {
            Ok(named_variable()?.display_format.clone())
        }
        "t" | "ty" | "typ" | "type" => Ok(named_variable()?.storage_type().to_string()),
        "data" => {
            let (sub, _) = split_word(rest);
            require_label_word(sub)?;
            Ok(session
                .dataset()
                .dataset_label_raw_bytes()
                .map(|b| crate::byte_text::bytes_to_text(b).into_owned())
                .unwrap_or_default())
        }
        "var" | "vari" | "varia" | "variab" | "variabl" | "variable" => {
            let (sub, name) = split_word(rest);
            require_label_word(sub)?;
            Ok(lookup_variable(session, name)?
                .label_raw_bytes()
                .map(|b| crate::byte_text::bytes_to_text(b).into_owned())
                .unwrap_or_default())
        }
        "val" | "valu" | "value" => {
            let (sub, name) = split_word(rest);
            require_label_word(sub)?;
            Ok(lookup_variable(session, name)?
                .value_label_name
                .clone()
                .unwrap_or_default())
        }
        "all" => ext_all(session, rest),
        "dir" => ext_dir(session, rest),
        "pwd" => Ok(lookup_c_macro(session, "c(pwd)").unwrap_or_default()),
        "char" => ext_char(session, rest),
        "piece" => ext_piece(rest),
        "tsnorm" => ext_tsnorm(rest),
        "subinstr" => ext_subinstr_eval(session, None, rest).map(|(result, _)| result),
        "sort" | "sorte" | "sorted" | "sortedb" | "sortedby" => {
            if !rest.trim().is_empty() {
                return Err(SessionError::syntax("sortedby takes no arguments"));
            }
            Ok(session.dataset().sort_keys().join(" "))
        }
        // Black-box Stata 19.5: the file of the unnamed log and whether it is on, under `version`
        // 6 or less only.
        "log" if rest.trim() == "on" && session.version_num() < 7.0 => {
            let log = session.open_log_named(crate::session::UNNAMED_LOG);
            Ok(if log.is_some_and(|log| log.on) {
                "on"
            } else {
                "off"
            }
            .to_string())
        }
        "log" if rest.is_empty() && session.version_num() < 7.0 => Ok(session
            .open_log_named(crate::session::UNNAMED_LOG)
            .map(|log| {
                let dir = super::absolute_directory(log.path.parent().unwrap_or(&log.path));
                path_text(&dir.join(log.path.file_name().unwrap_or_default()))
            })
            .unwrap_or_default()),
        "log" => Err(SessionError::syntax("log not allowed")),
        _ if MISSING_FUNCTIONS
            .iter()
            .any(|(name, min)| func.len() >= *min && name.starts_with(func)) =>
        {
            Err(SessionError::not_implemented(format!(
                "extended macro function `{func}`"
            )))
        }
        _ => Err(SessionError::runtime(
            101,
            format!("unknown extended macro function `{func}`"),
        )),
    }
}

/// The one name behind a macro function: r(198) without a name, r(101) with several.
fn one_name(rest: &str) -> Result<&str, SessionError> {
    let (name, more) = split_word(rest);
    if name.is_empty() || name.starts_with(['(', ',', '"', '`']) {
        return Err(SessionError::syntax("name required"));
    }
    if !more.trim().is_empty() || name.contains(',') {
        return Err(SessionError::runtime(101, "only one name allowed"));
    }
    Ok(name)
}

/// `: sysdir word`: the directory that a codeword (in capitals) stands for; any other word is a
/// directory of its own.
fn ext_sysdir(session: &StataSession, rest: &str) -> Result<String, SessionError> {
    let word = unquote_stata_literal(rest.trim());
    if word == rest.trim()
        && word.contains(|c: char| c.is_whitespace() || "\"'`,;=|(){}<>".contains(c))
    {
        return Err(SessionError::syntax("one directory or codeword required"));
    }
    if !word.contains(|c: char| c.is_lowercase() || c.is_whitespace())
        && let Ok(dir) = crate::runtime::ado_spine::ext_sysdir(session, word)
    {
        return Ok(dir);
    }
    let slash = if word.is_empty() || word.ends_with('/') {
        ""
    } else {
        "/"
    };
    Ok(format!("{word}{slash}"))
}

/// `: permname name [, length(#)]`: `name`, or with a variable of that name the first of `name1`,
/// `name2`, ... that is no variable, cut to `length()` (8 to 32, by default 32) characters.
fn ext_permname(session: &StataSession, rest: &str) -> Result<String, SessionError> {
    let (main, opts_raw) = split_options(rest);
    let name = one_name(main)?;
    let odd = |c: char| c.is_ascii() && !c.is_ascii_alphanumeric() && !"_.".contains(c);
    if name.contains(odd) {
        return Err(SessionError::runtime(101, "only one name allowed"));
    }
    let mut length = None;
    for opt in crate::commands::parse_options(opts_raw)? {
        let named = !opt.raw_name.is_empty() && "length".starts_with(&opt.raw_name);
        let value = opt.arg.as_deref().and_then(|arg| arg.trim().parse().ok());
        match value.filter(|n| named && length.is_none() && (8..=32).contains(n)) {
            Some(value) => length = Some(value),
            None => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed",
                    opt.raw_name
                )));
            }
        }
    }
    let length: usize = length.unwrap_or(32);
    let cut = |length: usize| name.chars().take(length).collect::<String>();
    if name.contains('.') || name.starts_with(|c: char| c.is_ascii_digit()) {
        return Err(SessionError::syntax(format!("{name} invalid name")));
    }
    let mut found = cut(length);
    let mut number = 0usize;
    while session.dataset().variable(&found).is_some() {
        number += 1;
        let digits = number.to_string();
        found = cut(length - digits.len()) + &digits;
    }
    Ok(found)
}

/// Functions of Stata 19.5 that Rustata does not have, with their shortest abbreviations.
const MISSING_FUNCTIONS: [(&str, usize); 22] = [
    ("adosubdir", 9),
    ("coleqnumb", 9),
    ("collfnames", 10),
    ("colnfreeparms", 13),
    ("colnlfs", 7),
    ("colnumb", 7),
    ("current", 7),
    ("properties", 10),
    ("regex", 5),
    ("regexm", 6),
    ("regexr", 6),
    ("regexs", 6),
    ("results", 7),
    ("roweqnumb", 9),
    ("rowlfnames", 10),
    ("rownfreeparms", 13),
    ("rownlfs", 7),
    ("rownumb", 7),
    ("serset", 6),
    ("tempfile", 5),
    ("tempvar", 5),
    ("udstrlen", 8),
];

/// `: tsnorm operators` and `: tsnorm name, varname`: the time-series operators as Stata writes them
/// (`ldl` is `L2D`, `l2l3.x` is `L5.x`). Black-box Stata 19.5; the variable need not exist.
fn ext_tsnorm(rest: &str) -> Result<String, SessionError> {
    use crate::dataset::ts_ops::{TsChain, TsOperator, parse_op_chunk};
    let (text, options) = crate::commands::split_options(rest);
    let (text, option) = (text.trim(), options.trim());
    let is_name = !option.is_empty();
    let (operators, name) = match text.rsplit_once('.') {
        Some(parts) if is_name => parts,
        _ if is_name => ("", text),
        _ => (text, ""),
    };
    let not_one_name = text.is_empty()
        || text.contains(['(', '-', '#', '*'])
        || operators.contains(['i', 'b', 'o']);
    if text.contains(char::is_whitespace) || is_name && not_one_name {
        return Err(SessionError::runtime(101, format!("{text} not allowed")));
    }
    if !"varname".starts_with(option) {
        return Err(SessionError::option_not_allowed(option));
    }
    let operators = operators.replace('.', "");
    let parsed = parse_op_chunk(&operators).or(operators.is_empty().then(Vec::new));
    let Some(mut parsed) = parsed.filter(|_| !is_name || is_valid_stata_name(name)) else {
        return Err(SessionError::syntax(format!("{text} invalid name")));
    };
    // Differences add up beyond the order that a variable can have.
    let order = |operator: &TsOperator| match operator {
        TsOperator::Difference(order) => Some(*order),
        _ => None,
    };
    let diff = parsed.iter().filter_map(order).sum();
    parsed.retain(|operator| order(operator).is_none());
    let mut chain = TsChain::from_ops(&parsed);
    chain.diff = diff;
    chain.seasonal.sort_unstable();
    let prefix = chain.prefix();
    let is_plain = prefix.is_empty() || !is_name;
    Ok(prefix + if is_plain { "" } else { "." } + name)
}

/// `: set setting`: its value. Black-box Stata 19.5: names are lower case and not abbreviated;
/// `display linesize` and the like only work before version 7; `more` is 1 where `c(more)` is `off`.
fn ext_set(session: &StataSession, rest: &str) -> Result<String, SessionError> {
    let setting = rest.split_whitespace().collect::<Vec<_>>().join(" ");
    let old = ["display ", "log "].iter();
    let old = old.filter_map(|word| setting.strip_prefix(word));
    let old = old.filter(|name| ["linesize", "pagesize"].contains(name));
    let old = old.filter(|_| session.version_num() < 7.0).last();
    let name = old.unwrap_or(&setting);
    let known = "adosize clevel dp graphics iterlog level linesize logtype matacache matafavor \
        matsize maxiter pagesize rmsg rng rngstate rngstream seed trace type virtual";
    if known.split_whitespace().any(|known| known == name) {
        return lookup_c_macro(session, &format!("c({name})"))
            .ok_or_else(|| SessionError::not_implemented(format!("`: set {name}`")));
    }
    // These have the value that Stata starts with, as `set` cannot change them here.
    Ok(match name {
        "more" => "1",
        "beep" => "off",
        "textsize" => "100",
        _ => {
            return Err(SessionError::syntax(format!(
                "extended macro function set {setting} not allowed"
            )));
        }
    }
    .to_string())
}

/// `: environment name`: the text of an environment variable, nothing when it is not set.
/// Black-box Stata 19.5: one word or one quoted text, which names no variable.
fn ext_environment(rest: &str) -> Result<String, SessionError> {
    let quoted = rest.starts_with('"') || rest.starts_with("`\"");
    let length = if quoted {
        quoted_len(rest).unwrap_or(rest.len())
    } else {
        let end = |c: char| c.is_ascii() && !c.is_ascii_alphanumeric() && !"_.".contains(c);
        rest.find(end).unwrap_or(rest.len())
    };
    let (name, more) = rest.split_at(length.max(rest.chars().next().map_or(0, char::len_utf8)));
    if name.is_empty() {
        return Err(SessionError::syntax("name required"));
    }
    if !more.trim().is_empty() {
        return Err(SessionError::runtime(101, "only one name allowed"));
    }
    let value = (length == name.len() && !quoted).then(|| std::env::var_os(name));
    let value = value.flatten().unwrap_or_default();
    Ok(crate::byte_text::bytes_to_text(value.as_encoded_bytes()).into_owned())
}

/// `: piece #1 #2 of "string" [, nobreak]`: break `string` into lines of at most `#2` characters
/// at word boundaries (breaking long words unless `nobreak`) and return 1-based piece `#1`.
fn ext_piece(rest: &str) -> Result<String, SessionError> {
    let (main, opts) = crate::commands::split_options(rest);
    let mut nobreak = false;
    for opt in crate::commands::parse_options(opts)? {
        if opt.name.eq_ignore_ascii_case("nobreak") {
            nobreak = true;
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.name),
            ));
        }
    }
    let (n_str, tail) = split_word(main);
    let (w_str, tail) = split_word(tail);
    let (of_kw, text_raw) = split_word(tail);
    if !of_kw.eq_ignore_ascii_case("of") {
        return Err(SessionError::syntax("piece: expected `of`"));
    }
    let piece_idx: i64 = n_str
        .parse()
        .map_err(|_| SessionError::syntax(format!("piece: invalid index `{n_str}`")))?;
    let max_len: usize = w_str
        .parse()
        .map_err(|_| SessionError::syntax(format!("piece: invalid width `{w_str}`")))?;
    if piece_idx <= 0 || max_len == 0 {
        return Ok(String::new());
    }
    let text = unquote_token(text_raw.trim());
    let mut pieces: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut current_len = 0usize;
    for word in text.split_whitespace() {
        let word_chars: Vec<char> = word.chars().collect();
        if current_len == 0 {
            if word_chars.len() <= max_len || nobreak {
                current.push_str(word);
                current_len = word_chars.len();
            } else {
                let mut pos = 0;
                while pos < word_chars.len() {
                    let end = (pos + max_len).min(word_chars.len());
                    let chunk: String = word_chars[pos..end].iter().collect();
                    if end < word_chars.len() {
                        pieces.push(chunk);
                    } else {
                        current = chunk;
                        current_len = end - pos;
                    }
                    pos = end;
                }
            }
        } else if current_len + 1 + word_chars.len() <= max_len {
            current.push(' ');
            current.push_str(word);
            current_len += 1 + word_chars.len();
        } else {
            pieces.push(std::mem::take(&mut current));
            current_len = 0;
            if word_chars.len() <= max_len || nobreak {
                current.push_str(word);
                current_len = word_chars.len();
            } else {
                let mut pos = 0;
                while pos < word_chars.len() {
                    let end = (pos + max_len).min(word_chars.len());
                    let chunk: String = word_chars[pos..end].iter().collect();
                    if end < word_chars.len() {
                        pieces.push(chunk);
                    } else {
                        current = chunk;
                        current_len = end - pos;
                    }
                    pos = end;
                }
            }
        }
    }
    if !current.is_empty() {
        pieces.push(current);
    }
    Ok(pieces
        .get((piece_idx - 1) as usize)
        .cloned()
        .unwrap_or_default())
}

/// `: char evarname[charname]` (the characteristic's text, empty when undefined) and
/// `: char evarname[]` (the names of the defined characteristics).
fn ext_char(session: &StataSession, rest: &str) -> Result<String, SessionError> {
    let rest = rest.trim();
    let (open, close) = match (rest.find('['), rest.rfind(']')) {
        (Some(o), Some(c)) if o < c => (o, c),
        _ => return Err(SessionError::syntax("invalid syntax")),
    };
    let target_raw = rest[..open].trim();
    let name = rest[open + 1..close].trim();
    let target = if target_raw == "_dta" {
        "_dta".to_string()
    } else {
        match crate::runtime::ado_loader::resolve_var_abbrev(session, target_raw) {
            Ok(var) => var,
            Err(_) => return Ok(String::new()),
        }
    };
    let ds = session.dataset();
    if name.is_empty() {
        return Ok(ds
            .characteristics()
            .keys()
            .filter(|(t, _)| *t == target)
            .map(|(_, n)| n.clone())
            .collect::<Vec<_>>()
            .join(" "));
    }
    Ok(ds
        .characteristic_raw_bytes(&target, name)
        .map(|b| crate::byte_text::bytes_to_text(b).into_owned())
        .unwrap_or_default())
}

fn split_word(input: &str) -> (&str, &str) {
    let trimmed = input.trim_start();
    match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    }
}

fn require_label_word(word: &str) -> Result<(), SessionError> {
    if matches!(
        word.to_ascii_lowercase().as_str(),
        "l" | "la" | "lab" | "labe" | "label"
    ) {
        Ok(())
    } else {
        Err(SessionError::syntax(format!(
            "expected `label`, found `{word}`"
        )))
    }
}

/// `` `varname[charname]' `` / `` `_dta[charname]' ``: the characteristic's contents (empty when
/// it is undefined), whatever follows the bracket. `None` when `reference` does not have that shape.
fn lookup_characteristic_ref(session: &StataSession, reference: &str) -> Option<String> {
    let (target, rest) = reference.split_once('[')?;
    let (name, _) = rest.split_once(']')?;
    if !is_valid_stata_name(target) || !is_valid_stata_name(name) {
        return None;
    }
    Some(
        session
            .dataset()
            .characteristic_raw_bytes(target, name)
            .map(|b| crate::byte_text::bytes_to_text(b).into_owned())
            .unwrap_or_default(),
    )
}

fn lookup_variable<'s>(
    session: &'s StataSession,
    raw: &str,
) -> Result<&'s crate::dataset::StataVariable, SessionError> {
    let name = raw.trim();
    let dataset = session.dataset();
    if let Some(var) = dataset.variable(name) {
        return Ok(var);
    }
    let mut matches = dataset.variables().iter().filter(|v| {
        !name.is_empty() && crate::commands::varabbrev_enabled() && v.name.starts_with(name)
    });
    match (matches.next(), matches.next()) {
        (Some(var), None) => Ok(var),
        (Some(_), Some(_)) => Err(SessionError::runtime(
            111,
            format!("{name} ambiguous abbreviation"),
        )),
        _ => Err(SessionError::runtime(
            111,
            format!("variable {name} not found"),
        )),
    }
}

/// The length of the name at the start of `text`.
fn name_length(text: &str) -> usize {
    text.find(|c: char| c.is_ascii() && !c.is_ascii_alphanumeric() && c != '_')
        .unwrap_or(text.len())
}

/// The macro list named at the start of `text`, and the text behind it: `name`, `local name`,
/// `local(name)`, `global name` or `global(name)`. Black-box Stata 19.5: these words are lower
/// case, and nothing (or `local` alone) as the `last` operand is an empty list.
fn list_operand<'s, 't>(
    session: &'s StataSession,
    text: &'t str,
    last: bool,
) -> Result<(Elements<'s>, &'t str), SessionError> {
    let invalid = || SessionError::syntax(format!("invalid macro list `{}`", text.trim()));
    let start = text.trim_start();
    let (scope, tail) = start.split_at(name_length(start));
    let scoped = ["local", "global"].contains(&scope);
    let open = tail.trim_start().strip_prefix('(').filter(|_| scoped);
    let named = match open {
        Some(inner) => inner.trim_start(),
        None if scoped => tail.trim_start(),
        None => start,
    };
    let (name, mut rest) = named.split_at(name_length(named));
    if open.is_some() {
        rest = rest.trim_start().strip_prefix(')').ok_or_else(invalid)?;
    }
    if name.is_empty() {
        let nothing = last && open.is_none() && scope != "global" && rest.is_empty();
        return nothing
            .then_some((Elements { rest: "" }, ""))
            .ok_or_else(invalid);
    }
    let valid = match scope {
        "global" => is_global_macro_name(name) && name.chars().count() <= 32,
        _ => is_local_macro_name(name),
    };
    if !valid || last && !rest.trim().is_empty() {
        return Err(invalid());
    }
    let list = match scope {
        "global" => session.global_macro(name),
        _ => session.local_macro(name),
    };
    let list = list.unwrap_or("");
    Ok((Elements { rest: list }, rest))
}

fn bool_text(value: bool) -> String {
    if value { "1" } else { "0" }.to_string()
}

/// `: list ...`: functions of one macro list, and operators between two.
fn ext_list(session: &StataSession, spec: &str) -> Result<String, SessionError> {
    let invalid = || SessionError::syntax(format!("invalid `: list {spec}`"));
    let (function, rest) = spec.split_at(name_length(spec));
    let long = function.len() >= 5 && "retokenize".starts_with(function);
    let function = if long { "retokenize" } else { function };
    if ["uniq", "dups", "sort", "retokenize", "clean", "sizeof"].contains(&function) {
        if rest.starts_with(|c: char| !c.is_whitespace()) {
            return Err(invalid());
        }
        let list = list_operand(session, rest, true)?.0;
        let mut seen = HashSet::with_hasher(FxBuildHasher::new());
        return Ok(match function {
            "uniq" => join_elements(list.filter(|element| seen.insert(element.unquoted()))),
            "dups" => join_elements(list.filter(|element| !seen.insert(element.unquoted()))),
            "sort" => {
                let mut sorted: Vec<Element<'_>> = list.collect();
                sorted.sort_by_key(|element| element.unquoted());
                join_elements(sorted)
            }
            // Black-box Stata 19.5: only the quotes that an element needs.
            "clean" => {
                let mut out = String::new();
                for text in list.map(Element::unquoted) {
                    let (open, close) = match text {
                        _ if text.contains('"') => ("`\"", "\"'"),
                        _ if text.contains(' ') => ("\"", "\""),
                        _ => ("", ""),
                    };
                    let blank = if out.is_empty() { "" } else { " " };
                    out.extend([blank, open, text, close]);
                }
                out
            }
            "sizeof" => list.count().to_string(),
            _ => join_elements(list),
        });
    }
    if function == "posof" {
        // `: list posof "element" in A`
        let mut words = Elements { rest };
        let sought = words.next().filter(|word| !word.open);
        let sought = sought.filter(|word| word.text.starts_with(['"', '`']));
        let sought = sought.ok_or_else(invalid)?.unquoted();
        let tail = words.rest.trim_start();
        let list = tail.strip_prefix("in").filter(|_| name_length(tail) == 2);
        return Ok(list_operand(session, list.ok_or_else(invalid)?, true)?
            .0
            .position(|element| element.unquoted() == sought)
            .map_or(0, |idx| idx + 1)
            .to_string());
    }
    let (a, rest) = list_operand(session, spec, false)?;
    let rest = rest.trim_start();
    let op = ["===", "==", "-", "&", "|"].into_iter();
    let op = op.chain((name_length(rest) == 2).then_some("in"));
    let op = op.into_iter().find(|op| rest.starts_with(op));
    let op = op.ok_or_else(invalid)?;
    let b = list_operand(session, &rest[op.len()..], true)?.0;
    Ok(match op {
        "in" => {
            let sought: Vec<&str> = a.map(Element::unquoted).collect();
            let mut b = b.map(Element::unquoted);
            bool_text(match sought[..] {
                // One name in a long list, the usual question.
                [sought] => b.any(|element| element == sought),
                _ => {
                    let b: HashSet<&str, FxBuildHasher> = b.collect();
                    sought.iter().all(|element| b.contains(element))
                }
            })
        }
        "&" => {
            // Multiset intersection in A's order.
            let mut pool = Counts::new(b);
            join_elements(a.filter(|&element| pool.take(element)))
        }
        "|" => {
            // A as it stands, then the elements of B that do not pair with an element of A.
            let text = a.rest;
            let mut pool = Counts::new(a);
            let more = join_elements(b.filter(|&element| !pool.take(element)));
            let blank = if text.is_empty() || more.is_empty() {
                ""
            } else {
                " "
            };
            format!("{text}{blank}{more}")
        }
        "-" => {
            // Each element of B removes the last matching occurrence from A.
            let mut pool = Counts::new(b);
            let mut left: Vec<Element<'_>> = a.collect();
            left.reverse();
            left.retain(|&element| !pool.take(element));
            left.reverse();
            join_elements(left)
        }
        "==" => bool_text(a.map(Element::unquoted).eq(b.map(Element::unquoted))),
        _ => {
            let [a, b] = [a, b].map(|list| {
                let mut list: Vec<&str> = list.map(Element::unquoted).collect();
                list.sort_unstable();
                list
            });
            bool_text(a == b)
        }
    })
}

/// `: word count string` and `: word # of string`.
fn ext_word(rest: &str) -> Result<String, SessionError> {
    let (first, tail) = split_word(rest);
    if first == "count" {
        return Ok(Elements { rest: tail }.count().to_string());
    }
    let (of_word, text) = split_word(tail);
    if !of_word.eq_ignore_ascii_case("of") {
        return Err(SessionError::syntax(format!("invalid `: word {rest}`")));
    }
    let index: usize = first
        .parse()
        .ok()
        .filter(|n| *n >= 1)
        .ok_or_else(|| SessionError::syntax(format!("invalid word number `{first}`")))?;
    Ok(Elements { rest: text }
        .nth(index - 1)
        .map_or("", Element::unquoted)
        .to_string())
}

struct SubinstrCountWrite {
    is_global: bool,
    target: String,
    count: usize,
}

/// `: subinstr local|global name "from" "to" [, all count(local|global name) word]`.
fn ext_subinstr(session: &mut StataSession, rest: &str) -> Result<String, SessionError> {
    let (result, count_write) = ext_subinstr_eval(session, None, rest)?;
    if let Some(write) = count_write {
        if write.is_global {
            session.set_global_macro(write.target, write.count.to_string());
        } else {
            session.set_local_macro(write.target, write.count.to_string());
        }
    }
    Ok(result)
}

fn ext_subinstr_eval(
    session: &StataSession,
    overlay: Option<&LocalOverlay>,
    rest: &str,
) -> Result<(String, Option<SubinstrCountWrite>), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (scope, after_scope) = split_word(main);
    let (name, args) = split_word(after_scope);
    let source = match scope.to_ascii_lowercase().as_str() {
        "loc" | "loca" | "local" => overlay
            .map_or_else(
                || session.local_macro(name).unwrap_or(""),
                |ov| ov.get_local(session, name),
            )
            .to_string(),
        "gl" | "glo" | "glob" | "globa" | "global" => overlay
            .map_or_else(
                || session.global_macro(name).unwrap_or(""),
                |ov| ov.get_global(session, name),
            )
            .to_string(),
        other => {
            return Err(SessionError::syntax(format!(
                "expected `local` or `global`, found `{other}`"
            )));
        }
    };
    let parts = macro_tokens(args)?;
    // Black-box Stata 19.5: `from` and `to` must both be quoted strings (`sum Sum`,
    // `"sum "Sum"` and `sum"y Sum` are r(198)); a token after two quoted ones is r(101).
    let quoted = |part: &String| {
        (part.len() >= 2 && part.starts_with('"') && part.ends_with('"'))
            || (part.starts_with("`\"") && part.ends_with("\"'"))
    };
    if parts.len() < 2 || !quoted(&parts[0]) || !quoted(&parts[1]) {
        return Err(SessionError::syntax(
            "subinstr requires quoted `from` and `to` strings",
        ));
    }
    if parts.len() > 2 {
        return Err(SessionError::runtime(101, "invalid syntax"));
    }
    let from = unquote_token(&parts[0]).to_string();
    let to = unquote_token(&parts[1]).to_string();

    let mut all = false;
    let mut whole_words = false;
    let mut count_target: Option<(bool, String)> = None;
    for opt in crate::commands::parse_options(opts_raw)? {
        match opt.name.to_ascii_lowercase().as_str() {
            "all" => all = true,
            "word" => whole_words = true,
            "count" => {
                let arg = opt.arg.unwrap_or_default();
                let (scope, target) = split_word(&arg);
                let is_global = match scope.to_ascii_lowercase().as_str() {
                    "loc" | "loca" | "local" => false,
                    "gl" | "glo" | "glob" | "globa" | "global" => true,
                    other => {
                        return Err(SessionError::syntax(format!(
                            "count() requires local or global, found `{other}`"
                        )));
                    }
                };
                count_target = Some((is_global, target.trim().to_string()));
            }
            other => {
                return Err(SessionError::syntax(format!("option {other} not allowed")));
            }
        }
    }

    let (result, count) = substitute(&source, &from, &to, all, whole_words);
    Ok((
        result,
        count_target.map(|(is_global, target)| SubinstrCountWrite {
            is_global,
            target,
            count,
        }),
    ))
}

fn substitute(source: &str, from: &str, to: &str, all: bool, whole_words: bool) -> (String, usize) {
    if from.is_empty() {
        return (source.to_string(), 0);
    }
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut count = 0usize;
    let mut i = 0usize;
    let mut last = 0usize;
    while i + from.len() <= source.len() {
        if !source.is_char_boundary(i) || !source[i..].starts_with(from) {
            i += 1;
            continue;
        }
        let end = i + from.len();
        let bounded = !whole_words
            || ((i == 0 || bytes[i - 1].is_ascii_whitespace())
                && (end == source.len() || bytes[end].is_ascii_whitespace()));
        if !bounded {
            i += 1;
            continue;
        }
        out.push_str(&source[last..i]);
        out.push_str(to);
        count += 1;
        i = end;
        last = end;
        if !all {
            break;
        }
    }
    out.push_str(&source[last..]);
    (out, count)
}

/// `: all globals|matrices|[numeric|string] scalars ["pattern"]`.
///
/// Black-box Stata 19.5: the newest names come first, no word may be shortened, the pattern needs
/// quotes and knows `*` and `?` only.
fn ext_all(session: &StataSession, rest: &str) -> Result<String, SessionError> {
    let (what, pattern) = rest.split_at(rest.find(['"', '`']).unwrap_or(rest.len()));
    let (what, pattern) = (what.split_whitespace(), macro_tokens(pattern)?);
    let (kind, text) = match &*what.collect::<Vec<_>>().join(" ") {
        "globals" => (Named::Global, None),
        "matrices" => (Named::Matrix, None),
        "scalars" => (Named::Scalar, None),
        "numeric scalars" => (Named::Scalar, Some(false)),
        "string scalars" => (Named::Scalar, Some(true)),
        _ => {
            return Err(SessionError::syntax(
                "globals, scalars or matrices expected",
            ));
        }
    };
    if pattern.len() > 1 {
        return Err(SessionError::syntax("only one pattern allowed"));
    }
    let pattern = pattern.first().map_or("", |pattern| unquote_token(pattern));
    let mut names = session.newest_first(kind);
    names.retain(|name| {
        let is_text = || matches!(session.scalar(name), Some(StataScalar::String(_)));
        text.is_none_or(|text| text == is_text())
    });
    if matches!(kind, Named::Global) {
        // Stata's own, which are the oldest.
        names.retain(|name| !SYSTEM_GLOBALS.contains(name));
        names.extend(SYSTEM_GLOBALS);
    }
    names.retain(|name| pattern.is_empty() || glob_match(pattern.as_bytes(), name.as_bytes()));
    Ok(names.join(" "))
}

const SYSTEM_GLOBALS: [&str; 8] = [
    "S_ADO",
    "S_StataSE",
    "S_CONSOLE",
    "S_FLAVOR",
    "S_OS",
    "S_MACH",
    "S_level",
    "S_MODE",
];

/// `: dir "dirname" files|dirs|other "pattern" [, nofail respectcase]`.
fn ext_dir(session: &StataSession, rest: &str) -> Result<String, SessionError> {
    let (main, opts_raw) = split_options(rest);
    for opt in crate::commands::parse_options(opts_raw)? {
        if !matches!(opt.name.as_str(), "nofail" | "respectcase") {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    let parts = macro_tokens(main)?;
    if parts.len() != 3 {
        return Err(SessionError::syntax(
            "dir requires `dirname files|dirs|other \"pattern\"`",
        ));
    }
    let dir = session.resolve_dir_path(unquote_token(&parts[0]))?;
    let kind = parts[1].to_ascii_lowercase();
    if !matches!(kind.as_str(), "files" | "dirs" | "other") {
        return Err(SessionError::syntax(format!(
            "expected files, dirs, or other, found `{kind}`"
        )));
    }
    let pattern_bytes = crate::byte_text::text_to_bytes(unquote_token(&parts[2])).into_owned();
    let mut names = Vec::new();
    if let Some(mem_fs) = session.memory_fs() {
        if let Ok(entries) = mem_fs.list_dir(&dir) {
            for entry in entries {
                let wanted = match kind.as_str() {
                    "files" => !entry.is_dir,
                    "dirs" => entry.is_dir,
                    _ => false,
                };
                if wanted && glob_match(&pattern_bytes, entry.name.as_bytes()) {
                    names.push(crate::byte_text::bytes_to_text(entry.name.as_bytes()).into_owned());
                }
            }
        }
    } else if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let wanted = match kind.as_str() {
                "files" => file_type.is_file(),
                "dirs" => file_type.is_dir(),
                _ => !file_type.is_file() && !file_type.is_dir(),
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            if wanted && glob_match(&pattern_bytes, name.as_bytes()) {
                names.push(crate::byte_text::bytes_to_text(name.as_bytes()).into_owned());
            }
        }
    }
    names.sort();
    Ok(names
        .iter()
        .map(|n| format!("\"{n}\""))
        .collect::<Vec<_>>()
        .join(" "))
}

fn glob_match(pattern: &[u8], text: &[u8]) -> bool {
    match (pattern.first(), text.first()) {
        (None, None) => true,
        (Some(b'*'), _) => {
            glob_match(&pattern[1..], text) || (!text.is_empty() && glob_match(pattern, &text[1..]))
        }
        (Some(b'?'), Some(_)) => glob_match(&pattern[1..], &text[1..]),
        (Some(p), Some(t)) if p == t => glob_match(&pattern[1..], &text[1..]),
        _ => false,
    }
}

/// Refresh local `*` after the positional locals changed: black-box Stata 19.5 keeps `` `*' ``
/// equal to `` `1' `2' ... `` joined by single blanks (at program entry, after `tokenize` and
/// after `macro shift`; `` `0' `` keeps the arguments as typed).
pub fn refresh_positional_star(session: &mut StataSession) {
    session.refresh_positional_star();
}

/// `macro shift [#]`: `` `1' `` takes `` `#+1' ``, `` `2' `` takes `` `#+2' ``, ..., the vacated
/// tail is cleared and `` `*' `` follows.
fn exec_macro_shift(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let by = if args.is_empty() {
        1
    } else {
        args.parse::<usize>()
            .map_err(|_| SessionError::syntax(format!("macro shift: '{args}' invalid")))?
    };
    session.shift_positional_locals(by);
    Ok(())
}

/// `macro drop name [name ...]` (globals; `_name` drops a local; `*`/`?` wildcards; `_all`
/// drops every global and every local in scope, as in Stata), `macro shift [#]` and the
/// display-only `macro dir` / `macro list`.
pub fn exec_macro_command(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let rest = rest.trim();
    let (sub, args) = rest
        .split_once(char::is_whitespace)
        .map_or((rest, ""), |(s, a)| (s, a.trim()));
    match sub.to_ascii_lowercase().as_str() {
        "dir" | "di" | "list" | "l" | "li" | "lis" => Ok(()),
        "shift" | "shif" | "shi" | "sh" => exec_macro_shift(session, args),
        "drop" | "dro" | "dr" => {
            if args.is_empty() {
                return Err(SessionError::syntax("macro drop: nothing to drop"));
            }
            for item in args.split_whitespace() {
                if item == "_all" {
                    session.clear_globals();
                    for name in session.local_macro_names() {
                        session.remove_local_macro(&name);
                    }
                    continue;
                }
                if let Some(local) = item.strip_prefix('_') {
                    let names: Vec<String> = session
                        .local_macro_names()
                        .into_iter()
                        .filter(|n| glob_match(local.as_bytes(), n.as_bytes()))
                        .collect();
                    for n in names {
                        session.remove_local_macro(&n);
                    }
                    continue;
                }
                if item == "S_FN" || item == "S_FNDATE" {
                    // Black-box StataNow/SE 19.5: explicit `macro drop S_FN` / `macro drop
                    // S_FNDATE` clears the corresponding dataset provenance field while wildcards
                    // (`macro drop S_*`, `macro drop S_FN*`) and `macro drop _all` preserve both.
                    session.remove_global_macro(item);
                    continue;
                }
                let names: Vec<String> = session
                    .globals()
                    .keys()
                    .filter(|n| glob_match(item.as_bytes(), n.as_bytes()))
                    .cloned()
                    .collect();
                for n in names {
                    session.remove_global_macro(&n);
                }
            }
            Ok(())
        }
        other => Err(SessionError::not_implemented(format!("macro {other}"))),
    }
}

/// `: e(scalars|macros|matrices|functions)` and the `r()` / `s()` equivalents: the names
/// stored in that result class.
fn ext_return_names(session: &StataSession, class: &str, kind: &str) -> Option<String> {
    let kind = kind.strip_prefix('(')?.strip_suffix(')')?;
    let store = match class {
        "e" => session.e_returns(),
        "r" => session.r_returns(),
        "s" => session.s_returns(),
        _ => return None,
    };
    let names: Vec<&str> = match kind.trim() {
        // Stata lists `e()` scalars in posting order (`estadd scalar` appends).
        "scalars" if class == "e" => store.scalar_names_in_posting_order(),
        "scalars" => store.scalars.keys().map(String::as_str).collect(),
        "macros" => store.macros.keys().map(String::as_str).collect(),
        "matrices" => {
            let mut names: Vec<&str> = store.matrices.keys().map(String::as_str).collect();
            // `b` and `V` lead the list as in Stata.
            names.sort_by_key(|n| match *n {
                "b" => 0,
                "V" => 1,
                _ => 2,
            });
            names
        }
        "functions" => {
            if class == "e" && session.e_sample().is_some() {
                vec!["sample"]
            } else {
                Vec::new()
            }
        }
        _ => return None,
    };
    Some(names.join(" "))
}

/// The matrix that `: rownames` and its family read, and the text behind its name. Black-box Stata
/// 19.5: one name, `e(name)` or `r(name)`, no expression; behind a `(` the text is ignored.
fn named_matrix<'a>(
    session: &'a StataSession,
    rest: &'a str,
) -> Result<(&'a StataMatrix, &'a str), SessionError> {
    fn word(text: &str) -> (&str, &str) {
        let in_name = |c: char| c.is_alphanumeric() || matches!(c, '_' | '.');
        text.split_at(text.find(|c| !in_name(c)).unwrap_or(text.len()))
    }
    let open = rest.trim_start().strip_prefix('(');
    let (name, tail) = word(open.unwrap_or(rest).trim_start());
    let inner = tail.trim_start().strip_prefix('(');
    let (matrix, tail) = match inner.filter(|_| matches!(name, "e" | "r")) {
        Some(inner) => {
            let (key, tail) = word(inner.trim_start());
            let tail = tail.trim_start().strip_prefix(')');
            let Some(tail) = tail.filter(|_| !key.is_empty()) else {
                return Err(SessionError::runtime(132, "too few parentheses"));
            };
            let returns = match name {
                "e" => session.e_returns(),
                _ => session.r_returns(),
            };
            (returns.get_matrix(key), tail)
        }
        None => (session.matrix(name), tail),
    };
    let missing = || SessionError::runtime(111, format!("matrix {name} not found"));
    let tail = if open.is_some() { "" } else { tail.trim() };
    Ok((matrix.ok_or_else(missing)?, tail))
}

/// Whether `func` is `rownames`, `roweq`, `rowfullnames` (or `col...`), or four or more letters of
/// one.
fn is_matrix_names_function(func: &str) -> bool {
    let kind = func.strip_prefix("row").or(func.strip_prefix("col"));
    kind.is_some_and(|kind| {
        !kind.is_empty()
            && (kind == "varlist"
                || ["names", "eq", "fullnames"]
                    .iter()
                    .any(|n| n.starts_with(kind)))
    })
}

/// `: rownames|colnames|roweq|coleq|rowfullnames|colfullnames matname [, quoted]`.
fn ext_matrix_names(
    session: &StataSession,
    func: &str,
    rest: &str,
) -> Result<String, SessionError> {
    let (m, tail) = named_matrix(session, rest)?;
    let quoted = match tail.strip_prefix(',').map(str::trim) {
        Some(option) => {
            let option = option.trim_end_matches([',', ' ', '\t']);
            if !"quoted".starts_with(option) {
                return Err(SessionError::syntax(format!("option {option} not allowed")));
            }
            !option.is_empty()
        }
        None if tail.is_empty() => false,
        None => return Err(SessionError::runtime(101, "only one matrix name allowed")),
    };
    let stripes = if func.starts_with("row") {
        &m.row_stripes
    } else {
        &m.col_stripes
    };
    // Black-box Stata 19.5: `colfullnames`/`rowfullnames` only prepend `eq:` (or `"eq":` when
    // `, quoted`) for stripes whose equation is non-empty and not the unnamed sentinel `_`,
    // even when sibling stripes carry equations (`a eq1:b c eq2:d` and `` `"a"' `""eq1":b"' ``).
    // A free parameter of the equation `/` has no colon (`/cut1`).
    let name = |(eq, term): &(String, String)| {
        let eq = if eq.is_empty() { "_" } else { eq };
        match func.as_bytes()[3] {
            b'e' if quoted => format!("\"{eq}\""),
            b'e' => eq.to_string(),
            b'f' if quoted && eq == "/" => format!("`\"/{term}\"'"),
            b'f' if eq == "/" => format!("/{term}"),
            b'f' if quoted && eq != "_" => format!("`\"\"{eq}\":{term}\"'"),
            b'f' if eq != "_" => format!("{eq}:{term}"),
            // Black-box Stata 19.5: `colvarlist` has `_cons` for a free parameter, and no quotes.
            b'v' if eq.starts_with('/') => "_cons".to_string(),
            b'v' => term.clone(),
            _ if quoted => format!("`\"{term}\"'"),
            _ => term.clone(),
        }
    };
    let names: Vec<String> = stripes.iter().map(name).collect();
    Ok(names.join(" "))
}

/// `: label lblname|(varname) value [length] [, strict]` and `: label lblname|(varname) maxlength`.
/// Black-box Stata 19.5: `length` cuts only a label, not the value that stands in for a missing one.
fn ext_value_label(session: &StataSession, rest: &str) -> Result<String, SessionError> {
    let invalid = || SessionError::syntax("invalid syntax");
    let (main, option) = split_options(rest);
    let option = option.trim();
    if !"strict".starts_with(option) {
        return Err(SessionError::option_not_allowed(option));
    }
    let ds = session.dataset();
    let (label_name, tail) = match main.trim_start().strip_prefix('(') {
        Some(inner) => {
            let (var, tail) = inner.split_once(')').ok_or_else(invalid)?;
            let var = lookup_variable(session, var.trim())?;
            (var.value_label_name.as_deref(), tail)
        }
        None => {
            let (name, tail) = split_word(main);
            (Some(name), tail)
        }
    };
    let (value_text, tail) = split_word(tail);
    let length_text = tail.trim();
    if value_text == "maxlength" && length_text.is_empty() && option.is_empty() {
        let texts = label_name.and_then(|name| ds.value_labels().get(name));
        let lengths = texts.into_iter().flat_map(|texts| texts.values());
        let longest = lengths.map(|text| crate::byte_text::display_text(text).chars().count());
        return Ok(longest.max().unwrap_or(0).to_string());
    }
    let value = stata_number(value_text.as_bytes()).ok_or_else(invalid)?;
    let length = match length_text.strip_prefix('+').unwrap_or(length_text) {
        "" if length_text.is_empty() => usize::MAX,
        digits => digits.parse().map_err(|_| invalid())?,
    };
    let code = crate::commands::vars_egen::label_key(value);
    let label = label_name
        .zip(code)
        .and_then(|(name, code)| ds.value_label_entry_bytes(name, code));
    let Some(label) = label else {
        let shown = if option.is_empty() { value_text } else { "" };
        return Ok(shown.to_string());
    };
    let label = crate::byte_text::truncate_label_bytes(label, length);
    // Stata drops the blanks at the end, also those that truncation leaves there.
    let text = crate::byte_text::bytes_to_text(&label);
    Ok(text.trim_end_matches(' ').to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every text of three of these parts, also with quotes that never close.
    #[test]
    fn elements_are_the_tokens_of_a_list() {
        let parts = "a|b c|\"|`\"|\"'|'|\"\"|\"a b\"|`\"x \"y\" z\"'|\t|é".split('|');
        let texts = parts.clone().flat_map(|a| {
            let pairs = parts.clone().map(move |b| [a, b]);
            pairs.flat_map(|[a, b]| parts.clone().map(move |c| [a, b, c]))
        });
        for text in texts.flat_map(|parts| [parts.concat(), parts.join(" ")]) {
            let tokens = macro_tokens(&text).unwrap();
            let list = Elements { rest: &text };
            assert_eq!(join_elements(list.clone()), tokens.join(" "), "{text}");
            let unquoted: Vec<&str> = tokens.iter().map(|token| unquote_token(token)).collect();
            let elements: Vec<&str> = list.map(Element::unquoted).collect();
            assert_eq!(elements, unquoted, "{text}");
        }
    }

    /// Elements that occur more than once, with and without quotes.
    #[test]
    fn list_operators_count_the_elements() {
        let mut session = StataSession::new(".");
        session.set_local_macro("a", "a b a \"a\" c \"x y\"");
        session.set_local_macro("b", "a \"x y\" d a");
        for (list, expected) in [
            ("uniq a", "a b c \"x y\""),
            ("dups a", "a \"a\""),
            ("sort a", "a a \"a\" b c \"x y\""),
            ("a & b", "a a \"x y\""),
            ("a | b", "a b a \"a\" c \"x y\" d"),
            ("a - b", "a b c"),
            ("b in a", "0"),
            ("a in a", "1"),
            ("a === b", "0"),
            ("posof \"x y\" in a", "6"),
        ] {
            assert_eq!(ext_list(&session, list).unwrap(), expected, "{list}");
        }
    }

    /// The blocks of 64 bytes and the rest behind them.
    #[test]
    fn a_wanted_byte_is_found_at_every_place() {
        for len in [0, 1, 31, 63, 64, 65, 128, 134] {
            let text = "é".repeat(len / 2) + &"x".repeat(len % 2);
            assert!(!contains_any(&text, *b"`$"));
            for at in (0..=len).filter(|&at| text.is_char_boundary(at)) {
                let (before, after) = text.split_at(at);
                assert!(contains_any(&format!("{before}${after}"), *b"`$"));
                assert!(closes_compound_quote(&format!("{before}\"'{after}")));
                assert!(!closes_compound_quote(&format!("{before}'\"{after}")));
                assert_eq!(plain_len(&format!("{before}\\{after}`")), at);
            }
        }
    }

    /// Quotes in the contents of a macro mean nothing here, and a backslash at their end escapes what
    /// comes next, but for one that is all there is.
    #[test]
    fn contents_are_copied_up_to_a_backslash_at_the_end() {
        let mut session = StataSession::new(".");
        session.set_local_macro("y", "Y");
        session.set_global_macro("g", "G");
        for x in [
            "",
            "a b",
            "\"",
            "\"\"",
            "\"'",
            "'\"",
            "say \"hi\"' é",
            r"\a \\ b",
            r"\theta & 1.0 \\ \hline of a long line of a table",
        ] {
            session.set_local_macro("x", x);
            for line in [
                "@",
                "a@b",
                "\"@\"",
                "@@",
                "@Y",
                "@ \\\\ @",
                "`\"@\"'",
                "`\"@",
                "`\"`\"@\"' \"@\"\"'",
                "'@'",
                "@G",
            ] {
                let typed = line
                    .replace('@', "`x'")
                    .replace('Y', "`y'")
                    .replace('G', "$g");
                let expanded = line.replace('@', x);
                assert_eq!(
                    expand_line(&session, &typed).unwrap(),
                    expanded,
                    "{typed} {x}"
                );
            }
        }
        // In front of `` `y' ``, `$g`, a compound quote, and a space.
        for (x, expected) in [
            (r"a\", ["a`y'", "a$g", "a`\"b\"'", r"a\ Y"]),
            (r"a\\", [r"a\Y", r"a\G", "a\\`\"b\"'", r"a\\ Y"]),
            (r"\", [r"\Y", r"\G", "\\`\"b\"'", r"\ Y"]),
            (r"\\", [r"\`y'", r"\$g", "\\`\"b\"'", r"\\ Y"]),
            (r"\\\", [r"\\Y", r"\\G", "\\\\`\"b\"'", r"\\\ Y"]),
            ("é\\", ["é`y'", "é$g", "é`\"b\"'", "é\\ Y"]),
        ] {
            session.set_local_macro("x", x);
            let typed = ["`x'`y'", "`x'$g", "`x'`\"b\"'", "`x' `y'"];
            let expanded = typed.map(|line| expand_line(&session, line).unwrap());
            assert_eq!(expanded, expected, "{x}");
        }
    }

    /// Black-box Stata 19.5 (the clean-room guard keeps `: sysdir` out of the differential tests).
    #[test]
    fn sysdir_takes_one_word() {
        let session = StataSession::new(".");
        let dir = |word: &str| ext_sysdir(&session, word).ok();
        let cases = "a=a/|\"a b\"=a b/|\"a/\"=a/|a//=a//|/=/|\"\"=|plus=plus/|a.B=a.B/";
        for (word, expected) in cases.split('|').filter_map(|case| case.split_once('=')) {
            assert_eq!(dir(word).as_deref(), Some(expected), "{word}");
        }
        assert_eq!(dir("PLUS"), dir("\"PLUS\""));
        assert_eq!(dir("\"PLUS \"").as_deref(), Some("PLUS /"));
        assert_eq!(dir("`\"a \"b\"\"'").as_deref(), Some("a \"b\"/"));
        assert_eq!(dir("`\"a `\"b\"' c\"'").as_deref(), Some("a `\"b\"' c/"));
        assert!(
            [
                "a b",
                "\"a\"b",
                "a,",
                "(a)",
                "a=b",
                "\"a\" \"b\"",
                "`\"a\"' `\"b\"'"
            ]
            .iter()
            .all(|word| dir(word).is_none())
        );
    }
}
