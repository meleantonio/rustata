//! The printed text of `matrix list`, and what it shares with `matlist` and `estimates table`:
//! options, names and numbers in columns. Measured black-box in StataNow/SE 19.5.
//!
//! A piece of a name that ends in `:`, `#`, `.` or `)` stands one column further right than the
//! numbers below it.

use crate::commands::inspect::{abbreviated_name, screen_width};
use crate::commands::{ParsedOption, parse_options};
use crate::dataset::StataNum;
use crate::runtime::expr_ext::{DisplayFormat, format_parsed, parse_display_format};
use crate::runtime::macros::unquote_stata_literal;
use crate::session::{MatrixCell, SessionError, StataMatrix, StataMissing};
use std::ops::RangeInclusive;

/// The words of a list such as `title2= nohalf4`: a name, its shortest abbreviation, and whether it
/// takes an argument.
fn words_of(list: &'static str) -> impl Iterator<Item = (&'static str, usize, bool)> {
    list.split_whitespace().map(|word| {
        let name = word.trim_end_matches(|c: char| c == '=' || c.is_ascii_digit());
        let digits = word[name.len()..].trim_end_matches('=');
        (name, digits.parse().unwrap_or(1), word.ends_with('='))
    })
}

/// The first of `choices` that `word` stands for, `r(198)` without one. A list such as
/// `title2 star4` holds each name with the length of its shortest abbreviation.
pub(super) fn choice(word: &str, choices: &'static str) -> Result<&'static str, SessionError> {
    words_of(choices)
        .find(|(name, min, _)| name.starts_with(word) && word.len() >= *min)
        .map(|(name, ..)| name)
        .ok_or_else(|| SessionError::option_not_allowed(word))
}

/// The options of a command with their arguments.
pub(super) struct Options(Vec<(&'static str, Option<String>)>);

impl Options {
    /// Reads `given`; `r(198)` for an option that is not in `known`, that has or lacks an argument,
    /// that is given twice, or that comes with its opposite, such as `half` with `nohalf`. `b` and
    /// `b()` are two options.
    pub(super) fn read(given: &[ParsedOption], known: &'static str) -> Result<Self, SessionError> {
        let mut found: Vec<(&'static str, Option<String>)> = Vec::new();
        for opt in given {
            let (word, takes) = (opt.raw_name.as_str(), opt.arg.is_some());
            let spec = words_of(known).find(|(name, min, argument)| {
                name.starts_with(word) && word.len() >= *min && *argument == takes
            });
            let is_new = |name| {
                let mut same = found.iter().filter(|(other, _)| *other == name);
                same.all(|(_, arg)| arg.is_some() != takes)
            };
            match spec {
                Some((name, ..)) if is_new(name) => found.push((name, opt.arg.clone())),
                _ => {
                    let shown = format!("{word}{}", if takes { "()" } else { "" });
                    return Err(SessionError::option_not_allowed(&shown));
                }
            }
        }
        let options = Self(found);
        let names = options.0.iter().map(|(name, _)| name);
        let mut opposites = names.filter_map(|name| name.strip_prefix("no"));
        if let Some(name) = opposites.find(|name| options.has(name)) {
            let message = format!("options {name} and no{name} may not be combined");
            return Err(SessionError::syntax(message));
        }
        Ok(options)
    }

    /// Whether an option is given at all, if only as `name()`.
    pub(super) fn is_given(&self, name: &str) -> bool {
        self.0.iter().any(|(other, _)| *other == name)
    }

    /// Whether an option is given without parentheses.
    pub(super) fn is_bare(&self, name: &str) -> bool {
        self.0.contains(&(name, None))
    }

    /// Whether an option has an effect: it is bare, or its argument is not empty.
    pub(super) fn has(&self, name: &str) -> bool {
        self.is_bare(name) || self.arg(name).is_some()
    }

    /// The argument of an option as written, empty for an option without one.
    pub(super) fn raw(&self, name: &str) -> &str {
        let mut same = self.0.iter().filter(|(other, _)| *other == name);
        same.find_map(|(_, arg)| arg.as_deref())
            .unwrap_or("")
            .trim()
    }

    /// The argument of an option without its quotes and the blanks around it. Nothing between the
    /// quotes is the same as no option: programs pass on `format("`format'")`.
    pub(super) fn arg(&self, name: &str) -> Option<&str> {
        let arg = unquote_stata_literal(self.raw(name)).trim();
        Some(arg).filter(|arg| !arg.is_empty())
    }

    /// The number in an option such as `twidth()`: `r(121)` for text, `r(125)` outside of `range`.
    pub(super) fn count(
        &self,
        name: &str,
        range: RangeInclusive<usize>,
        default: usize,
    ) -> Result<usize, SessionError> {
        let Some(raw) = self.arg(name) else {
            return Ok(default);
        };
        let invalid = |rc, why| SessionError::runtime(rc, format!("{name}() invalid -- {why}"));
        let number: i64 = raw.parse().map_err(|_| invalid(121, "invalid number"))?;
        let count = usize::try_from(number).ok();
        count
            .filter(|count| range.contains(count))
            .ok_or_else(|| invalid(125, "invalid number, outside of allowed range"))
    }
}

/// A format for numbers, `None` for text that is none. `%9s` is none either, nor is a format with
/// a blank in it.
pub(super) fn number_format(text: &str) -> Option<DisplayFormat> {
    let text = text.trim();
    let is_format = text.starts_with('%') && !text.contains(char::is_whitespace);
    let parsed = parse_display_format(text).filter(|_| is_format)?;
    format_parsed(StataNum::Finite(0.0), &parsed).map(|_| parsed)
}

/// A cell as `display` shows it, nothing for `.z` with `nodotz`.
pub(super) fn cell_text(cell: &MatrixCell, format: &DisplayFormat, nodotz: bool) -> String {
    let value = match cell {
        MatrixCell::Missing(StataMissing::Z) if nodotz => return String::new(),
        MatrixCell::Missing(tag) => StataNum::Missing(*tag),
        MatrixCell::Finite(x) => StataNum::Finite(*x),
    };
    format_parsed(value, format).unwrap_or_default()
}

pub(super) fn right(text: &str, width: usize) -> String {
    format!("{:1$}{text}", "", width.saturating_sub(screen_width(text)))
}

pub(super) fn left(text: &str, width: usize) -> String {
    format!("{text}{:1$}", "", width.saturating_sub(screen_width(text)))
}

/// `text` in the middle of `width` columns, `odd` blanks further right where they are uneven.
pub(super) fn center(text: &str, width: usize, odd: usize) -> String {
    let blanks = width.saturating_sub(screen_width(text));
    left(&format!("{:1$}{text}", "", (blanks + odd) / 2), width)
}

/// Whether a piece of a name ends in a mark that stands right of the numbers.
fn sticks_out(piece: &str) -> bool {
    piece.ends_with([':', '#', '@', '|', '.', ')', ','])
}

/// The width of a piece without such a mark.
fn inner_width(piece: &str) -> usize {
    screen_width(piece) - usize::from(sticks_out(piece))
}

/// `piece` right-aligned with the numbers of `width` columns, always in `width + 1` columns.
pub(super) fn aligned(piece: &str, width: usize) -> String {
    left(
        &right(piece, width + usize::from(sticks_out(piece))),
        width + 1,
    )
}

/// The operator of a variable (`1b.`, `cL.`, or nothing) and its name.
fn operator(atom: &str) -> (&str, &str) {
    atom.split_at(atom.find('.').map_or(0, |dot| dot + 1))
}

/// One variable of an interaction, whole or cut like a name; its operator is a piece of its own
/// where less than five columns are left for the name.
fn atom_pieces(atom: &str, width: usize) -> Vec<String> {
    let (op, name) = operator(atom);
    if screen_width(atom) > width && !op.is_empty() && op.len() + 5 > width {
        return vec![op.to_string(), abbreviated_name(name, width)];
    }
    vec![abbreviated_name(atom, width)]
}

/// The pieces of a name in `width` columns, one below the other: one for each variable of an
/// interaction. `splits_operator` puts the operator of a single variable on its own.
pub(super) fn name_pieces(name: &str, width: usize, splits_operator: bool) -> Vec<String> {
    if let Some((function, inner)) = name.strip_suffix(')').and_then(|n| n.split_once('(')) {
        let function = format!("{function}(");
        if let Some((first, second)) = inner.split_once(',') {
            return vec![format!("{function}{first},"), format!("{second})")];
        }
        if screen_width(name) <= width + 1 {
            return vec![name.to_string()];
        }
        let room = width.saturating_sub(function.len());
        if !inner.contains('[') && room >= operator(inner).0.len() + 5 {
            return vec![format!("{function}{})", abbreviated_name(inner, room))];
        }
        let room = width.max(operator(inner).0.len() + 5);
        return vec![function, format!("{})", abbreviated_name(inner, room))];
    }
    let is_mark = |c: char| matches!(c, '#' | '@' | '|');
    let mut pieces = Vec::new();
    let mut rest = name;
    while let Some(at) = rest.find(is_mark) {
        let mut atom = atom_pieces(&rest[..at], width);
        if let Some(last) = atom.last_mut() {
            last.push_str(&rest[at..=at]);
        }
        pieces.extend(atom);
        rest = &rest[at + 1..];
    }
    let (op, var) = operator(rest);
    if pieces.is_empty() && splits_operator && !op.is_empty() && !var.is_empty() {
        return vec![op.to_string(), abbreviated_name(var, width)];
    }
    pieces.extend(atom_pieces(rest, width));
    pieces
}

/// The pieces of the name of a row: one line where it fits.
pub(super) fn row_pieces(name: &str, width: usize) -> Vec<String> {
    if screen_width(name) <= width {
        return vec![name.to_string()];
    }
    name_pieces(name, width, false)
}

/// Whether `matrix list` takes two cells for the same one.
fn is_close(a: &MatrixCell, b: &MatrixCell) -> bool {
    match (a, b) {
        (MatrixCell::Finite(a), MatrixCell::Finite(b)) => (a - b).abs() / (b.abs() + 1.0) < 1e-8,
        _ => a == b,
    }
}

pub(super) fn is_symmetric(
    m: &StataMatrix,
    is_same: impl Fn(&MatrixCell, &MatrixCell) -> bool,
) -> bool {
    m.rows == m.cols
        && (0..m.rows)
            .all(|i| (0..i).all(|j| is_same(&m.values[i * m.cols + j], &m.values[j * m.cols + i])))
}

pub(super) fn has_equations(stripes: &[(String, String)]) -> bool {
    stripes.iter().any(|(eq, _)| !eq.is_empty())
}

/// The options of `matrix list`; the last five are the defaults.
const LIST_OPTIONS: &str = "format1= title2= noheader3 nohalf4 noblank3 nonames3 nodotz6 \
    half1 header1 names1 blank1 dotz4";

/// The names of the columns of `matrix list`, each with the same number of pieces; the equations
/// stand in the first one.
fn list_heads(stripes: &[(String, String)]) -> Vec<Vec<String>> {
    let pieces = stripes.iter().map(|(_, name)| name_pieces(name, 12, true));
    let mut heads: Vec<Vec<String>> = pieces.collect();
    let depth = heads.iter().map(Vec::len).max().unwrap_or(0);
    for (head, (eq, _)) in heads.iter_mut().zip(stripes) {
        head.splice(..0, vec![String::new(); depth - head.len()]);
        if has_equations(stripes) {
            let eq = match eq.as_str() {
                "" => String::new(),
                eq => abbreviated_name(eq, 11) + ":",
            };
            head.insert(0, eq);
        }
    }
    heads
}

/// The names of the rows of `matrix list`, the columns they take, and whether their equations stand
/// on lines of their own, as they do where some name takes several lines.
fn list_labels(stripes: &[(String, String)]) -> (Vec<Vec<String>>, usize, bool) {
    let pieces = stripes.iter().map(|(_, name)| row_pieces(name, 12));
    let mut labels: Vec<Vec<String>> = pieces.collect();
    let is_tall = labels.iter().any(|label| label.len() > 1);
    let mut width = 0;
    for (label, (eq, _)) in labels.iter_mut().zip(stripes) {
        if is_tall && has_equations(stripes) {
            width = width.max(screen_width(eq) + 1);
        } else if !is_tall && !eq.is_empty() {
            label[0] = format!("{eq}:{}", label[0]);
        }
    }
    let widths = labels.iter().flatten().map(|piece| inner_width(piece));
    let width = widths.fold(width, usize::max);
    (labels, width, is_tall && has_equations(stripes))
}

/// The lines of `matrix list name [, options]`.
pub(super) fn matrix_list_lines(
    name: &str,
    m: &StataMatrix,
    options: &str,
    linesize: usize,
) -> Result<Vec<String>, SessionError> {
    let opts = Options::read(&parse_options(options)?, LIST_OPTIONS)?;
    let format = opts.arg("format").unwrap_or("%10.0g");
    let format = number_format(format).ok_or_else(|| {
        let message = format!("'{format}' found where numeric format expected");
        SessionError::runtime(7, message)
    })?;
    let mut lines = Vec::new();
    if !opts.has("noblank") {
        lines.push(String::new());
    }
    let symmetric = is_symmetric(m, is_close);
    if !opts.has("noheader") {
        let kind = if symmetric { "symmetric " } else { "" };
        let title = opts.arg("title").map(|title| format!(":  {title}"));
        let title = title.unwrap_or_default();
        lines.push(format!("{kind}{name}[{},{}]{title}", m.rows, m.cols));
    }
    let nodotz = opts.has("nodotz");
    let text = |cell| match cell_text(cell, &format, false).trim_start() {
        ".z" if nodotz => String::new(),
        text => text.to_string(),
    };
    let texts: Vec<String> = m.values.iter().map(text).collect();
    let (heads, (labels, label_width, has_eq_lines)) = match opts.has("nonames") {
        true => (Vec::new(), (vec![vec![String::new()]; m.rows], 0, false)),
        false => (list_heads(&m.col_stripes), list_labels(&m.row_stripes)),
    };
    let shown = texts.iter().chain(heads.iter().flatten());
    let width = 2 + shown.map(|text| screen_width(text)).max().unwrap_or(0);
    let half = symmetric && !opts.has("nohalf");

    let count = (linesize.saturating_sub(1 + label_width) / width).max(1);
    for from in (0..m.cols).step_by(count) {
        let to = (from + count).min(m.cols);
        if from > 0 {
            lines.push(String::new());
        }
        let depth = heads.first().map_or(0, Vec::len);
        for level in 0..depth {
            let mut line = " ".repeat(label_width + 1);
            for head in &heads[from..to] {
                let piece = aligned(&head[level], width);
                // A mark of the name before stands in the first blank.
                match line.strip_suffix(' ') {
                    Some(start) => line = start.to_string() + &piece,
                    None => line.push_str(&piece[1..]),
                }
            }
            if level + 1 == depth && line.ends_with(' ') {
                line.pop();
            }
            lines.push(line);
        }
        let first = if half { from } else { 0 };
        for (i, label) in labels.iter().enumerate().skip(first) {
            let eq = m.row_stripes[i].0.as_str();
            let before = if i == first {
                ""
            } else {
                &m.row_stripes[i - 1].0
            };
            if has_eq_lines && eq != before {
                let line = aligned(&format!("{eq}:"), label_width);
                lines.push(line.trim_end().to_string());
            }
            let (last, above) = label.split_last().expect("a name");
            for piece in above {
                lines.push(aligned(piece, label_width).trim_end().to_string());
            }
            let mut line = aligned(last, label_width);
            if line.ends_with(' ') || last.is_empty() {
                line.pop();
            }
            let to = if half { to.min(i + 1) } else { to };
            for (at, text) in texts[i * m.cols + from..i * m.cols + to].iter().enumerate() {
                let room = label_width + width * (at + 1);
                line.push_str(&right(text, room - screen_width(&line)));
            }
            lines.push(line);
        }
    }
    Ok(lines)
}
