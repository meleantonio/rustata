//! The printed text of `matlist`, measured black-box in StataNow/SE 19.5.

use super::matrix_text::{
    Options, aligned, cell_text, center, choice, has_equations, is_symmetric, left, name_pieces,
    number_format, right, row_pieces,
};
use crate::commands::inspect::{abbreviated_name, first_columns};
use crate::commands::parse_options;
use crate::runtime::expr_ext::{DisplayFormat, display_width, parse_display_format};
use crate::session::{MatrixCell, SessionError, StataMatrix};

/// The options of `matlist`; `noheader` and the four before it change nothing.
const OPTIONS: &str = "format3= title3= twidth2= tindent4= rowtitle3= left4= linesize8= \
    names3= names3 border3= border3 lines3= aligncolnames9= showcoleq9= colorcoleq10= cspec3= rspec3= \
    half1 nohalf4 nodotz6 noblank3 nonames5 roweqonly9 coleqonly9 keepcoleq9 underscore5 \
    header1 blank1 dotz4 noheader3";

/// The most columns that `twidth()`, `left()` and `tindent()` take.
const MOST: usize = 2045;

/// What stands between two columns: the blanks before and after a possible bar.
#[derive(Clone, Copy)]
struct Gap {
    before: usize,
    bar: bool,
    after: usize,
}

impl Gap {
    const fn new(before: usize, bar: bool, after: usize) -> Self {
        Self { before, bar, after }
    }

    /// The gap with `fill` for its blanks and `bar` for its bar.
    fn text(self, fill: &str, bar: &str) -> String {
        let bar = if self.bar { bar } else { "" };
        fill.repeat(self.before) + bar + &fill.repeat(self.after)
    }

    fn width(self) -> usize {
        self.before + usize::from(self.bar) + self.after
    }
}

/// How the numbers of a column stand in it.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    Left,
    Center,
    Right,
}

struct Column {
    width: usize,
    format: DisplayFormat,
    side: Side,
}

fn syntax<T>(message: &str) -> Result<T, SessionError> {
    Err(SessionError::syntax(message))
}

/// The format of a column of numbers. One for text is no error in Stata, which prints the numbers
/// in uneven columns then.
fn column_format(raw: &str) -> Result<DisplayFormat, SessionError> {
    let raw = match parse_display_format(raw.trim()) {
        Some(DisplayFormat::Str { .. }) => "%9.0g",
        _ => raw,
    };
    number_format(raw).ok_or_else(|| invalid_format(raw))
}

fn invalid_format(format: &str) -> SessionError {
    SessionError::runtime(120, format!("invalid %format {format}"))
}

/// The number of a mark such as `o2` or `w12`.
fn number_after(letter: char, token: &str) -> Option<usize> {
    let number = token.strip_prefix(letter)?.parse().ok()?;
    (number <= MOST).then_some(number)
}

fn invalid_mark<T>(token: &str) -> Result<T, SessionError> {
    syntax(&format!("cspec() invalid at '{token}'"))
}

impl Column {
    /// One column of `cspec()`: a format and marks in any order, of which the last one counts.
    fn read(marks: &[&str], is_names: bool) -> Result<Self, SessionError> {
        let parse = |raw: &str| match parse_display_format(raw) {
            Some(format) if is_names => Ok(format),
            _ => column_format(raw),
        };
        let (mut format, mut width, mut side) = (parse("%9.0g")?, 0, Side::Right);
        for mark in marks {
            match *mark {
                "L" => side = Side::Left,
                "C" => side = Side::Center,
                "R" => side = Side::Right,
                // Bold, italic, and the colors of text, results, commands and errors.
                "s" | "b" | "i" | "t" | "r" | "e" | "c" => {}
                _ if mark.starts_with('%') => format = parse(mark)?,
                _ => match number_after('w', mark) {
                    Some(number) => width = number,
                    None => return invalid_mark(mark),
                },
            }
        }
        let width = display_width(&format).max(width);
        Ok(Self {
            width,
            format,
            side,
        })
    }
}

/// The columns and gaps of `cspec()`: columns with `&` or `|` between and around them, each of
/// these with its blanks before and after as `o#`. The first column is that of the names if
/// `row_names`.
fn read_cspec(spec: &str, row_names: bool) -> Result<(Vec<Column>, Vec<Gap>), SessionError> {
    let spec = spec.replace('&', " & ").replace('|', " | ");
    let mut cells: Vec<Vec<&str>> = vec![Vec::new()];
    let mut bars = Vec::new();
    for token in spec.split_whitespace() {
        if matches!(token, "&" | "|") {
            bars.push(token == "|");
            cells.push(Vec::new());
        } else if let Some(cell) = cells.last_mut() {
            cell.push(token);
        }
    }
    let last = bars.len();
    let mut blanks = vec![(None, None); last];
    let mut columns = Vec::new();
    for (at, mut cell) in cells.into_iter().enumerate() {
        let offset = |token: Option<&&str>| token.and_then(|token| number_after('o', token));
        if at > 0
            && let Some(number) = offset(cell.first())
        {
            blanks[at - 1].1 = Some(number);
            cell.remove(0);
        }
        if at < last
            && let Some(number) = offset(cell.last())
        {
            blanks[at].0 = Some(number);
            cell.pop();
        }
        let is_column = at > 0 && at < last;
        match cell.first() {
            Some(_) if is_column => columns.push(Column::read(&cell, row_names && at == 1)?),
            Some(token) => return invalid_mark(token),
            None if is_column => return syntax("format expected in cspec()"),
            None => {}
        }
    }
    if columns.is_empty() {
        return syntax("& or | expected in cspec()");
    }
    let gaps = bars.into_iter().zip(blanks).enumerate();
    let gaps = gaps.map(|(at, (bar, (before, after)))| {
        // The outer sides have no blanks, and next to an outer `&` none on the inner side.
        let (outer_left, outer_right) = (at == 0, at + 1 == last);
        let before = before.unwrap_or(usize::from(!outer_left && (bar || !outer_right)));
        let after = after.unwrap_or(usize::from(!outer_right && (bar || !outer_left)));
        Gap::new(before, bar, after)
    });
    Ok((columns, gaps.collect()))
}

/// The lines that `rspec()` asks for: above the heading, below it, and below each row.
fn read_rspec(spec: &str, count: usize) -> Result<Vec<bool>, SessionError> {
    let marks: Vec<char> = spec.chars().filter(|c| !c.is_whitespace()).collect();
    if marks.len() != count {
        let few = if marks.len() < count { "few" } else { "many" };
        return syntax(&format!("too {few} specifications in rspec()"));
    }
    match marks.iter().find(|mark| !matches!(mark, '-' | '&' | '|')) {
        Some(mark) => syntax(&format!("'{mark}' not allowed in rspec()")),
        None => Ok(marks.iter().map(|mark| *mark != '&').collect()),
    }
}

/// Whether the names of the rows and those of the columns are shown.
fn read_names(opts: &Options) -> Result<(bool, bool), SessionError> {
    let Some(raw) = opts.arg("names") else {
        let shown = !opts.has("nonames");
        return Ok((shown, shown));
    };
    if raw.split_whitespace().count() > 1 {
        return syntax("names() expects a single specification");
    }
    let chosen = choice(raw, "rows1 columns1 all1 none1")?;
    let (rows, columns) = (chosen == "rows", chosen == "columns");
    let all = chosen == "all";
    Ok((rows || all, columns || all))
}

fn read_lines(opts: &Options) -> Result<&'static str, SessionError> {
    let styles = "oneline1 eq2 rows1 rowtotal4 columns2 coltotal4 rctotal3 cells2 none1";
    match opts.arg("lines") {
        None => Ok("eq"),
        Some(raw) if raw.contains(' ') => syntax("lines() expects a single lstyle specification"),
        Some(raw) => choice(raw, styles),
    }
}

/// The edges of the table that `border()` draws.
#[derive(Default)]
struct Border {
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
}

impl Border {
    fn read(opts: &Options) -> Result<Self, SessionError> {
        let mut border = Self::default();
        let mut seen = Vec::new();
        let default = if opts.is_bare("border") { "all" } else { "" };
        for word in opts.arg("border").unwrap_or(default).split_whitespace() {
            let edges = "top1 bottom1 left1 right1 none1 all3 rows3 columns3";
            let chosen = choice(word, edges)?;
            if seen.contains(&chosen) {
                return syntax(&format!("border() names {chosen} twice"));
            }
            seen.push(chosen);
            border.top |= matches!(chosen, "top" | "all" | "rows");
            border.bottom |= matches!(chosen, "bottom" | "all" | "rows");
            border.left |= matches!(chosen, "left" | "all" | "columns");
            border.right |= matches!(chosen, "right" | "all" | "columns");
        }
        Ok(border)
    }
}

/// Whether column or row `i` has the equation of the one before it.
fn same_eq(stripes: &[(String, String)], i: usize) -> bool {
    stripes[i].0 == stripes[i - 1].0
}

/// A matrix and how `matlist` shows it.
struct Table<'a> {
    m: &'a StataMatrix,
    opts: Options,
    row_names: bool,
    col_names: bool,
    /// The `lines()` between the rows and columns.
    lines: &'static str,
    /// The lines that `rspec()` asks for.
    rules: Option<Vec<bool>>,
    top: bool,
    bottom: bool,
    /// Where the names of the columns stand, and which columns show their equation.
    head_side: Side,
    eq_style: &'static str,
    label_width: usize,
    columns: Vec<Column>,
    /// `gaps[0]` is left of the names of the rows, and `gaps[j + 1]` left of column `j`.
    gaps: Vec<Gap>,
}

impl<'a> Table<'a> {
    fn read(m: &'a StataMatrix, options: &str) -> Result<Self, SessionError> {
        let opts = Options::read(&parse_options(options)?, OPTIONS)?;
        let (row_names, col_names) = read_names(&opts)?;
        let lines = read_lines(&opts)?;
        let border = Border::read(&opts)?;
        let chosen_side = |raw| choice(raw, "ralign1 lalign1 center1");
        let head_side = match opts
            .arg("aligncolnames")
            .map_or(Ok("ralign"), chosen_side)?
        {
            "lalign" => Side::Left,
            "center" => Side::Center,
            _ => Side::Right,
        };
        let eq_styles = "first1 each1 combined1 lcombined1 rcombined1";
        let chosen_style = |raw| choice(raw, eq_styles);
        let eq_style = opts.arg("showcoleq").map_or(Ok("first"), chosen_style)?;
        if let Some(color) = opts.arg("colorcoleq") {
            choice(color, "res1 txt1")?;
        }
        let label_width = opts.count("twidth", 5..=MOST, 12)?;
        let specs = match (opts.arg("cspec"), opts.arg("rspec")) {
            (None, None) => None,
            (Some(cspec), Some(rspec)) => Some((cspec.to_string(), rspec.to_string())),
            (None, _) => return syntax("cspec() required with rspec()"),
            _ => return syntax("rspec() required with cspec()"),
        };
        for (name, shown) in [("roweqonly", row_names), ("coleqonly", col_names)] {
            if opts.has(name) && !shown {
                return syntax(&format!("{name} requires the names that it shortens"));
            }
        }
        if opts.has("keepcoleq") && !has_equations(&m.col_stripes) {
            return syntax("keepcoleq requires equations of the columns");
        }
        let mut table = Self {
            m,
            opts,
            row_names,
            col_names,
            lines,
            rules: None,
            top: border.top,
            bottom: border.bottom,
            head_side,
            eq_style,
            label_width,
            columns: Vec::new(),
            gaps: Vec::new(),
        };
        match specs {
            None => table.use_format(&border)?,
            Some((cspec, rspec)) => table.use_specs(&cspec, &rspec)?,
        }
        Ok(table)
    }

    /// Columns of one `format()`, with the bars of `lines()` and `border()`.
    fn use_format(&mut self, border: &Border) -> Result<(), SessionError> {
        let format = column_format(self.opts.arg("format").unwrap_or("%9.0g"))?;
        self.gaps = vec![Gap::new(0, border.left, usize::from(border.left))];
        for j in 0..self.m.cols {
            let bar = match self.lines {
                _ if j == 0 => self.row_names && self.lines != "none",
                "columns" | "cells" => true,
                "coltotal" | "rctotal" => j + 1 == self.m.cols,
                "eq" => !same_eq(&self.m.col_stripes, j),
                _ => false,
            };
            self.gaps.push(Gap::new(1, bar, 1));
            self.columns.push(Column {
                width: display_width(&format),
                format: format.clone(),
                side: Side::Right,
            });
        }
        self.gaps.push(Gap::new(1, border.right, 0));
        Ok(())
    }

    /// The columns of `cspec()` and the lines of `rspec()`.
    fn use_specs(&mut self, cspec: &str, rspec: &str) -> Result<(), SessionError> {
        let taken = ["format", "twidth", "left", "lines"];
        if let Some(name) = taken.into_iter().find(|name| self.opts.has(name)) {
            return syntax(&format!(
                "option {name}() not allowed with rspec() and cspec()"
            ));
        }
        if self.opts.is_bare("border") {
            return syntax("option border not allowed with rspec() and cspec()");
        }
        let (mut columns, mut gaps) = read_cspec(cspec, self.row_names)?;
        if columns.len() != self.m.cols + usize::from(self.row_names) {
            return syntax("cspec() does not fit the columns of the matrix");
        }
        if self.row_names {
            self.label_width = columns.remove(0).width;
        } else {
            gaps.insert(1, Gap::new(0, false, 0));
        }
        let rules = read_rspec(rspec, self.m.rows + 1 + usize::from(self.col_names))?;
        (self.top, self.bottom) = (rules[0], rules[rules.len() - 1]);
        (self.columns, self.gaps, self.rules) = (columns, gaps, Some(rules));
        Ok(())
    }

    fn names_width(&self) -> usize {
        if self.row_names { self.label_width } else { 0 }
    }

    /// The blank in front of later panels without the names of the rows.
    fn lead(&self, from: usize) -> usize {
        usize::from(!self.row_names && from > 0 && !self.gaps[0].bar)
    }

    fn end(&self) -> Gap {
        self.gaps[self.gaps.len() - 1]
    }

    /// A name as it is shown.
    fn clean(&self, name: &str) -> String {
        match self.opts.has("underscore") {
            true => name.replace('_', " ").trim_start().to_string(),
            false => name.to_string(),
        }
    }

    /// The columns that fit on a line, those of an equation together with `keepcoleq`.
    fn panels(&self, linesize: usize) -> Result<Vec<Panel<'_>>, SessionError> {
        let limit = self.opts.count("linesize", 40..=255, linesize)?;
        let limit = limit.saturating_sub(usize::from(!self.end().bar));
        let left = self.opts.count("left", 0..=MOST, 0)?;
        let mut panels = Vec::new();
        let mut from = 0;
        while from < self.m.cols {
            let mut panel = Panel {
                table: self,
                from,
                to: from,
            };
            let mut used = left + self.gaps[0].width() + self.end().width();
            used += self.lead(from) + self.names_width();
            while panel.to < self.m.cols {
                let j = panel.to;
                if j > from || self.row_names {
                    used += panel.gap_before(j).width();
                }
                used += self.columns[j].width;
                // The blank behind the last column may stand outside of the line.
                let is_open = !self.end().bar && !self.opts.has("keepcoleq");
                let end = usize::from(j + 1 == self.m.cols && is_open);
                if j > from && used > limit + end {
                    break;
                }
                panel.to += 1;
            }
            if self.opts.has("keepcoleq") && panel.to < self.m.cols {
                let stripes = &self.m.col_stripes;
                let start = (from + 1..=panel.to).rev().find(|&j| !same_eq(stripes, j));
                panel.to = start.unwrap_or(panel.to);
            }
            from = panel.to;
            panels.push(panel);
        }
        Ok(panels)
    }

    fn has_rule_before(&self, i: usize) -> bool {
        match (&self.rules, self.lines) {
            (Some(rules), _) => rules[i + usize::from(self.col_names)],
            (None, "rows" | "cells") => true,
            (None, "rowtotal" | "rctotal") => i + 1 == self.m.rows,
            (None, "eq") => !same_eq(&self.m.row_stripes, i),
            _ => false,
        }
    }
}

/// The columns `from..to` of a table, which stand next to each other.
struct Panel<'a> {
    table: &'a Table<'a>,
    from: usize,
    to: usize,
}

impl Panel<'_> {
    /// The first gap of every panel is the one next to the names of the rows.
    fn gap_before(&self, j: usize) -> Gap {
        self.table.gaps[if j == self.from { 1 } else { j + 1 }]
    }

    /// Whether the last columns end with a single blank, which headings and rules don't cover.
    fn has_open_end(&self) -> bool {
        let end = self.table.end();
        let is_last = self.to == self.table.m.cols;
        is_last && self.table.rules.is_none() && !end.bar && end.before == 1
    }

    /// A line without cells: `start`, one column wider than the names, and `fill`.
    fn across(&self, fill: &str, bar: &str, start: Option<String>) -> String {
        let table = self.table;
        let is_named = start.is_some();
        let mut line = start.unwrap_or_else(|| {
            let blanks = table.lead(self.from) + table.names_width();
            // Nothing is drawn left of the edge.
            let Gap { before, bar, after } = table.gaps[0];
            let edge = Gap::new(0, bar, after).text(fill, "|");
            " ".repeat(before) + &edge + &fill.repeat(blanks)
        });
        for j in self.from..self.to {
            if j > self.from || table.row_names {
                let mut gap = self.gap_before(j);
                if is_named && j == self.from {
                    gap.before = gap.before.saturating_sub(1);
                }
                line += &gap.text(fill, bar);
            }
            line += &fill.repeat(table.columns[j].width);
        }
        let end = table.end();
        let blanks = end.before - usize::from(self.has_open_end());
        line + &fill.repeat(blanks) + if end.bar { "|" } else { "" }
    }

    /// The line above or below the table.
    fn frame(&self) -> String {
        let line = self.across("-", "-", None);
        line.replace('|', "+")
    }

    /// One line of texts at their columns, each in one column more than its numbers: this one is
    /// the first blank of the gap that follows. A heading without its last text is as long as the
    /// rules.
    fn row(&self, label: &str, is_heading: bool, cells: &[(usize, String)]) -> String {
        let table = self.table;
        let mut line = table.gaps[0].text(" ", "|") + &" ".repeat(table.lead(self.from));
        let join = |line: &mut String, gap: Gap| {
            if gap.before == 0 && line.ends_with(' ') {
                line.pop();
            }
            *line += &Gap::new(gap.before.saturating_sub(1), gap.bar, gap.after).text(" ", "|");
        };
        if table.row_names {
            line += &aligned(label, table.label_width);
        }
        for (at, (j, text)) in cells.iter().enumerate() {
            if at > 0 || table.row_names {
                join(&mut line, self.gap_before(*j));
            }
            line += text;
        }
        join(&mut line, table.end());
        let is_blank = cells.last().is_some_and(|(_, text)| text.trim().is_empty());
        if is_heading && is_blank && self.has_open_end() {
            line.pop();
        }
        line
    }

    /// The line with the equations of the columns.
    fn equations(&self) -> String {
        let table = self.table;
        let stripes = &table.m.col_stripes;
        let is_combined = table.eq_style.ends_with("combined");
        let mut cells: Vec<(usize, String)> = Vec::new();
        let mut j = self.from;
        while j < self.to {
            let at = j;
            let is_start = j == self.from || !same_eq(stripes, j);
            let mut span = table.columns[j].width;
            j += 1;
            while is_combined && j < self.to && same_eq(stripes, j) {
                span += table.gaps[j + 1].width() + table.columns[j].width;
                j += 1;
            }
            let name = match stripes[at].0.as_str() {
                // An empty equation has a sign in narrow columns and at the end of a line.
                "" if span < 5 || (is_combined && j == self.to) => "_",
                name => name,
            };
            let name = match span {
                _ if !is_start && table.eq_style != "each" => "",
                0..5 => first_columns(name, span),
                _ => &abbreviated_name(name, span),
            };
            let text = match table.eq_style {
                "combined" => center(name, span, 1),
                "rcombined" | "each" => right(name, span),
                _ => left(name, span),
            };
            cells.push((at, text + " "));
        }
        self.row("", true, &cells)
    }

    /// The lines with the names of the columns; `title` stands over the names of the rows.
    fn headings(&self, heads: &[Vec<String>], title: &str) -> Vec<String> {
        let table = self.table;
        let depth = heads.iter().map(Vec::len).max().unwrap_or(0);
        let cell = |j: usize, level: usize| {
            let width = table.columns[j].width;
            let at = (level + heads[j].len()).checked_sub(depth);
            let piece = at
                .and_then(|at| heads[j].get(at))
                .map_or("", String::as_str);
            match table.head_side {
                // A name that is only cut does not stand out.
                Side::Right if width < 5 => right(piece, width) + " ",
                Side::Right => aligned(piece, width),
                Side::Left => left(piece, width) + " ",
                Side::Center => center(piece, width, 0) + " ",
            }
        };
        let line = |level: usize| {
            let title = if level + 1 == depth { title } else { "" };
            let cells: Vec<_> = (self.from..self.to).map(|j| (j, cell(j, level))).collect();
            self.row(title, false, &cells)
        };
        (0..depth).map(line).collect()
    }

    /// The equation of a row, on a line of its own.
    fn row_equation(&self, eq: &str) -> String {
        let table = self.table;
        let eq = abbreviated_name(&table.clean(eq), table.label_width);
        let first = table.gaps[0];
        let (edge, after) = if first.bar {
            ("|", 0)
        } else {
            ("", first.after)
        };
        let width = table.label_width + 1 + usize::from(first.bar);
        let start = format!("{edge}{:after$}{}", "", left(&eq, width));
        self.across(" ", "|", Some(start))
    }

    /// The numbers of row `i`, those above the diagonal only without `half`.
    fn numbers(&self, i: usize, label: &str, half: bool) -> String {
        let table = self.table;
        let nodotz = table.opts.has("nodotz");
        let cell = |j: usize| {
            let column = &table.columns[j];
            let text = match half && j > i {
                true => String::new(),
                false => cell_text(
                    &table.m.values[i * table.m.cols + j],
                    &column.format,
                    nodotz,
                ),
            };
            // The marks of `cspec()` move a number together with the blanks of its format.
            let text = right(&text, display_width(&column.format));
            let text = match column.side {
                Side::Right => right(&text, column.width),
                Side::Left => left(&text, column.width),
                Side::Center => center(&text, column.width, 0),
            };
            (j, text + " ")
        };
        let cells: Vec<_> = (self.from..self.to).map(cell).collect();
        self.row(label, false, &cells)
    }

    fn lines(&self, heads: &[Vec<String>], labels: &[Vec<String>], half: bool) -> Vec<String> {
        let table = self.table;
        let m = table.m;
        let mut lines = Vec::new();
        if table.top {
            lines.push(self.frame());
        }
        if table.col_names {
            if has_equations(&m.col_stripes) || table.opts.has("coleqonly") {
                lines.push(self.equations());
            }
            let title = table.opts.arg("rowtitle").unwrap_or_default();
            lines.extend(self.headings(heads, first_columns(title, table.label_width)));
            let is_ruled = table.rules.as_ref().map(|rules| rules[1]);
            if is_ruled.unwrap_or(table.lines != "none") {
                lines.push(self.across("-", "+", None));
            }
        }
        let first = if half { self.from } else { 0 };
        for (i, label) in labels.iter().enumerate().skip(first) {
            if i > first && table.has_rule_before(i) {
                lines.push(self.across("-", "+", None));
            }
            let (last, above) = label.split_last().expect("a name");
            if table.row_names {
                let is_start = i == first || !same_eq(&m.row_stripes, i);
                let shows_eq = has_equations(&m.row_stripes) || table.opts.has("roweqonly");
                if shows_eq && is_start {
                    lines.push(self.row_equation(&m.row_stripes[i].0));
                }
                for piece in above {
                    let edge = table.gaps[0].text(" ", "|");
                    let start = edge + &aligned(piece, table.label_width);
                    lines.push(self.across(" ", "|", Some(start)));
                }
            }
            lines.push(self.numbers(i, last, half));
        }
        if table.bottom {
            lines.push(self.frame());
        }
        lines
    }
}

/// The lines of `matlist matrix_exp [, options]`.
pub(super) fn matlist_lines(
    m: &StataMatrix,
    options: &str,
    linesize: usize,
) -> Result<Vec<String>, SessionError> {
    let table = Table::read(m, options)?;
    let has = |name: &str| table.opts.has(name);
    let columns = m.col_stripes.iter().zip(&table.columns);
    let heads = columns.map(|((_, name), column)| match has("coleqonly") {
        true => Vec::new(),
        false if column.width < 5 => {
            vec![first_columns(&table.clean(name), column.width).to_string()]
        }
        false => name_pieces(&table.clean(name), column.width, true),
    });
    let heads: Vec<Vec<String>> = heads.collect();
    let labels = m
        .row_stripes
        .iter()
        .map(|(_, name)| row_pieces(&table.clean(name), table.label_width));
    let mut labels: Vec<Vec<String>> = labels.collect();
    if has("roweqonly") {
        // Every row keeps the lines of the longest name.
        let depth = labels.iter().map(Vec::len).max().unwrap_or(1);
        labels.fill(vec![String::new(); depth]);
    }
    let half = is_symmetric(m, MatrixCell::eq) && !has("nohalf");

    let mut lines = Vec::new();
    if !has("noblank") {
        lines.push(String::new());
    }
    let indent = table.opts.count("tindent", 0..=MOST, 0)?;
    if let Some(title) = table.opts.arg("title") {
        lines.push(" ".repeat(indent) + title);
        lines.push(String::new());
    }
    let indent = " ".repeat(table.opts.count("left", 0..=MOST, 0)?);
    for panel in table.panels(linesize)? {
        if panel.from > 0 {
            lines.push(String::new());
        }
        let panel = panel.lines(&heads, &labels, half);
        lines.extend(panel.into_iter().map(|line| format!("{indent}{line}")));
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_format_for_text_hides_no_number() {
        let names = |word: &str| (String::new(), word.to_string());
        let m = StataMatrix {
            rows: 1,
            cols: 2,
            values: vec![MatrixCell::Finite(1.5), MatrixCell::Finite(2.5)],
            row_stripes: vec![names("r1")],
            col_stripes: vec![names("c1"), names("c2")],
            notes: Default::default(),
        };
        for options in [
            "format(%9s)",
            "nonames cspec(& %9s & %9s &) rspec(--)",
            "cspec(& %9s & %9s & b &) rspec(-&-)",
        ] {
            let text = matlist_lines(&m, options, 80).unwrap().join("\n");
            assert!(text.contains("1.5") && text.contains("2.5"), "{text}");
        }
    }
}
