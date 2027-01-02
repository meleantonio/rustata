//! What `estimates table` prints and how `equations()` lines the models up, measured black-box in
//! StataNow/SE 19.5.

use super::matrix_text::{Options, aligned, center, choice, left, right, row_pieces};
use crate::commands::ParsedOption;
use crate::commands::inspect::{abbreviated_name, first_columns, fit_cell, screen_width};
use crate::runtime::macros::unquote_stata_literal;
use crate::runtime::source::is_valid_stata_name;
use crate::session::SessionError;

/// The options of `estimates table` with their shortest abbreviations.
const OPTIONS: &str = "b1 b1= se2 se2= t1 t1= p1 p1= stats4= stfmt3= star4 star4= keep1= drop1= \
    title2= varwidth3= modelwidth5= eform5 baselevels4 allbaselevels7 nobaselevels6 noomitted6 \
    omitted4 fvlabel5 nofvlabel7 vsquish7 equations2= newpanel3 style3= varlabel4 emptycells5 \
    noemptycells7 coded3";

/// Reads the options of `estimates table`; `r(198)` for those that exclude each other.
pub(super) fn read_options(given: &[ParsedOption]) -> Result<Options, SessionError> {
    let opts = Options::read(given, OPTIONS)?;
    let pairs = [
        ("allbaselevels", "nobaselevels"),
        ("coded", "b"),
        ("coded", "se"),
        ("coded", "t"),
        ("coded", "p"),
        ("coded", "star"),
        ("coded", "eform"),
        ("coded", "stfmt"),
    ];
    if let Some((a, b)) = pairs
        .iter()
        .find(|(a, b)| opts.is_given(a) && opts.is_given(b))
    {
        let message = format!("options {a} and {b} may not be combined");
        return Err(SessionError::syntax(message));
    }
    if opts.is_bare("star") && opts.arg("star").is_some() {
        let message = "options star and star() may not be combined";
        return Err(SessionError::syntax(message));
    }
    let mut others = ["se", "t", "p"].iter();
    if opts.has("star") && others.any(|name| opts.has(name)) {
        let message = "option star may not be combined with se, t, or p";
        return Err(SessionError::syntax(message));
    }
    Ok(opts)
}

/// The three levels of `star()`, largest first whatever their order.
pub(super) fn star_levels(opts: &Options) -> Result<[f64; 3], SessionError> {
    let Some(raw) = opts.arg("star") else {
        return Ok([0.05, 0.01, 0.001]);
    };
    let invalid = || SessionError::syntax("star() requires three different levels between 0 and 1");
    // Single commas may stand between the levels and after the last one.
    let mut groups = raw.strip_suffix(',').unwrap_or(raw).split(',');
    if groups.any(|group| group.trim().is_empty()) {
        return Err(invalid());
    }
    let words = raw.split([' ', '\t', ',']).filter(|word| !word.is_empty());
    let levels: Result<Vec<f64>, _> = words.map(str::parse).collect();
    let mut levels: [f64; 3] = levels
        .ok()
        .and_then(|levels| levels.try_into().ok())
        .ok_or_else(invalid)?;
    levels.sort_by(|a, b| b.total_cmp(a));
    let is_valid = levels.iter().all(|level| 0.0 < *level && *level < 1.0);
    match is_valid && levels[0] != levels[1] && levels[1] != levels[2] {
        true => Ok(levels),
        false => Err(invalid()),
    }
}

/// The columns of `varwidth()` or `modelwidth()`, at least `min`.
pub(super) fn width_option(
    opts: &Options,
    name: &str,
    min: usize,
) -> Result<Option<usize>, SessionError> {
    let Some(raw) = opts.arg(name) else {
        return Ok(None);
    };
    let width = raw.parse::<i64>().ok().filter(|width| *width <= 255);
    let width = width
        .ok_or_else(|| SessionError::syntax(format!("option {name}() incorrectly specified")))?;
    Ok(Some(usize::try_from(width).unwrap_or(0).max(min)))
}

pub(super) fn style_option(opts: &Options) -> Result<Style, SessionError> {
    let Some(raw) = opts.arg("style") else {
        return Ok(Style::OneLine);
    };
    match choice(raw, "oneline1 columns1 noline1") {
        Ok("columns") => Ok(Style::Columns),
        Ok("noline") => Ok(Style::NoLine),
        Ok(_) => Ok(Style::OneLine),
        Err(_) => {
            let message = format!("{raw} is invalid style() specification");
            Err(SessionError::syntax(message))
        }
    }
}

/// Gives the equations that `equations(matchlist)` names in each model a common name.
///
/// The terms of `matchlist` are separated by commas: `[name=]#[:#...]` has the number of an
/// equation for each model, `.` for none, or one number for all models. The first term that has an
/// equation names it, `#1` for the first term and so on. Nothing may follow the last comma.
pub(super) fn match_equations(
    models: &mut [&mut Vec<(String, String)>],
    matchlist: &str,
) -> Result<(), SessionError> {
    let invalid = |why: String| SessionError::syntax(format!("option equations() invalid\n{why}"));
    let mut names: Vec<Vec<String>> = Vec::new();
    for model in &*models {
        let mut own: Vec<String> = Vec::new();
        for (eq, _) in model.iter() {
            if !own.contains(eq) {
                own.push(eq.clone());
            }
        }
        names.push(own);
    }
    let mut renamed: Vec<Vec<Option<String>>> = names.iter().map(|n| vec![None; n.len()]).collect();
    let mut terms: Vec<&str> = matchlist.split(',').map(str::trim).collect();
    if terms.len() > 1 && terms.last() == Some(&"") {
        terms.pop();
    }
    if terms.iter().all(|term| term.is_empty()) {
        return Err(invalid(
            "nothing found where a term was expected".to_string(),
        ));
    }
    let mut given: Vec<String> = Vec::new();
    for (at, term) in terms.into_iter().enumerate() {
        if term.is_empty() {
            return Err(SessionError::runtime(9, "empty term in equations()"));
        }
        let (name, numbers) = match term.split_once('=') {
            Some((name, numbers)) => {
                let name = unquote_stata_literal(name.trim());
                if !is_valid_stata_name(name) || name.chars().count() > 32 {
                    return Err(SessionError::runtime(7, format!("{name} invalid name")));
                }
                (name.to_string(), numbers)
            }
            None => (format!("#{}", at + 1), term),
        };
        if given.contains(&name) {
            return Err(invalid("duplicate matched equation names".to_string()));
        }
        // An equation without a name is shown as `_`.
        let is_taken = |eq: &String| *eq == name || eq.is_empty() && name == "_";
        if let Some(model) = names.iter().position(|own| own.iter().any(is_taken)) {
            let model = model + 1;
            let why = format!("specified equation name already occurs in model {model}");
            return Err(invalid(why));
        }
        let mut chosen = Vec::new();
        for word in numbers
            .split([':', ' ', '\t'])
            .filter(|word| !word.is_empty())
        {
            let number = match word.starts_with('+') {
                true => None,
                false => word.parse::<usize>().ok().filter(|n| *n > 0),
            };
            if number.is_none() && word != "." {
                let why = "was found, while an integer equation number was expected";
                return Err(invalid(format!("{word} {why}")));
            }
            chosen.push(number);
        }
        if chosen.len() == 1 {
            chosen = vec![chosen[0]; models.len()];
        }
        if chosen.len() != models.len() {
            let count = models.len();
            let why = format!("a term should consist of either 1 or {count} equation numbers");
            return Err(invalid(why));
        }
        for (model, (number, renamed)) in chosen.into_iter().zip(&mut renamed).enumerate() {
            let Some(number) = number else { continue };
            let Some(slot) = renamed.get_mut(number - 1) else {
                let model = model + 1;
                let why = format!("equation number {number} for model {model} out of range");
                return Err(invalid(why));
            };
            slot.get_or_insert_with(|| name.clone());
        }
        given.push(name);
    }
    for ((model, own), renamed) in models.iter_mut().zip(&names).zip(renamed) {
        for (eq, _) in model.iter_mut() {
            let at = own.iter().position(|name| name == eq);
            if let Some(name) = at.and_then(|at| renamed[at].clone()) {
                *eq = name;
            }
        }
    }
    Ok(())
}

/// What separates the levels of an interaction in the name of a [`RowKind::Level`] where they have
/// labels: `#` on one line, and the end of a line where they don't fit.
pub(super) const LEVEL_BREAK: &str = "\n";

/// What the first column of a row holds.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum RowKind {
    /// The name of an equation.
    Equation,
    /// The variables of factor terms, whose levels follow.
    Factor,
    /// A level of a factor.
    Level,
    Term,
    /// The label of a variable, for a term or above the levels of a factor.
    Label,
    /// A free parameter such as `/cut1`.
    Parameter,
    /// A standard error, t statistic or p-value.
    Below,
    Statistic,
    Blank,
}

/// The lines between and around the columns.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Style {
    OneLine,
    Columns,
    NoLine,
}

/// The names of the models in a `coded` table: letters one below the other, in lines that end
/// together.
pub(super) fn vertical_names(models: &[String]) -> Vec<Vec<String>> {
    let depth = models.iter().map(|m| m.chars().count()).max().unwrap_or(0);
    let letter = |model: &String, line: usize| {
        let at = (line + model.chars().count()).checked_sub(depth);
        let letter = at.and_then(|at| model.chars().nth(at));
        letter.map(String::from).unwrap_or_default()
    };
    let line = |line: usize| models.iter().map(|model| letter(model, line)).collect();
    (0..depth).map(line).collect()
}

pub(super) struct TextTable<'a> {
    pub title: Option<&'a str>,
    pub models: Vec<String>,
    pub rows: &'a [(RowKind, Vec<String>)],
    /// The columns of the names and of the numbers, stars included.
    pub name_width: usize,
    pub width: usize,
    pub has_equations: bool,
    pub is_coded: bool,
    pub has_stars: bool,
    pub new_panel: bool,
    pub style: Style,
    pub legend: Option<String>,
}

impl TextTable<'_> {
    /// A line with `name`, already as wide as the column of names and its last blank.
    fn line(&self, name: &str, cells: &[String]) -> String {
        let is_boxed = self.style == Style::Columns;
        let mut line = match self.style {
            Style::OneLine => format!("{name}|"),
            Style::Columns => format!("| {name}|"),
            Style::NoLine => format!("{name} "),
        };
        for cell in cells {
            line += &format!(" {cell}");
            line += match (is_boxed, self.is_coded) {
                (_, true) => "",
                (true, false) => " |",
                (false, false) => "  ",
            };
        }
        if self.is_coded && !cells.is_empty() {
            line += if is_boxed { " |" } else { "  " };
        }
        line
    }

    fn rule(&self, from: usize, to: usize, is_outer: bool) -> String {
        let name = "-".repeat(self.name_width + 1);
        let cells = vec!["-".repeat(self.width); to - from];
        let line = self.line(&name, &cells).replace(' ', "-");
        match (self.style, is_outer) {
            (Style::Columns, true) => {
                let inner = line.len() - 2;
                format!("+{}+", "-".repeat(inner))
            }
            (Style::Columns, false) => {
                let inner = line[1..line.len() - 1].replace('|', "+");
                format!("|{inner}|")
            }
            (_, true) => line.replace('|', "-"),
            (_, false) => line.replace('|', "+"),
        }
    }

    fn header(&self, lines: &mut Vec<String>, name: &str, from: usize, to: usize) {
        let models = &self.models[from..to];
        lines.push(self.rule(from, to, true));
        let names = match self.is_coded {
            true => vertical_names(models),
            false => vec![models.to_vec()],
        };
        for (level, models) in names.iter().enumerate() {
            let cell = |model: &String| center(&abbreviated_name(model, self.width), self.width, 0);
            let cells: Vec<String> = models.iter().map(cell).collect();
            let name = if level + 1 == names.len() { name } else { "" };
            lines.push(self.line(&(right(name, self.name_width) + " "), &cells));
        }
        lines.push(self.rule(from, to, false));
    }

    /// The lines of the names of a row, the last one next to its numbers.
    fn names(&self, kind: RowKind, name: &str) -> Vec<String> {
        let width = self.name_width;
        match kind {
            RowKind::Equation => vec![left(&abbreviated_name(name, width), width + 1)],
            RowKind::Level => {
                let cut = |part: &str| fit_cell(part, width - 1, false).trim_start().to_string();
                let parts: Vec<&str> = name.split(LEVEL_BREAK).collect();
                let whole = parts.join("#");
                if screen_width(&whole) < width || parts.len() == 1 {
                    return vec![right(&cut(&whole), width - 1) + "  "];
                }
                let last = parts.len() - 1;
                let lines = parts.iter().enumerate().map(|(at, part)| {
                    let end = if at == last { "  " } else { " #" };
                    right(&cut(part), width - 1) + end
                });
                lines.collect()
            }
            RowKind::Label => {
                // Long labels lose what is right of 32 columns first.
                let name = first_columns(name, width.max(32));
                vec![right(&abbreviated_name(name, width), width) + " "]
            }
            _ => {
                let pieces = row_pieces(name, width);
                pieces.iter().map(|piece| aligned(piece, width)).collect()
            }
        }
    }

    pub(super) fn lines(&self, linesize: usize) -> Vec<String> {
        let mut lines = vec![String::new()];
        if let Some(title) = self.title {
            lines.push(title.to_string());
            lines.push(String::new());
        }
        let cell = if self.is_coded { 2 } else { self.width + 3 };
        let end = 2 * (usize::from(self.is_coded) + usize::from(self.style == Style::Columns));
        let count = linesize.saturating_sub(self.name_width + 2 + end) / cell;
        let count = count.max(1);
        for from in (0..self.models.len()).step_by(count) {
            let to = (from + count).min(self.models.len());
            if from > 0 {
                lines.extend([String::new(), String::new()]);
            }
            self.header(&mut lines, "Variable", from, to);
            let mut before = None;
            for (kind, row) in self.rows {
                if *kind == RowKind::Statistic && before != Some(RowKind::Statistic) {
                    if self.new_panel {
                        lines.push(self.rule(from, to, true));
                        lines.push(String::new());
                        self.header(&mut lines, "Statistics", from, to);
                    } else {
                        lines.push(self.rule(from, to, false));
                        if self.has_equations {
                            let name = left("Statistics", self.name_width + 1);
                            let blanks = vec![" ".repeat(self.width); to - from];
                            lines.push(self.line(&name, &blanks));
                        }
                    }
                } else if before.is_some()
                    && (*kind == RowKind::Equation
                        || *kind == RowKind::Parameter && before != Some(RowKind::Parameter))
                {
                    lines.push(self.rule(from, to, false));
                }
                if *kind != RowKind::Below {
                    before = Some(*kind);
                }
                let is_short = match self.style {
                    Style::OneLine => {
                        matches!(kind, RowKind::Equation | RowKind::Factor | RowKind::Blank)
                    }
                    Style::NoLine => matches!(kind, RowKind::Factor | RowKind::Blank),
                    Style::Columns => false,
                };
                let cells: Vec<String> = if !is_short {
                    let cells = row[from + 1..=to].iter();
                    // Notes such as `(base)` end where the numbers end, before the stars.
                    let text = |cell: &String| match cell.starts_with('(') && self.has_stars {
                        true => right(&format!("{cell}   "), self.width),
                        false => right(&cell.replace('\u{2000}', " "), self.width),
                    };
                    cells.map(text).collect()
                } else {
                    Vec::new()
                };
                let names = self.names(*kind, &row[0]);
                let (name, above) = names.split_last().expect("a name");
                for piece in above {
                    let blanks = match self.style {
                        Style::Columns => vec![" ".repeat(self.width); to - from],
                        _ => Vec::new(),
                    };
                    lines.push(self.line(piece, &blanks));
                }
                lines.push(self.line(name, &cells));
            }
            let rule = self.rule(from, to, true);
            let width = rule.len();
            lines.push(rule);
            if let Some(legend) = &self.legend {
                lines.push(right(legend, width));
            }
        }
        lines
    }
}
