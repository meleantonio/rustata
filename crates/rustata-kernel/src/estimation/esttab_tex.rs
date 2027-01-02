//! The options of `esttab` and `estout` for all formats, their LaTeX, RTF and HTML tables, and the
//! `r(coefs)` / `r(stats)` matrices that every call returns.
//!
//! The engine models an `estout` table generically (black-box verified against installed
//! `estout 3.34`):
//! - models: a namelist (wildcards allowed), `*`/`_all`, or — when omitted — the `eststo` sets
//!   (`$eststo`) or else the active results;
//! - coefficients: the union of every model's `e(b)` columns (or, without `e(b)`, the columns of
//!   the first `e()` matrix a cell names), merged in order of appearance; base/omitted factor
//!   flags are dropped from the display name;
//! - cells: a grid of statistics (`b`, `se`, `t`, `p`, or any `e()` matrix such as an
//!   `estadd matrix` or `estpost` result) with `fmt()`, `star`, `par`/`par(l r)`;
//! - header rows (`mgroups`, numbers, model titles, cell labels), body with optional gaps,
//!   summary-statistic rows, and footer notes, honoring `booktabs`, `plain`, `title()`,
//!   `prehead()`/`posthead()`/`prefoot()`/`postfoot()`, `label`, `coeflabels()`, `wrap`, and
//!   `compress`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;

use crate::commands::{ParsedOption, parse_options, split_options};
use crate::estimation::estout::{
    CellItem, CellLayout, CellScope, CoefNames, TableCell, check_cell_names,
    is_valid_estout_stata_fmt, parse_cell_rows, parse_stats_star_arg, validate_estout_stat_name,
};
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

// ---------------------------------------------------------------------------------------------
// Option model
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum NumFmt {
    Fixed(usize),
    /// Explicit Stata `%w.df[c]` format (preserves exact width `w` for comma/overflow budgeting).
    StataFixed {
        width: usize,
        decimals: usize,
        comma: bool,
    },
    /// Explicit Stata `%w.de` scientific format.
    StataExp {
        width: usize,
        decimals: usize,
    },
    /// Stata `estout` adaptive `a#` format (`a3` by default in `esttab`).
    Auto(usize),
    #[default]
    General,
    /// Stata `%w.dg[c]` with explicit width & decimals (`%12.2g`, `%9.0gc`).
    Digits {
        width: usize,
        decimals: usize,
        comma: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Cell {
    pub(crate) stat: String,
    label: Option<String>,
    fmts: Vec<NumFmt>,
    pub(crate) star: bool,
    pub(crate) par: Option<(String, String)>,
    /// Optional explicit separator between CI bounds from 3-arg `par(open sep close)`.
    pub(crate) ci_sep: Option<String>,
    pub(crate) scope: CellScope,
    /// The cells that `&` or `onecell` made into this one.
    joined: Vec<Cell>,
}

impl TableCell for Cell {
    fn joined(&self) -> &[Self] {
        &self.joined
    }
    fn scope(&self) -> &CellScope {
        &self.scope
    }
    fn star(&self) -> bool {
        self.star
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StarLevel {
    pub(crate) symbol: String,
    threshold: f64,
    text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StatRow {
    name: String,
    label: Option<String>,
    fmt: Option<NumFmt>,
    /// The cells of `stats(, layout())`; none for a row with one statistic.
    layout_cells: Vec<LayoutCell>,
    pub(crate) default_obs: bool,
    /// True when `stats(..., star[(statlist)])` attaches model-significance stars to this row.
    star: bool,
    /// Set of stat names starred inside multi-column `layout(...)` rows.
    star_names: HashSet<String>,
}

/// A cell of `stats(, layout())`: its text and the statistics for the `@` in it.
#[derive(Debug, Clone, PartialEq, Default)]
struct LayoutCell {
    text: String,
    stats: Vec<(String, Option<NumFmt>)>,
}

impl LayoutCell {
    /// The text with `values` in the places of the first `@` and `rest` in those of the others.
    fn filled(&self, mut values: impl Iterator<Item = String>, rest: &str) -> String {
        let mut parts = self.text.split('@');
        let mut out = parts.next().unwrap_or_default().to_string();
        for part in parts {
            out += &values.next().unwrap_or_else(|| rest.to_string());
            out += part;
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Mgroups {
    labels: Vec<String>,
    pattern: Vec<bool>,
    prefix: String,
    suffix: String,
    pub(crate) span: bool,
    erepeat: Option<String>,
    pub(crate) lhs: Option<String>,
    begin: Vec<String>,
    end: Vec<String>,
    replace: bool,
    none: bool,
}

impl Mgroups {
    /// The groups over models with `spans` blocks each: the first block, the number of blocks and
    /// the text of each group, then the lines of `erepeat()` below them. `place(b, n)` is the
    /// first column and the number of columns of `n` blocks from `b` on; `cut` shortens a label to
    /// the room it has there.
    #[allow(clippy::type_complexity)]
    pub(crate) fn groups(
        &self,
        spans: &[usize],
        place: &dyn Fn(usize, usize) -> (usize, usize),
        cut: &dyn Fn(&str, usize, usize) -> String,
    ) -> Option<(Vec<(usize, usize, String)>, String)> {
        if self.none || self.labels.is_empty() {
            return None;
        }
        let mut groups: Vec<(usize, usize, String)> = Vec::new();
        let mut first = 0usize;
        for (i, &count) in spans.iter().enumerate() {
            match groups.last_mut() {
                Some(last) if !self.pattern.get(i).copied().unwrap_or(false) => last.1 += count,
                _ => groups.push((first, count, String::new())),
            }
            first += count;
        }
        let mut rules = String::new();
        for (group, (first, count, text)) in groups.iter_mut().enumerate() {
            let label = self.labels.get(group).map_or("", String::as_str);
            let (start, columns) = place(*first, *count);
            let span = if self.span { columns } else { 1 }.to_string();
            let affix = |text: &String| text.replace("@span", &span);
            *text = affix(&self.prefix) + &cut(label, *first, *count) + &affix(&self.suffix);
            if let Some(rule) = self.erepeat.as_ref().filter(|_| self.span) {
                let columns = format!("{}-{}", start + 2, start + columns + 1);
                rules.push_str(&rule.replace("@span", &columns));
            }
        }
        Some((groups, rules))
    }

    /// The lines of the row `text`, which has `usual` around it unless `begin()` and `end()`
    /// replace that.
    pub(crate) fn lines(&self, text: &str, usual: [&str; 2], rules: &str) -> Vec<String> {
        let own = [&self.begin, &self.end].map(|own| self.replace && !own.is_empty());
        let begin = if own[0] { "" } else { usual[0] };
        let end = if own[1] { "" } else { usual[1] };
        let mut lines = self.begin.clone();
        let before = lines.pop().unwrap_or_default();
        let mut after = self.end.iter().cloned();
        let last = after.next().unwrap_or_default();
        lines.push(format!("{before}{begin}{text}{end}{rules}{last}"));
        lines.extend(after);
        lines
    }
}

/// What a table is written as. `Fixed` has columns of fixed width, `Tab` one field per column.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Format {
    #[default]
    Fixed,
    Tab,
    Csv,
    Tex,
    Rtf,
    Html,
}

impl Format {
    fn italic(self, text: &str) -> String {
        match self {
            Self::Tex => format!("\\textit{{{text}}}"),
            Self::Rtf => format!("{{\\i {text}}}"),
            Self::Html => format!("<i>{text}</i>"),
            Self::Fixed | Self::Tab | Self::Csv => text.to_string(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Opts {
    replace: bool,
    pub(crate) format: Format,
    /// The option that names the format.
    format_option: Option<&'static str>,
    /// `type`: show the table also when it goes to a file.
    also_type: bool,
    pub(crate) plain: bool,
    booktabs: bool,
    /// `longtable` / `nolongtable`: emit LaTeX `\begin{longtable}...\end{longtable}`.
    longtable: bool,
    pub(crate) fragment: bool,
    /// `None` = disabled; `Some(vec![])` = bare `eform` (all models, auto-drop `_cons` & note);
    /// `Some(pat)` = explicit `eform(1 0 ...)` pattern (no auto-drop `_cons`, no note).
    eform: Option<Vec<bool>>,
    /// `eform` without a pattern, which leaves out `_cons` and has a note.
    pub(crate) bare_eform: bool,
    pub(crate) constant_explicit: bool,
    pub(crate) eqlines: Option<bool>,
    /// `None` = no `page`; `Some(None)` = bare `page`; `Some(Some(raw))` = `page(<raw>)`.
    pub(crate) page: Option<Option<String>>,
    pub(crate) title: Option<String>,
    /// True when variable/value/depvar labels are enabled (disabled by `nolabel` in any order).
    pub(crate) label: bool,
    /// True when `esttab`'s `label` option was specified (sets `varwidth(20)`/`16`, `Constant`,
    /// `Observations`, `Adjusted R-squared`, etc., even when `nolabel` is also specified).
    pub(crate) label_defaults: bool,
    b_fmt: Vec<NumFmt>,
    aux: Option<(String, Vec<NumFmt>)>,
    no_aux: bool,
    stars: Option<Vec<StarLevel>>,
    nostar: bool,
    star_forced: bool,
    raw_stars: bool,
    pub(crate) noconstant: bool,
    pub(crate) keep: CoefNames,
    pub(crate) drop: CoefNames,
    pub(crate) order: CoefNames,
    pub(crate) stats: Option<Vec<StatRow>>,
    noobs: bool,
    pub(crate) numbers: Option<bool>,
    /// Optional custom prefix/suffix delimiters from `numbers("A" "B")` (all but LaTeX).
    numbers_delims: Option<(String, String)>,
    mtitles: Option<Vec<String>>,
    mtitles_from_mlabels: bool,
    mlabels_depvars: bool,
    mlabels_prefix: Option<String>,
    mlabels_suffix: Option<String>,
    pub(crate) mlabels_lhs: Option<String>,
    pub(crate) mlabels_span: bool,
    mlabels_titles: bool,
    mlabels_notitles: bool,
    mlabels_active: bool,
    /// `mlabels(, numbers)`: the number of the model stands in front of its title.
    mlabels_numbers: bool,
    pub(crate) nomtitles: bool,
    depvars: Option<bool>,
    collabels: Option<Option<Vec<String>>>,
    collabels_prefix: Option<String>,
    collabels_suffix: Option<String>,
    coeflabels: Vec<(String, String)>,
    /// `varlabels()` replaces what `esttab` puts there itself: `coeflabels()`, `Constant` and,
    /// without an `end()` of its own, the gap after each coefficient.
    pub(crate) varlabels: Option<Vec<(String, String)>>,
    pub(crate) varlabels_end: bool,
    /// `varlabels(none)`: only the rows of statistics have names.
    no_varlabels: bool,
    blist: Vec<(String, String)>,
    elist: Vec<(String, String)>,
    pub(crate) is_estout: bool,
    cells: Option<Vec<Vec<Cell>>>,
    pub(crate) prehead: Option<Vec<String>>,
    pub(crate) posthead: Option<Vec<String>>,
    pub(crate) prefoot: Option<Vec<String>>,
    pub(crate) postfoot: Option<Vec<String>>,
    pub(crate) compress: bool,
    abbrev: Option<bool>,
    wrap: bool,
    pub(crate) varwidth: Option<usize>,
    /// `modelwidth()`: the widths of the columns, over and over.
    pub(crate) modelwidths: Vec<usize>,
    notes: Option<bool>,
    gaps: Option<bool>,
    pub(crate) mgroups: Option<Mgroups>,
    /// `main(stat [fmt...])`: the statistic (and format) of the first cell row, in place of `b`.
    main: Option<(String, Vec<NumFmt>)>,
    /// True only when the `beta` option (not `cells(beta)`) was specified on `esttab`.
    pub(crate) beta_option: bool,
    main_explicit: bool,
    aux_explicit: bool,
    /// `unstack`: one table column per equation of each model.
    pub(crate) unstack: bool,
    /// `addnotes()`: notes printed after the default notes (also under `nonotes`).
    pub(crate) addnotes: Vec<String>,
    /// `alignment()`: the LaTeX column type of the model columns (default `c`).
    alignment: Option<String>,
    /// `noomitted`: drop rows whose coefficient is omitted (`o.`) in every model.
    pub(crate) noomitted: bool,
    /// `nobaselevels`: drop rows whose coefficient is a factor base level in every model.
    pub(crate) nobaselevels: bool,
    /// `append`: add the table to the end of an existing output file.
    append: bool,
    /// `note()`: replaces the default note naming the statistic in parentheses.
    pub(crate) note: Option<Vec<String>>,
    /// `substitute()`: text substitutions applied to the whole table, replacing the default
    /// LaTeX escaping of `_`.
    substitute: Option<Vec<(String, String)>>,
    /// `indicate()`: groups of coefficients summarized by one Yes/No row each.
    pub(crate) indicate: Vec<IndicateGroup>,
    /// `brackets` / `nobrackets`: wrap auxiliary stat in `[...]` instead of `(...)`.
    brackets: bool,
    /// `wide`: place auxiliary stat next to main stat on the same row.
    wide: bool,
    onecell: bool,
    /// `nolz`: omit leading zero before decimal point (`.123`, `-.123`).
    pub(crate) nolz: bool,
    /// `abs`: the t or z statistics below the coefficients have no sign.
    abs: bool,
    /// `stardetach`: the stars stand in columns of their own.
    pub(crate) stardetach: bool,
    /// `dmarker()` and `msign()`: the texts for the decimal point and the minus sign.
    dmarker: Option<String>,
    msign: Option<String>,
    /// `sfmt(...)`: default numeric formats for scalar stats rows.
    sfmt: Vec<NumFmt>,
    /// Shorthand scalar stat flags (`r2`, `ar2`, `pr2`, `aic`, `bic`) with optional format.
    extra_stats: Vec<(String, Option<NumFmt>)>,
    /// `lines` / `nolines`: whether horizontal rules are emitted in LaTeX tables.
    pub(crate) lines: Option<bool>,
    /// `legend` / `nolegend`: whether the significance star legend is printed.
    pub(crate) legend: Option<bool>,
    /// `width(...)`: LaTeX `tabular*` width specification (e.g. `\hsize`).
    width: Option<String>,
    /// `interaction(...)`: separator string for interaction terms.
    pub(crate) interaction: Option<String>,
    /// `obslast`: place the default observation count row at the bottom of `stats`.
    obslast: bool,
    /// `scalars(...)`: extra scalar rows appended to the default `N` row (unlike `stats()` which
    /// replaces it), supporting `"name label"` quoted pairs.
    scalars_rows: Vec<StatRow>,
    /// `noparentheses` / `parentheses`: explicitly override parentheses around auxiliary statistics.
    noparentheses: bool,
    parentheses_forced: bool,
    /// `eqlabels(none)` / `noeqlabels`: suppress equation headers (both stacked and `unstack`).
    pub(crate) eqlabels_none: bool,
    /// `eqlabels()` has options, which only leave their mark where they are known (`none`).
    eqlabels_options: bool,
    pub(crate) eqlabels: Vec<String>,
    /// `refcat(coef "label" [, label(text) nolabel below])`: reference category label rows.
    pub(crate) refcat: Option<RefCat>,
    /// `delimiter(str)`: custom column delimiter (replaces `&` in LaTeX output).
    pub(crate) delimiter: Option<String>,
    /// `rename(old new ...)`: simultaneous coefficient renaming applied before alignment/keep/drop.
    pub(crate) rename: Vec<(String, String)>,
    /// `level(#)`: confidence interval level (integer `10..=99`, default `95`).
    level: Option<u32>,
    /// `dropped` / `dropped(string)`: replacement label for omitted/base coefficients.
    pub(crate) dropped: Option<String>,
    /// `staraux`: place significance stars on the auxiliary statistic instead of the main cell.
    staraux: bool,
    /// `transform(...)`: coefficient/SE/CI value transformation rules.
    pub(crate) transform: Option<TransformSpec>,
    /// `margin` / `margins`: display marginal effects from `mfx` (`e(Xmfx_*)`) or `dprobit` (`e(dfdx)`).
    pub(crate) margin: bool,
    /// True when `esttab`-specific margin defaults (auto-dropping `_cons` and emitting the
    /// `"Marginal effects"` note) apply; false when `margin()` preceded `margin(u)`.
    pub(crate) margin_esttab_defaults: bool,
    /// `nodiscrete`: suppress discrete dummy suffix and note under `margin`.
    pub(crate) nodiscrete: bool,
    /// `discrete(str)`: custom `(row_suffix, footnote)` pair under `margin`.
    discrete: Option<(String, String)>,
}

impl Opts {
    /// The label that `varlabels()` or `coeflabels()` gives to the coefficient `name` with the
    /// full name `key`: the first one for either of these names. An empty one is none.
    pub(crate) fn given_label(&self, key: &str, name: &str) -> Option<String> {
        if self.no_varlabels {
            return Some(String::new());
        }
        let labels = self.varlabels.as_ref().unwrap_or(&self.coeflabels);
        let own = |given: &str| given == name || given == term_label(key);
        let label = labels.iter().find(|(k, _)| own(k));
        label.map(|(_, l)| l.clone()).filter(|l| !l.is_empty())
    }

    /// The label that a `_cons` alone in its equation has with `eqlabels(none)` (black-box estout
    /// 3.34): the equation, `cut1` for `cut1:_cons`, or the title that `eqlabels()` has at its place
    /// among the headings, but not in a table of one row. A label for `cut1:_cons` in full counts, but
    /// one for `_cons` in front of it comes first.
    pub(crate) fn lone_constant(&self, rows: &[String], key: &str) -> Option<String> {
        let (eq, name) = split_key(key);
        let is_constant = !eq.is_empty() && term_label(name) == "_cons";
        if !self.eqlabels_none || self.no_varlabels || !is_constant || rows.len() == 1 {
            return None;
        }
        if rows.iter().filter(|row| split_key(row).0 == eq).count() > 1 {
            return None;
        }
        let labels = self.varlabels.as_ref().unwrap_or(&self.coeflabels);
        let is_full = |name: &str| name == term_label(key);
        if !labels.iter().any(|(name, _)| is_full(name)) {
            let mut eqs: Vec<&str> = rows.iter().map(|row| split_key(row).0).collect();
            eqs.dedup();
            let place = eqs.iter().position(|own| *own == eq);
            return match place.and_then(|place| self.eqlabels.get(place)) {
                Some(title) if title.is_empty() => Some("_cons".to_string()),
                title => Some(title.map_or(eq, String::as_str).to_string()),
            };
        }
        let first = labels
            .iter()
            .find(|(name, _)| is_full(name) || name == "_cons");
        first.map(|(_, label)| label.clone())
    }

    pub(crate) fn discrete_suffix(&self) -> &str {
        self.discrete
            .as_ref()
            .map_or(" (d)", |(suffix, _)| suffix.as_str())
    }

    /// The names in the texts around a table of `counts` columns, models and equations.
    pub(crate) fn at_names(
        &self,
        counts: [usize; 3],
        starlegend: &str,
        esc: &dyn Fn(&str) -> String,
    ) -> AtNames {
        let note = self.note.iter().flatten().map(|line| esc(line));
        AtNames {
            counts,
            title: esc(self.title.as_deref().unwrap_or_default()),
            note: note.collect::<Vec<_>>().join("\n"),
            discrete: match self.marks_discrete() {
                true => esc(&self.discrete_note()),
                false => String::new(),
            },
            starlegend: starlegend.to_string(),
        }
    }

    /// The table with the replacements of `substitute()`. Without them `esttab` escapes each `_` of
    /// a TeX table, those in `prehead()` and so on too.
    pub(crate) fn substituted(&self, table: String) -> String {
        match &self.substitute {
            Some(pairs) => (pairs.iter())
                .filter(|(from, _)| !from.is_empty())
                .fold(table, |table, (from, to)| table.replace(from.as_str(), to)),
            None if self.format == Format::Tex && !self.is_estout => table.replace('_', "\\_"),
            None => table,
        }
    }

    fn marks_discrete(&self) -> bool {
        self.margin_esttab_defaults && !self.is_estout && !self.nodiscrete
    }

    /// `margin` explains the marks of its discrete changes behind `addnotes()`.
    fn has_discrete_note(&self, by_default: bool) -> bool {
        self.marks_discrete() && self.legend.unwrap_or(by_default)
    }

    fn discrete_note(&self) -> String {
        self.discrete.as_ref().map_or_else(
            || " (d) for discrete change of dummy variable from 0 to 1".to_string(),
            |(_, note)| note.clone(),
        )
    }
}

/// What the names in the texts around a table stand for.
#[derive(Default)]
pub(crate) struct AtNames {
    /// `@span`, `@M` and `@E`.
    counts: [usize; 3],
    title: String,
    note: String,
    discrete: String,
    starlegend: String,
}

impl AtNames {
    /// A line of `note()`, which has only the last two.
    pub(crate) fn own(&self, text: &str) -> String {
        text.replace("@discrete", &self.discrete)
            .replace("@starlegend", &self.starlegend)
    }

    pub(crate) fn all(&self, text: &str) -> String {
        let names = ["@span", "@M", "@E"].into_iter().zip(self.counts);
        let text = names.fold(text.to_string(), |text, (name, n)| {
            text.replace(name, &n.to_string())
        });
        let text = text.replace("@title", &self.title);
        self.own(&text.replace("@note", &self.note))
    }
}

/// The stars and their levels, from the highest level on; nothing without stars in the table.
pub(crate) fn star_legend(
    levels: &[StarLevel],
    any_star: bool,
    text: impl Fn(&StarLevel) -> String,
) -> String {
    let mut levels: Vec<&StarLevel> = levels.iter().filter(|_| any_star).collect();
    levels.sort_by(|a, b| b.threshold.total_cmp(&a.threshold));
    levels.into_iter().map(text).collect::<Vec<_>>().join(", ")
}

impl StarLevel {
    pub(crate) fn plain_text(&self) -> String {
        format!("{} p<{}", self.symbol, self.text)
    }
}

impl StatRow {
    fn new(name: &str, label: Option<String>, fmt: Option<NumFmt>) -> Self {
        StatRow {
            name: name.to_string(),
            label,
            fmt,
            layout_cells: Vec::new(),
            default_obs: false,
            star: false,
            star_names: HashSet::new(),
        }
    }

    pub(crate) fn label(&self) -> &str {
        self.label.as_ref().unwrap_or(&self.name)
    }

    /// Whether the statistic `name` is in it.
    pub(crate) fn shows(&self, name: &str) -> bool {
        let of_layout = self.layout_cells.iter().flat_map(|cell| &cell.stats);
        self.name == name || of_layout.into_iter().any(|(shown, _)| shown == name)
    }

    pub(crate) fn has_star(&self) -> bool {
        self.star || !self.star_names.is_empty()
    }

    /// Whether the column `col` of a model has stars.
    fn has_star_in(&self, col: usize) -> bool {
        match self.layout_cells.get(col) {
            None => self.layout_cells.is_empty() && col == 0 && self.star,
            Some(cell) => (cell.stats.iter()).any(|(name, _)| self.star_names.contains(name)),
        }
    }

    /// The text in the column `col` of a model and whether it has stars. `text` gives that of a
    /// statistic; a cell without any is blank.
    pub(crate) fn cell(
        &self,
        col: usize,
        text: impl Fn(&str, Option<NumFmt>) -> String,
    ) -> (String, bool) {
        let shown = match self.layout_cells.get(col) {
            None if self.layout_cells.is_empty() && col == 0 => text(&self.name, self.fmt),
            None => String::new(),
            Some(cell) => {
                let values = cell.stats.iter().map(|(name, fmt)| text(name, *fmt));
                let mut values = values.filter(|value| !value.is_empty()).peekable();
                match values.peek() {
                    Some(_) => cell.filled(values, "@"),
                    None => String::new(),
                }
            }
        };
        let has_star = !shown.is_empty() && self.has_star_in(col);
        (shown, has_star)
    }
}

/// Whether a statistic below the coefficients has stars in the column `col` of a model.
pub(crate) fn has_stat_star(stats: &[StatRow], col: usize) -> bool {
    stats.iter().any(|s| s.has_star_in(col))
}

impl Cell {
    /// The format of the statistic for the coefficient in row `at`: the last one goes on.
    pub(crate) fn fmt_at(&self, at: usize) -> NumFmt {
        let fmt = self.fmts.get(at).or(self.fmts.last());
        fmt.copied().unwrap_or_default()
    }
}

/// What the options mean, for the tables of every format.
impl Opts {
    pub(crate) fn ci_level(&self) -> u32 {
        self.level.unwrap_or(95)
    }

    pub(crate) fn model_eform(&self, model: usize) -> bool {
        let pattern = self.eform.as_deref().unwrap_or_default();
        self.bare_eform && pattern.is_empty() || pattern.get(model).copied().unwrap_or(false)
    }

    /// The table has the cells of `cells()` or, in `estout`, its default ones.
    fn explicit_cells(&self) -> bool {
        self.cells.is_some() || self.is_estout
    }

    /// Tables with columns of fixed width cut long texts, the others only on request.
    pub(crate) fn abbreviates(&self) -> bool {
        self.abbrev.unwrap_or(self.format == Format::Fixed)
    }

    pub(crate) fn has_gaps(&self, cells: &[Vec<Cell>]) -> bool {
        let by_default = !self.plain && !self.explicit_cells() && cells.len() > 1;
        self.gaps.unwrap_or(by_default)
    }

    pub(crate) fn label_width(&self) -> usize {
        let by_default = match (self.label_defaults || self.label, self.compress) {
            (true, true) => 16,
            (true, false) => 20,
            (false, true) => 10,
            (false, false) => 12,
        };
        self.varwidth.unwrap_or(by_default)
    }

    /// The widths of the numbers, over and over from the first column of the table on.
    pub(crate) fn num_widths(&self) -> Vec<usize> {
        let (one, interval) = if self.compress { (9, 16) } else { (12, 22) };
        let is_ci = self.aux.as_ref().is_some_and(|(stat, _)| stat == "ci");
        match &self.modelwidths {
            own if !own.is_empty() => own.clone(),
            _ if self.explicit_cells() || self.aux_explicit || !is_ci => vec![one],
            _ if self.wide => vec![one, interval],
            _ => vec![interval],
        }
    }

    /// The first width in `modelwidth()`, the only one for a matrix.
    pub(crate) fn modelwidth(&self) -> Option<usize> {
        self.modelwidths.first().copied()
    }

    /// A number with the texts of `dmarker()` and `msign()` in it.
    pub(crate) fn marked(&self, number: String) -> String {
        let number = match &self.dmarker {
            Some(mark) => number.replacen('.', mark, 1),
            None => number,
        };
        match (&self.msign, number.strip_prefix('-')) {
            (Some(sign), Some(rest)) => format!("{sign}{rest}"),
            _ => number,
        }
    }

    /// `alignment()`, or the TeX types of the columns of a model with these cells.
    fn column_types(&self, cells: &[Vec<Cell>]) -> String {
        let of_column = |c: usize| {
            let mut leaves = cells.iter().filter_map(|row| row.get(c));
            let is_detached = self.stardetach && !self.explicit_cells();
            match is_detached && leaves.any(|cell| cell.star) {
                true => "r@{}l",
                false => "c",
            }
        };
        let own = || (0..grid_cols(cells)).map(of_column).collect();
        self.alignment.clone().unwrap_or_else(own)
    }

    pub(crate) fn star_levels(&self) -> Vec<StarLevel> {
        self.stars.clone().unwrap_or_else(default_stars)
    }

    /// The cells of `cells()` or those that the other options stand for.
    pub(crate) fn table_cells(&self) -> Vec<Vec<Cell>> {
        if let Some(cells) = &self.cells {
            return cells.clone();
        }
        let b_fmts = match self.b_fmt.is_empty() {
            true => vec![self.default_fmt()],
            false => self.b_fmt.clone(),
        };
        let has_stars = !self.nostar && !self.is_estout;
        let (stat, own_fmts) = self.main.clone().unwrap_or(("b".to_string(), Vec::new()));
        let fmts = match own_fmts.is_empty() {
            true if self.beta_option && !self.plain => vec![NumFmt::Fixed(3)],
            true => b_fmts.clone(),
            false => own_fmts,
        };
        let mut row = vec![Cell {
            stat,
            fmts,
            star: has_stars && !self.staraux && (!self.plain || self.star_forced),
            ..Cell::default()
        }];
        if self.is_estout || (self.no_aux && self.aux.is_none()) {
            return vec![row];
        }
        let (stat, own_fmts) = self.aux.clone().unwrap_or(("t".to_string(), Vec::new()));
        let fmts = match stat.as_str() {
            _ if !own_fmts.is_empty() => own_fmts,
            "t" | "z" if !self.plain && !self.aux_explicit => vec![NumFmt::Fixed(2)],
            "p" if !self.plain && !self.aux_explicit => vec![NumFmt::Fixed(3)],
            _ => b_fmts,
        };
        let (open, close) = match self.brackets || stat == "ci" {
            true => ("[", "]"),
            false => ("(", ")"),
        };
        let has_par = self.brackets || self.has_parentheses();
        let mut aux = Cell {
            stat,
            fmts,
            star: has_stars && self.staraux,
            par: has_par.then(|| (open.to_string(), close.to_string())),
            ..Cell::default()
        };
        aux.scope.abs = self.shows_absolute();
        if self.wide {
            row.push(aux);
            vec![row]
        } else {
            vec![row, vec![aux]]
        }
    }

    /// Whether `abs` takes the sign off the statistic below the coefficients.
    fn shows_absolute(&self) -> bool {
        let stat = self.aux.as_ref().map_or("t", |(stat, _)| stat);
        self.abs && matches!(stat, "t" | "z")
    }

    fn has_parentheses(&self) -> bool {
        !self.noparentheses && (!self.plain || self.parentheses_forced)
    }

    /// The format of coefficients without `b()`.
    fn default_fmt(&self) -> NumFmt {
        match self.plain || self.is_estout {
            true => NumFmt::General,
            false => NumFmt::Auto(3),
        }
    }

    /// `cells` as printed: under `onecell` the statistics of a column are one cell.
    pub(crate) fn printed_cells(&self, cells: &[Vec<Cell>]) -> Vec<Vec<Cell>> {
        let is_one = cells.iter().flatten().count() < 2;
        if !self.onecell || self.explicit_cells() || is_one {
            return cells.to_vec();
        }
        // Without `cells()` there is one column, or one row under `wide`.
        vec![vec![Cell {
            joined: cells.iter().flatten().cloned().collect(),
            ..Cell::default()
        }]]
    }

    /// The rows of statistics below the coefficients, each with its format.
    pub(crate) fn stat_rows(&self, cells: &[Vec<Cell>]) -> Vec<StatRow> {
        if let Some(own) = &self.stats {
            let mut leaves = cells.iter().flatten().flat_map(TableCell::leaves);
            let first = leaves.find(|cell| !cell.scope.blank);
            let fmt = first.map_or(NumFmt::General, |cell| cell.fmt_at(0));
            let mut rows = own.clone();
            for row in &mut rows {
                row.fmt.get_or_insert(fmt);
                for (_, own) in row.layout_cells.iter_mut().flat_map(|cell| &mut cell.stats) {
                    own.get_or_insert(fmt);
                }
            }
            return rows;
        }
        let with_label = self.label_defaults;
        let mut rows = Vec::new();
        if !self.noobs && !self.is_estout {
            let label = match self.format {
                _ if with_label => "Observations".to_string(),
                Format::Tex => "\\(N\\)".to_string(),
                format => format.italic("N"),
            };
            let fmt = NumFmt::Digits {
                width: 18,
                decimals: 0,
                comma: false,
            };
            rows.push(StatRow {
                default_obs: true,
                ..StatRow::new("N", Some(label), Some(fmt))
            });
        }
        let b_fmt = self.b_fmt.first().copied().unwrap_or(self.default_fmt());
        let r2 = match self.format {
            Format::Tex => "\\(R^{2}\\)",
            Format::Rtf => "{\\i R}{\\super 2}",
            Format::Html => "<i>R</i><sup>2</sup>",
            _ if with_label => "R-squared",
            _ => "R-sq",
        };
        // They have an order of their own, before those of `scalars()`.
        for name in ["r2", "r2_a", "r2_p", "aic", "bic"] {
            let Some((_, own)) = self.extra_stats.iter().find(|(given, _)| given == name) else {
                continue;
            };
            let (label, fmt) = match (name, with_label) {
                ("r2", _) => (r2.to_string(), None),
                ("r2_a", true) => (format!("Adjusted {r2}"), None),
                ("r2_a", false) => (format!("adj. {r2}"), None),
                ("r2_p", true) => (format!("Pseudo {r2}"), None),
                ("r2_p", false) => (format!("pseudo {r2}"), None),
                _ => (self.format.italic(&name.to_uppercase()), Some(b_fmt)),
            };
            let fmt = fmt.unwrap_or(if self.plain { b_fmt } else { NumFmt::Fixed(3) });
            rows.push(StatRow::new(name, Some(label), own.or(Some(fmt))));
        }
        for (at, row) in self.scalars_rows.iter().enumerate() {
            // A repeated one still uses up its format.
            if rows.iter().any(|own| own.name == row.name) {
                continue;
            }
            let fmt = self.sfmt.get(at).or(self.sfmt.last()).copied();
            rows.push(StatRow {
                fmt: fmt.or(Some(b_fmt)),
                ..row.clone()
            });
        }
        if self.obslast {
            rows.sort_by_key(|row| row.default_obs);
        }
        rows
    }

    /// Whether the titles are the names of the models rather than their dependent variables.
    fn titled_by_name(&self) -> bool {
        let by_default = !self.plain && !self.is_estout;
        !self.depvars.unwrap_or(by_default)
    }

    /// The title of a model, whose title in `estimates store` is `stored`.
    pub(crate) fn model_title(
        &self,
        model: usize,
        name: &str,
        stored: Option<&str>,
        depvar: impl Fn() -> String,
    ) -> String {
        let (by_depvar, by_title) = match &self.mtitles {
            Some(_) => {
                let by_title = !self.mtitles_from_mlabels || self.mlabels_titles || self.label;
                (self.mlabels_depvars, by_title)
            }
            None => (
                !self.titled_by_name() && !self.mlabels_titles,
                self.mlabels_titles || self.label,
            ),
        };
        let own = self.mtitles.as_ref().and_then(|titles| titles.get(model));
        let title = match own {
            Some(own) => own.clone(),
            None if by_depvar => depvar(),
            None => {
                let stored = stored.filter(|t| by_title && !self.mlabels_notitles && !t.is_empty());
                stored.unwrap_or(name).to_string()
            }
        };
        match self.mlabels_numbers {
            true => format!("({}) {title}", model + 1),
            false => title,
        }
    }

    /// `title` between the `prefix()` and `suffix()` of `mlabels()`, above `columns` columns.
    pub(crate) fn with_affixes(&self, title: &str, columns: usize) -> String {
        let span = if self.mlabels_span { columns } else { 1 }.to_string();
        let affix = |text: &Option<String>| {
            let text = text.as_deref().unwrap_or("");
            text.replace("@span", &span)
        };
        affix(&self.mlabels_prefix) + title + &affix(&self.mlabels_suffix)
    }

    /// The label of each column of `grid`, if the table has a row for them.
    pub(crate) fn column_labels(&self, grid: &[Vec<Cell>]) -> Option<Vec<String>> {
        let (prefix, suffix) = (&self.collabels_prefix, &self.collabels_suffix);
        let columns = 0..grid_cols(grid);
        let labels: Vec<String> = match &self.collabels {
            Some(own) => {
                let own = own.as_ref()?;
                columns
                    .map(|c| own.get(c).cloned().unwrap_or_default())
                    .collect()
            }
            // `cells(none)` has no cell statistics to label (black-box TableA7 of W3-2).
            None if !grid.is_empty()
                && (self.explicit_cells()
                    || self.plain
                    || prefix.is_some()
                    || suffix.is_some()) =>
            {
                let label = |cell: &Cell| match (&cell.label, cell.stat.as_str()) {
                    (Some(label), _) => label.clone(),
                    (None, "ci") => format!("ci{}", self.ci_level()),
                    (None, "ci_l") => format!("min{}", self.ci_level()),
                    (None, "ci_u") => format!("max{}", self.ci_level()),
                    (None, stat) => stat.to_string(),
                };
                let column = |c: usize| {
                    let cells = grid.iter().filter_map(move |row| row.get(c));
                    let leaves = cells.flat_map(TableCell::leaves);
                    leaves.filter(|cell| !cell.scope.blank).map(label)
                };
                columns
                    .map(|c| column(c).collect::<Vec<_>>().join("/"))
                    .collect()
            }
            None => return None,
        };
        let mut labels = self.with_label_affixes(labels);
        // For the columns that `stardetach` adds.
        labels.push(String::new());
        Some(labels)
    }

    /// Put the title above and the note below the table as they are, unless there is any other
    /// text around the table.
    pub(crate) fn bare_title_and_note(&mut self) {
        let texts = [&self.prehead, &self.posthead, &self.prefoot, &self.postfoot];
        if texts.iter().all(|t| t.is_none()) {
            let title = self.title.clone().filter(|title| !title.is_empty());
            self.prehead = title.map(|title| vec![title]);
            let empty = |note: &Vec<String>| note.iter().all(String::is_empty);
            self.postfoot = self.note.clone().filter(|note| !empty(note));
        }
    }

    /// The number of a model as `numbers()` prints it.
    pub(crate) fn number_text(&self, number: usize) -> String {
        match &self.numbers_delims {
            Some((left, right)) => format!("{left}{number}{right}"),
            None => format!("({number})"),
        }
    }

    /// The label of each column of a matrix, unless they are left out.
    pub(crate) fn matrix_labels(&self, mat: &StataMatrix) -> Option<Vec<String>> {
        let label = |c: usize| match (&self.collabels, mat.col_stripes.get(c)) {
            (Some(own), _) => Some(own.as_ref()?.get(c).cloned().unwrap_or_default()),
            (None, Some((eq, name))) => Some(coef_key(eq, name)),
            (None, None) => Some(format!("c{}", c + 1)),
        };
        let labels = (0..mat.cols).map(label).collect::<Option<_>>()?;
        Some(self.with_label_affixes(labels))
    }

    /// `labels` between the `prefix()` and `suffix()` of `collabels()`.
    fn with_label_affixes(&self, labels: Vec<String>) -> Vec<String> {
        let side = |text: &Option<String>| text.clone().unwrap_or_default();
        let prefix = side(&self.collabels_prefix);
        let suffix = side(&self.collabels_suffix);
        let affix = |label: String| format!("{prefix}{label}{suffix}");
        labels.into_iter().map(affix).collect()
    }

    /// The note below a table of `esttab`: what was done to the coefficients, the statistic of
    /// `main()`, and the one beside or below them. Stata puts nothing between the first two.
    fn main_note(&self) -> Option<String> {
        let mut parts = Vec::new();
        let margin = ["", "Marginal effects"][usize::from(self.margin_esttab_defaults)];
        let eform = ["", "Exponentiated coefficients"][usize::from(self.bare_eform)];
        if !margin.is_empty() || !eform.is_empty() {
            parts.push(format!("{margin}{eform}"));
        }
        if !self.explicit_cells() {
            if self.beta_option {
                parts.push("Standardized beta coefficients".to_string());
            }
            if let Some((stat, _)) = self.main.as_ref().filter(|_| self.main_explicit) {
                parts.push(format!("{stat} coefficients"));
            }
            parts.extend(self.aux_note());
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }

    fn aux_note(&self) -> Option<String> {
        let stat = match &self.aux {
            Some((stat, _)) => stat.as_str(),
            None if self.no_aux => return None,
            None => "t",
        };
        let place = match (self.has_parentheses(), self.brackets || stat == "ci") {
            (true, true) => "brackets",
            (true, false) => "parentheses",
            (false, _) if self.wide => "second column",
            (false, _) => "second row",
        };
        let percent = match self.format {
            Format::Tex => "\\%",
            _ => "%",
        };
        let statistic = match stat {
            _ if self.aux_explicit => stat.to_string(),
            "se" => "Standard errors".to_string(),
            "p" => format!("{}-values", self.format.italic("p")),
            "ci" => format!("{}{percent} confidence intervals", self.ci_level()),
            stat => {
                let absolute = ["", "Absolute "][usize::from(self.shows_absolute())];
                format!("{absolute}{} statistics", self.format.italic(stat))
            }
        };
        Some(format!("{statistic} in {place}"))
    }

    /// The lines below a table of `esttab`.
    pub(crate) fn notes(
        &self,
        names: &AtNames,
        any_star: bool,
        any_table_star: bool,
        esc: &dyn Fn(&str) -> String,
    ) -> Vec<String> {
        let has_main = self.notes.unwrap_or(!self.plain) && !self.is_estout;
        let by_default = has_main && !self.explicit_cells();
        let mut notes = Vec::new();
        // `note()` prints even under `plain` or `nonotes`, and so do `addnotes()`.
        if let Some(note) = &self.note {
            notes.extend(note.iter().map(|line| names.own(&esc(line))));
        } else if has_main {
            notes.extend(self.main_note());
        }
        notes.extend(self.addnotes.iter().map(|line| names.all(&esc(line))));
        if self.has_discrete_note(by_default) {
            notes.push(esc(&self.discrete_note()));
        }
        let has_legend = self.explicit_cells() || !self.nostar && (!self.plain || self.star_forced);
        let is_starred = any_star || (self.staraux && !self.nostar);
        if has_legend && self.legend.unwrap_or(by_default && is_starred) {
            // The legend of a table without stars is an empty line.
            let is_empty = match self.explicit_cells() {
                true => self.legend == Some(true),
                false => self.staraux && !self.nostar,
            };
            if any_table_star || is_empty {
                notes.push(names.starlegend.clone());
            }
        }
        notes
    }
}
/// Parse `esttab`/`estout`'s `discrete(...)` option into `(row_suffix, footnote)`.
/// Black-box Stata 19.5: the first quoted/unquoted token is appended to discrete dummy labels;
/// any remaining text is appended verbatim to the footnote line.
fn parse_discrete_opt(raw: &str) -> (String, String) {
    let s = raw.trim();
    if s.is_empty() {
        return (
            " (d)".to_string(),
            " (d) for discrete change of dummy variable from 0 to 1".to_string(),
        );
    }
    let (suffix, rest) = if let Some(body) = s.strip_prefix("`\"") {
        let mut depth = 1usize;
        let mut i = 0usize;
        let bytes = body.as_bytes();
        while i < bytes.len() && depth > 0 {
            if bytes[i..].starts_with(b"`\"") {
                depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"\"'") {
                depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
        }
        let end = if depth == 0 { i - 2 } else { i };
        (body[..end].to_string(), &body[i..])
    } else if let Some(body) = s.strip_prefix('"') {
        if let Some(end) = body.find('"') {
            (body[..end].to_string(), &body[end + 1..])
        } else {
            (body.to_string(), "")
        }
    } else {
        match s.find(char::is_whitespace) {
            Some(pos) => (s[..pos].to_string(), &s[pos..]),
            None => (s.to_string(), ""),
        }
    };
    let note = if rest.is_empty() {
        suffix.clone()
    } else {
        format!("{suffix}{rest}")
    };
    (suffix, note)
}

/// Project marginal-effect matrices (`e(Xmfx_*)` from `mfx` or `e(dfdx)`/`e(se_dfdx)` from
/// `dprobit`) onto `e(b)` and diagonal `e(V)` for `esttab`/`estout, margin`, returning the set
/// of discrete dummy term labels (`e(Xmfx_dummy)` / `e(dummy)` == 1). Models without stored
/// marginal effects keep their original `e(b)`/`e(V)` unchanged.
pub(crate) fn apply_margin_to_store(store: &mut ReturnStore) -> HashSet<String> {
    let mut discrete_terms = HashSet::new();
    let orig_b = store.get_matrix("b").cloned();
    let is_mfx = store.get_macro("Xmfx_cmd") == Some("mfx");
    let is_dprobit = !is_mfx && store.get_macro("cmd") == Some("dprobit");
    if !is_mfx && !is_dprobit {
        return discrete_terms;
    }
    let (fx_mat, se_mat) = if is_mfx {
        let mfx_type = store.get_macro("Xmfx_type").unwrap_or("dydx").to_string();
        let fx = store.get_matrix(&format!("Xmfx_{mfx_type}")).cloned();
        let se = store.get_matrix(&format!("Xmfx_se_{mfx_type}")).cloned();
        (fx, se)
    } else {
        (
            store.get_matrix("dfdx").cloned(),
            store.get_matrix("se_dfdx").cloned(),
        )
    };
    let Some(fx) = fx_mat else {
        return discrete_terms;
    };
    let k_fx = fx.cols;
    // Collect discrete dummy flags.
    if is_mfx {
        if let Some(dm) = store.get_matrix("Xmfx_dummy") {
            for (j, (_, col)) in fx.col_stripes.iter().enumerate() {
                if let Some(MatrixCell::Finite(v)) = dm.values.get(j)
                    && (*v - 1.0).abs() < 1e-9
                {
                    discrete_terms.insert(term_label(&strip_flags(col)).to_string());
                }
            }
        } else if let Some(raw) = store.get_macro("Xmfx_dummy") {
            for (tok, (_, col)) in raw.split_whitespace().zip(fx.col_stripes.iter()) {
                if tok == "1" {
                    discrete_terms.insert(term_label(&strip_flags(col)).to_string());
                }
            }
        }
    } else if let Some(dm) = store.get_matrix("dummy") {
        for (j, (_, col)) in fx.col_stripes.iter().enumerate() {
            if let Some(MatrixCell::Finite(v)) = dm.values.get(j)
                && (*v - 1.0).abs() < 1e-9
            {
                discrete_terms.insert(term_label(&strip_flags(col)).to_string());
            }
        }
    } else if let Some(raw) = store.get_macro("dummy") {
        for (tok, (_, col)) in raw.split_whitespace().zip(fx.col_stripes.iter()) {
            if tok == "1" {
                discrete_terms.insert(term_label(&strip_flags(col)).to_string());
            }
        }
    }
    // Preserve equation stripe from original `e(b)` when `mfx` left equation names empty.
    let mut col_stripes: Vec<(String, String)> = Vec::with_capacity(k_fx + 1);
    let mut b_vals: Vec<MatrixCell> = Vec::with_capacity(k_fx + 1);
    let mut se_vals: Vec<Option<f64>> = Vec::with_capacity(k_fx + 1);
    for j in 0..k_fx {
        let (mut eq, col) = fx
            .col_stripes
            .get(j)
            .cloned()
            .unwrap_or_else(|| (String::new(), format!("c{}", j + 1)));
        if is_mfx
            && eq.is_empty()
            && let Some(ob) = &orig_b
            && let Some((oeq, _)) = ob
                .col_stripes
                .iter()
                .find(|(_, oc)| term_label(&strip_flags(oc)) == term_label(&strip_flags(&col)))
        {
            eq = oeq.clone();
        }
        col_stripes.push((eq, col));
        b_vals.push(
            fx.values
                .get(j)
                .copied()
                .unwrap_or(MatrixCell::Missing(StataMissing::Z)),
        );
        let se = se_mat
            .as_ref()
            .and_then(|sm| sm.values.get(j))
            .and_then(|c| match c {
                MatrixCell::Finite(v) if v.is_finite() => Some(*v),
                _ => None,
            });
        se_vals.push(se);
    }
    // Retain trailing `_cons` as blank missing (`.z`) so `estout, margin` and
    // `esttab, margin constant` show a blank `_cons` row (while default `esttab, margin` drops it).
    if let Some(ob) = &orig_b {
        for (oeq, ocol) in &ob.col_stripes {
            if term_label(&strip_flags(ocol)) == "_cons"
                && !col_stripes
                    .iter()
                    .any(|(_, c)| term_label(&strip_flags(c)) == "_cons")
            {
                col_stripes.push((
                    if is_mfx { oeq.clone() } else { String::new() },
                    "_cons".to_string(),
                ));
                b_vals.push(MatrixCell::Missing(StataMissing::Z));
                se_vals.push(None);
            }
        }
    }
    let k = col_stripes.len();
    let new_b = StataMatrix::new(
        1,
        k,
        vec![(String::new(), "y1".to_string())],
        col_stripes.clone(),
        b_vals,
    );
    let mut v_vals = vec![MatrixCell::Finite(0.0); k * k];
    for (j, se) in se_vals.into_iter().enumerate() {
        v_vals[j * k + j] = match se {
            Some(s) => MatrixCell::Finite(s * s),
            None => MatrixCell::Missing(StataMissing::Z),
        };
    }
    let new_v = StataMatrix::new(k, k, col_stripes.clone(), col_stripes, v_vals);
    store.set_matrix("b", new_b);
    store.set_matrix("V", new_v);
    discrete_terms
}

/// One `(eq_pattern, f(@), f'(@))` rule from `esttab`/`estout`'s `transform()` option.
#[derive(Debug, Clone)]
pub(crate) struct TransformRule {
    eq_pattern: Option<String>,
    f_expr: String,
    /// Optional derivative expression (`None` for 1-expression global `transform(f)` -> `se` untouched).
    df_expr: Option<String>,
}

/// Parsed `transform(spec [, pattern(...)])` option.
#[derive(Debug, Clone)]
pub(crate) struct TransformSpec {
    rules: Vec<TransformRule>,
    pattern: Vec<bool>,
}

impl TransformSpec {
    pub(crate) fn match_rule(&self, model_idx: usize, eq_name: &str) -> Option<&TransformRule> {
        if !self.pattern.is_empty() && !self.pattern.get(model_idx).copied().unwrap_or(false) {
            return None;
        }
        self.rules.iter().find(|r| match &r.eq_pattern {
            None => true,
            Some(pat) => crate::commands::wildcard_match(pat, eq_name),
        })
    }
}

/// Pre-evaluated transformed cell values for one coefficient under `transform()`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TransformedCell {
    pub(crate) b: Option<f64>,
    pub(crate) se: Option<f64>,
    pub(crate) ci: Option<(Option<f64>, Option<f64>)>,
}

/// Parse `transform(spec [, pattern(...)])` for `esttab` / `estout`.
/// Completely empty `transform()` is accepted as a no-op (`Ok(None)`), while `transform(, ...)`
/// returns `r(100)`.
fn parse_transform_opt(raw: &str) -> Result<Option<TransformSpec>, SessionError> {
    let (main, sub) = split_options(raw);
    let has_comma = raw.contains(',');
    let mut pattern: Vec<bool> = Vec::new();
    for opt in parse_options(sub)? {
        let l = opt.name.to_ascii_lowercase();
        if opt_is(&l, "pattern", 3) {
            let arg = opt.arg.as_deref().ok_or_else(|| {
                SessionError::runtime(198, "transform() pattern() requires an argument")
            })?;
            for tok in arg.split_whitespace() {
                let v: i64 = tok.parse().map_err(|_| {
                    SessionError::syntax(format!("transform() pattern({arg}) invalid"))
                })?;
                pattern.push(v != 0);
            }
        } else {
            return Err(SessionError::runtime(
                198,
                format!("transform() suboption {} not allowed", opt.name),
            ));
        }
    }
    let toks = head_words(main)?;
    if toks.is_empty() {
        if has_comma {
            return Err(SessionError::runtime(
                100,
                "transform() expression required",
            ));
        }
        return Ok(None);
    }
    // Distinguish equation-scoped (`pat: f df ...`) vs global (`f [df]`).
    let has_eq_colon = toks.iter().any(|t| t.contains(':'));
    let mut rules = Vec::new();
    if has_eq_colon {
        let mut idx = 0usize;
        while idx < toks.len() {
            let tok = &toks[idx];
            let Some((eq_pat, inline_f)) = tok.split_once(':') else {
                return Err(SessionError::runtime(
                    111,
                    format!("transform(): expected equation pattern before `{tok}`"),
                ));
            };
            // Black-box Stata 19.5: `ln*:exp(@) exp(@)` without whitespace after `:` returns r(111).
            if !inline_f.is_empty() {
                return Err(SessionError::runtime(
                    111,
                    format!("transform(): invalid equation specification `{tok}`"),
                ));
            }
            let eq_pat = eq_pat.trim().to_string();
            let f = toks.get(idx + 1).ok_or_else(|| {
                SessionError::runtime(111, "transform(): missing transform expression")
            })?;
            let df = toks.get(idx + 2).ok_or_else(|| {
                SessionError::runtime(111, "transform(): missing derivative expression")
            })?;
            if f.ends_with(':') || df.ends_with(':') {
                return Err(SessionError::runtime(
                    111,
                    "transform(): missing transform or derivative expression",
                ));
            }
            idx += 3;
            rules.push(TransformRule {
                eq_pattern: Some(eq_pat),
                f_expr: f.clone(),
                df_expr: Some(df.clone()),
            });
        }
    } else {
        match toks.len() {
            1 => rules.push(TransformRule {
                eq_pattern: None,
                f_expr: toks[0].clone(),
                df_expr: None,
            }),
            2 => rules.push(TransformRule {
                eq_pattern: None,
                f_expr: toks[0].clone(),
                df_expr: Some(toks[1].clone()),
            }),
            _ => {
                return Err(SessionError::runtime(
                    111,
                    "transform() requires expression and derivative pair",
                ));
            }
        }
    }
    // Validate expression syntax upfront.
    for rule in &rules {
        for expr in std::iter::once(&rule.f_expr).chain(rule.df_expr.as_ref()) {
            let probe = expr.replace('@', "(1.0)");
            crate::runtime::expr::parse_expr(&probe).map_err(|_| {
                SessionError::runtime(198, format!("invalid transform() expression `{expr}`"))
            })?;
        }
    }
    Ok(Some(TransformSpec { rules, pattern }))
}

fn check_transform_expr_scalar_only(
    expr: &crate::runtime::expr::Expr,
    session: &StataSession,
) -> Result<(), SessionError> {
    use crate::runtime::expr::Expr;
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) => Ok(()),
        Expr::Ident(name) => {
            // Black-box Stata 19.5: `transform()` runs in a scalar context where dataset variables
            // are not in scope (`r(111)`).
            if session.dataset().variable(name).is_some()
                && session.scalar(name).is_none()
                && !matches!(name.as_str(), "_pi" | "_N" | "_n" | "_rc")
            {
                return Err(SessionError::runtime(111, format!("{name} not found")));
            }
            Ok(())
        }
        Expr::TsVar { var, .. } => Err(SessionError::runtime(111, format!("{var} not found"))),
        Expr::Subscript { name, .. } => {
            Err(SessionError::runtime(111, format!("{name} not found")))
        }
        Expr::Unary { expr, .. } => check_transform_expr_scalar_only(expr, session),
        Expr::Binary { left, right, .. } => {
            check_transform_expr_scalar_only(left, session)?;
            check_transform_expr_scalar_only(right, session)
        }
        Expr::Call { args, .. } => {
            for a in args {
                check_transform_expr_scalar_only(a, session)?;
            }
            Ok(())
        }
    }
}

/// Validate expressions in [`TransformSpec`] against the active session: rejects dataset
/// variables (`r(111)`) and unknown functions (`r(133)`) upfront instead of silently emitting `.`.
/// Derivative expressions (`df_expr`) are validated only when `se` is rendered (matching Stata 19.5).
pub(crate) fn validate_transform_spec(
    spec: &TransformSpec,
    session: &StataSession,
    need_se: bool,
) -> Result<(), SessionError> {
    for rule in &spec.rules {
        let df_iter = if need_se { rule.df_expr.as_ref() } else { None };
        for expr_tpl in std::iter::once(&rule.f_expr).chain(df_iter) {
            let probe = expr_tpl.replace('@', "(1.0)");
            let ast = crate::runtime::expr::parse_expr(&probe).map_err(|_| {
                SessionError::runtime(198, format!("invalid transform() expression `{expr_tpl}`"))
            })?;
            check_transform_expr_scalar_only(&ast, session)?;
            crate::runtime::expr::eval_expr(&ast, session, None).map_err(|e| {
                if e.rc() == 199 {
                    SessionError::runtime(133, e.to_string())
                } else {
                    e
                }
            })?;
        }
    }
    Ok(())
}

/// Evaluate a `transform()` expression (`@` substituted with `x`) in the active session.
fn eval_transform_expr(expr_tpl: &str, x: f64, session: &StataSession) -> Option<f64> {
    if !x.is_finite() {
        return None;
    }
    let lit = format!("({x:.17e})");
    let substituted = expr_tpl.replace('@', &lit);
    let ast = crate::runtime::expr::parse_expr(&substituted).ok()?;
    match crate::runtime::expr::eval_expr(&ast, session, None).ok()? {
        crate::dataset::StataValue::Numeric(crate::dataset::StataNum::Finite(v))
            if v.is_finite() =>
        {
            Some(v)
        }
        _ => None,
    }
}

/// Compute transformed `(b, se, ci)` for one coefficient given a matched [`TransformRule`].
pub(crate) fn eval_transformed_cell(
    rule: &TransformRule,
    b: Option<f64>,
    se: Option<f64>,
    crit: f64,
    session: &StataSession,
) -> TransformedCell {
    let tb = b.and_then(|bv| eval_transform_expr(&rule.f_expr, bv, session));
    let tse = match (&rule.df_expr, b, se) {
        (None, _, Some(sv)) if sv.is_finite() => Some(sv),
        (Some(df), Some(bv), Some(sv)) if bv.is_finite() && sv.is_finite() => {
            eval_transform_expr(df, bv, session).map(|d| d.abs() * sv)
        }
        _ => None,
    };
    let tci = match (b, se) {
        (Some(bv), Some(sv)) if bv.is_finite() && sv.is_finite() => Some((
            eval_transform_expr(&rule.f_expr, bv - crit * sv, session),
            eval_transform_expr(&rule.f_expr, bv + crit * sv, session),
        )),
        (Some(0.0), None) => {
            let z = eval_transform_expr(&rule.f_expr, 0.0, session);
            Some((z, z))
        }
        _ => None,
    };
    TransformedCell {
        b: tb,
        se: tse,
        ci: tci,
    }
}

/// Normalize Stata `esttab`/`estout` comma-separated `using` syntax:
/// `esttab m1 m2, [opts1], using "file" [, opts2]` -> `esttab m1 m2 using "file", opts1 opts2`.
/// Strictly requires no prior `using` in `head`, `using_part` containing solely `using <filename>`,
/// and at most one trailing comma (matching Stata 19.5's exact r(0) vs r(198) boundary).
///
/// There need not be a blank between `using` and a quoted file name.
pub(crate) fn normalize_esttab_using_commas(rest: &str) -> std::borrow::Cow<'_, str> {
    if let Some((head, file)) = rest.split_once("using")
        && (head.is_empty() || head.ends_with(char::is_whitespace))
        && !head.contains(['"', ','])
        && file.starts_with(['"', '`'])
    {
        let spaced = format!("{head}using {file}");
        return normalize_esttab_using_commas(&spaced).into_owned().into();
    }
    let bytes = rest.as_bytes();
    let mut commas = Vec::new();
    let mut depth = 0usize;
    let mut in_dq = false;
    let mut compound_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_dq && i + 1 < bytes.len() && bytes[i] == b'`' && bytes[i + 1] == b'"' {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 && i + 1 < bytes.len() && bytes[i] == b'"' && bytes[i + 1] == b'\'' {
            compound_depth -= 1;
            i += 2;
            continue;
        }
        if compound_depth == 0 && bytes[i] == b'"' {
            in_dq = !in_dq;
            i += 1;
            continue;
        }
        if !in_dq && compound_depth == 0 {
            match bytes[i] {
                b'(' => depth += 1,
                b')' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => commas.push(i),
                _ => {}
            }
        }
        i += 1;
    }
    if commas.len() != 2 && commas.len() != 3 {
        return std::borrow::Cow::Borrowed(rest);
    }
    let head = rest[..commas[0]].trim();
    // Must not already have `using` before the first comma.
    if let Ok(head_toks) = head_words(head)
        && head_toks.iter().any(|t| t.eq_ignore_ascii_case("using"))
    {
        return std::borrow::Cow::Borrowed(rest);
    }
    let opts1 = rest[commas[0] + 1..commas[1]].trim();
    let (using_part, opts2) = if commas.len() == 2 {
        (rest[commas[1] + 1..].trim(), "")
    } else {
        (
            rest[commas[1] + 1..commas[2]].trim(),
            rest[commas[2] + 1..].trim(),
        )
    };
    let Ok(utoks) = head_words(using_part) else {
        return std::borrow::Cow::Borrowed(rest);
    };
    if utoks.len() != 2 || utoks[0] != "using" {
        return std::borrow::Cow::Borrowed(rest);
    }
    let combined_opts = match (opts1.is_empty(), opts2.is_empty()) {
        (true, true) => String::new(),
        (true, false) => opts2.to_string(),
        (false, true) => opts1.to_string(),
        (false, false) => format!("{opts1} {opts2}"),
    };
    if combined_opts.is_empty() {
        std::borrow::Cow::Owned(format!("{head} {using_part}"))
    } else {
        std::borrow::Cow::Owned(format!("{head} {using_part}, {combined_opts}"))
    }
}

/// Split an `esttab`/`estout` time-series prefix (`L.x`, `L2.x`, `D.x`, `F.x`, `S.x`, `oS.x`,
/// `oL.x`, `LD.x`, `cL.x`, `cD.x`, ...) from its base variable name. Strips an optional leading
/// `c`/`C` continuous-interaction marker so `cL.x` yields `("L", "x")`. Returns `None` for plain
/// variables, numeric factor levels (`1.g`), or non-TS prefixes.
pub(crate) fn split_ts_prefix(atom: &str) -> Option<(&str, &str)> {
    let (raw_prefix, var) = atom.split_once('.')?;
    if raw_prefix.is_empty() || var.is_empty() {
        return None;
    }
    let prefix = raw_prefix.strip_prefix(['c', 'C']).unwrap_or(raw_prefix);
    let mut rest = prefix;
    if let Some(after_o) = rest.strip_prefix(['o', 'O']) {
        rest = after_o;
    }
    if rest.is_empty() {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut pos = 0usize;
    let mut saw_op = false;
    while pos < bytes.len() {
        if !matches!(
            bytes[pos],
            b'L' | b'l' | b'D' | b'd' | b'F' | b'f' | b'S' | b's'
        ) {
            return None;
        }
        saw_op = true;
        pos += 1;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
    }
    saw_op.then_some((prefix, var))
}

/// For a plain non-omitted time-series term (`L.x`, `D2.x`), return its omitted counterpart
/// (`oL.x`, `oD2.x`) so multi-model alignment matches Stata 19.5 when an earlier model already
/// placed `oL.x` in the table.
/// For an omitted time-series term (`oL.x`, `oD2.x`), return its non-omitted counterpart
/// (`L.x`, `D2.x`) so `merge_terms` / `collect_union_terms` places `oL.x` directly after an
/// existing `L.x` row (matching Stata 19.5).
pub(crate) fn non_omitted_ts_base(term: &str) -> Option<String> {
    if term.contains('#') {
        return None;
    }
    let (op, var) = split_ts_prefix(term)?;
    let rest = op.strip_prefix(['o', 'O'])?;
    if rest.is_empty() {
        return None;
    }
    Some(format!("{rest}.{var}"))
}

/// An operand of a coefficient name without the mark of a base level or an omitted one, and that
/// mark. Only operators count: `qo.c.x` is a name as it is.
fn regular_operand(atom: &str) -> (String, &'static str) {
    let Some(mut operand) = stripe_operand(atom) else {
        return (atom.to_string(), "");
    };
    let is_base = std::mem::take(&mut operand.base);
    let is_omitted = std::mem::take(&mut operand.omitted);
    let mark = if is_base {
        "b"
    } else {
        ["", "o"][usize::from(is_omitted)]
    };
    (operand.op() + operand.name, mark)
}

/// A coefficient name without marks, its operands in sorted order, and whether it stands for an
/// omitted coefficient. Black-box Stata 19.5: one operand is omitted, or all of an interaction are
/// base levels. The last is the same for a row, where a base level alone counts too.
type Form = (Vec<String>, bool, bool);

fn form_of(term: &str) -> Form {
    let (mut names, marks): (Vec<String>, Vec<&str>) = term.split('#').map(regular_operand).unzip();
    names.sort_unstable();
    let is_base = marks.iter().all(|mark| *mark == "b");
    let is_omitted = marks.contains(&"o") || (is_base && marks.len() > 1);
    (names, is_omitted, is_omitted || is_base)
}

/// The rows of a table (`eq:name`), found by name.
///
/// Black-box Stata 19.5: a pattern of `order()`, `keep()`, `drop()` or `indicate()` stands for the
/// names of the rows that it matches as text, a name without an equation in every equation. Such a
/// name then finds the rows whose names differ only in the order of their operands and in what is
/// omitted or a base level. Only the name of an omitted one does not find a row that is not: `x`
/// finds `o.x`, which `order()` can add, `o.x` does not find `x`, `1b.g#co.x` not `1b.g#c.x`.
struct RowIndex<'a> {
    rows: &'a [String],
    forms: Vec<Form>,
    at: HashMap<(&'a str, Vec<String>), Vec<usize>>,
    eqs: Vec<&'a str>,
    /// Whether a row is among the first ones of its equation, which `order()` can part.
    is_leading: Vec<bool>,
}

impl<'a> RowIndex<'a> {
    /// `is_regular` has the rows that are not omitted, though their names say so
    /// ([`Ordered::regular`]).
    fn new(rows: &'a [String], is_regular: impl Fn(usize) -> bool) -> Self {
        let mut forms: Vec<Form> = (rows.iter())
            .map(|row| form_of(term_label(split_key(row).1)))
            .collect();
        for (at, form) in forms.iter_mut().enumerate() {
            form.2 &= !is_regular(at);
        }
        let mut out = Self {
            rows,
            forms,
            at: HashMap::new(),
            eqs: Vec::new(),
            is_leading: Vec::with_capacity(rows.len()),
        };
        for (at, row) in rows.iter().enumerate() {
            let eq = split_key(row).0;
            let key = (eq, out.forms[at].0.clone());
            out.at.entry(key).or_default().push(at);
            let is_new = !out.eqs.contains(&eq);
            if is_new {
                out.eqs.push(eq);
            }
            let is_next = at > 0 && split_key(&rows[at - 1]).0 == eq;
            out.is_leading
                .push(is_new || (is_next && out.is_leading[at - 1]));
        }
        out
    }

    /// The rows that each name `pattern` stands for finds in an equation.
    fn find(&self, pattern: &str) -> Vec<Vec<usize>> {
        self.find_from(pattern, matcher(pattern, self.rows), 0..self.rows.len())
    }

    /// The same for a pattern that stands for the names of the rows `among` with `is_match`.
    fn find_from(
        &self,
        pattern: &str,
        is_match: impl Fn(&str) -> bool,
        among: Range<usize>,
    ) -> Vec<Vec<usize>> {
        let has_eq = pattern
            .split_once(':')
            .is_some_and(|(eq, _)| !eq.is_empty());
        let rows = self.rows[among.clone()].iter();
        let mut out: Vec<Vec<usize>> = Vec::new();
        for (row, form) in rows.zip(&self.forms[among]) {
            if !is_match(row) {
                continue;
            }
            let own = [split_key(row).0];
            for eq in if has_eq { &own[..] } else { &self.eqs[..] } {
                let rows = self.at.get(&(*eq, form.0.clone())).into_iter().flatten();
                let is_found = |at: &&usize| !form.1 || self.forms[**at].2;
                out.push(rows.filter(is_found).copied().collect());
            }
        }
        out
    }

    /// The first row that the name of the row `at` finds in the equation `eq`.
    fn first(&self, eq: &'a str, at: usize) -> Option<usize> {
        let form = &self.forms[at];
        let mut rows = self.at.get(&(eq, form.0.clone())).into_iter().flatten();
        rows.find(|row| !form.1 || self.forms[**row].2).copied()
    }
}

pub(crate) fn omitted_ts_alias(term: &str) -> Option<String> {
    if term.starts_with(['c', 'C', 'o', 'O']) || term.contains('#') {
        return None;
    }
    let (op, var) = split_ts_prefix(term)?;
    if op.starts_with(['o', 'O']) {
        return None;
    }
    Some(format!("o{op}.{var}"))
}

/// Parse `level(#)` for `esttab` / `estout`: integer in `10..=99` (`r(121)` non-numeric,
/// `r(125)` out of range, `r(126)` non-integer in `[10, 99]`).
fn parse_estout_level(arg: &str) -> Result<u32, SessionError> {
    let trimmed = arg.trim();
    let val: f64 = trimmed
        .parse()
        .map_err(|_| SessionError::runtime(121, format!("invalid level({trimmed})")))?;
    if !val.is_finite() || !(10.0..=99.0).contains(&val) {
        return Err(SessionError::runtime(
            125,
            format!("level({trimmed}) out of range"),
        ));
    }
    if val.fract() != 0.0 {
        return Err(SessionError::runtime(
            126,
            format!("level({trimmed}) must be an integer"),
        ));
    }
    Ok(val as u32)
}

/// `e(df_r)` as `estout` reads it: a number that a program stored as a text counts too.
pub(crate) fn residual_df(store: &ReturnStore) -> Option<f64> {
    match store.get_scalar("df_r") {
        Some(StataScalar::Float(df)) => Some(*df).filter(|df| df.is_finite()),
        _ => store.macro_number("df_r"),
    }
    .filter(|df| *df > 0.0)
}

/// Two-sided critical value for `level`% confidence intervals (Student t with `df_r`, or normal).
pub(crate) fn ci_critical_value(df_r: Option<f64>, level: u32) -> f64 {
    let prob = 0.5 + f64::from(level) / 200.0;
    df_r.map(|df| super::postest::invttail(df, 1.0 - prob))
        .filter(|crit| crit.is_finite())
        .unwrap_or_else(|| {
            statrs::distribution::Normal::new(0.0, 1.0)
                .map(|d| statrs::distribution::ContinuousCDF::inverse_cdf(&d, prob))
                .unwrap_or(1.959_963_984_540_054)
        })
}

/// `refcat(coef "label" ... [, label(text) nolabel below])`.
#[derive(Debug, Clone)]
pub(crate) struct RefCat {
    entries: Vec<(String, String)>,
    label: String,
    below: bool,
}

impl RefCat {
    /// The title, text and place of the row at a coefficient. Only the name of the coefficient
    /// counts, neither an equation nor `*`.
    pub(crate) fn row(&self, name: &str) -> Option<(&str, &str, bool)> {
        let (_, title) = self.entries.iter().find(|(of, _)| of == name)?;
        Some((title, &self.label, self.below))
    }
}

/// One `indicate("label = patterns")` group with its `labels(yes no)` texts.
#[derive(Debug, Clone, Default)]
pub(crate) struct IndicateGroup {
    pub(crate) label: String,
    pub(crate) patterns: Vec<String>,
    pub(crate) yes: String,
    pub(crate) no: String,
}

fn opt_is(name: &str, full: &str, min: usize) -> bool {
    name.len() >= min && full.starts_with(name)
}

/// The name in `style()`: that of a definition file, of which `estout` brings these five.
fn style_name(arg: &str) -> Result<&str, SessionError> {
    match arg.trim().trim_matches('"') {
        name @ ("tab" | "fixed" | "smcl" | "tex" | "html" | "") => Ok(name),
        name => Err(SessionError::runtime(
            601,
            format!("file estout_{name}.def not found"),
        )),
    }
}

/// What an option has between its parentheses: nothing, a text, or either.
#[derive(Clone, Copy, PartialEq)]
enum Takes {
    Nothing,
    Text,
    Either,
}

/// The options of `esttab` with the shortest spelling that Stata takes. `true` marks those that
/// `estout` has too.
#[rustfmt::skip]
const OPTIONS: [(&str, usize, Takes, bool); 128] = {
    use Takes::{Either, Nothing, Text};
    [
        ("abbrev", 2, Nothing, true), ("noabbrev", 4, Nothing, true),
        ("abs", 3, Nothing, false), ("dmarker", 2, Text, true),
        ("msign", 2, Text, true), ("stardetach", 5, Nothing, true),
        ("addnotes", 4, Text, false), ("aic", 3, Either, false),
        ("alignment", 5, Text, false), ("append", 1, Nothing, true),
        ("ar2", 3, Either, false), ("aux", 3, Text, false),
        ("b", 1, Either, false), ("baselevels", 4, Nothing, true),
        ("nobaselevels", 6, Nothing, true), ("beta", 1, Either, false),
        ("bic", 3, Either, false), ("booktabs", 5, Nothing, false),
        ("brackets", 2, Nothing, false), ("nobrackets", 4, Nothing, false),
        ("cells", 1, Text, true), ("ci", 2, Either, false),
        ("noci", 4, Nothing, false), ("coeflabels", 4, Text, false),
        ("collabels", 4, Text, true), ("compress", 3, Nothing, false),
        ("constant", 3, Nothing, false), ("noconstant", 5, Nothing, false),
        ("csv", 3, Nothing, false), ("delimiter", 3, Text, true),
        ("depvars", 3, Nothing, false), ("nodepvars", 5, Nothing, false),
        ("discrete", 2, Text, true), ("nodiscrete", 4, Nothing, true),
        ("drop", 1, Text, true), ("dropped", 7, Either, true),
        ("nodropped", 9, Nothing, true), ("eform", 5, Either, true),
        ("noeform", 7, Nothing, true), ("noeqlines", 6, Nothing, false),
        ("eqlabels", 3, Text, true), ("equations", 9, Text, true),
        ("fixed", 3, Nothing, false), ("fragment", 1, Nothing, false),
        ("nofragment", 3, Nothing, false), ("gaps", 3, Nothing, false),
        ("nogaps", 5, Nothing, false), ("html", 3, Nothing, false),
        ("indicate", 1, Text, true), ("interaction", 8, Text, true),
        ("keep", 1, Text, true), ("label", 1, Nothing, true),
        ("nolabel", 3, Nothing, true), ("legend", 2, Nothing, true),
        ("nolegend", 4, Nothing, true), ("level", 5, Text, true),
        ("lines", 2, Nothing, false), ("nolines", 4, Nothing, false),
        ("longtable", 4, Nothing, false), ("nolongtable", 6, Nothing, false),
        ("lz", 2, Nothing, true), ("nolz", 4, Nothing, true),
        ("main", 4, Text, false), ("margin", 1, Either, true),
        ("nomargin", 3, Nothing, true), ("mgroups", 3, Text, true),
        ("mlabels", 2, Text, true), ("modelwidth", 5, Text, true),
        ("mtitles", 3, Either, false), ("nomtitles", 5, Nothing, false),
        ("noisily", 1, Nothing, false), ("noobs", 5, Nothing, false),
        ("not", 3, Nothing, false), ("nose", 4, Nothing, false),
        ("nop", 3, Nothing, false), ("noz", 3, Nothing, false),
        ("note", 4, Text, true), ("notes", 4, Nothing, false),
        ("nonotes", 6, Nothing, false), ("notype", 4, Nothing, true),
        ("numbers", 3, Either, true), ("nonumbers", 5, Nothing, true),
        ("obslast", 7, Nothing, false), ("omitted", 4, Nothing, true),
        ("noomitted", 6, Nothing, true), ("onecell", 3, Nothing, false),
        ("order", 1, Text, true), ("p", 1, Either, false),
        ("page", 4, Either, false), ("parentheses", 2, Nothing, false),
        ("noparentheses", 4, Nothing, false), ("plain", 5, Nothing, false),
        ("postfoot", 5, Text, true), ("posthead", 5, Text, true),
        ("pr2", 3, Either, false), ("prefoot", 4, Text, true),
        ("prehead", 4, Text, true), ("r2", 2, Either, false),
        ("refcat", 3, Text, true), ("rename", 3, Text, true),
        ("replace", 1, Nothing, true), ("rtf", 3, Nothing, false),
        ("scalars", 3, Text, false), ("scsv", 4, Nothing, false),
        ("se", 2, Either, false), ("sfmt", 4, Text, false),
        ("smcl", 4, Nothing, false), ("star", 4, Either, false),
        ("nostar", 6, Nothing, false), ("staraux", 7, Nothing, false),
        ("nostaraux", 9, Nothing, false), ("starlevels", 5, Text, true),
        ("stats", 1, Text, true), ("style", 3, Text, true),
        ("substitute", 3, Text, true), ("t", 1, Either, false),
        ("tab", 3, Nothing, false), ("tex", 3, Nothing, false),
        ("title", 2, Text, true), ("transform", 2, Text, true),
        ("type", 2, Nothing, true), ("unstack", 3, Nothing, true),
        ("varlabels", 4, Text, true), ("varwidth", 3, Text, true),
        ("wide", 4, Nothing, false), ("width", 5, Text, false),
        ("wrap", 4, Nothing, true), ("z", 1, Either, false),
    ]
};

const FORMATS: [&str; 9] = [
    "csv", "scsv", "tab", "fixed", "smcl", "tex", "booktabs", "rtf", "html",
];

/// The full name of an option of `esttab` or `estout`.
fn option_name(option: &ParsedOption, is_estout: bool) -> Result<&'static str, SessionError> {
    let typed = option.raw_name.as_str();
    let spelled = match (typed, option.arg.is_some()) {
        // With a format, these need no digit (`ar(2)`).
        ("r", true) => "r2",
        ("ar", true) => "ar2",
        ("pr", true) => "pr2",
        ("note", false) if !is_estout => "notes",
        ("bf" | "bfm" | "bfmt", true) if !is_estout => "b",
        _ => typed,
    };
    let mut options = OPTIONS.iter();
    let Some(&(name, _, takes, of_estout)) = options.find(|(n, min, ..)| opt_is(spelled, n, *min))
    else {
        return Err(SessionError::option_not_allowed(typed));
    };
    if is_estout && name == "page" {
        return Err(SessionError::not_implemented(
            "option `page` is not implemented",
        ));
    }
    if is_estout && !of_estout {
        return Err(SessionError::option_not_allowed(typed));
    }
    match (takes, option.arg.is_some()) {
        (Takes::Nothing, true) => Err(SessionError::syntax(format!(
            "option {typed} takes no argument"
        ))),
        (Takes::Text, false) => Err(SessionError::syntax(format!(
            "option {typed}() requires an argument"
        ))),
        _ => Ok(name),
    }
}

/// The option that `noreplace`, `nor2` and so on switch off, which it is anyway. Those that have
/// an opposite of their own are not among them.
fn switched_off(option: &ParsedOption, is_estout: bool) -> Option<&'static str> {
    if option.arg.is_some() || option_name(option, is_estout).is_ok() {
        return None;
    }
    let typed = option.raw_name.strip_prefix("no")?;
    let mut own = OPTIONS.iter().filter(|o| o.3 || !is_estout);
    let &(name, _, takes, _) = own.find(|(n, min, ..)| opt_is(typed, n, *min))?;
    let has_opposite = OPTIONS.iter().any(|o| o.0.strip_prefix("no") == Some(name));
    (takes != Takes::Text && !has_opposite && !name.starts_with("no")).then_some(name)
}

/// Refuse options that stand too often or beside their opposite.
fn check_options(
    options: &[(&'static str, ParsedOption)],
    is_estout: bool,
    is_matrix: bool,
) -> Result<(), SessionError> {
    // `esttab` passes these pairs on as one option, the others as two.
    const ONE_OPTION: [&str; 5] = ["longtable", "legend", "brackets", "parentheses", "fragment"];
    const OPPOSITES: [&str; 9] = [
        "numbers", "mtitles", "notes", "gaps", "lines", "constant", "depvars", "staraux", "abbrev",
    ];
    let twice = |name: &str| {
        SessionError::syntax(format!(
            "option {name} specified more than once or beside its opposite"
        ))
    };
    let mut counts: HashMap<(&str, bool), usize> = HashMap::new();
    let mut without_text: HashSet<&str> = HashSet::new();
    for (name, option) in options {
        let is_empty = option.arg.is_some() && !option.is_given();
        let bare_name = name.strip_prefix("no").unwrap_or(name);
        let key = match *name {
            _ if FORMATS.contains(name) => ("format", false),
            _ if ONE_OPTION.contains(&bare_name) => (bare_name, false),
            "numbers" | "page" => (*name, false),
            _ => (*name, option.arg.is_some()),
        };
        let count = counts.entry(key).or_default();
        // In front of another one, `title()` and so on are as if absent.
        let may_precede = is_empty && *count == 0 && !is_estout;
        if may_precede
            && match *name {
                "title" | "margin" => without_text.insert(name),
                "mlabels" => is_matrix && without_text.insert(name),
                _ => false,
            }
        {
            continue;
        }
        *count += 1;
        let most = match *name {
            "nonumbers" | "nomtitles" | "nonotes" | "nogaps" | "nolines" | "noconstant"
            | "noabbrev" | "noeqlines" | "notype" => usize::MAX,
            "nolabel" | "noeform" if !is_estout => usize::MAX,
            "nomargin" if !is_estout => 3,
            "nolabel" | "noeform" | "nomargin" | "nodepvars" | "nostar" | "noomitted"
            | "nobaselevels" | "nolz" | "nodropped" => 2,
            _ => 1,
        };
        if *count > most {
            return Err(twice(name));
        }
    }
    let bare = |name: &str| counts.get(&(name, false)).copied().unwrap_or(0);
    let has = |name: &str| bare(name) > 0 || counts.contains_key(&(name, true));
    let is_set = |name: &str| {
        let mut own = options.iter().filter(|(n, _)| *n == name);
        own.any(|(_, option)| option.arg.is_none() || option.is_given())
    };
    let has_star = |(name, option): &(&str, ParsedOption)| {
        *name == "star" && (option.arg.is_none() || option.is_given())
    };
    let conflict = OPPOSITES
        .iter()
        .filter(|name| **name != "abbrev" || !is_estout)
        .find(|name| has(name) && has(&format!("no{name}")))
        .or_else(|| {
            let mut statistics = ["t", "se", "z", "p", "ci"].iter();
            statistics.find(|name| bare(name) > 0 && has(&format!("no{name}")))
        });
    let clash = [
        ("type", has("type") && has("notype") && !is_estout),
        ("label", has("label") && bare("nolabel") > 1),
        ("omitted", bare("omitted") + bare("noomitted") > 2),
        ("baselevels", bare("baselevels") + bare("nobaselevels") > 2),
        ("margin", bare("margin") > 0 && bare("nomargin") > 1),
        ("star", has("nostar") && options.iter().any(has_star)),
        ("staraux", has("nostar") && has("staraux")),
        ("page", is_set("page") && is_set("fragment")),
        ("width", is_set("width") && is_set("longtable")),
    ];
    let clash = clash.iter().find(|(_, clashes)| *clashes);
    match conflict.or(clash.map(|(name, _)| name)) {
        Some(name) => Err(twice(name)),
        None => Ok(()),
    }
}

/// The labels in `mlabels()`, `collabels()`, `eqlabels()` or `varlabels()` and their options.
struct Labels {
    names: Vec<String>,
    none: bool,
    flags: Vec<(&'static str, bool)>,
    texts: Vec<(&'static str, String)>,
}

impl Labels {
    /// `flags` and `texts` are the options that only this list of labels has.
    fn parse(
        raw: &str,
        flags: &[(&'static str, usize)],
        texts: &[(&'static str, usize)],
    ) -> Result<Self, SessionError> {
        const FLAGS: [(&str, usize); 5] = [
            ("none", 4),
            ("span", 4),
            ("last", 2),
            ("first", 1),
            ("replace", 3),
        ];
        const TEXTS: [(&str, usize); 6] = [
            ("prefix", 1),
            ("suffix", 1),
            ("begin", 1),
            ("end", 1),
            ("erepeat", 2),
            ("lhs", 3),
        ];
        let find = |typed: &str, own: &[(&'static str, usize)], all: &[(&'static str, usize)]| {
            let mut names = own.iter().chain(all);
            let found = names.find(|(name, min)| opt_is(typed, name, *min));
            found.map(|(name, _)| *name)
        };
        let (main, sub) = split_options(raw);
        let mut labels = Labels {
            names: words(main)?,
            none: false,
            flags: Vec::new(),
            texts: Vec::new(),
        };
        for option in parse_options(sub)? {
            let typed = option.raw_name.as_str();
            let flag = |typed: &str| find(typed, flags, &FLAGS);
            let off = typed.strip_prefix("no").and_then(flag);
            let is_new = match (&option.raw_arg, flag(typed).map(|n| (n, true))) {
                (None, on) => {
                    let Some(flag) = on.or(off.map(|name| (name, false))) else {
                        return Err(SessionError::option_not_allowed(typed));
                    };
                    let is_new = !labels.flags.contains(&flag);
                    labels.flags.push(flag);
                    is_new
                }
                (Some(text), _) => {
                    let Some(name) = find(typed, texts, &TEXTS) else {
                        return Err(SessionError::option_not_allowed(typed));
                    };
                    let is_new = labels.texts.iter().all(|(of, _)| *of != name);
                    labels.texts.push((name, text.clone()));
                    is_new
                }
            };
            if !is_new {
                return Err(SessionError::option_not_allowed(typed));
            }
        }
        // Beside an option, or with a comma alone, `none` is a label.
        labels.none = labels.flag("none") == Some(true) || raw.trim() == "none";
        if labels.none {
            labels.names.clear();
        }
        Ok(labels)
    }

    /// The `no` form of a flag wins.
    fn flag(&self, name: &str) -> Option<bool> {
        let own = self.flags.iter().filter(|(of, _)| *of == name);
        own.map(|(_, on)| *on).min()
    }

    fn raw_text(&self, name: &str) -> Option<&str> {
        let own = self.texts.iter().find(|(of, _)| *of == name);
        own.map(|(_, text)| text.as_str())
    }

    fn text(&self, name: &str) -> Result<Option<String>, SessionError> {
        self.raw_text(name).map(joined_words).transpose()
    }

    /// The names in pairs: what is labelled and its label.
    fn pairs(&self) -> Vec<(String, String)> {
        text_pairs(&self.names)
    }
}

/// A text with quotes is a list of words, which stand with one blank between them.
pub(crate) fn joined_words(raw: &str) -> Result<String, SessionError> {
    match raw.contains('"') {
        true => Ok(words(raw)?.join(" ")),
        false => Ok(raw.trim().to_string()),
    }
}

fn text_pairs(words: &[String]) -> Vec<(String, String)> {
    let pairs = words.chunks_exact(2);
    pairs.map(|p| (p[0].clone(), p[1].clone())).collect()
}

/// One call of `esttab` or `estout`.
pub(crate) struct Call {
    pub(crate) names: Vec<String>,
    pub(crate) using: Option<String>,
    pub(crate) matrix: Option<MatrixSpec>,
    pub(crate) opts: Opts,
}

pub(crate) fn read_call(rest: &str, is_estout: bool) -> Result<Call, SessionError> {
    let (main, raw) = split_options(rest);
    let (names, using) = parse_head(main)?;
    let matrix = match names.as_slice() {
        [name] => parse_matrix_head_spec(name)?,
        _ => None,
    };
    let opts = parse_opts(raw, using.as_deref(), is_estout, matrix.is_some())?;
    Ok(Call {
        names,
        using,
        matrix,
        opts,
    })
}

fn parse_opts(
    raw: &str,
    using: Option<&str>,
    is_estout: bool,
    is_matrix: bool,
) -> Result<Opts, SessionError> {
    let is_off = |option: &ParsedOption| switched_off(option, is_estout).is_some();
    let (off, options): (Vec<_>, Vec<_>) = parse_options(raw)?.into_iter().partition(is_off);
    let named = |option| Ok((option_name(&option, is_estout)?, option));
    let options = options.into_iter().map(named);
    let mut options: Vec<_> = options.collect::<Result<_, SessionError>>()?;
    for (at, option) in off.iter().enumerate() {
        let name = switched_off(option, is_estout);
        let is_twice = off[..at].iter().any(|o| switched_off(o, is_estout) == name);
        // The opposite wins in `estout`, so also of what `esttab` only passes on.
        let is_own = !is_estout && !matches!(name, Some("replace" | "append" | "wrap"));
        let is_on = |(n, own): &(&str, ParsedOption)| Some(*n) == name && own.arg.is_none();
        if is_twice || is_own && options.iter().any(is_on) {
            return Err(SessionError::option_not_allowed(&option.raw_name));
        }
    }
    check_options(&options, is_estout, is_matrix)?;
    let is_off = |name: &str| off.iter().any(|o| switched_off(o, is_estout) == Some(name));
    options.retain(|(name, option)| option.arg.is_some() || !is_off(name));
    let has = |name: &str| options.iter().any(|(n, _)| *n == name);
    let is_given = |(_, option): &&(&str, ParsedOption)| option.arg.is_none() || option.is_given();
    let given = |name: &str| options.iter().filter(is_given).any(|(n, _)| *n == name);
    let bare = |name: &str| {
        let mut options = options.iter();
        options.any(|(n, option)| *n == name && option.arg.is_none())
    };
    let either = |yes: &str, no: &str| match (has(yes), has(no)) {
        (_, true) => Some(false),
        (true, false) => Some(true),
        (false, false) => None,
    };
    let own_cells = given("cells");
    let own_labels = given("mlabels");
    let mut o = Opts {
        is_estout,
        replace: has("replace"),
        append: has("append"),
        also_type: has("type") || has("noisily"),
        plain: has("plain"),
        booktabs: has("booktabs"),
        longtable: has("longtable"),
        fragment: has("fragment"),
        constant_explicit: has("constant"),
        noconstant: has("noconstant"),
        label: has("label") && !has("nolabel"),
        label_defaults: has("label") && !is_estout,
        no_aux: has("not"),
        nostar: has("nostar"),
        star_forced: given("star"),
        raw_stars: given("starlevels"),
        staraux: has("staraux"),
        noobs: has("noobs"),
        obslast: has("obslast"),
        numbers: either("numbers", "nonumbers"),
        nomtitles: has("nomtitles") && !own_labels,
        depvars: either("depvars", "nodepvars"),
        eqlines: has("noeqlines").then_some(false),
        compress: has("compress"),
        abbrev: either("abbrev", "noabbrev"),
        wrap: has("wrap"),
        notes: either("notes", "nonotes"),
        gaps: either("gaps", "nogaps"),
        lines: either("lines", "nolines"),
        legend: either("legend", "nolegend"),
        unstack: has("unstack"),
        noomitted: has("noomitted"),
        nobaselevels: has("nobaselevels"),
        brackets: has("brackets"),
        noparentheses: has("noparentheses"),
        parentheses_forced: has("parentheses"),
        wide: has("wide"),
        onecell: has("onecell"),
        nolz: has("nolz"),
        abs: has("abs"),
        stardetach: has("stardetach"),
        bare_eform: bare("eform") && !has("noeform"),
        nodiscrete: has("nodiscrete"),
        ..Opts::default()
    };
    let formats = |arg: &str| match arg {
        "" => Ok(Vec::new()),
        arg => parse_fmts(arg),
    };
    let mut style = None;
    let mut no_title = false;
    let mut aux_option = "";
    let (mut margin, mut margin_is_empty) = (None, false);
    for (name, option) in &options {
        let arg = option.arg.as_deref().unwrap_or("");
        let raw_arg = option.raw_arg.as_deref().unwrap_or("");
        match *name {
            "note" => o.note = parse_esttab_note_arg(raw_arg)?,
            "addnotes" => o.addnotes = parse_esttab_addnotes_arg(raw_arg)?,
            "prehead" => o.prehead = parse_esttab_text_lines_opt(raw_arg)?,
            "posthead" => o.posthead = parse_esttab_text_lines_opt(raw_arg)?,
            "prefoot" => o.prefoot = parse_esttab_text_lines_opt(raw_arg)?,
            "postfoot" => o.postfoot = parse_esttab_text_lines_opt(raw_arg)?,
            "style" if option.is_given() => style = Some(style_name(arg)?),
            // `title()` leaves out also the title that comes after it.
            "title" if option.is_given() && !no_title => {
                o.title = Some(words(arg)?.join(" "));
            }
            "title" => no_title = true,
            "substitute" if option.is_given() => {
                let words = words(arg)?;
                let pairs = words.chunks(2);
                let pairs = pairs.map(|p| (p[0].clone(), p.get(1).cloned().unwrap_or_default()));
                o.substitute = Some(pairs.collect());
            }
            "indicate" => o.indicate = parse_indicate(arg)?,
            // The table of a matrix has no use for these, whatever stands in them.
            "b" | "t" | "se" | "z" | "p" | "ci" | "aux" | "main" | "scalars" | "sfmt" | "r2"
            | "ar2" | "pr2" | "aic" | "bic" | "star" | "starlevels"
                if is_matrix && !is_estout => {}
            "b" if option.arg.is_some() => o.b_fmt = formats(arg)?,
            "t" | "se" | "z" | "p" | "ci" | "aux" => {
                let mut fmts = formats(match *name {
                    "aux" => "",
                    _ => arg,
                })?;
                let mut stat = name.to_string();
                if *name == "aux" {
                    (stat, fmts) = parse_statistic(arg)?;
                }
                let gives_way = !matches!(aux_option, "" | "t") || has("not");
                if (option.arg.is_some() && arg.is_empty()) || (*name == "t" && gives_way) {
                    continue;
                }
                if !matches!(aux_option, "" | "t") && aux_option != *name && !own_cells {
                    return Err(SessionError::syntax(
                        "only one auxiliary statistic option allowed",
                    ));
                }
                if let Some((_, own)) = o.aux.take_if(|_| aux_option == *name)
                    && fmts.is_empty()
                {
                    fmts = own;
                }
                aux_option = *name;
                o.aux_explicit = *name == "aux";
                o.aux = Some((stat, fmts));
            }
            "main" if !arg.is_empty() => {
                o.main = Some(parse_statistic(arg)?);
                o.main_explicit = true;
            }
            "beta" if option.arg.is_none() || !arg.is_empty() => {
                if is_matrix {
                    return Err(SessionError::runtime(111, "coefficient matrix not found"));
                }
                let fmts = formats(arg)?;
                if !fmts.is_empty() || o.main.is_none() {
                    o.main = Some(("beta".to_string(), fmts));
                }
                o.beta_option = true;
            }
            // `starlevels()` wins.
            "star" if !arg.is_empty() && !o.raw_stars => {
                o.stars = Some(parse_starlevels(arg, true)?);
            }
            "starlevels" if option.is_given() => {
                o.stars = Some(parse_starlevels(arg, !is_estout)?).filter(|l| !l.is_empty());
            }
            "r2" | "ar2" | "pr2" | "aic" | "bic" if option.arg.is_none() || !arg.is_empty() => {
                let scalar = match *name {
                    "ar2" => "r2_a",
                    "pr2" => "r2_p",
                    name => name,
                };
                let fmt = (!arg.is_empty()).then(|| parse_fmt(arg)).transpose()?;
                match o.extra_stats.iter_mut().find(|(s, _)| s == scalar) {
                    Some((_, own)) => *own = fmt.or(*own),
                    None => o.extra_stats.push((scalar.to_string(), fmt)),
                }
            }
            "sfmt" => o.sfmt = formats(arg)?,
            "refcat" => o.refcat = Some(parse_refcat(arg)?),
            "keep" => o.keep = CoefNames::parse(arg)?.or_none(option.is_given()),
            "drop" => o.drop = CoefNames::parse(arg)?,
            "order" => o.order = CoefNames::parse(arg)?,
            // Without anything between the parentheses these are as if absent.
            "stats" if option.is_given() => o.stats = Some(parse_stats(arg)?),
            "cells" if own_cells && !is_matrix => o.cells = Some(parse_cells(arg)?),
            "scalars" if !given("stats") => {
                for word in words(without_suboptions(name, arg)?)? {
                    let word = word.trim();
                    let (name, label) = match word.split_once(char::is_whitespace) {
                        Some((name, label)) => (name, Some(label.trim().to_string())),
                        None => (word, None),
                    };
                    if name.contains(',') || matches!(name, "if" | "in" | "using") {
                        return Err(SessionError::syntax(format!("invalid name `{name}`")));
                    }
                    if !name.is_empty() {
                        validate_estout_stat_name(name)?;
                        o.scalars_rows.push(StatRow::new(name, label, None));
                    }
                }
            }
            "numbers" if option.arg.is_some() => {
                let mut words = words(arg)?.into_iter();
                match words.next() {
                    Some(prefix) => {
                        o.numbers_delims = Some((prefix, words.next().unwrap_or_default()));
                    }
                    None if is_estout || is_matrix => o.numbers = None,
                    None => o.numbers_delims = Some(("(".into(), ")".into())),
                }
            }
            "mtitles" => {
                let titles = words(without_suboptions(name, arg)?)?;
                if (option.arg.is_none() || option.is_given()) && !own_labels {
                    o.mlabels_titles = titles.is_empty() && o.mtitles.is_none();
                    o.mtitles = Some(titles).filter(|t| !t.is_empty()).or(o.mtitles.take());
                }
            }
            "mlabels" if own_labels && option.is_given() => {
                let own = [("numbers", 3), ("depvars", 3), ("titles", 2)];
                let labels = Labels::parse(arg, &own, &[])?;
                let titles = labels.flag("titles");
                o.nomtitles = labels.none;
                o.mlabels_active = !labels.none;
                o.mlabels_depvars = labels.flag("depvars") == Some(true);
                o.mlabels_titles = titles == Some(true) && !o.mlabels_depvars;
                o.mlabels_notitles = titles == Some(false);
                o.mlabels_numbers = labels.flag("numbers") == Some(true);
                o.mlabels_span = labels.flag("span") == Some(true);
                o.mlabels_prefix = labels.text("prefix")?;
                o.mlabels_suffix = labels.text("suffix")?;
                o.mlabels_lhs = labels.text("lhs")?;
                o.depvars = Some(o.mlabels_depvars);
                o.mtitles_from_mlabels = true;
                o.mtitles = Some(labels.names).filter(|names| !names.is_empty());
            }
            "collabels" if option.is_given() => {
                let labels = Labels::parse(arg, &[], &[])?;
                o.collabels_prefix = labels.text("prefix")?;
                o.collabels_suffix = labels.text("suffix")?;
                if labels.none {
                    o.collabels = Some(None);
                } else if !labels.names.is_empty() {
                    o.collabels = Some(Some(labels.names));
                } else {
                    // The labels of the cells, which `esttab` leaves out by itself.
                    o.collabels_prefix.get_or_insert_default();
                }
            }
            "eqlabels" => {
                let labels = Labels::parse(arg, &[("merge", 5)], &[])?;
                o.eqlabels_options = !labels.flags.is_empty() || !labels.texts.is_empty();
                o.eqlabels_none = labels.none;
                // Beside `none` they are titles of lone constants.
                let titles = split_options(arg).0;
                o.eqlabels = match titles.trim() {
                    "none" => labels.names,
                    titles => words(titles)?,
                };
            }
            "varlabels" if option.is_given() => {
                let texts = [("blist", 2), ("elist", 2)];
                let labels = Labels::parse(arg, &[("numbers", 3)], &texts)?;
                let list = |name| {
                    let words = words(labels.raw_text(name).unwrap_or_default());
                    words.map(|words| text_pairs(&words))
                };
                (o.blist, o.elist) = (list("blist")?, list("elist")?);
                o.varlabels = Some(labels.pairs());
                o.no_varlabels = labels.none;
                o.varlabels_end = labels.raw_text("end").is_some();
            }
            "coeflabels" => o.coeflabels = text_pairs(&words(without_suboptions(name, arg)?)?),
            "varwidth" => o.varwidth = Some(parse_width(name, arg)?),
            "modelwidth" if option.is_given() => o.modelwidths = parse_widths(name, arg)?,
            "dmarker" => o.dmarker = Some(unquote(arg)).filter(|text| !text.is_empty()),
            "msign" => o.msign = Some(unquote(arg)).filter(|text| !text.is_empty()),
            "mgroups" if arg != "none" => o.mgroups = Some(parse_mgroups(arg)?),
            "alignment" => o.alignment = Some(unquote(arg)).filter(|a| !a.is_empty()),
            "width" => o.width = Some(unquote(arg)).filter(|w| !w.is_empty()),
            "dropped" if has("nodropped") => {}
            // A text wins over the default.
            "dropped" if option.arg.is_none() => {
                o.dropped.get_or_insert_with(|| "(dropped)".to_string());
            }
            "dropped" => {
                let text = Some(joined_words(arg)?).filter(|text| !text.is_empty());
                o.dropped = text.or(o.dropped.take());
            }
            "level" => o.level = Some(parse_estout_level(arg)?),
            "delimiter" if option.is_given() => {
                o.delimiter = Some(match arg {
                    "" => String::new(),
                    "_tab" => "\t".to_string(),
                    _ if arg.contains('"') => unquote(arg),
                    _ => raw_arg.to_string(),
                });
            }
            "rename" => o.rename = parse_rename(arg)?,
            "interaction" => o.interaction = Some(unquote(arg)),
            "eform" if !has("noeform") => {
                let is_on = |word: &str| match word.parse::<i64>() {
                    Ok(number) => Ok(number != 0),
                    Err(_) => Err(SessionError::syntax(format!("eform({arg}) invalid"))),
                };
                let pattern = arg.split_whitespace().map(is_on);
                let pattern = pattern.collect::<Result<Vec<bool>, _>>()?;
                if !pattern.is_empty() || (option.arg.is_none() && o.eform.is_none()) {
                    o.eform = Some(pattern);
                }
            }
            "page" if option.arg.is_none() || option.is_given() => {
                o.page = Some(Some(arg.to_string()).filter(|a| !a.is_empty()));
            }
            "transform" => o.transform = parse_transform_opt(arg)?,
            "margin" if option.arg.is_some() => match unquote(arg) {
                text if text.is_empty() => margin_is_empty = true,
                text => margin = Some(text),
            },
            "discrete" => o.discrete = Some(parse_discrete_opt(arg)),
            _ => {}
        }
    }
    if o.no_varlabels {
        o.indicate.iter_mut().for_each(|group| group.label.clear());
        let refcats = o.refcat.iter_mut().flat_map(|refcat| &mut refcat.entries);
        refcats.for_each(|(_, title)| title.clear());
    }
    if is_matrix && given("ci") && !own_cells {
        // The columns of a matrix are as wide as an interval.
        if o.modelwidths.is_empty() {
            o.modelwidths.push(if o.compress { 16 } else { 22 });
        }
    }
    if !has("nomargin") && (bare("margin") || margin.is_some()) {
        if let Some(text) = margin.filter(|text| !matches!(text.as_str(), "u" | "c" | "p")) {
            return Err(SessionError::syntax(format!("margin({text}) not allowed")));
        }
        o.margin = true;
        o.margin_esttab_defaults = !is_estout && (bare("margin") || !margin_is_empty);
    }
    let format = options.iter().find(|(name, _)| FORMATS.contains(name));
    o.format_option = format.map(|(name, _)| *name);
    o.format = match (o.format_option, style) {
        (Some("tab"), _) => Format::Tab,
        (Some("csv"), _) => Format::Csv,
        (Some("tex" | "booktabs"), _) => Format::Tex,
        (Some("rtf"), _) => Format::Rtf,
        (Some("html"), _) => Format::Html,
        (Some(_), _) => Format::Fixed,
        (None, Some("tex")) if is_estout => Format::Tex,
        (None, Some("tab")) if is_estout => Format::Tab,
        (None, Some(style)) if is_estout => {
            o.lines = (style != "smcl").then_some(false);
            Format::Fixed
        }
        (None, _) if is_estout => match using {
            Some(_) => Format::Tab,
            None => Format::Fixed,
        },
        (None, style) => {
            let file = Path::new(using.unwrap_or_default());
            match file.extension().and_then(|e| e.to_str()) {
                Some("csv") => Format::Csv,
                Some("tex") => Format::Tex,
                Some("rtf") => Format::Rtf,
                Some("html" | "htm") => Format::Html,
                _ if style == Some("tex") => Format::Tex,
                _ => Format::Fixed,
            }
        }
    };
    let delimited = matches!(o.format, Format::Csv | Format::Tab);
    if o.abs && o.unstack || o.stardetach && o.onecell {
        return Err(SessionError::not_implemented(
            "esttab, abs unstack and stardetach onecell",
        ));
    }
    if is_matrix && !delimited && o.modelwidths.len() > 1 {
        return Err(SessionError::not_implemented(
            "several widths in modelwidth() for a matrix",
        ));
    }
    let is_text = matches!(o.format, Format::Fixed | Format::Csv);
    let is_drawn = match (o.format_option, style) {
        (None, Some("html")) => !is_text,
        (Some("smcl"), Some(_)) | (Some(_), Some("smcl")) => false,
        (Some("csv" | "tab"), Some("fixed" | "tex")) => false,
        (Some("fixed"), Some("tex")) => false,
        (Some(format), Some("html")) => matches!(format, "html" | "rtf"),
        _ => true,
    };
    if !is_drawn {
        return Err(SessionError::not_implemented(
            "this style() is not implemented for this format",
        ));
    }
    if let Some(name) = ["scsv", "equations"].into_iter().find(|name| has(name)) {
        return Err(SessionError::not_implemented(format!(
            "option `{name}` is not implemented"
        )));
    }
    Ok(o)
}

fn without_suboptions<'a>(option: &str, arg: &'a str) -> Result<&'a str, SessionError> {
    let (list, suboptions) = split_options(arg);
    if list.len() < arg.len() || !suboptions.is_empty() {
        return Err(SessionError::syntax(format!(
            "{option}() does not allow suboptions"
        )));
    }
    Ok(list)
}

/// `main(b 4)`: the statistic and its format; what follows has no effect.
fn parse_statistic(arg: &str) -> Result<(String, Vec<NumFmt>), SessionError> {
    let mut words = words(&unquote(arg))?.into_iter();
    let stat = words.next().unwrap_or_default();
    let fmt = words.next().map(|word| parse_fmt(&word)).transpose()?;
    Ok((stat, fmt.into_iter().collect()))
}

fn parse_widths(name: &str, arg: &str) -> Result<Vec<usize>, SessionError> {
    let list = crate::runtime::control_flow::expand_numlist(arg)?;
    let widths = list
        .iter()
        .map(|width| parse_width(name, &width.to_string()));
    widths.collect()
}

fn parse_width(name: &str, arg: &str) -> Result<usize, SessionError> {
    let invalid = |rc| SessionError::runtime(rc, format!("invalid {name}({arg})"));
    let width: i64 = arg.parse().map_err(|_| invalid(121))?;
    usize::try_from(width).map_err(|_| invalid(125))
}

fn parse_rename(raw: &str) -> Result<Vec<(String, String)>, SessionError> {
    let words = words(raw)?;
    if !words.len().is_multiple_of(2) {
        return Err(SessionError::syntax("rename() requires old/new name pairs"));
    }
    let mut pairs = text_pairs(&words);
    pairs.retain(|(old, new)| !old.is_empty() || !new.is_empty());
    let is_name = |(old, new): &(String, String)| {
        !old.is_empty() && !old.ends_with(':') && !new.is_empty() && !new.contains(':')
    };
    match pairs.iter().find(|pair| !is_name(pair)) {
        Some((old, new)) => Err(SessionError::syntax(format!(
            "invalid rename() pair '{old}' '{new}'"
        ))),
        None => Ok(pairs),
    }
}

/// `refcat(coef "label" ... [, label(text) nolabel below])`.
fn parse_refcat(raw: &str) -> Result<RefCat, SessionError> {
    let (main, sub) = split_options(raw);
    let mut label = "ref.".to_string();
    let mut below = false;
    for opt in parse_options(sub)? {
        let l = opt.name.to_ascii_lowercase();
        if opt_is(&l, "nolabel", 3) {
            label.clear();
        } else if opt_is(&l, "label", 3) {
            label = joined_words(opt.arg.as_deref().unwrap_or(""))?;
        } else if opt_is(&l, "below", 1) {
            below = true;
        } else {
            return Err(SessionError::syntax(format!(
                "refcat() suboption {} not allowed",
                opt.name
            )));
        }
    }
    let toks = words(main)?;
    let mut entries = Vec::new();
    for pair in toks.chunks_exact(2) {
        entries.push((pair[0].clone(), pair[1].clone()));
    }
    Ok(RefCat {
        entries,
        label,
        below,
    })
}

/// `indicate(name = coefs)` or `indicate("name = coefs" coef ...)`, each with `, labels(yes no)`.
/// One `=` outside quotes makes a single group of the whole text.
fn parse_indicate(raw: &str) -> Result<Vec<IndicateGroup>, SessionError> {
    let (main, sub) = split_options(raw);
    let mut texts = None;
    for opt in parse_options(sub)? {
        if !opt_is(&opt.raw_name, "labels", 1) || opt.arg.is_none() || texts.is_some() {
            return Err(SessionError::option_not_allowed(&opt.raw_name));
        }
        let mut labels = words(opt.arg.as_deref().unwrap_or_default())?.into_iter();
        let mut label = || labels.next().unwrap_or_default();
        texts = Some(match opt.is_given() {
            true => (label(), label()),
            false => ("Yes".to_string(), "No".to_string()),
        });
    }
    let (yes, no) = texts.unwrap_or_else(|| ("Yes".to_string(), "No".to_string()));
    let groups = match named_group(main)? {
        Some(group) => vec![group],
        None => (words(main)?.into_iter())
            .map(|text| {
                let coefs = || text.split_whitespace().map(str::to_string).collect();
                Ok(named_group(&text)?.unwrap_or_else(|| (text.trim().to_string(), coefs())))
            })
            .collect::<Result<_, SessionError>>()?,
    };
    let group = |(label, patterns)| IndicateGroup {
        label,
        patterns,
        yes: yes.clone(),
        no: no.clone(),
    };
    Ok(groups.into_iter().map(group).collect())
}

/// The name and the coefficients of `name = coefs` if its `=` stands outside quotes. The name keeps
/// its quotes, but not those at its start.
fn named_group(text: &str) -> Result<Option<(String, Vec<String>)>, SessionError> {
    let mut rest = text;
    let coefs = loop {
        let Some(at) = rest.find(['=', '"', '`']) else {
            return Ok(None);
        };
        match quoted(&rest[at..])? {
            Some((_, after)) => rest = after,
            None if rest[at..].starts_with('=') => break &rest[at + 1..],
            None => rest = &rest[at + 1..],
        }
    };
    let mut name = text[..text.len() - coefs.len() - 1].trim_start();
    let mut parts = Vec::new();
    while let Some((part, after)) = quoted(name)? {
        parts.push(part);
        name = after.trim_start();
    }
    parts.extend(Some(name).filter(|name| !name.is_empty()));
    let coefs = words(coefs)?;
    if coefs.is_empty() {
        return Err(SessionError::runtime(101, "varlist required"));
    }
    Ok(Some((parts.join(" "), coefs)))
}

fn unquote(raw: &str) -> String {
    let t = raw.trim();
    if let Some(inner) = t.strip_prefix("`\"").and_then(|s| s.strip_suffix("\"'")) {
        return inner.to_string();
    }
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') && !t[1..t.len() - 1].contains('"') {
        return t[1..t.len() - 1].to_string();
    }
    t.to_string()
}

/// The words of a list in an option: blanks end a word, but not within `"..."` or `` `"..."' ``, whose
/// quotes go. Parentheses do not hold words together: `mtitles(A (b c))` has three.
pub(crate) fn words(raw: &str) -> Result<Vec<String>, SessionError> {
    split_words(raw, false)
}

/// The words at the head of a call, where `matrix(M, fmt(2 3))` is one.
fn head_words(raw: &str) -> Result<Vec<String>, SessionError> {
    split_words(raw, true)
}

fn split_words(raw: &str, in_parentheses: bool) -> Result<Vec<String>, SessionError> {
    let mut out = Vec::new();
    let mut rest = raw.trim_start();
    while !rest.is_empty() {
        let (word, after) = quoted(rest)?.unwrap_or_else(|| {
            let mut depth = 0usize;
            let end = rest.find(|c: char| {
                match c {
                    '(' if in_parentheses => depth += 1,
                    ')' => depth = depth.saturating_sub(1),
                    _ => {}
                }
                c.is_whitespace() && depth == 0
            });
            rest.split_at(end.unwrap_or(rest.len()))
        });
        out.push(word.to_string());
        rest = after.trim_start();
    }
    Ok(out)
}

/// The text in the quotes at the start of `raw`, if it starts with some, and what follows them.
fn quoted(raw: &str) -> Result<Option<(&str, &str)>, SessionError> {
    if let Some(inner) = raw.strip_prefix("`\"") {
        let mut depth = 1usize;
        for (at, _) in inner.match_indices('"') {
            if inner[..at].ends_with('`') {
                depth += 1;
            } else if inner[at + 1..].starts_with('\'') {
                depth -= 1;
            }
            if depth == 0 {
                return Ok(Some((&inner[..at], &inner[at + 2..])));
            }
        }
        return Err(SessionError::syntax("unmatched compound quote"));
    }
    let Some(inner) = raw.strip_prefix('"') else {
        return Ok(None);
    };
    let parts = inner.split_once('"');
    let parts = parts.ok_or_else(|| SessionError::syntax("unmatched quote"))?;
    Ok(Some(parts))
}

/// `prehead(...)`-style text: one line per quoted string, or the raw text as one line.
fn text_lines(raw: &str) -> Result<Vec<String>, SessionError> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(Vec::new());
    }
    if t.starts_with('"') || t.starts_with("`\"") {
        return words(t);
    }
    Ok(vec![t.to_string()])
}

fn parse_fmts(raw: &str) -> Result<Vec<NumFmt>, SessionError> {
    let mut out = Vec::new();
    for tok in words(raw)? {
        for word in tok.split_whitespace() {
            out.push(parse_fmt(word)?);
        }
    }
    if out.is_empty() {
        return Err(SessionError::syntax(format!(
            "invalid format `{}`",
            raw.trim()
        )));
    }
    Ok(out)
}

fn parse_fmt(raw: &str) -> Result<NumFmt, SessionError> {
    let t = raw.trim().trim_matches('"');
    if let Ok(d) = t.parse::<usize>() {
        return Ok(NumFmt::Fixed(d));
    }
    let lower = t.to_ascii_lowercase();
    if lower == "gc" {
        return Ok(NumFmt::Digits {
            width: 9,
            decimals: 0,
            comma: true,
        });
    }
    if matches!(lower.as_str(), "g" | "s") {
        return Ok(NumFmt::General);
    }
    if let Some(rest) = lower.strip_prefix('a')
        && let Ok(sig) = rest.parse::<usize>()
    {
        return Ok(NumFmt::Auto(sig));
    }
    if let Some(rest) = lower.strip_suffix("fc")
        && !rest.starts_with('%')
        && let Ok(d) = rest.parse::<usize>()
    {
        return Ok(NumFmt::StataFixed {
            width: 9,
            decimals: d,
            comma: true,
        });
    }
    if let Some(rest) = lower.strip_suffix('f')
        && !rest.starts_with('%')
        && let Ok(d) = rest.parse::<usize>()
    {
        return Ok(NumFmt::Fixed(d));
    }
    if t.starts_with('%') {
        if !is_valid_estout_stata_fmt(t) {
            return Err(SessionError::runtime(120, format!("invalid %fmt `{t}`")));
        }
        if let Some(body) = lower.strip_prefix('%') {
            if body.ends_with('s') {
                return Ok(NumFmt::General);
            }
            let comma = body.ends_with('c');
            let body = body.trim_end_matches('c');
            if let Some(core) = body.strip_suffix('g') {
                let core = core.trim_start_matches('-').trim_start_matches('0');
                if let Some((w, d)) = core.split_once('.').or_else(|| core.split_once(','))
                    && let (Ok(width), Ok(decimals)) = (w.parse::<usize>(), d.parse::<usize>())
                {
                    return Ok(NumFmt::Digits {
                        width,
                        decimals,
                        comma,
                    });
                }
                return Ok(NumFmt::General);
            }
            if let Some(core) = body.strip_suffix('f') {
                let core = core.trim_start_matches('-').trim_start_matches('0');
                if let Some((w, dec)) = core.split_once('.').or_else(|| core.split_once(','))
                    && let (Ok(width), Ok(decimals)) = (w.parse::<usize>(), dec.parse::<usize>())
                {
                    return Ok(NumFmt::StataFixed {
                        width,
                        decimals,
                        comma,
                    });
                }
            }
            if let Some(core) = body.strip_suffix('e') {
                let core = core.trim_start_matches('-').trim_start_matches('0');
                if let Some((w, dec)) = core.split_once('.').or_else(|| core.split_once(','))
                    && let (Ok(width), Ok(decimals)) = (w.parse::<usize>(), dec.parse::<usize>())
                {
                    return Ok(NumFmt::StataExp { width, decimals });
                }
            }
        }
        return Ok(NumFmt::General);
    }
    Err(SessionError::syntax(format!("invalid format `{t}`")))
}

/// The levels of `star()` or `starlevels()`, which stand in falling order (`ordered`) in `esttab`.
fn parse_starlevels(raw: &str, ordered: bool) -> Result<Vec<StarLevel>, SessionError> {
    let toks = words(raw)?;
    if toks.len() % 2 != 0 {
        return Err(SessionError::syntax("star() requires symbol/level pairs"));
    }
    let mut out: Vec<StarLevel> = Vec::new();
    for pair in toks.chunks(2) {
        let invalid = |rc| SessionError::runtime(rc, format!("invalid star level `{}`", pair[1]));
        let threshold: f64 = pair[1].parse().map_err(|_| invalid(7))?;
        let is_lower = out.last().is_none_or(|last| threshold < last.threshold);
        if !(threshold > 0.0 && threshold <= 1.0) || (ordered && !is_lower) {
            return Err(invalid(198));
        }
        out.push(StarLevel {
            symbol: pair[0].clone(),
            threshold,
            text: pair[1].clone(),
        });
    }
    Ok(out)
}

fn default_stars() -> Vec<StarLevel> {
    let levels = [
        ("*", 0.05, "0.05"),
        ("**", 0.01, "0.01"),
        ("***", 0.001, "0.001"),
    ];
    let level = |(symbol, threshold, text): (&str, f64, &str)| StarLevel {
        symbol: symbol.to_string(),
        threshold,
        text: text.to_string(),
    };
    levels.into_iter().map(level).collect()
}

fn parse_stats(raw: &str) -> Result<Vec<StatRow>, SessionError> {
    let (main, sub) = split_options(raw);
    let mut names: Vec<String> = Vec::new();
    // Black-box Stata 19.5: primary `stats(names, ...)` list rejects quoted tokens with r(7),
    // while `star("N r2")` parses quoted lists via `parse_stats_star_arg`.
    for word in main.split_whitespace() {
        validate_estout_stat_name(word)?;
        names.push(word.to_string());
    }
    let mut fmts: Vec<NumFmt> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    let mut no_labels = false;
    let mut lbl_prefix: Option<String> = None;
    let mut lbl_suffix: Option<String> = None;
    let mut layouts: Vec<String> = Vec::new();
    let mut star_names: HashSet<String> = HashSet::new();
    let mut seen_sub = std::collections::HashSet::new();
    for s in parse_options(sub)? {
        let raw_n = s.raw_name.as_str();
        if opt_is(raw_n, "fmt", 1) {
            if !seen_sub.insert("fmt") {
                return Err(SessionError::syntax(
                    "stats(): option fmt() specified more than once",
                ));
            }
            let arg = s
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("stats(..., fmt()) requires formats"))?;
            for t in words(arg)? {
                for w in t.split_whitespace() {
                    fmts.push(parse_fmt(w)?);
                }
            }
        } else if opt_is(raw_n, "labels", 1) {
            if !seen_sub.insert("labels") {
                return Err(SessionError::syntax(
                    "stats(): option labels() specified more than once",
                ));
            }
            let arg = s
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("stats(..., labels()) requires labels"))?;
            let own = Labels::parse(arg, &[], &[])?;
            lbl_prefix = own.text("prefix")?;
            lbl_suffix = own.text("suffix")?;
            no_labels = own.none;
            labels = own.names;
        } else if opt_is(raw_n, "layout", 3) {
            if !seen_sub.insert("layout") {
                return Err(SessionError::syntax(
                    "stats(): option layout() specified more than once",
                ));
            }
            let arg = s
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("stats(..., layout()) requires an argument"))?;
            layouts = words(arg)?;
        } else if opt_is(raw_n, "star", 1) {
            if !seen_sub.insert("star") {
                return Err(SessionError::syntax(
                    "stats(): option star specified more than once",
                ));
            }
            let parsed = parse_stats_star_arg(s.arg.as_deref())?;
            if parsed.is_empty() {
                if let Some(first) = names.first() {
                    star_names.insert(first.clone());
                }
            } else {
                for sname in parsed {
                    if !names.contains(&sname) {
                        names.push(sname.clone());
                    }
                    star_names.insert(sname);
                }
            }
        } else if opt_is(raw_n, "pchar", 2) {
            if !seen_sub.insert("pchar") {
                return Err(SessionError::syntax(
                    "stats(): option pchar() specified more than once",
                ));
            }
            if s.arg.is_none() {
                return Err(SessionError::syntax(
                    "stats(..., pchar()) requires an argument",
                ));
            }
        } else {
            return Err(SessionError::syntax(format!(
                "stats(): option {} not allowed",
                s.raw_name
            )));
        }
    }
    // An empty label is no label: the row has the name of the statistic.
    let label_at = |i: usize| match no_labels {
        true => Some(String::new()),
        false => labels.get(i).filter(|l| !l.is_empty()).cloned(),
    };
    let apply_pre_suf = |base: Option<String>, fallback_name: &str| -> Option<String> {
        if lbl_prefix.is_some() || lbl_suffix.is_some() {
            let inner = base.unwrap_or_else(|| fallback_name.to_string());
            Some(format!(
                "{}{inner}{}",
                lbl_prefix.as_deref().unwrap_or(""),
                lbl_suffix.as_deref().unwrap_or("")
            ))
        } else {
            base
        }
    };
    // Each element of `layout()` is a row, its words are the cells side by side, and each `@` takes
    // the next statistic.
    let fmt_at = |i: usize| fmts.get(i).or(fmts.last()).copied();
    let mut rows = Vec::new();
    let mut stat_idx = 0usize;
    for (row_idx, lay) in layouts.iter().enumerate() {
        let mut cells = Vec::new();
        for text in words(lay)? {
            let first = stat_idx;
            stat_idx = names.len().min(first + text.matches('@').count());
            let stats = (first..stat_idx).map(|i| (names[i].clone(), fmt_at(i)));
            let stats = stats.collect();
            cells.push(LayoutCell { text, stats });
        }
        if cells.is_empty() {
            cells.push(LayoutCell::default());
        }
        let own_names = |cell: &LayoutCell| {
            let names = cell.stats.iter().map(|(name, _)| name.clone());
            cell.filled(names, "")
        };
        let default_label = cells.iter().map(own_names).collect::<Vec<_>>().join(" ");
        let first = cells.iter().flat_map(|cell| &cell.stats).next().cloned();
        let (name, fmt) = first.unwrap_or_default();
        rows.push(StatRow {
            label: apply_pre_suf(label_at(row_idx).or(Some(default_label)), &name),
            fmt,
            layout_cells: cells,
            default_obs: false,
            star: star_names.contains(&name),
            star_names: star_names.clone(),
            name,
        });
    }
    let mut row_idx = rows.len();
    while stat_idx < names.len() {
        let rname = names[stat_idx].clone();
        let label = apply_pre_suf(label_at(row_idx), &rname);
        let row_star = star_names.contains(&rname);
        rows.push(StatRow {
            name: rname,
            label,
            fmt: fmt_at(stat_idx),
            layout_cells: Vec::new(),
            default_obs: false,
            star: row_star,
            star_names: HashSet::new(),
        });
        stat_idx += 1;
        row_idx += 1;
    }
    Ok(rows)
}

fn parse_mgroups(raw: &str) -> Result<Mgroups, SessionError> {
    let (main, sub) = split_options(raw);
    let mut g = Mgroups {
        labels: words(main)?,
        ..Mgroups::default()
    };
    for s in parse_options(sub)? {
        let l = s.name.to_ascii_lowercase();
        let a = s.arg.as_deref().unwrap_or("");
        match l.as_str() {
            _ if opt_is(&l, "pattern", 3) => {
                g.pattern = a.split_whitespace().map(|t| t != "0").collect();
            }
            _ if opt_is(&l, "prefix", 4) => g.prefix = joined_words(a)?,
            _ if opt_is(&l, "suffix", 4) => g.suffix = joined_words(a)?,
            "span" => g.span = true,
            _ if opt_is(&l, "erepeat", 4) => g.erepeat = Some(joined_words(a)?),
            "lhs" => g.lhs = Some(joined_words(a)?),
            _ if opt_is(&l, "begin", 3) => g.begin = text_lines(a)?,
            _ if opt_is(&l, "end", 1) => g.end = text_lines(a)?,
            _ if opt_is(&l, "replace", 3) => g.replace = true,
            "none" => g.none = true,
            _ => {
                return Err(SessionError::not_implemented(format!(
                    "mgroups() suboption {}",
                    s.name
                )));
            }
        }
    }
    Ok(g)
}

fn parse_cells(raw: &str) -> Result<Vec<Vec<Cell>>, SessionError> {
    fn cell(item: CellItem) -> Result<Cell, SessionError> {
        Ok(Cell {
            stat: item.stat,
            label: item.label,
            fmts: item.fmt.as_deref().map_or(Ok(Vec::new()), parse_fmts)?,
            star: item.star,
            par: item.par,
            ci_sep: item.ci_sep,
            scope: item.scope,
            joined: item
                .joined
                .into_iter()
                .map(cell)
                .collect::<Result<_, _>>()?,
        })
    }
    let rows = parse_cell_rows(raw)?.into_iter();
    rows.map(|row| row.into_iter().map(cell).collect())
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Model data
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Model {
    name: String,
    /// Original stored model name (preserved across [`Model::unstacked`], whereas `name` becomes
    /// the equation name for `r(coefs)`/`r(stats)` stripes).
    orig_name: String,
    store: ReturnStore,
    /// The model's own coefficients, `(equation, display term)` in `e(b)` order (base/omitted
    /// flags stripped; `""` = unnamed equation).
    own: Vec<(String, String)>,
    /// The model's equations in order of appearance.
    eqs: Vec<String>,
    /// Table coefficient key -> the model's own `(equation, term)` (set by [`align_models`]).
    keys: HashMap<String, (String, String)>,
    /// Own `(equation, term)` -> column index in `e(b)` (when present).
    b_index: HashMap<(String, String), usize>,
    /// `unstack`: this column shows only this equation of the stored results; its own
    /// coefficients then live in the unnamed equation.
    unstack_eq: Option<String>,
    /// Own coefficients flagged omitted (`o.`) / base level (`#b.`) in `e(b)`.
    omitted: HashSet<(String, String)>,
    base: HashSet<(String, String)>,
    /// Own coefficients whose cells are blank (`noomitted` / `nobaselevels`).
    suppressed: HashSet<(String, String)>,
    /// Whether this model column reports exponentiated coefficients (`eform` / `eform(1 0)`).
    eform: bool,
    /// True when `transform()` was specified (overrides built-in `eform` numeric transform).
    has_transform: bool,
    /// Pre-evaluated `transform()` overrides keyed by own `(equation, term)`.
    transformed: HashMap<(String, String), TransformedCell>,
    /// Term labels flagged discrete (`1`) under `margin`.
    discrete_terms: HashSet<String>,
    /// The columns of the matrices of `store` that were looked at.
    columns: RefCell<HashMap<String, Rc<Columns>>>,
}

/// Where a matrix has each coefficient, in order if it has it more than once.
#[derive(Debug, Default)]
struct Columns {
    /// By equation and display term.
    of_equation: HashMap<(String, String), Vec<usize>>,
    /// By display term in all equations.
    of_any: HashMap<String, Vec<usize>>,
    /// Whether no equation has a name.
    is_unnamed: bool,
}

impl Columns {
    fn of(stripes: &[(String, String)]) -> Self {
        let mut columns = Self {
            is_unnamed: stripes.iter().all(|(eq, _)| norm_eq(eq).is_empty()),
            ..Self::default()
        };
        for (j, (eq, term)) in stripes.iter().enumerate() {
            let term = strip_flags(term);
            columns.of_any.entry(term.clone()).or_default().push(j);
            let name = (norm_eq(eq).to_string(), term);
            columns.of_equation.entry(name).or_default().push(j);
        }
        columns
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum StatVal {
    Finite(f64),
    Dot,
    Blank,
}

impl StatVal {
    fn as_finite(self) -> Option<f64> {
        match self {
            Self::Finite(v) => Some(v),
            Self::Dot | Self::Blank => None,
        }
    }

    fn from_cell(cell: Option<&MatrixCell>) -> Self {
        match cell {
            Some(MatrixCell::Finite(v)) if v.is_finite() => Self::Finite(*v),
            Some(MatrixCell::Missing(StataMissing::Z)) => Self::Blank,
            _ => Self::Dot,
        }
    }
}

/// Stata's unnamed equation is `__` or `_`; it is stored as `""`.
pub(crate) fn norm_eq(eq: &str) -> &str {
    if matches!(eq, "_" | "__") { "" } else { eq }
}

impl Model {
    fn new(
        name: String,
        mut store: ReturnStore,
        cells: &[Vec<Cell>],
        rename_pairs: &[(String, String)],
        main: Option<&str>,
        margin: bool,
    ) -> Self {
        let mut own = Vec::new();
        let mut eqs: Vec<String> = Vec::new();
        let mut b_index = HashMap::new();
        let mut omitted = HashSet::new();
        let mut base = HashSet::new();
        // Capture pre-rename omitted/base flags so `noomitted` / `nobaselevels` still fire on
        // renamed coefficients like `rename(0b.g g0)` or `rename(xdup xx)` (matching Stata 19.5).
        let pre_flags: Vec<(bool, bool)> = store
            .get_matrix("b")
            .or_else(|| {
                let mut leaves = cells.iter().flatten().flat_map(TableCell::leaves);
                leaves.find_map(|c| store.get_matrix(&c.stat))
            })
            .map(|m| m.col_stripes.iter().map(|(_, t)| term_flags(t)).collect())
            .unwrap_or_default();
        apply_rename_to_store(&mut store, rename_pairs, main);
        let discrete_terms = if margin {
            apply_margin_to_store(&mut store)
        } else {
            HashSet::new()
        };
        let source = store.get_matrix("b").cloned().or_else(|| {
            let mut leaves = cells.iter().flatten().flat_map(TableCell::leaves);
            leaves.find_map(|c| store.get_matrix(&c.stat).cloned())
        });
        // A term repeated within an equation (`regress y x x` posts `x` and `o.x`) is a
        // separate coefficient per occurrence (see [`occurrence_key`]).
        let mut seen: HashMap<(String, String), usize> = HashMap::new();
        if let Some(m) = source {
            for (j, (eq, term)) in m.col_stripes.iter().enumerate() {
                let stripped = (norm_eq(eq).to_string(), strip_flags(term));
                let occurrence = seen.entry(stripped.clone()).or_insert(0);
                let key = (stripped.0, occurrence_key(&stripped.1, *occurrence));
                *occurrence += 1;
                let (is_omitted, is_base) = pre_flags
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| term_flags(term));
                if is_omitted {
                    omitted.insert(key.clone());
                }
                if is_base {
                    base.insert(key.clone());
                }
                if !eqs.contains(&key.0) {
                    eqs.push(key.0.clone());
                }
                if !b_index.contains_key(&key) {
                    b_index.insert(key.clone(), j);
                    own.push(key);
                }
            }
        }
        Self {
            orig_name: name.clone(),
            name,
            store,
            own,
            eqs,
            keys: HashMap::new(),
            b_index,
            unstack_eq: None,
            omitted,
            base,
            suppressed: HashSet::new(),
            eform: false,
            has_transform: false,
            transformed: HashMap::new(),
            discrete_terms,
            columns: RefCell::default(),
        }
    }

    /// `noomitted` / `nobaselevels`: blank this model's flagged cells (black-box estout 3.34:
    /// the cell of an omitted `o.z` is empty while another model's estimate of `z` prints).
    fn suppress_flagged(&mut self, noomitted: bool, nobaselevels: bool) {
        self.suppressed = self
            .own
            .iter()
            .filter(|k| {
                (noomitted && self.omitted.contains(*k)) || (nobaselevels && self.base.contains(*k))
            })
            .cloned()
            .collect();
    }

    /// Whether the table coefficient is present in this model but flagged in `set`.
    fn flagged(&self, set: &HashSet<(String, String)>, coef: &str) -> bool {
        self.keys.get(coef).is_some_and(|k| set.contains(k))
    }

    /// `unstack`: one column (model) per equation, titled by the equation name.
    /// Even a single-equation model with an explicit non-empty equation name (e.g. `p-value` from
    /// `matrix coleq`) takes its equation name as the unstacked column title and restricts
    /// auxiliary-matrix lookups to that equation.
    fn unstacked(self, drop_empty_suppressed: bool) -> Vec<Self> {
        if self.eqs.is_empty() || (self.eqs.len() == 1 && self.eqs[0].is_empty()) {
            return vec![self];
        }
        let all_parts: Vec<Self> = self
            .eqs
            .iter()
            .map(|eq| {
                let mut own = Vec::new();
                let mut b_index = HashMap::new();
                let mut omitted = HashSet::new();
                let mut base = HashSet::new();
                let mut suppressed = HashSet::new();
                let mut transformed = HashMap::new();
                for (e, t) in &self.own {
                    if e != eq {
                        continue;
                    }
                    let clean = term_label(t).to_string();
                    let new_key = (String::new(), clean);
                    if own.contains(&new_key) {
                        continue;
                    }
                    let old_key = (e.clone(), t.clone());
                    own.push(new_key.clone());
                    if let Some(&j) = self.b_index.get(&old_key) {
                        b_index.insert(new_key.clone(), j);
                    }
                    if self.omitted.contains(&old_key) {
                        omitted.insert(new_key.clone());
                    }
                    if self.base.contains(&old_key) {
                        base.insert(new_key.clone());
                    }
                    if self.suppressed.contains(&old_key) {
                        suppressed.insert(new_key.clone());
                    }
                    if let Some(&tc) = self.transformed.get(&old_key) {
                        transformed.insert(new_key, tc);
                    }
                }
                Self {
                    name: eq.clone(),
                    orig_name: self.orig_name.clone(),
                    store: self.store.clone(),
                    own,
                    eqs: vec![String::new()],
                    keys: HashMap::new(),
                    b_index,
                    unstack_eq: Some(eq.clone()),
                    omitted,
                    base,
                    suppressed,
                    eform: self.eform,
                    has_transform: self.has_transform,
                    transformed,
                    discrete_terms: self.discrete_terms.clone(),
                    columns: RefCell::default(),
                }
            })
            .collect();
        if drop_empty_suppressed {
            let kept: Vec<Self> = all_parts
                .iter()
                .filter(|p| p.own.iter().any(|k| !p.suppressed.contains(k)))
                .cloned()
                .collect();
            if !kept.is_empty() {
                return kept;
            }
        }
        all_parts
    }

    fn matrix_value(&self, matrix: &str, coef: &str) -> Option<StatVal> {
        let m = self.store.get_matrix(matrix)?;
        let (eq, key) = self.keys.get(coef)?;
        let eq = self.unstack_eq.as_ref().unwrap_or(eq);
        let (term, occurrence) = split_occurrence(key);
        let columns = self.columns_of(matrix, m);
        let nth = |places: Option<&Vec<usize>>| places?.get(occurrence).copied();
        let name = (eq.clone(), term.to_string());
        let col = nth(columns.of_equation.get(&name)).or_else(|| {
            if self.unstack_eq.is_some() {
                // Under `unstack`, only fall back when the auxiliary matrix has no named
                // equations at all; never pull a value from a different equation (e.g. a leftover
                // `e(sd)` from an earlier `estpost tabstat`).
                nth(columns.of_any.get(term).filter(|_| columns.is_unnamed))
            } else {
                // A single-equation model's auxiliary matrices may name the equation differently.
                nth(columns.of_any.get(term).filter(|_| self.eqs.len() <= 1))
            }
        })?;
        Some(StatVal::from_cell(m.values.get(col)))
    }

    /// The columns of `m`, the matrix `name` of the stored results.
    fn columns_of(&self, name: &str, m: &StataMatrix) -> Rc<Columns> {
        let mut known = self.columns.borrow_mut();
        if let Some(columns) = known.get(name) {
            return Rc::clone(columns);
        }
        let columns = Rc::new(Columns::of(&m.col_stripes));
        known.insert(name.to_string(), Rc::clone(&columns));
        columns
    }

    fn b(&self, coef: &str) -> Option<f64> {
        self.matrix_value("b", coef).and_then(StatVal::as_finite)
    }

    /// `Some(StatVal::Dot)` = statistic defined for this model but missing for the coefficient;
    /// `Some(StatVal::Blank)` = Stata `.z` blank cell.
    fn se(&self, coef: &str) -> Option<StatVal> {
        if let Some(v) = self.matrix_value("se", coef) {
            return Some(v);
        }
        let v = self.store.get_matrix("V")?;
        let j = *self.b_index.get(self.keys.get(coef)?)?;
        if matches!(
            v.values.get(j * v.cols + j),
            Some(MatrixCell::Missing(StataMissing::Z))
        ) {
            return Some(StatVal::Blank);
        }
        let var = cell_f64(v.values.get(j * v.cols + j));
        Some(
            var.filter(|x| *x > 0.0)
                .map_or(StatVal::Dot, |x| StatVal::Finite(x.sqrt())),
        )
    }

    fn t(&self, coef: &str) -> Option<StatVal> {
        if let Some(v) = self.matrix_value("t", coef) {
            return Some(v);
        }
        let se = self.se(coef)?;
        if se == StatVal::Blank {
            return Some(StatVal::Blank);
        }
        Some(match (self.b(coef), se.as_finite()) {
            (Some(b), Some(se)) if se > 0.0 => StatVal::Finite(b / se),
            _ => StatVal::Dot,
        })
    }

    fn p(&self, coef: &str) -> Option<StatVal> {
        if let Some(v) = self.matrix_value("p", coef) {
            return Some(v);
        }
        let t = self.t(coef)?;
        if t == StatVal::Blank {
            return Some(StatVal::Blank);
        }
        Some(t.as_finite().map_or(StatVal::Dot, |tv| {
            StatVal::Finite(two_sided_p(tv, self.df_r()))
        }))
    }

    fn df_r(&self) -> Option<f64> {
        residual_df(&self.store)
    }

    fn has_coef(&self, coef: &str) -> bool {
        self.keys.contains_key(coef)
    }

    /// Value of a cell statistic: `None` = vacant (statistic undefined for the model or the
    /// coefficient absent), `Some(StatVal::Blank)` = `.z` blank cell, `Some(StatVal::Dot)` = `.`.
    fn stat(&self, stat: &str, coef: &str) -> Option<StatVal> {
        if !self.has_coef(coef) || self.flagged(&self.suppressed, coef) {
            return None;
        }
        match stat {
            // `e(b)`-less models (estpost) have no `b` cell.
            "b" => self.matrix_value("b", coef),
            "se" => self.se(coef),
            "t" => self.t(coef),
            "z" if self.store.get_matrix("z").is_none() => self.t(coef),
            "p" => self.p(coef),
            "ci" | "ci_l" | "ci_u" => self.matrix_value("b", coef),
            other => self.matrix_value(other, coef),
        }
    }
}

/// What stands for the dependent variable of a model.
pub(crate) fn depvar_of(store: &ReturnStore) -> &str {
    match store.get_macro("depvar").unwrap_or_default() {
        "" => match store.get_macro("cmd").unwrap_or_default() {
            "proportion" => "Proportion",
            "mean" => "Mean",
            "total" => "Total",
            "ratio" => "Ratio",
            _ => "",
        },
        depvar => depvar,
    }
}

fn cell_f64(cell: Option<&MatrixCell>) -> Option<f64> {
    match cell {
        Some(MatrixCell::Finite(v)) if v.is_finite() => Some(*v),
        _ => None,
    }
}

pub(crate) fn two_sided_p(t: f64, df: Option<f64>) -> f64 {
    if t.is_nan() || df.is_some_and(|d| d.is_nan() || d <= 0.0) {
        return f64::NAN;
    }
    let p = crate::estimation::result::two_sided_tail(t, df);
    if df.is_some() {
        return p;
    }
    // Without `e(df_r)` estout reports `2*(1-normal(|z|))`, cancellation included (black-box:
    // `z = 5` gives 5.7330314384707e-7, not 5.7330314375839e-7; `z = 9` gives 0).
    2.0 * (1.0 - (1.0 - 0.5 * p))
}

/// Strip base/omitted factor flags from every `#`-joined atom (`1b.g` -> `1.g`, `o.x` -> `x`).
/// `(omitted, base level)` flags of an `e(b)` column term (`o.x`, `2o.g`, `1b.g`, `1b.g#co.x`).
/// A `bn` level (`1bn.g` from `ibn.g`) is an estimated coefficient, never a base level.
pub(crate) fn term_flags(term: &str) -> (bool, bool) {
    let mut omitted = false;
    let mut base = false;
    for atom in term.split('#') {
        if let Some((prefix, _)) = atom.split_once('.') {
            let digits = prefix.bytes().take_while(u8::is_ascii_digit).count();
            let flags = &prefix[digits..];
            if flags.contains('o')
                && flags
                    .bytes()
                    .all(|b| matches!(b, b'b' | b'n' | b'o' | b'c'))
            {
                omitted = true;
            }
            if digits > 0 && flags.contains('b') && !flags.contains('n') {
                base = true;
            }
        }
    }
    (omitted, base)
}

/// Row key of the `occurrence`-th (0-based) copy of display term `term` within one model's
/// equation: the term itself for the first copy, `term` + `\u{1}` + `occurrence` for a repeat.
///
/// Black-box estout 3.34 under Stata 19.5: `regress y x x` posts `x` and `o.x`, which are two
/// rows both labeled `x`, matched across models by name and occurrence number, so
/// `noomitted` drops only the omitted copy (`regress y w x w x` keeps `w`, `x`, `_cons`).
pub(crate) fn occurrence_key(term: &str, occurrence: usize) -> String {
    if occurrence == 0 {
        term.to_string()
    } else {
        format!("{term}\u{1}{occurrence}")
    }
}

/// Display name of a row key built by [`occurrence_key`].
pub(crate) fn term_label(key: &str) -> &str {
    split_occurrence(key).0
}

/// `(display term, 0-based occurrence)` of a row key built by [`occurrence_key`].
fn split_occurrence(key: &str) -> (&str, usize) {
    match key.split_once('\u{1}') {
        Some((term, n)) => (term, n.parse().unwrap_or(0)),
        None => (key, 0),
    }
}

/// `term` without the flags of base and omitted levels (`1b.g` -> `1.g`, `o.x` -> `x`,
/// `co.x` -> `c.x`, `1b.a#2o.b` -> `1.a#2.b`, `0bn.y@1924bn.year` -> `0.y@1924.year`).
pub(crate) fn strip_flags(term: &str) -> String {
    let strip = |atom: &str| {
        let Some((prefix, var)) = atom.split_once('.') else {
            return atom.to_string();
        };
        let digits = prefix.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 {
            let rest = &prefix[digits..];
            if rest.bytes().all(|b| matches!(b, b'b' | b'n' | b'o')) {
                return format!("{}.{var}", &prefix[..digits]);
            }
            return atom.to_string();
        }
        if split_ts_prefix(atom).is_some() {
            return atom.to_string();
        }
        let cleaned = prefix.replace('o', "");
        match cleaned.is_empty() {
            true => var.to_string(),
            false => format!("{cleaned}.{var}"),
        }
    };
    term.split_inclusive(['#', '@'])
        .map(|atom| match atom.strip_suffix(['#', '@']) {
            Some(own) => strip(own) + &atom[own.len()..],
            None => strip(atom),
        })
        .collect()
}

/// A table coefficient key: the display term, qualified as `eq:term` for a named equation.
pub(crate) fn coef_key(eq: &str, term: &str) -> String {
    if eq.is_empty() {
        term.to_string()
    } else {
        format!("{eq}:{term}")
    }
}

/// Split a coefficient key into `(equation, term)` (terms never contain a colon).
pub(crate) fn split_key(coef: &str) -> (&str, &str) {
    coef.split_once(':').unwrap_or(("", coef))
}

fn coef_matches(pattern: &str, coef: &str) -> bool {
    let (eq, term) = split_key(coef);
    let term = term_label(term);
    let term_matches = |p: &str| crate::commands::wildcard_match(p, term);
    match pattern.split_once(':') {
        // An unqualified pattern matches the term in any equation.
        None => term_matches(pattern),
        // So does `:x`, while `:` alone selects nothing.
        Some(("", pterm)) => term_matches(pterm),
        // `eq:` selects the whole equation; the unnamed equation is `_` or `__` (`?:` is not).
        Some((peq, pterm)) => {
            let is_eq = match eq {
                "" => peq == "_" || crate::commands::wildcard_match(peq, "__"),
                eq => crate::commands::wildcard_match(peq, eq),
            };
            is_eq && (pterm.is_empty() || term_matches(pterm))
        }
    }
}

/// Which rows of a table `pattern` stands for. Black-box: a row that is called `q*` itself
/// (`order(q*)`, `rename(x q*)`) is all that `q*` and `:q*` stand for, and an equation `y*` all that
/// `y*:` and `y*:x` do. In `y:q*` the name stays a wildcard.
pub(crate) fn matcher<'a>(pattern: &'a str, rows: &[String]) -> impl Fn(&str) -> bool + 'a {
    let (eq, name) = split_key(pattern);
    let typed = if eq.is_empty() { name } else { eq };
    let is_as_typed = move |row: &str| {
        let (row_eq, row_name) = split_key(row);
        let own = if eq.is_empty() {
            term_label(row_name)
        } else {
            row_eq
        };
        own == typed
    };
    let is_literal = typed.contains(['*', '?']) && rows.iter().any(|row| is_as_typed(row));
    move |row| coef_matches(pattern, row) && (!is_literal || is_as_typed(row))
}

/// A whole-equation pattern (`eq:`), the one kind of `order()` token that never adds a row.
fn is_whole_equation(token: &str) -> bool {
    token.ends_with(':')
}

/// The names of the models a table shows, `.` for the active results.
fn select_models(session: &StataSession, names: &[String]) -> Result<Vec<String>, SessionError> {
    if names.is_empty() {
        let eststo = crate::estimation::eststo::eststo_names(session);
        return Ok(if eststo.is_empty() {
            vec![".".to_string()]
        } else {
            eststo
        });
    }
    let stored = session.stored_estimate_names();
    let mut selected: Vec<String> = Vec::new();
    for pat in names {
        if pat == "." {
            selected.push(pat.clone());
            continue;
        }
        let pat = if pat == "_all" { "*" } else { pat.as_str() };
        if pat == "*" && names.len() == 1 && stored.is_empty() {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        let before = selected.len();
        selected.extend(
            stored
                .iter()
                .filter(|n| crate::commands::wildcard_match(pat, n))
                .cloned(),
        );
        if selected.len() == before {
            return Err(SessionError::runtime(
                111,
                format!("estimation result {pat} not found"),
            ));
        }
    }
    Ok(selected)
}

/// The models a table shows: their names and copies of their results.
pub(crate) fn model_stores(
    session: &StataSession,
    names: &[String],
) -> Result<Vec<(String, ReturnStore)>, SessionError> {
    let mut out = Vec::new();
    for name in select_models(session, names)? {
        if name != "." {
            let store = session.stored_estimates()[&name].e_returns.clone();
            out.push((name, store));
            continue;
        }
        let e = session.e_returns();
        if e.matrices.is_empty() && e.scalars.is_empty() && e.macros.is_empty() {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        let active = e.get_macro("_estimates_name").unwrap_or(".");
        out.push((active.to_string(), e.clone()));
    }
    Ok(out)
}

/// The option `beta` of `esttab` puts standardized coefficients into `e(beta)` of the models, where
/// a later `cells(beta)` finds them (before, only `regress` has an `e(beta)`, without `_cons`).
/// This happens before `estout` reads the other options, so also when it then refuses one.
pub(crate) fn write_betas(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (Ok(options), Ok((names, _))) = (parse_options(opts_raw), parse_head(main)) else {
        return Ok(());
    };
    let name_of = |o: &ParsedOption| option_name(o, false).ok();
    let own_cells = (options.iter()).any(|o| o.is_given() && name_of(o) == Some("cells"));
    let given = |o: &&ParsedOption| o.arg.as_ref().is_none_or(|a| !a.trim().is_empty());
    let options: Vec<&ParsedOption> = options.iter().filter(given).collect();
    let has = |name: &str| options.iter().any(|o| name_of(o) == Some(name));
    if !has("beta") || esttab_refuses(&options, own_cells) {
        return Ok(());
    }
    if has("main") && !own_cells {
        return Err(SessionError::syntax(
            "options beta and main() may not be combined",
        ));
    }
    if names.len() == 1 && parse_matrix_head_spec(&names[0]).is_ok_and(|m| m.is_some()) {
        return Ok(());
    }
    // Models that do not exist are reported when the table is laid out.
    for name in select_models(session, &names).unwrap_or_default() {
        // The active results and the stored ones they came from are one set of results.
        let active = session.e_returns().get_macro("_estimates_name");
        let active = active.map(str::to_string);
        let is_active = name == "." || active.as_ref() == Some(&name);
        let stored = if name == "." { active } else { Some(name) };
        let slot = stored
            .as_ref()
            .and_then(|n| session.stored_estimates().get(n));
        let (store, esample) = match slot {
            Some(slot) if !is_active => (&slot.e_returns, live_stored_sample(session, slot)),
            _ => {
                let sample = active_beta_sample(session).map(<[bool]>::to_vec);
                (session.e_returns(), sample)
            }
        };
        let Some(beta) = standardized_beta(session, store, esample.as_deref())? else {
            continue;
        };
        if is_active {
            session.e_returns_mut().set_matrix("beta", beta.clone());
        }
        if let Some(slot) = stored.and_then(|n| session.stored_estimates_mut().get_mut(&n)) {
            slot.e_returns.set_matrix("beta", beta);
        }
    }
    Ok(())
}

/// Whether `esttab` itself refuses these options, before it passes anything on to `estout`.
fn esttab_refuses(options: &[&ParsedOption], own_cells: bool) -> bool {
    const SWITCHES: [&str; 11] = [
        "star",
        "constant",
        "parentheses",
        "gaps",
        "lines",
        "depvars",
        "mtitles",
        "numbers",
        "abbrev",
        "notes",
        "type",
    ];
    let mut names: HashSet<&str> = options.iter().map(|o| o.raw_name.as_str()).collect();
    if names.iter().any(|n| opt_is(n, "booktabs", 5)) {
        names.insert("booktabs");
    }
    let count = |list: &[&str]| list.iter().filter(|n| names.contains(*n)).count();
    let both = |full: &str| {
        let short = |n: &str| n.len() > 2 && full.starts_with(n);
        names.iter().any(|n| short(n))
            && names
                .iter()
                .any(|n| n.strip_prefix("no").is_some_and(short))
    };
    let arg = |name: &str| {
        options
            .iter()
            .find(|o| o.raw_name == name)
            .and_then(|o| o.arg.as_deref())
    };
    (count(&["se", "p", "ci", "aux", "z"]) > 1 && !own_cells)
        || count(&[
            "fixed", "tab", "csv", "scsv", "rtf", "html", "tex", "booktabs", "smcl",
        ]) > 1
        || SWITCHES.iter().any(|full| both(full))
        || arg("level").is_some_and(|a| parse_estout_level(a).is_err())
        || arg("scalars").is_some_and(|a| !split_options(a).1.trim().is_empty())
}

/// Whether `old` in `rename()` is the coefficient `term` of an equation. It has no wildcards.
fn is_renamed(old: &str, eq: &str, term: &str) -> bool {
    match old.split_once(':') {
        Some((old_eq, name)) if !old_eq.is_empty() => {
            norm_eq(eq) == norm_eq(old_eq) && term == name
        }
        _ => term == old.trim_start_matches(':'),
    }
}

/// The equation of each model that a table calls `main` (`main_names`).
pub(crate) fn main_equations(
    stores: &[(String, ReturnStore)],
    unstack: bool,
    noomitted: bool,
    nobaselevels: bool,
) -> Vec<Option<String>> {
    let equation = |(eq, term): &(String, String)| {
        let (is_omitted, is_base) = term_flags(term);
        let is_shown = !(noomitted && is_omitted || nobaselevels && is_base);
        (norm_eq(eq).to_string(), is_shown)
    };
    let equations = |(_, store): &(String, ReturnStore)| {
        let stripes = store.get_matrix("b").map(|b| &b.col_stripes[..]);
        stripes.unwrap_or_default().iter().map(equation).collect()
    };
    let names = stores.iter().map(|(name, _)| name.as_str());
    match unstack {
        true => vec![None; stores.len()],
        false => main_names(names, &stores.iter().map(equations).collect::<Vec<_>>()),
    }
}

/// Which of the equations of each model goes by the name `main`, from those of its coefficients and
/// whether the table shows them. Black-box: none does if the models show but one equation between
/// them, or if every model behind the first one shows the first of all (a model without coefficients
/// does not). Else it is the first one of every model, though `noomitted` or `nobaselevels` may have
/// taken all of it away. Of a list that names a model twice, Stata looks at as many models as it has
/// different names (`esttab m1 m1 m2` has no `main`).
pub(crate) fn main_names<'a>(
    names: impl Iterator<Item = &'a str>,
    models: &[Vec<(String, bool)>],
) -> Vec<Option<String>> {
    let count = distinct(names).len();
    let shown = |own: &Vec<(String, bool)>| -> Vec<String> {
        let shown = own.iter().filter(|(_, is_shown)| *is_shown);
        shown.map(|(eq, _)| eq.clone()).collect()
    };
    let shown: Vec<_> = models.iter().map(shown).collect();
    let mut names = shown.iter().flatten();
    let head = names.next();
    let is_single = names.all(|eq| Some(eq) == head);
    let has_head = |own: &Vec<String>| head.is_some_and(|eq| own.contains(eq));
    let is_merged = !is_single && !shown[..count].iter().skip(1).all(has_head);
    let first = |own: &Vec<(String, bool)>| own.first().map(|(eq, _)| eq.clone());
    let first = |own| first(own).filter(|_| is_merged);
    models.iter().map(first).collect()
}

/// Simultaneously rename coefficient stripes across every matrix in `store` per `rename(old new ...)`.
/// Black-box Stata 19.5 (`esttab`/`estout`): simultaneous (not chained), applied before model
/// alignment / `keep()` / `drop()` / `label` / `coeflabels()` while callers snapshot pre-rename
/// omitted/base flags so `noomitted` / `nobaselevels` continue to filter renamed terms. `main` is
/// the equation that goes by that name (`main_equations`).
pub(crate) fn apply_rename_to_store(
    store: &mut ReturnStore,
    pairs: &[(String, String)],
    main: Option<&str>,
) {
    if pairs.is_empty() {
        return;
    }
    let rename_stripe = |(eq, term): &mut (String, String)| {
        let eq_norm = Some(norm_eq(eq)).filter(|eq| Some(*eq) != main);
        let stripped = strip_flags(term);
        for (old, new) in pairs {
            // Black-box Stata 19.5 (`esttab, rename()`): matches against flag-stripped names
            // (`xdup`, `0.g`), so `rename(o.xdup foo)` and `rename(0b.g base)` are no-ops.
            if is_renamed(old, eq_norm.unwrap_or("main"), &stripped) {
                *term = new.clone();
                break;
            }
        }
    };
    for mat in store.matrices.values_mut() {
        if mat.rows == 1 {
            for stripe in &mut mat.col_stripes {
                rename_stripe(stripe);
            }
        } else if mat.rows == mat.cols {
            for stripe in &mut mat.col_stripes {
                rename_stripe(stripe);
            }
            for stripe in &mut mat.row_stripes {
                rename_stripe(stripe);
            }
        }
    }
}

/// Current estimation sample of a stored slot, read from its physical `_est_<name>` column
/// (`None` when the column was dropped or never created under `noesample`), so it tracks
/// `drop`/`keep`/`append`/`set obs`/`expand`/`sort`/`merge`.
fn live_stored_sample(
    session: &StataSession,
    slot: &crate::session::StoredEstimateSlot,
) -> Option<Vec<bool>> {
    let var = session.dataset().variable(&slot.effective_sample_var())?;
    Some(
        (0..session.dataset().n_obs())
            .map(|r| var.data().get_num(r).and_then(|v| v.finite()) == Some(1.0))
            .collect(),
    )
}

/// Black-box Stata 19.5 (`esttab` `note(...)`):
/// - `note()` (empty) is a no-op that preserves the default note.
/// - Any non-empty argument (`note("a" "b")`, `note(See "Panel A" here)`, `note(  a   b  )`,
///   `note( )`, `note("")`) tokenizes via `gettoken` rules and joins with `" "` into one line.
fn parse_esttab_note_arg(raw_arg: &str) -> Result<Option<Vec<String>>, SessionError> {
    if raw_arg.is_empty() {
        return Ok(None);
    }
    let toks = words(raw_arg)?;
    Ok(Some(vec![toks.join(" ")]))
}

/// Black-box Stata 19.5 (`esttab` `addnotes(...)`):
/// - `addnotes()` (empty) is a no-op.
/// - If any `"` appears anywhere in `raw_arg` (quoted or mixed unquoted/quoted tokens, including
///   compound quotes), tokenize via `gettoken` rules (one note line per token).
/// - Otherwise (unquoted text with no `"`), preserve exact leading, internal, and trailing
///   whitespace as a single note line.
fn parse_esttab_addnotes_arg(raw_arg: &str) -> Result<Vec<String>, SessionError> {
    if raw_arg.is_empty() {
        return Ok(Vec::new());
    }
    if raw_arg.contains('"') {
        return words(raw_arg);
    }
    Ok(vec![raw_arg.to_string()])
}

/// Black-box Stata 19.5 (`prehead()`, `posthead()`, `prefoot()`, `postfoot()`):
/// - Truly empty (`opt()`) is a no-op (`Ok(None)`) preserving default table headers/footers.
/// - Any argument containing `"` tokenizes via `gettoken` rules (one line per token).
/// - Unquoted non-empty text (including whitespace-only `opt( )`) preserves exact spaces as one
///   line.
fn parse_esttab_text_lines_opt(raw_arg: &str) -> Result<Option<Vec<String>>, SessionError> {
    if raw_arg.is_empty() {
        return Ok(None);
    }
    if raw_arg.contains('"') {
        return Ok(Some(words(raw_arg)?));
    }
    Ok(Some(vec![raw_arg.to_string()]))
}

/// Resolve whether the active model (`.`) actually has an `e(sample)` available for `esttab, beta`.
///
/// Black-box Stata 19.5:
/// - `estimates use` and `estimates restore` of a `noesample` / dropped-`_est_` model have no
///   `e(sample)` and must return `r(498)`.
/// - A live model whose rows were later dropped (`drop if e(sample)`, `keep if 0`) or a restored
///   model whose `_est_<name>` variable still exists (even if set to all zeros) *does* have an
///   empty `e(sample)`, yielding `.` cells with `rc == 0`.
fn active_beta_sample(session: &StataSession) -> Option<&[bool]> {
    let mask = session.e_sample()?;
    if let Some(name) = session.e_returns().get_macro("_estimates_name")
        && !name.is_empty()
        && let Some(slot) = session.stored_estimates().get(name)
    {
        let var_name = slot.effective_sample_var();
        return session.dataset().variable(&var_name).map(|_| mask);
    }
    if mask.iter().any(|&b| b) {
        return Some(mask);
    }
    session
        .active_estimation()
        .is_some_and(|est| est.esample.iter().any(|&b| b))
        .then_some(mask)
}

/// `set obs` / `insobs` append rows with missing time values but leave the data in `tsset` /
/// `xtset` order; return a copy carrying the sort keys again in that case only.
fn with_set_obs_sort(ds: &crate::dataset::StataDataset) -> Option<crate::dataset::StataDataset> {
    let tvar = ds.ts_var()?.to_string();
    let keys: Vec<String> = ds
        .ts_panel()
        .map(str::to_string)
        .into_iter()
        .chain(std::iter::once(tvar))
        .collect();
    let cols: Vec<_> = keys
        .iter()
        .map(|k| ds.variable(k).map(|v| v.data()))
        .collect::<Option<_>>()?;
    let n = ds.n_obs();
    let time = cols.last()?;
    let last_missing = n > 0 && time.get_num(n - 1).and_then(|v| v.finite()).is_none();
    let ordered = (1..n).all(|r| {
        cols.iter()
            .map(|c| c.cmp_rows(r - 1, r))
            .find(|o| *o != std::cmp::Ordering::Equal)
            != Some(std::cmp::Ordering::Greater)
    });
    (last_missing && ordered).then(|| {
        let mut copy = ds.clone();
        copy.set_sort_keys(keys);
        copy
    })
}

/// Compute standardized beta coefficients `beta_j = b_j * sd(x_j) / sd(y)` over `esample`,
/// honoring `e(wtype)` / `e(wexp)` weights and time-series operators (`L.x`, `D.x`, etc.).
/// - `e(sample)` must exist (`r(498)` when missing, e.g. `noesample` or `collapse`), while an
///   existing all-zero `e(sample)` or dropped weight variable yields `.` cells with `rc == 0`
///   matching live Stata 19.5.
/// - `_cons`, interactions and rows without a live dataset variable (e.g. auxiliary
///   `lnalpha`/`cut1` or dropped/renamed regressors) receive `.z` (blank cell), distinct from `.`
///   (SD undefined on live sample).
fn standardized_beta(
    session: &StataSession,
    store: &ReturnStore,
    esample: Option<&[bool]>,
) -> Result<Option<StataMatrix>, SessionError> {
    let Some(b_mat) = store.get_matrix("b").cloned() else {
        return Ok(None);
    };
    let depvars: Vec<String> = store
        .get_macro("depvar")
        .unwrap_or("")
        .split_whitespace()
        .map(str::to_string)
        .collect();
    if depvars.is_empty() {
        return Ok(None);
    }
    let ds = session.dataset();
    let n_obs = ds.n_obs();
    let sample_rows: Vec<usize> = match esample {
        Some(mask) if mask.len() == n_obs => (0..n_obs).filter(|&r| mask[r]).collect(),
        _ => {
            return Err(SessionError::runtime(
                498,
                "cannot compute beta coefficients: e(sample) is not available",
            ));
        }
    };
    // Numeric column over `sample_rows`: `None` when the variable is absent or a string (blank
    // cell), `Some(None)` when a time-series operator cannot be evaluated (`.` cell).
    let column = |name: &str| -> Option<Option<Vec<Option<f64>>>> {
        let pick = |c: &crate::dataset::ColumnData| {
            sample_rows
                .iter()
                .map(|&r| c.get_num(r).and_then(|n| n.finite()))
                .collect::<Vec<_>>()
        };
        if let Some(v) = ds.variable(name) {
            return v.storage_type().is_numeric().then(|| Some(pick(v.data())));
        }
        let reference = crate::dataset::ts_ops::parse_ts_varname(name)?;
        ds.variable(&reference.var)
            .filter(|v| v.storage_type().is_numeric())?;
        if let Ok(col) = crate::dataset::ts_ops::ts_column(ds, &reference) {
            return Some(Some(pick(&col)));
        }
        Some(with_set_obs_sort(ds).and_then(|d| {
            crate::dataset::ts_ops::ts_column(&d, &reference)
                .ok()
                .map(|c| pick(&c))
        }))
    };
    let wtype = store.get_macro("wtype").unwrap_or("").to_string();
    let wexp = store.get_macro("wexp").unwrap_or("").trim().to_string();
    let rhs = wexp.strip_prefix('=').unwrap_or(&wexp).trim();
    let weights: Result<Option<Vec<f64>>, ()> = if rhs.is_empty() {
        Ok(None)
    } else {
        crate::runtime::expr::parse_expr(rhs)
            .map_err(|_| ())
            .and_then(|ast| {
                sample_rows
                    .iter()
                    .map(|&r| {
                        let w = match crate::runtime::expr::eval_expr(&ast, session, Some(r)) {
                            Ok(crate::dataset::StataValue::Numeric(n)) => n.finite().unwrap_or(0.0),
                            _ => return Err(()),
                        };
                        let bad = (w < 0.0 && wtype != "iweight")
                            || (wtype == "fweight" && w.fract() != 0.0);
                        if bad { Err(()) } else { Ok(w) }
                    })
                    .collect::<Result<Vec<f64>, ()>>()
            })
            .map(Some)
    };
    let unit_total = matches!(wtype.as_str(), "fweight" | "iweight");
    let sample_sd = |vals: &[Option<f64>]| -> Option<f64> {
        let weights = weights.as_ref().ok()?;
        let used: Vec<(f64, f64)> = vals
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.map(|v| (v, weights.as_ref().map_or(1.0, |w| w[i]))))
            .filter(|(_, w)| *w != 0.0)
            .collect();
        if used.len() < 2 {
            return None;
        }
        let n = used.len() as f64;
        let sum_w: f64 = used.iter().map(|(_, w)| w).sum();
        if !sum_w.is_finite() || sum_w == 0.0 || (wtype != "iweight" && sum_w <= 0.0) {
            return None;
        }
        let mean = used.iter().map(|(v, w)| v * w).sum::<f64>() / sum_w;
        let ss = used
            .iter()
            .map(|(v, w)| w * (v - mean).powi(2))
            .sum::<f64>();
        let var = if weights.is_some() && unit_total {
            if (sum_w - 1.0) == 0.0 || (wtype != "iweight" && sum_w <= 1.0) {
                return None;
            }
            ss / (sum_w - 1.0)
        } else {
            ss * n / sum_w / (n - 1.0)
        };
        if !var.is_finite() || var < 0.0 {
            return None;
        }
        let sd = var.sqrt();
        sd.is_finite().then_some(sd)
    };
    let blank = MatrixCell::Missing(crate::session::StataMissing::Z);
    let dot = MatrixCell::Missing(crate::session::StataMissing::Dot);
    // Resolve per-equation outcome SDs: single-equation models use `depvars[0]`, multi-equation
    // systems (`sureg`, `heckman`) match each equation stripe to its own depvar in `e(depvar)`,
    // while non-depvar equations (`mlogit` outcome levels, `/` auxiliary eqs, `/mills`) leave
    // beta cells blank matching live Stata 19.5.
    let mut dep_cache: std::collections::HashMap<&str, (bool, Option<f64>)> =
        std::collections::HashMap::new();
    for dv in &depvars {
        let y_col = column(dv);
        let has_y = y_col.is_some();
        let sd_y = y_col
            .as_ref()
            .and_then(|y| y.as_ref())
            .and_then(|y| sample_sd(y))
            .filter(|sd| *sd > 0.0);
        dep_cache.insert(dv.as_str(), (has_y, sd_y));
    }
    let mut beta_cells = Vec::with_capacity(b_mat.cols);
    for (j, (eq, raw_term)) in b_mat.col_stripes.iter().enumerate() {
        let b_val = match b_mat.values.get(j) {
            Some(MatrixCell::Finite(v)) if v.is_finite() => *v,
            _ => {
                beta_cells.push(dot);
                continue;
            }
        };
        let clean = strip_flags(raw_term);
        if clean == "_cons" || clean.contains('#') {
            beta_cells.push(blank);
            continue;
        }
        let eq_depvar: Option<&str> = if eq.is_empty() || (depvars.len() == 1 && eq == "model") {
            Some(depvars[0].as_str())
        } else {
            depvars
                .iter()
                .map(String::as_str)
                .find(|&d| d == eq.as_str())
        };
        let Some(&(has_y, sd_y)) = eq_depvar.and_then(|dv| dep_cache.get(dv)) else {
            beta_cells.push(blank);
            continue;
        };
        let x_col = match clean.split_once('.') {
            Some((pref, vn)) if pref.parse::<i64>().is_ok() => {
                let lvl = pref.parse::<i64>().unwrap_or_default() as f64;
                column(vn).map(|c| {
                    c.map(|c| {
                        c.into_iter()
                            .map(|v| v.map(|v| if v == lvl { 1.0 } else { 0.0 }))
                            .collect()
                    })
                })
            }
            Some((pref, vn)) if pref.eq_ignore_ascii_case("c") => column(vn),
            _ => column(&clean),
        };
        let cell = match (has_y, x_col) {
            (false, _) | (_, None) => blank,
            (true, Some(x)) => match (x.and_then(|x| sample_sd(&x)), sd_y) {
                (Some(sd_x), Some(sd_y)) => MatrixCell::Finite(b_val * sd_x / sd_y),
                _ => dot,
            },
        };
        beta_cells.push(cell);
    }
    Ok(Some(StataMatrix::new(
        1,
        b_mat.cols,
        vec![(String::new(), "r1".to_string())],
        b_mat.col_stripes,
        beta_cells,
    )))
}

/// For an operator-bearing prior row (any term containing `.`, including factor levels `2.g`,
/// time-series `L.x1`/`oL.x1`, omitted `o.x1`, or interactions `c.x1#c.x2`), return the variable
/// stem after its final `.` (e.g. `g`, `x1`, `x2`). Bare terms without `.` return `None`.
pub(crate) fn prior_op_stem(term: &str) -> Option<&str> {
    let bare = term.split_once(':').map_or(term, |(_, r)| r);
    let (_, stem) = bare.rsplit_once('.')?;
    (!stem.is_empty()).then_some(stem)
}

/// For an incoming unseen term from a later model, return the variable stem eligible to insert
/// after matching prior operator-bearing rows: bare variables (`x1`) and non-factor-level
/// operator terms (`L.g`, `D.x1`, `oL.x1`, `o.x1`). Interactions (`#`) and factor levels
/// (`0.g`, `1.g`, `2b.g`) return `None` and append at the end before `_cons`.
pub(crate) fn incoming_insert_stem(term: &str) -> Option<&str> {
    let bare = term.split_once(':').map_or(term, |(_, r)| r);
    if bare.contains('#') || bare.is_empty() {
        return None;
    }
    match bare.rsplit_once('.') {
        None => Some(bare),
        Some((prefix, stem)) => {
            if !stem.is_empty() && !prefix.starts_with(|ch: char| ch.is_ascii_digit()) {
                Some(stem)
            } else {
                None
            }
        }
    }
}

/// Merge `terms` into `out` in first-model appearance order: unseen terms from later models
/// are appended at the end, immediately before a trailing `_cons` (black-box estout 3.34),
/// except that an unseen bare or non-factor-level operator term for `v` inserts immediately
/// after the last prior operator-bearing row whose text after its final `.` is `v`.
fn merge_terms(out: &mut Vec<String>, terms: &[&String]) {
    let prior_len = out.len();
    let mut prior_end = prior_len;
    for c in terms {
        if out.iter().any(|x| x == *c) {
            continue;
        }
        let pos = if prior_len > 0
            && let Some(stem) = incoming_insert_stem(c)
            && let Some(fi) = out[..prior_end]
                .iter()
                .rposition(|x| prior_op_stem(x) == Some(stem))
        {
            prior_end += 1;
            fi + 1
        } else if out.last().is_some_and(|l| l == "_cons") {
            out.len() - 1
        } else {
            out.len()
        };
        out.insert(pos, (*c).clone());
    }
}

/// Align duplicate coefficient occurrences (e.g., `reg y x x`) of an incoming model equation
/// against an existing table equation (black-box Stata 19.5 `estout`):
/// - When `whole_model_same_seq` is true (the incoming model's full `(eq, term_label)` sequence
///   matches the accumulated table 1-to-1), duplicate rows align directly onto the existing rows.
/// - Otherwise, the first occurrence of each name matches the table's first row for that name,
///   while every repeated occurrence (`occ >= 1`) receives a fresh unused occurrence key so it
///   stays distinct and appends in the incoming model's position instead of fusing onto an
///   earlier model's duplicate row.
fn remap_duplicate_occurrences(
    existing: &[String],
    resolved: &mut [String],
    orig_terms: &[&String],
    whole_model_same_seq: bool,
) -> Vec<(String, String)> {
    let mut remaps: Vec<(String, String)> = Vec::new();
    if existing.is_empty() || resolved.is_empty() {
        return remaps;
    }
    if whole_model_same_seq
        && existing.len() == resolved.len()
        && existing
            .iter()
            .zip(resolved.iter())
            .all(|(a, b)| term_label(a) == term_label(b))
    {
        for ((res, orig), ex) in resolved
            .iter_mut()
            .zip(orig_terms.iter())
            .zip(existing.iter())
        {
            if res != ex {
                *res = ex.clone();
                remaps.push(((*orig).clone(), ex.clone()));
            }
        }
        return remaps;
    }
    let mut used: HashSet<String> = existing.iter().cloned().collect();
    for (res, orig) in resolved.iter_mut().zip(orig_terms.iter()) {
        let (lbl, occ) = split_occurrence(res);
        if occ > 0 {
            let mut next_occ = occ;
            let mut cand = occurrence_key(lbl, next_occ);
            while used.contains(&cand) {
                next_occ += 1;
                cand = occurrence_key(lbl, next_occ);
            }
            used.insert(cand.clone());
            if *res != cand {
                *res = cand.clone();
                remaps.push(((*orig).clone(), cand));
            }
        }
    }
    remaps
}

/// Align the models' equations into table equations (black-box estout) and return the table's
/// coefficient keys. Equations match by name (`main_names`). New equations are appended; terms
/// merge within each equation.
fn align_models(models: &mut [Model], unstack: bool) -> Vec<String> {
    // Table equations: (original name, terms).
    let mut table: Vec<(String, Vec<String>)> = Vec::new();
    // Under `unstack`, Stata merges terms equation by equation (using `unstack_eq`, with `""` for
    // single-equation models) with operator-stem insertion inside each equation, then walks the
    // equations in first-seen order listing distinct row names (`_cons` last).
    let mut unstack_buckets: Vec<(String, Vec<String>)> = Vec::new();
    let mut maps: Vec<Vec<usize>> = Vec::with_capacity(models.len());
    let mut term_aliases: Vec<HashMap<(String, String), String>> = Vec::with_capacity(models.len());
    let mut seen_ts_by_eq: HashMap<(usize, String), HashSet<String>> = HashMap::new();
    let equations = |m: &Model| -> Vec<(String, bool)> {
        let names = m.own.iter();
        names
            .map(|k| (k.0.clone(), !m.suppressed.contains(k)))
            .collect()
    };
    let equations: Vec<_> = models.iter().map(equations).collect();
    for (m, own) in models.iter_mut().zip(&equations) {
        m.eqs.retain(|eq| own.contains(&(eq.clone(), true)));
    }
    let names = models.iter().map(|m| m.orig_name.as_str());
    for (m, main) in models.iter().zip(main_names(names, &equations)) {
        let mut map = Vec::with_capacity(m.eqs.len());
        let mut aliases: HashMap<(String, String), String> = HashMap::new();
        let mut per_eq = Vec::with_capacity(m.eqs.len());
        for eq in &m.eqs {
            let name = if main.as_ref() == Some(eq) {
                "main"
            } else {
                eq
            };
            let idx = table.iter().position(|(n, _)| n == name);
            let idx = idx.unwrap_or_else(|| {
                table.push((name.to_string(), Vec::new()));
                table.len() - 1
            });
            let eq_terms: Vec<&String> = m
                .own
                .iter()
                .filter(|(e, _)| e == eq)
                .filter(|k| !m.suppressed.contains(*k))
                .map(|(_, t)| t)
                .collect();
            let ueq = m.unstack_eq.clone().unwrap_or_default();
            let ts_key = (idx, ueq.clone());
            let seen_ts = seen_ts_by_eq.entry(ts_key).or_default();
            let mut resolved: Vec<String> = Vec::with_capacity(eq_terms.len());
            for &&t in &eq_terms.iter().collect::<Vec<_>>() {
                if !seen_ts.contains(t)
                    && let Some(alias) = omitted_ts_alias(t)
                    && seen_ts.contains(&alias)
                    && !eq_terms.iter().any(|x| x.as_str() == alias)
                {
                    aliases.insert((eq.clone(), t.clone()), alias.clone());
                    resolved.push(alias);
                } else {
                    seen_ts.insert(t.clone());
                    resolved.push(t.clone());
                }
            }
            per_eq.push((idx, eq.clone(), eq_terms, resolved, ueq));
            map.push(idx);
        }
        let whole_model_same_seq = !unstack && {
            let table_seq: Vec<(usize, &str)> = table
                .iter()
                .enumerate()
                .flat_map(|(ei, (_, ts))| ts.iter().map(move |t| (ei, term_label(t))))
                .collect();
            let model_seq: Vec<(usize, &str)> = per_eq
                .iter()
                .flat_map(|(ei, _, _, res, _)| res.iter().map(move |t| (*ei, term_label(t))))
                .collect();
            !table_seq.is_empty() && table_seq == model_seq
        };
        for (idx, eq, eq_terms, mut resolved, ueq) in per_eq {
            if unstack && idx == 0 {
                let refs: Vec<&String> = resolved.iter().collect();
                let bidx = if let Some(bi) = unstack_buckets.iter().position(|(n, _)| n == &ueq) {
                    bi
                } else {
                    unstack_buckets.push((ueq, Vec::new()));
                    unstack_buckets.len() - 1
                };
                merge_terms(&mut unstack_buckets[bidx].1, &refs);
            } else {
                for (orig_t, new_t) in remap_duplicate_occurrences(
                    &table[idx].1,
                    &mut resolved,
                    &eq_terms,
                    whole_model_same_seq,
                ) {
                    aliases.insert((eq.clone(), orig_t), new_t);
                }
                let refs: Vec<&String> = resolved.iter().collect();
                merge_terms(&mut table[idx].1, &refs);
            }
        }
        maps.push(map);
        term_aliases.push(aliases);
    }
    if unstack && !unstack_buckets.is_empty() && !table.is_empty() {
        let mut flat = Vec::new();
        let mut has_cons = false;
        for (_, bterms) in unstack_buckets {
            for t in bterms {
                if t == "_cons" {
                    has_cons = true;
                } else if !flat.contains(&t) {
                    flat.push(t);
                }
            }
        }
        if has_cons {
            flat.push("_cons".to_string());
        }
        table[0].1 = flat;
    }
    for ((m, map), aliases) in models.iter_mut().zip(&maps).zip(&term_aliases) {
        let mut keys = HashMap::new();
        for (eq, term) in &m.own {
            if m.suppressed.contains(&(eq.clone(), term.clone())) {
                continue;
            }
            let k = m.eqs.iter().position(|e| e == eq).unwrap_or(0);
            let target = aliases
                .get(&(eq.clone(), term.clone()))
                .map(String::as_str)
                .unwrap_or(term.as_str());
            keys.insert(
                coef_key(&table[map[k]].0, target),
                (eq.clone(), term.clone()),
            );
        }
        m.keys = keys;
    }
    let mut out = Vec::new();
    for (eq, terms) in &table {
        for t in terms {
            out.push(coef_key(eq, t));
        }
    }
    out
}

/// An operand of a coefficient name: `x`, `2b.x`, `oL2.x`, `r2vs1.x`, `e.x`.
#[derive(Default)]
struct Operand<'a> {
    contrast: &'static str,
    level: Option<i32>,
    versus: Option<i32>,
    base: bool,
    omitted: bool,
    continuous: bool,
    error: bool,
    lags: Vec<(u8, i32)>,
    name: &'a str,
}

/// The number that `text` starts with, if any, and what follows it.
fn leading_number(text: &str) -> Option<(Option<i64>, &str)> {
    let rest = text.trim_start_matches(|c: char| c.is_ascii_digit());
    let digits = &text[..text.len() - rest.len()];
    let number = (!digits.is_empty()).then(|| digits.parse());
    Some((number.transpose().ok()?, rest))
}

/// The same for a level, which can be in parentheses.
fn level_number(text: &str) -> Option<(Option<i64>, &str)> {
    let Some((inner, rest)) = text.strip_prefix('(').and_then(|rest| rest.split_once(')')) else {
        return leading_number(text);
    };
    let (level, tail) = leading_number(inner)?;
    (level.is_some() && tail.is_empty()).then_some((level, rest))
}

impl Operand<'_> {
    /// Read the operators between two dots, `None` for what is none.
    ///
    /// Black-box Stata 19.5: a contrast (`a1`, `r2vs1`) stands in a level's place, and its letters
    /// can be apart from the level (`1.a`), as can the second level (`2.vs1`). It goes with `r`,
    /// with `ar` and `j` if it is below the first, with `a` and `h` if it is above, and with no
    /// letter. Numbers are 32 bits long, `D` goes to 20.
    fn read(&mut self, segment: &str) -> Option<()> {
        const CONTRASTS: [&str; 9] = ["ar", "a", "g", "h", "j", "p", "q", "r", "u"];
        let segment = segment.to_ascii_lowercase();
        let mut rest = segment.as_str();
        while let Some(first) = rest.chars().next() {
            let is_start = rest.len() == segment.len();
            let contrast = CONTRASTS.into_iter().find(|op| rest.starts_with(op));
            let after = &rest[contrast.map_or(first.len_utf8(), str::len)..];
            rest = match first {
                _ if contrast.is_some() || first == 'i' || (is_start && first.is_ascii_digit()) => {
                    let after = if first.is_ascii_digit() { rest } else { after };
                    let (level, after) = level_number(after)?;
                    if level.is_none() && !(is_start && self.level.is_some()) {
                        return None;
                    }
                    let level = level.map(|level| level as i32).or(self.level)?;
                    if *self.level.get_or_insert(level) != level {
                        return None;
                    }
                    if let Some(op) = contrast {
                        if !self.contrast.is_empty() && self.contrast != op {
                            return None;
                        }
                        self.contrast = op;
                    }
                    after
                }
                'v' => {
                    let (versus, after) = level_number(after.strip_prefix('s').unwrap_or(after))?;
                    let versus = versus? as i32;
                    if *self.versus.get_or_insert(versus) != versus {
                        return None;
                    }
                    after
                }
                'l' | 'f' | 'd' | 's' => {
                    let (count, after) = leading_number(after)?;
                    let count = i32::try_from(count.unwrap_or(1)).ok()?;
                    if count == i32::MAX || (first == 'd' && count > 20) {
                        return None;
                    }
                    self.lags.push((first as u8, count));
                    after
                }
                'b' if after.starts_with('n') => {
                    self.base = false;
                    &after[1..]
                }
                'b' | 'c' | 'e' | 'o' => {
                    *match first {
                        'b' => &mut self.base,
                        'c' => &mut self.continuous,
                        'e' => &mut self.error,
                        _ => &mut self.omitted,
                    } = true;
                    after
                }
                _ => return None,
            };
        }
        Some(())
    }

    /// The operators as Stata writes them, with the dot. Without a level, a continuous operand has
    /// no mark.
    fn op(&self) -> String {
        let mut op = match self.level {
            Some(level) => format!("{}{level}", self.contrast),
            None => String::new(),
        };
        if let Some(versus) = self.versus {
            op.push_str(&format!("vs{versus}"));
        }
        op.push_str(match self.omitted {
            _ if self.base => "b",
            true => "o",
            false => "",
        });
        op.push_str(&self.lag_name());
        op.push_str(if self.error { "e" } else { "" });
        if !op.is_empty() {
            op.push('.');
        }
        op
    }

    /// Time-series operators as Stata names them: `LL1D` is `L2D` and `L0` is nothing.
    fn lag_name(&self) -> String {
        let of = |op: u8| self.lags.iter().filter(move |o| o.0 == op).map(|o| o.1);
        let sum = |op: u8| of(op).fold(0, i32::wrapping_add);
        let part = |op: &str, n: i32| match n.unsigned_abs() {
            0 => String::new(),
            1 => op.to_string(),
            n => format!("{op}{n}"),
        };
        let lag = sum(b'l').wrapping_sub(sum(b'f'));
        let mut out = part(if lag < 0 { "F" } else { "L" }, lag) + &part("D", sum(b'd'));
        let mut spans: Vec<i32> = of(b's').collect();
        spans.sort_unstable();
        out.extend(spans.into_iter().map(|n| part("S", n)));
        out
    }
}

/// Read an operand, `None` for operators that a matrix row cannot have. Black-box: a name with
/// two dots and no operator in front of the first is a name as it is (`q.c.x`), and so is one that
/// starts with a dot (`.c.x`), but not `..x` (`..x-` is one).
fn stripe_operand(text: &str) -> Option<Operand<'_>> {
    let as_typed = Operand {
        name: text,
        ..Operand::default()
    };
    if let Some(rest) = text.strip_prefix('.') {
        let is_name = |name: &str| {
            name.starts_with(['@', '|', '[', ']', '='])
                || crate::runtime::source::is_valid_stata_name(name)
        };
        return (!rest.strip_prefix('.').is_some_and(is_name)).then_some(as_typed);
    }
    let Some((ops, name)) = text.rsplit_once('.').filter(|(ops, _)| !ops.is_empty()) else {
        return Some(as_typed);
    };
    if name.contains(['*', '?']) {
        return None;
    }
    if !crate::runtime::source::is_valid_stata_name(name) {
        return Some(as_typed);
    }
    let mut out = Operand {
        name,
        ..Operand::default()
    };
    for (i, segment) in ops.split('.').enumerate() {
        if out.read(segment).is_none() {
            return (i == 0 && segment != ops).then_some(as_typed);
        }
    }
    let conflict = match out.level {
        Some(level) => {
            let is_versus = |versus: i32| match out.contrast {
                "" => true,
                "r" => versus != level,
                "ar" | "j" => versus < level,
                "a" | "h" => versus > level,
                _ => false,
            };
            out.continuous
                || out.error
                || out.lags.iter().any(|(op, _)| b"ds".contains(op))
                || (out.base && (out.omitted || !out.contrast.is_empty()))
                || out.versus.is_some_and(|versus| !is_versus(versus))
        }
        None => out.base || out.versus.is_some() || (out.error && out.omitted),
    };
    (!conflict).then_some(out)
}

/// The name that Stata gives a matrix row called `name`, `None` where it refuses it.
///
/// Black-box Stata 19.5: `bn.x` and `c.x` are `x`, `i2.g` is `2.g`, `1b.g` keeps its mark. In an
/// interaction the levels come first and what has none gets `c.`; it is omitted only if every
/// operand is omitted or a base level (`1o.g#x` is `1.g#c.x`).
fn stripe_name(name: &str) -> Option<String> {
    if name.contains(['*', '?']) {
        return (!name.contains('.')).then(|| name.to_string());
    }
    // An operand has a character at least: `##x` is `#` and `x`.
    let mut atoms: Vec<&str> = Vec::new();
    let mut rest = Some(name);
    while let Some(text) = rest {
        let first = text.chars().next().map_or(0, char::len_utf8);
        let end = text[first..].find('#').map(|at| first + at);
        atoms.push(&text[..end.unwrap_or(text.len())]);
        rest = end.map(|end| &text[end + 1..]);
    }
    let is_cut = |atom: &&str| atom.len() > 1 && atom.starts_with('#');
    let is_open = atoms.last().is_some_and(|atom| atom.is_empty()) && !atoms.iter().any(is_cut);
    if !name.contains('.') && (is_open || is_cut(&atoms[0])) {
        // `#x`, `x#`, `##` and `#x#z` are names as they are.
        return (name.chars().count() <= 32).then(|| name.to_string());
    }
    if atoms.iter().any(|atom| atom.is_empty() || is_cut(atom)) {
        return None;
    }
    let mut parts: Vec<Operand> = (atoms.into_iter().map(stripe_operand)).collect::<Option<_>>()?;
    let crossed = parts.len() > 1;
    let refused = parts.iter().enumerate().any(|(i, part)| {
        let is_same = |o: &Operand| {
            o.level.is_some() && o.name == part.name && o.lag_name() == part.lag_name()
        };
        // A name as typed is an operand only if its last operator is a level, or if all its dots
        // are at the end and no operator is in front of them (`1.`, `x.`, but not `c.`).
        let body = part.name.trim_end_matches('.');
        let is_operand = || {
            let mut ops = part.name.split('.').rev().skip(1);
            let mut read = Operand::default();
            match ops.next() {
                None => !part.name.is_empty(),
                Some(_) if body.len() < part.name.len() => {
                    let is_op = !body.is_empty() && read.read(body).is_some();
                    !body.contains('.') && (!is_op || read.level.is_some())
                }
                Some(op) => {
                    let is_level = op.starts_with(|c: char| c.is_ascii_digit());
                    is_level
                        && matches!((ops.next(), ops.next()), (Some(op), None) if !op.is_empty())
                }
            }
        };
        let last = part.name.rsplit('.').next().unwrap_or_default();
        (!part.name.starts_with('.') && last.chars().count() > 32)
            || (crossed && !is_operand())
            || (part.level.is_some() && parts[..i].iter().any(is_same))
    });
    if refused {
        return None;
    }
    parts.sort_by_key(|part| part.level.is_none());
    let omitted = parts.iter().all(|part| part.base || part.omitted);
    let names = parts.into_iter().map(|mut part| {
        part.omitted = omitted;
        let is_continuous = crossed && part.level.is_none() && !part.error;
        let c = if is_continuous { "c" } else { "" };
        let op = part.op();
        let dot = if op.is_empty() && is_continuous {
            "."
        } else {
            ""
        };
        format!("{c}{op}{dot}{}", part.name)
    });
    Some(names.collect::<Vec<_>>().join("#"))
}

/// The parts of an operand that is a level: `1`, `vs2`, `b` (`o`, `bn`) and `L.x` of `1vs2bL.x`.
fn level_parts(atom: &str) -> Option<[&str; 4]> {
    let digits =
        |text: &str| text.len() - text.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let (level, rest) = atom.split_at(digits(atom));
    let versus = rest.strip_prefix("vs").map_or(0, |rest| 2 + digits(rest));
    let (versus, rest) = rest.split_at(versus);
    let mark = ["bn", "b", "o"]
        .iter()
        .find(|mark| rest.starts_with(**mark));
    let (mark, rest) = rest.split_at(mark.map_or(0, |mark| mark.len()));
    (!level.is_empty() && rest.contains('.')).then_some([level, versus, mark, rest])
}

/// The base levels (`2.g` of `2b.g`) that the operands of `term` are marked as.
fn marked_bases(term: &str) -> impl Iterator<Item = String> + '_ {
    let mut levels = term.split('#').filter_map(level_parts);
    std::iter::from_fn(move || {
        levels.find_map(|[level, _, mark, rest]| (mark == "b").then(|| format!("{level}{rest}")))
    })
}

/// `key` with the mark of the base level on its operands among `bases` (`2.g` for `2b.g`).
fn mark_bases(key: &str, bases: &[String]) -> String {
    let name = term_label(key);
    let (eq, term) = split_key(name);
    let marked = term.split('#').map(|atom| match level_parts(atom) {
        Some([level, versus, _, rest]) if bases.contains(&format!("{level}{rest}")) => {
            format!("{level}{versus}b{rest}")
        }
        _ => atom.to_string(),
    });
    let term = marked.collect::<Vec<_>>().join("#");
    coef_key(eq, &term) + &key[name.len()..]
}

/// The variables of the coefficients that have a level, in sorted order.
#[derive(Default)]
struct LevelTerms {
    all: Vec<Vec<String>>,
    /// Those of a later model whose first coefficient is in no model before it.
    clashing: Vec<Vec<String>>,
}

impl LevelTerms {
    /// The variables of a coefficient name; those with a level end in `.` and keep their time-series
    /// operators: `h`, `L.h` and `F.h` have a base level each.
    fn variables(term: &str) -> Vec<String> {
        let mut out: Vec<String> = (term.split('#'))
            .map(|atom| match (level_parts(atom), atom.rsplit_once('.')) {
                (Some([.., var]), _) => format!("{var}."),
                (None, Some((_, var))) => var.to_string(),
                (None, None) => atom.to_string(),
            })
            .collect();
        out.sort_unstable();
        out
    }

    fn of(models: &[Vec<String>]) -> Self {
        let mut out = Self::default();
        let mut seen: HashSet<&String> = HashSet::new();
        for (k, model) in models.iter().enumerate() {
            // Black-box: one level alone (`2.g`) has no base.
            let mut firsts: Vec<(String, Vec<String>, &String, usize)> = Vec::new();
            for key in model {
                let (eq, term) = split_key(key);
                let vars = Self::variables(term_label(term));
                if !vars.iter().any(|var| var.ends_with('.')) {
                    continue;
                }
                match firsts.iter_mut().find(|(e, v, ..)| e == eq && *v == vars) {
                    Some(found) => found.3 += 1,
                    None => firsts.push((eq.to_string(), vars, key, 1)),
                }
            }
            for (_, vars, key, count) in firsts {
                if k > 0 && count > 1 && !seen.contains(key) {
                    out.clashing.push(vars.clone());
                }
                out.all.push(vars);
            }
            seen.extend(model);
        }
        out
    }

    /// Whether a base level of `var` in the coefficient name `term` fails. Black-box: not in an
    /// interaction if `var` has levels only in this interaction.
    fn clash(&self, var: &str, term: &str) -> bool {
        let var = format!("{var}.");
        let own = Self::variables(term);
        let has_var = |vars: &&Vec<String>| vars.contains(&var);
        let is_alone = own.len() > 1 && self.all.iter().filter(has_var).all(|vars| *vars == own);
        !is_alone && self.clashing.iter().any(|vars| has_var(&vars))
    }
}

/// The rows of a table as [`apply_order`] leaves them.
struct Ordered {
    /// The names of the coefficients, then of the rows it adds, with the base levels marked.
    names: Vec<String>,
    /// Those of regular coefficients that a base level in another name makes look omitted.
    regular: Vec<bool>,
    /// The places of the names in the order of the table.
    rows: Vec<usize>,
}

/// `order()` (black-box estout): a qualified pattern (`eq:name`) moves its coefficients to the
/// next table position; a run of unqualified patterns reorders within every equation, each
/// equation then keeping its remaining coefficients.
///
/// A name that matches no coefficient as it is typed adds an empty row (an unqualified one in the
/// unnamed equation), behind the coefficient that has the name Stata makes of it: `order(c.x)`
/// shows `x` and an empty `x`. A base level in it is one in all rows, which get the mark. It cannot
/// be a variable that has other levels as base in a later model ([`LevelTerms`]).
///
/// `models` has the coefficients of each model.
fn apply_order(
    coefs: &[String],
    models: &[Vec<String>],
    order: &CoefNames,
) -> Result<Ordered, SessionError> {
    order.check(|tok| !is_whole_equation(tok) || coefs.iter().any(|c| coef_matches(tok, c)))?;
    let any_eq = |tok: &String| tok.strip_prefix(':').unwrap_or(tok).to_string();
    // The patterns, each with the place in `names` of the row that it adds.
    let mut order: Vec<(String, Option<usize>)> =
        order.iter().map(|tok| (any_eq(tok), None)).collect();
    order.retain(|(tok, _)| !tok.is_empty());
    let own_terms = coefs.iter().map(|c| term_label(split_key(c).1));
    let mut bases: Vec<String> = own_terms.flat_map(marked_bases).collect();
    let terms = LevelTerms::of(models);
    // The names of the rows in `order()`: the coefficients, then what it adds.
    let mut names: Vec<String> = coefs.to_vec();
    for (tok, added) in &mut order {
        if is_whole_equation(tok) || coefs.iter().any(|c| coef_matches(tok, c)) {
            continue;
        }
        let (eq, name) = tok.split_once(':').unwrap_or(("", tok));
        let invalid = || SessionError::syntax(format!("{name} invalid name"));
        let term = stripe_name(name).ok_or_else(invalid)?;
        for base in marked_bases(&term) {
            let var_of = |base: &str| {
                base.trim_start_matches(|c: char| c.is_ascii_digit())
                    .to_string()
            };
            let var = var_of(&base);
            let mut others = bases.iter().filter(|other| **other != base);
            if others.any(|other| var_of(other) == var) || terms.clash(&var, &term) {
                return Err(invalid());
            }
            if !bases.contains(&base) {
                bases.push(base);
            }
        }
        // The operands have the order of a coefficient of the table.
        let mut atoms: Vec<&str> = term.split('#').collect();
        if atoms.len() > 1 {
            let names = form_of(&term).0;
            let mut terms = coefs.iter().map(|c| term_label(split_key(c).1));
            let known = terms.find(|c| c.contains('#') && form_of(c).0 == names);
            let known = known
                .into_iter()
                .flat_map(|c| c.split('#').map(regular_operand));
            let known: Vec<String> = known.map(|(name, _)| name).collect();
            atoms.sort_by_key(|atom| known.iter().position(|k| *k == regular_operand(atom).0));
        }
        *added = Some(names.len());
        names.push(coef_key(norm_eq(eq), &atoms.join("#")));
        *tok = coef_key(eq, &atoms.join("#"));
    }
    let index = RowIndex::new(&names, |_| false);
    // Black-box: a wildcard does not see the rows that `order()` adds (`x* z x1`). `eq:` does, but
    // finds no equation that has only such rows.
    let own_eqs = distinct(coefs.iter().map(|c| split_key(c).0));
    let find = |(tok, added): &(String, Option<usize>)| {
        let among = match added {
            Some(at) => *at..at + 1,
            None if is_whole_equation(tok) => 0..names.len(),
            None => 0..coefs.len(),
        };
        let is_match = matcher(tok, coefs);
        let has_own = |row: &str| added.is_some() || own_eqs.contains(&split_key(row).0);
        let is_match = |row: &str| is_match(row) && has_own(row);
        index.find_from(tok, is_match, among).concat()
    };
    let mut rows: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < order.len() {
        if order[i].0.contains(':') {
            let mut found = find(&order[i]);
            let eq_at = |row: usize| {
                index
                    .eqs
                    .iter()
                    .position(|eq| *eq == split_key(&names[row]).0)
            };
            found.sort_by_key(|row| (eq_at(*row), *row));
            rows.extend(found);
            i += 1;
            continue;
        }
        let end = order[i..].iter().position(|(tok, _)| tok.contains(':'));
        let run = &order[i..end.map_or(order.len(), |k| i + k)];
        let found: Vec<usize> = run.iter().flat_map(find).collect();
        for eq in &index.eqs {
            let is_own = |row: &usize| split_key(&names[*row]).0 == *eq;
            let rest = 0..names.len();
            rows.extend(found.iter().copied().chain(rest).filter(is_own));
        }
        i += run.len();
    }
    rows = distinct(rows.into_iter().chain(0..names.len()));

    // Rows of one name stay apart. Copies are numbered from far above the repeated terms of a model.
    let mut marked: Vec<String> = names.iter().map(|name| mark_bases(name, &bases)).collect();
    let (mut taken, mut copies) = (HashSet::new(), 1000..);
    for name in &mut marked {
        if !taken.insert(name.clone()) {
            *name = occurrence_key(term_label(name), copies.next().unwrap_or_default());
        }
    }
    let is_omitted = |name: &String| form_of(term_label(split_key(name).1)).2;
    let is_regular = |(name, form): (&String, &Form)| is_omitted(name) && !form.2;
    Ok(Ordered {
        regular: marked.iter().zip(&index.forms).map(is_regular).collect(),
        names: marked,
        rows,
    })
}

/// What picks the rows of a table: the names in the options, those of each `indicate()` apart.
pub(crate) struct RowOptions<'a> {
    pub(crate) order: &'a CoefNames,
    pub(crate) indicate: Vec<&'a [String]>,
    pub(crate) keep: &'a CoefNames,
    pub(crate) drop: &'a CoefNames,
    /// Whether `_cons` goes if there is no `drop()`.
    pub(crate) drops_cons: bool,
    pub(crate) unstack: bool,
}

/// The rows of a table that [`select_rows`] makes.
pub(crate) struct TableRows {
    /// Their names (`eq:name`, with `unstack` the name alone), all different.
    pub(crate) rows: Vec<String>,
    /// Their names before `unstack`.
    pub(crate) stacked: Vec<String>,
    /// For each `indicate()`, whether the columns have one of its coefficients.
    pub(crate) indicated: Vec<Vec<bool>>,
    /// The equations of the rows (before `unstack` puts them side by side), also those that have
    /// only rows of `order()`.
    pub(crate) eqs: Vec<String>,
    /// The places of the columns, which `unstack` can change, and their number for each model.
    columns: Vec<usize>,
    pub(crate) spans: Vec<usize>,
    /// The rows that show the coefficients, by `eq:name` for `unstack` too.
    names: HashMap<String, Vec<String>>,
}

impl TableRows {
    /// The names of the rows of coefficients.
    pub(crate) fn coef_rows(&self) -> HashSet<&str> {
        self.names.values().flatten().map(String::as_str).collect()
    }

    /// The rows that show the coefficients of a column, with `unstack` of its equation `eq`.
    pub(crate) fn names_of(&self, eq: &str, coefs: &[String]) -> HashMap<String, Vec<String>> {
        let names_of = |coef: &String| {
            let names = self.names.get(&coef_key(eq, coef)).cloned();
            let names = names.unwrap_or_else(|| match self.rows.contains(coef) {
                true => Vec::new(),
                false => vec![coef.clone()],
            });
            (coef.clone(), names)
        };
        coefs.iter().map(names_of).collect()
    }

    /// The columns in their order in the table.
    pub(crate) fn arrange<T>(&self, columns: Vec<T>) -> Vec<T> {
        let mut columns: Vec<Option<T>> = columns.into_iter().map(Some).collect();
        let columns = self.columns.iter().filter_map(|at| columns[*at].take());
        columns.collect()
    }
}

/// The rows of a table with the coefficients `coefs`, of which those in `hidden` do not show.
/// `columns` has the equation (for `unstack`) and the coefficients of each column, `spans` the
/// number of columns of each model.
///
/// Black-box estout: `order()`, `indicate()`, `keep()` and `drop()` work one after the other on the
/// rows of all equations. `unstack` then puts what is left of these side by side.
pub(crate) fn select_rows(
    coefs: &[String],
    hidden: &HashSet<String>,
    columns: &[(String, Vec<String>)],
    spans: &[usize],
    opts: &RowOptions,
) -> Result<TableRows, SessionError> {
    let keys_of = |eq: &str, own: &[String]| -> Vec<String> {
        own.iter().map(|coef| coef_key(eq, coef)).collect()
    };
    let own: Vec<Vec<String>> = columns.iter().map(|(eq, own)| keys_of(eq, own)).collect();
    let hidden: HashSet<String> = match opts.unstack {
        true => (columns.iter())
            .flat_map(|(eq, _)| hidden.iter().map(move |coef| coef_key(eq, coef)))
            .collect(),
        false => hidden.clone(),
    };
    let coefs: Vec<String> = if opts.unstack {
        let mut stacked: Vec<(&String, Vec<String>)> = Vec::new();
        for (eq, own) in columns {
            let own: Vec<&String> = own.iter().filter(|coef| coefs.contains(coef)).collect();
            let at = stacked.iter().position(|(other, _)| *other == eq);
            let at = at.unwrap_or_else(|| {
                stacked.push((eq, Vec::new()));
                stacked.len() - 1
            });
            merge_terms(&mut stacked[at].1, &own);
        }
        let rows = stacked.iter().flat_map(|(eq, own)| keys_of(eq, own));
        rows.collect()
    } else {
        coefs.to_vec()
    };
    let mut ordered = Ordered {
        names: coefs.clone(),
        regular: vec![false; coefs.len()],
        rows: (0..coefs.len()).collect(),
    };
    if !opts.order.is_empty() && !coefs.is_empty() {
        let mut columns = own.iter();
        let models = (spans.iter())
            .map(|n| columns.by_ref().take(*n).flatten().cloned().collect())
            .collect::<Vec<_>>();
        ordered = apply_order(&coefs, &models, opts.order)?;
    }
    let (names, regular, mut rows) = (ordered.names, ordered.regular, ordered.rows);
    let names_of = |rows: &[usize]| -> Vec<String> {
        let names = rows.iter().map(|row| names[*row].clone());
        names.collect()
    };
    let is_row = |rows: &[usize], pat: &str| {
        let names = names_of(rows);
        let is_match = matcher(pat, &names);
        names.iter().any(|name| is_match(name))
    };
    let is_hidden = |row: &usize| coefs.get(*row).is_some_and(|key| hidden.contains(key));
    let mut left: Vec<usize> = rows.iter().copied().filter(is_hidden).collect();
    rows.retain(|row| !is_hidden(row));

    let mut indicated = Vec::with_capacity(opts.indicate.len());
    for pats in &opts.indicate {
        // Black-box: `"x1 x2"` in quotes is no error if there are both, but finds nothing. Blanks
        // around a name do not count: `" x1"`, as a loop builds it, finds `x1`.
        let mut single = pats.iter().flat_map(|pat| pat.split_whitespace());
        let unknown = single.find(|pat| *pat != ":" && !is_row(&rows, pat));
        if let Some(pat) = unknown {
            let text = format!("coefficient {pat} not found");
            return Err(SessionError::runtime(111, text));
        }
        let shown = names_of(&rows);
        let index = RowIndex::new(&shown, |at| regular[rows[at]]);
        let found: Vec<Vec<usize>> = pats.iter().flat_map(|pat| index.find(pat.trim())).collect();
        // Black-box: of what a name finds, the first row counts, with `unstack` the first in the
        // equation of the column. It must be in the first block of rows of its equation.
        let has_one = |((eq, _), own): (&(String, Vec<String>), &Vec<String>)| {
            let is_own = |at: &&usize| !opts.unstack || split_key(&shown[**at]).0 == eq;
            let has_coef = |at: &usize| {
                let key = coefs.get(rows[*at]);
                index.is_leading[*at] && key.is_some_and(|key| own.contains(key))
            };
            let mut firsts = found.iter().filter_map(|found| found.iter().find(is_own));
            firsts.any(has_coef)
        };
        indicated.push(columns.iter().zip(&own).map(has_one).collect());
        let found: HashSet<usize> = found.iter().flatten().map(|at| rows[*at]).collect();
        rows.retain(|row| !found.contains(row));
    }
    let select = |rows: &[usize], pats: &CoefNames| -> HashSet<usize> {
        let shown = names_of(rows);
        let index = RowIndex::new(&shown, |at| regular[rows[at]]);
        let found = pats.iter().flat_map(|pat| index.find(pat));
        found.flatten().map(|at| rows[at]).collect()
    };
    opts.keep.check(|pat| is_row(&rows, pat))?;
    if !opts.keep.is_empty() {
        let kept = select(&rows, opts.keep);
        rows.retain(|row| kept.contains(row));
        left.retain(|row| opts.keep.iter().any(|pat| is_row(&[*row], pat)));
    }
    // `drop()` can also name the hidden rows.
    opts.drop
        .check(|pat| is_row(&rows, pat) || is_row(&left, pat))?;
    if !opts.drop.is_empty() {
        let dropped = select(&rows, opts.drop);
        rows.retain(|row| !dropped.contains(row));
    } else if opts.drops_cons {
        rows.retain(|row| term_label(split_key(&names[*row]).1) != "_cons");
    }

    let shown = names_of(&rows);
    let eqs = distinct(shown.iter().map(|name| split_key(name).0));
    let mut out = TableRows {
        eqs: eqs.into_iter().map(str::to_string).collect(),
        stacked: shown.clone(),
        rows: shown,
        indicated,
        columns: (0..columns.len()).collect(),
        spans: spans.to_vec(),
        names: (coefs.iter().cloned())
            .zip(names.iter().map(|name| vec![name.clone()]))
            .collect(),
    };
    if !opts.unstack {
        return Ok(out);
    }
    let shown = &std::mem::take(&mut out.rows);
    let index = RowIndex::new(shown, |at| regular[rows[at]]);
    let eq_at = |eq: &str| index.eqs.iter().position(|other| *other == eq);
    // The names equation by equation and `_cons` last, but in front those that `order()` has as
    // they are. A wildcard stands for the names that it finds before `order()` marks a base level
    // (`*h` for `1.h`, not `1b.h`) and before any row is removed.
    let name_of = |row: &'_ usize| split_key(term_label(&shown[*row])).1;
    let mut walk: Vec<usize> = (0..shown.len()).collect();
    walk.sort_by_key(|at| (name_of(at) == "_cons", eq_at(split_key(&shown[*at]).0)));
    let typed = opts.order.iter().filter(|tok| !is_whole_equation(tok));
    let front = typed.flat_map(|tok| {
        let name = split_key(tok).1;
        let is_open = name.contains(['*', '?']);
        let is_match = matcher(tok, &coefs);
        let found = coefs.iter().filter(|coef| is_open && is_match(coef));
        let found = distinct(found.map(|coef| split_key(term_label(coef)).1));
        match found.is_empty() {
            true => vec![name],
            false => found,
        }
    });
    let front = front.filter_map(|name| walk.iter().find(|at| name_of(at) == name));
    let mut taken = HashSet::new();
    let walk = front.chain(&walk).filter(|at| taken.insert(name_of(at)));
    out.names.values_mut().for_each(Vec::clear);
    for at in walk {
        out.rows.push(name_of(at).to_string());
        // A value is that of the first row that the name finds in the equation.
        let found = index.eqs.iter().filter_map(|eq| index.first(eq, *at));
        for key in found.filter_map(|row| coefs.get(rows[row])) {
            let names = out.names.entry(key.clone()).or_default();
            names.push(name_of(at).to_string());
        }
    }
    // The equations of a model have the order of the rows. One without a value has no column if the
    // model has another.
    let has_row = |key: &String| out.names.get(key).is_some_and(|names| !names.is_empty());
    let has_value = |at: &usize| own[*at].iter().any(has_row);
    out.columns.clear();
    let mut first = 0;
    for span in &mut out.spans {
        let mut columns_of: Vec<usize> = (first..first + *span).collect();
        first += *span;
        if columns_of.iter().any(has_value) {
            columns_of.retain(has_value);
        }
        columns_of.sort_by_key(|at| eq_at(&columns[*at].0));
        *span = columns_of.len();
        out.columns.extend(columns_of);
    }
    for indicated in &mut out.indicated {
        *indicated = out.columns.iter().map(|at| indicated[*at]).collect();
    }
    Ok(out)
}

/// The items without repetitions.
fn distinct<T: Copy + Eq + std::hash::Hash>(items: impl Iterator<Item = T>) -> Vec<T> {
    let mut seen = HashSet::new();
    items.filter(|item| seen.insert(*item)).collect()
}

// ---------------------------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------------------------

/// Format `v` with Stata `%w.dg[c]` matching Stata 19.5's comma-width budgeting: for `%w.0gc`,
/// Stata reserves space for thousands commas inside the display width before rounding so that
/// e.g. `1234.564` under `%9.0gc` renders as `1,234.56` (8 chars) rather than dropping the comma.
fn fmt_stata_g_spec(v: f64, width: usize, decimals: usize, comma: bool) -> String {
    let v = if v == 0.0 { 0.0 } else { v };
    if comma && decimals == 0 && v.is_finite() && v.abs() >= 1000.0 {
        let int_digits = (v.abs().log10().floor() as usize) + 1;
        let commas = (int_digits - 1) / 3;
        if int_digits + commas <= width.saturating_sub(2) {
            let eff_w = width.saturating_sub(commas).max(2);
            let spec = format!("%{eff_w}.0g");
            if let Some(s) =
                crate::runtime::expr_ext::format_display(crate::dataset::StataNum::Finite(v), &spec)
            {
                return insert_commas(s.trim());
            }
        }
    }
    let spec = format!("%{width}.{decimals}g{}", if comma { "c" } else { "" });
    crate::runtime::expr_ext::format_display(crate::dataset::StataNum::Finite(v), &spec)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| fmt_general(v))
}

/// Format `v` with Stata `%w.df[c]` respecting exact display width `width` for comma & overflow
/// budgeting (matching `string(x, "%w.df[c]")` in StataNow/SE 19.5).
fn fmt_stata_f_spec(v: f64, width: usize, decimals: usize, comma: bool) -> String {
    let clean = if v.abs() < 1e-15 { 0.0 } else { v };
    let spec = format!("%{width}.{decimals}f{}", if comma { "c" } else { "" });
    crate::runtime::expr_ext::format_display(crate::dataset::StataNum::Finite(clean), &spec)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| fmt_fixed(clean, decimals))
}

/// Format `v` with Stata `%w.de` scientific notation (matching `string(x, "%w.de")` in Stata 19.5).
fn fmt_stata_e_spec(v: f64, width: usize, decimals: usize) -> String {
    let clean = if v == 0.0 { 0.0 } else { v };
    let spec = format!("%{width}.{decimals}e");
    crate::runtime::expr_ext::format_display(crate::dataset::StataNum::Finite(clean), &spec)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| fmt_e(clean, decimals))
}

pub(crate) fn fmt_num(v: f64, fmt: NumFmt) -> String {
    if !v.is_finite() {
        return ".".to_string();
    }
    let v = if v == 0.0 { 0.0 } else { v };
    match fmt {
        NumFmt::Fixed(d) => fmt_fixed(v, d),
        NumFmt::StataFixed {
            width,
            decimals,
            comma,
        } => fmt_stata_f_spec(v, width, decimals, comma),
        NumFmt::StataExp { width, decimals } => fmt_stata_e_spec(v, width, decimals),
        NumFmt::Auto(sig) => fmt_auto(v, sig),
        NumFmt::General => fmt_general(v),
        NumFmt::Digits {
            width,
            decimals,
            comma,
        } => fmt_stata_g_spec(v, width, decimals, comma),
    }
}

/// Strip leading zero before the decimal point (`0.123` -> `.123`, `-0.123` -> `-.123`) for `nolz`.
pub(crate) fn strip_leading_zero(s: String) -> String {
    if let Some(rest) = s.strip_prefix("0.") {
        format!(".{rest}")
    } else if let Some(rest) = s.strip_prefix("-0.") {
        format!("-.{rest}")
    } else {
        s
    }
}

/// The number behind the statistic `name` of a model. `aic`, `bic`, the `p` of the model and `rank`
/// are computed: the first two whatever `e()` has, the others where it has none.
pub(crate) fn lookup_model_scalar(store: &ReturnStore, name: &str) -> Option<f64> {
    use crate::estimation::ml_common::{chi2_tail, f_tail};
    let number = |name: &str| match store.get_scalar(name) {
        Some(StataScalar::Float(v)) => Some(*v),
        _ => None,
    };
    let finite = |name: &str| number(name).filter(|v| v.is_finite());
    if matches!(name, "aic" | "bic")
        && let Some(ll) = finite("ll")
        && let Some(df) = finite("rank").or_else(|| finite("df_m").map(|df| df + 1.0))
    {
        if name == "aic" {
            return Some(-2.0 * ll + 2.0 * df);
        }
        let n = finite("N").filter(|n| *n > 0.0)?;
        return Some(-2.0 * ll + n.ln() * df);
    }
    if store.get_scalar(name).is_some() && !(name == "rank" && finite(name).is_none()) {
        return number(name);
    }
    match name {
        "p" if store.get_scalar("F").is_some() => {
            let (df_m, df_r) = (finite("df_m")?, finite("df_r")?);
            let f = finite("F").filter(|_| df_m > 0.0 && df_r > 0.0)?;
            Some(f_tail(df_m, df_r, f))
        }
        "p" => {
            let df_m = finite("df_m").filter(|df| *df > 0.0)?;
            Some(chi2_tail(df_m, finite("chi2")?))
        }
        "rank" => {
            let on_diagonal = |v: &StataMatrix| {
                let cells = (0..v.rows.min(v.cols)).map(|i| &v.values[i * (v.cols + 1)]);
                cells
                    .filter(|c| !matches!(c, MatrixCell::Finite(x) if *x == 0.0))
                    .count()
            };
            Some(store.get_matrix("V").map_or(0, on_diagonal) as f64)
        }
        _ => None,
    }
}

/// What `stats()` prints for `name`: a number, a missing value, the text in `e(name)` or nothing.
pub(crate) fn stat_text(store: &ReturnStore, name: &str, number: impl Fn(f64) -> String) -> String {
    if let Some(v) = lookup_model_scalar(store, name).filter(|v| v.is_finite()) {
        return number(v);
    }
    let has = |name: &str| store.get_scalar(name).is_some();
    match store.get_scalar(name) {
        Some(StataScalar::Missing(m)) => m.as_str().replace(".z", ""),
        _ if name == "p" && (has("F") || has("chi2")) => ".".to_string(),
        _ if name == "p" => String::new(),
        _ => match store.get_macro(name) {
            Some(text) => text.to_string(),
            None if matches!(name, "aic" | "bic") => ".".to_string(),
            None => String::new(),
        },
    }
}

fn insert_commas(s: &str) -> String {
    if s.contains(['e', 'E']) {
        return s.to_string();
    }
    let (sign, body) = s.strip_prefix('-').map_or(("", s), |b| ("-", b));
    let (int, frac) = body
        .split_once('.')
        .map_or((body, None), |(i, f)| (i, Some(f)));
    let mut grouped = String::new();
    for (i, ch) in int.chars().enumerate() {
        if i > 0 && (int.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(ch);
    }
    match frac {
        Some(f) => format!("{sign}{grouped}.{f}"),
        None => format!("{sign}{grouped}"),
    }
}

fn fmt_e(v: f64, dec: usize) -> String {
    let raw = format!("{v:.dec$e}");
    let Some((mant, exp)) = raw.split_once('e') else {
        return raw;
    };
    let e: i32 = exp.parse().unwrap_or(0);
    if e >= 0 {
        format!("{mant}e+{e:02}")
    } else {
        format!("{mant}e-{:02}", -e)
    }
}

/// `estout` adaptive `a#` format (black-box estout 3.34 under Stata 19.5).
///
/// - A value that is an integer at 16 significant digits (`1 + 2ulp`, not `1 + 3ulp` nor
///   `0.9999999999999998`) prints without decimals while that takes at most 12 characters
///   (`-10000000000`, `100000000000`), else as `%.5e` (`1.00000e+12`).
/// - `|x| >= 1` prints `max(1, sig - floor(log10|x|))` decimals while the fixed string takes
///   at most 11 characters (`999999999.5`, `-12345678.9`), else `%.5e` (`1.23457e+09`).
/// - `|x| < 1` prints `sig - 1 - floor(log10|x|)` decimals while that is at most 9, else
///   `%.(sig-1)e` (`1.23e-08`; five mantissa decimals under `a1`).
fn fmt_auto(v: f64, sig: usize) -> String {
    let v = if v == 0.0 { 0.0 } else { v };
    let a = v.abs();
    if a == 0.0 {
        return "0".to_string();
    }
    let rounded: f64 = format!("{v:.15e}").parse().unwrap_or(v);
    if rounded.fract() == 0.0 {
        let s = format!("{rounded:.0}");
        return if s.len() <= 12 { s } else { fmt_e(v, 5) };
    }
    let mag = a.log10().floor() as i32;
    if a >= 1.0 {
        let dec = (sig as i32 - mag).max(1) as usize;
        let s = format!("{v:.dec$}");
        if s.len() <= 11 { s } else { fmt_e(v, 5) }
    } else {
        let dec = sig as i32 - 1 - mag;
        if dec > 9 {
            fmt_e(v, if sig <= 1 { 5 } else { sig - 1 })
        } else {
            let d = dec.max(0) as usize;
            format!("{v:.d$}")
        }
    }
}

/// `estout` fixed `#` format: `d` decimals. A number whose sign and integer digits, before it is
/// rounded, exceed 8 characters (without decimals 9) is written as `display` does with `%#.#f`.
fn fmt_fixed(v: f64, d: usize) -> String {
    let v = if v == 0.0 { 0.0 } else { v };
    let whole = usize::from(v < 0.0) + format!("{:.0}", v.abs().trunc()).len();
    if whole <= if d == 0 { 9 } else { 8 } {
        return format!("{v:.d$}");
    }
    let spec = format!("%{}.{d}f", 9 + d);
    crate::runtime::expr_ext::format_display(crate::dataset::StataNum::Finite(v), &spec)
        .map_or_else(|| fmt_e(v, d), |text| text.trim().to_string())
}

/// Stata `%9.0g`.
fn fmt_general(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    crate::runtime::expr_ext::format_display(crate::dataset::StataNum::Finite(v), "%9.0g")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| v.to_string())
}

pub(crate) fn stars_for(p: Option<f64>, levels: &[StarLevel]) -> String {
    let Some(p) = p else {
        return String::new();
    };
    let mut best: Option<&StarLevel> = None;
    for l in levels {
        if p < l.threshold && best.is_none_or(|b| l.threshold < b.threshold) {
            best = Some(l);
        }
    }
    best.map(|l| l.symbol.clone()).unwrap_or_default()
}

// ---------------------------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------------------------

struct Plan {
    opts: Opts,
    models: Vec<Model>,
    /// Number of table columns produced by each original model (differs from `[1; n]` under `unstack`).
    orig_model_spans: Vec<usize>,
    coefs: Vec<String>,
    /// The equations of the rows, see [`TableRows::eqs`].
    eqs: Vec<String>,
    /// `indicate()` rows: label and one Yes/No text per model.
    indicators: Vec<(String, Vec<String>)>,
    cells: Vec<Vec<Cell>>,
    /// `cells` as printed: under `onecell` the statistics of a column are one cell.
    grid: Vec<Vec<Cell>>,
    layout: CellLayout,
    stars: Vec<StarLevel>,
    stats: Vec<StatRow>,
    discrete_terms: HashSet<String>,
}

fn build_plan(
    session: &mut StataSession,
    names: &[String],
    opts: Opts,
) -> Result<Plan, SessionError> {
    let session = &*session;
    let cells = opts.table_cells();
    if let Some(spec) = &opts.transform {
        let mut leaves = cells.iter().flatten().flat_map(TableCell::leaves);
        let need_se = leaves.any(|c| c.stat == "se");
        validate_transform_spec(spec, session, need_se)?;
    }
    let stars = opts.star_levels();
    let stores = model_stores(session, names)?;
    let mains = main_equations(&stores, opts.unstack, opts.noomitted, opts.nobaselevels);
    let mut models: Vec<Model> = (stores.into_iter().zip(&mains))
        .map(|((name, store), main)| {
            let main = main.as_deref();
            Model::new(name, store, &cells, &opts.rename, main, opts.margin)
        })
        .collect();
    let discrete_terms: HashSet<String> = models
        .iter()
        .flat_map(|m| m.discrete_terms.iter().cloned())
        .collect();
    for (orig_idx, model) in models.iter_mut().enumerate() {
        model.eform = opts.model_eform(orig_idx);
        if let Some(spec) = &opts.transform {
            model.has_transform = true;
            let df_r = residual_df(&model.store);
            let crit = ci_critical_value(df_r, opts.ci_level());
            let b_mat = model.store.get_matrix("b");
            let v_mat = model.store.get_matrix("V");
            for own_key in model.own.clone() {
                let match_eq = if mains[orig_idx].as_deref() == Some(norm_eq(&own_key.0)) {
                    "main"
                } else if own_key.0.is_empty() {
                    "_"
                } else {
                    own_key.0.as_str()
                };
                if let Some(rule) = spec.match_rule(orig_idx, match_eq)
                    && let Some(&col_j) = model.b_index.get(&own_key)
                {
                    let b_val = b_mat
                        .and_then(|m| m.values.get(col_j))
                        .and_then(|c| match c {
                            MatrixCell::Finite(v) if v.is_finite() => Some(*v),
                            _ => None,
                        });
                    let se_val = v_mat
                        .and_then(|v| v.values.get(col_j * v.cols + col_j))
                        .and_then(|c| match c {
                            MatrixCell::Finite(x) if *x > 0.0 && x.is_finite() => Some(x.sqrt()),
                            _ => None,
                        });
                    let tc = eval_transformed_cell(rule, b_val, se_val, crit, session);
                    model.transformed.insert(own_key, tc);
                }
            }
        }
    }
    if opts.noomitted || opts.nobaselevels {
        for model in &mut models {
            model.suppress_flagged(opts.noomitted, opts.nobaselevels);
        }
    }
    let orig_model_spans: Vec<usize> = if opts.unstack {
        let drop_empty = opts.noomitted || opts.nobaselevels;
        let mut spans = Vec::with_capacity(models.len());
        let mut unstacked = Vec::new();
        for m in models {
            let parts = m.unstacked(drop_empty);
            spans.push(parts.len());
            unstacked.extend(parts);
        }
        models = unstacked;
        spans
    } else {
        vec![1; models.len()]
    };

    let mut coefs = align_models(&mut models, opts.unstack);
    // A row needs a value for some cell in some model (e.g. a regression's coefficients do not
    // appear in `cells(mean sd)` tables).
    coefs.retain(|c| {
        (opts.margin
            && (opts.is_estout || opts.constant_explicit || !opts.margin_esttab_defaults)
            && split_key(c).1 == "_cons"
            && models.iter().any(|m| m.has_coef(c)))
            || models.iter().any(|m| {
                let mut leaves = cells.iter().flatten().flat_map(TableCell::leaves);
                leaves.any(|cell| {
                    m.stat(&cell.stat, c).is_some()
                        || (cell.stat == "beta" && cell.star && m.has_coef(c))
                })
            })
    });
    // A row survives `noomitted` / `nobaselevels` when some model has a regular coefficient.
    let is_hidden = |c: &&String| {
        let has_regular = |set: fn(&Model) -> &HashSet<(String, String)>| {
            let mut models = models.iter().filter(|m| m.has_coef(c));
            models.any(|m| !m.flagged(set(m), c))
        };
        models.iter().any(|m| m.has_coef(c))
            && ((opts.noomitted && !has_regular(|m| &m.omitted))
                || (opts.nobaselevels && !has_regular(|m| &m.base)))
    };
    let hidden: HashSet<String> = coefs.iter().filter(is_hidden).cloned().collect();
    let own = |m: &Model| {
        let mut places = HashMap::new();
        for (place, own) in m.own.iter().enumerate() {
            places.entry(own).or_insert(place);
        }
        let mut keys: Vec<String> = m.keys.keys().cloned().collect();
        keys.sort_by_cached_key(|key| places.get(&m.keys[key]).copied());
        (m.unstack_eq.clone().unwrap_or_default(), keys)
    };
    let columns: Vec<(String, Vec<String>)> = models.iter().map(own).collect();
    // `noconstant`, `margin`, `eform` and `beta` stand for `drop(_cons)`: a `drop()` replaces it.
    let changed = opts.margin_esttab_defaults || opts.bare_eform || opts.beta_option;
    let selection = RowOptions {
        order: &opts.order,
        indicate: opts.indicate.iter().map(|g| &g.patterns[..]).collect(),
        keep: &opts.keep,
        drop: &opts.drop,
        drops_cons: opts.noconstant || (!opts.is_estout && !opts.constant_explicit && changed),
        unstack: opts.unstack,
    };
    let table = select_rows(&coefs, &hidden, &columns, &orig_model_spans, &selection)?;
    for (m, (eq, keys)) in models.iter_mut().zip(&columns) {
        let own = std::mem::take(&mut m.keys);
        for (key, names) in table.names_of(eq, keys) {
            m.keys
                .extend(names.into_iter().map(|name| (name, own[&key].clone())));
        }
    }
    let models = table.arrange(models);
    let orig_model_spans = table.spans;
    let eqs = table.eqs;
    coefs = table.rows;
    let indicators: Vec<(String, Vec<String>)> = (opts.indicate.iter().zip(table.indicated))
        .map(|(group, columns)| {
            let text = |is_yes| if is_yes { &group.yes } else { &group.no };
            let texts = columns.into_iter().map(|is_yes| text(is_yes).clone());
            (group.label.clone(), texts.collect())
        })
        .collect();
    let stats = opts.stat_rows(&cells);
    check_cell_names(&cells, &table.stacked)?;
    let grid = opts.printed_cells(&cells);
    let mut layout = CellLayout::new(
        &grid,
        grid_cols(&grid),
        &orig_model_spans,
        &table.stacked,
        |col| has_stat_star(&stats, col),
    );
    if opts.stardetach {
        layout.detach_stars();
    }
    Ok(Plan {
        opts,
        models,
        orig_model_spans,
        coefs,
        eqs,
        indicators,
        cells,
        grid,
        layout,
        stars,
        stats,
        discrete_terms,
    })
}

pub(crate) fn grid_cols(grid: &[Vec<Cell>]) -> usize {
    grid.iter().map(Vec::len).max().unwrap_or(1).max(1)
}

/// The name of a coefficient in each block of the table, as `keep()` and `drop()` see it.
fn block_keys(models: &[Model], coef: &str) -> Vec<String> {
    let own = |m: &Model| match &m.unstack_eq {
        Some(eq) => coef_key(eq, split_key(coef).1),
        None => coef.to_string(),
    };
    models.iter().map(own).collect()
}

impl Plan {
    fn any_star(&self) -> bool {
        let mut leaves = self.cells.iter().flatten().flat_map(TableCell::leaves);
        leaves.any(TableCell::star)
    }

    /// The text of a statistic of the coefficient `coefs[ci]` and its stars, without markup.
    fn cell_text(&self, m: &Model, ci: usize, cell: &Cell) -> (String, String) {
        let (o, coef) = (&self.opts, &self.coefs[ci]);
        if let Some(drop_lbl) = &o.dropped
            && m.has_coef(coef)
            && !m.flagged(&m.suppressed, coef)
            && (m.flagged(&m.omitted, coef) || m.flagged(&m.base, coef))
        {
            let text = if cell.stat == "b" { drop_lbl } else { "" };
            return (text.to_string(), String::new());
        }
        let fmt = cell.fmt_at(ci);
        let show = |stat: &str, lz: bool| match self.stat(m, stat, coef)? {
            StatVal::Blank => None,
            StatVal::Dot => Some(o.marked(".".to_string())),
            StatVal::Finite(x) => {
                let x = if cell.scope.abs { x.abs() } else { x };
                let text = fmt_num(x, fmt);
                Some(o.marked(if lz { text } else { strip_leading_zero(text) }))
            }
        };
        let text = if cell.stat == "ci" {
            let sep = cell.ci_sep.as_deref().unwrap_or(",");
            show("ci_l", true).and_then(|lo| Some(format!("{lo}{sep}{}", show("ci_u", true)?)))
        } else {
            show(&cell.stat, !o.nolz)
        };
        let starred = cell.star && (text.is_some() || (cell.stat == "beta" && m.has_coef(coef)));
        let stars = if starred {
            stars_for(m.p(coef).and_then(StatVal::as_finite), &self.stars)
        } else {
            String::new()
        };
        let text = match (text, &cell.par) {
            (None, _) => cell.scope.vacant.clone(),
            (Some(text), Some((open, close))) => format!("{open}{text}{close}"),
            (Some(text), None) => text,
        };
        (text, stars)
    }

    /// `stat_value` with the bounds `ci_l` and `ci_u` of the confidence interval.
    fn stat(&self, m: &Model, stat: &str, coef: &str) -> Option<StatVal> {
        let side = match stat {
            "ci_l" => -1.0,
            "ci_u" => 1.0,
            _ => return stat_value(m, stat, coef),
        };
        let Some(StatVal::Finite(b)) = m.stat("b", coef) else {
            return None;
        };
        let se = m.se(coef).filter(|se| *se != StatVal::Blank)?;
        let transformed = m.keys.get(coef).and_then(|k| m.transformed.get(k));
        if let Some((lo, hi)) = transformed.and_then(|tc| tc.ci) {
            let bound = if side < 0.0 { lo } else { hi };
            return Some(bound.map_or(StatVal::Dot, StatVal::Finite));
        }
        let df_r = residual_df(&m.store);
        let crit = ci_critical_value(df_r, self.opts.ci_level());
        let bound = match se {
            StatVal::Finite(se) if se.is_finite() => b + side * crit * se,
            // An omitted or base coefficient.
            _ if b == 0.0 => b,
            _ => return Some(StatVal::Dot),
        };
        Some(StatVal::Finite(if m.eform && !m.has_transform {
            bound.exp()
        } else {
            bound
        }))
    }
}

/// Parse `[namelist] [using file]` with optional quotes.
fn parse_head(main: &str) -> Result<(Vec<String>, Option<String>), SessionError> {
    let mut names = head_words(main)?;
    let Some(at) = names.iter().position(|name| name == "using") else {
        return Ok((names, None));
    };
    let file = names.split_off(at);
    match file.as_slice() {
        [_, file] if !file.contains('"') => Ok((names, Some(file.clone()))),
        _ => Err(SessionError::syntax("using needs one file name")),
    }
}

/// Run a call that writes a TeX, RTF or HTML table.
pub(crate) fn exec_markup(session: &mut StataSession, call: Call) -> Result<(), SessionError> {
    let Call {
        names,
        using,
        matrix,
        mut opts,
    } = call;
    let beyond_html = opts.longtable
        || opts.page.is_some()
        || opts.width.is_some()
        || opts.alignment.is_some()
        || opts.mgroups.is_some()
        || opts.onecell
        || opts.eqlabels_options
        || matrix.is_some();
    if opts.format == Format::Html && beyond_html {
        return Err(SessionError::not_implemented(
            "esttab, html of a matrix or with alignment(), eqlabels() options, longtable, \
             mgroups(), onecell, page or width()",
        ));
    }
    let is_model_table = !opts.is_estout && matrix.is_none();
    if opts.numbers_delims.is_some() && opts.format == Format::Tex && is_model_table {
        return Err(SessionError::syntax("option numbers() not allowed"));
    }
    estout_defaults(&mut opts);
    if let Some(spec) = matrix {
        let mat = matrix_of(session, &spec, &opts)?;
        let name = spec.display_name();
        let table = match opts.format {
            Format::Rtf => render_matrix_rtf_body(session, &name, &mat, &spec, &opts),
            _ => render_matrix_tex(session, &name, &mat, &spec, &opts),
        };
        set_matrix_returns(session, mat);
        return write_markup(session, &opts, using, table);
    }
    let plan = build_plan(session, &names, opts)?;
    let table = match plan.opts.format {
        Format::Rtf => render_rtf_body(session, &plan),
        _ => render_tex(session, &plan),
    };
    set_returns(session, &plan);
    write_markup(session, &plan.opts, using, table)
}

/// The TeX tables of `estout` have none of what `esttab` puts around them.
fn estout_defaults(opts: &mut Opts) {
    if !opts.is_estout {
        return;
    }
    opts.bare_title_and_note();
    opts.prehead.get_or_insert_default();
    opts.posthead.get_or_insert_default();
    opts.prefoot.get_or_insert_default();
    opts.postfoot.get_or_insert_default();
    opts.numbers.get_or_insert(false);
    opts.raw_stars = true;
    opts.nostar = true;
    opts.notes.get_or_insert(false);
}

fn write_markup(
    session: &mut StataSession,
    opts: &Opts,
    using: Option<String>,
    table: String,
) -> Result<(), SessionError> {
    if opts.format != Format::Rtf {
        return write_output(session, opts, using, &table, None);
    }
    let has_head = !opts.fragment && opts.prehead.is_none();
    let has_foot = !opts.fragment && opts.postfoot.is_none();
    let head = match has_head {
        true => rtf_preamble(session) + "\n",
        false => String::new(),
    };
    let foot = if has_foot { "}\n" } else { "" };
    let text = opts.substituted(format!("{head}{table}\n{foot}"));
    let table = opts.substituted(table);
    // `append` puts a table without texts of its own behind the last one of the file.
    let inner = (has_head && has_foot).then_some(table.as_str());
    write_output(session, opts, using, &text, inner)
}

/// Write `text` to the file or show it. `inner` is the RTF table in it, which `append` adds to the
/// tables of the file.
pub(crate) fn write_output(
    session: &mut StataSession,
    opts: &Opts,
    using: Option<String>,
    text: &str,
    inner: Option<&str>,
) -> Result<(), SessionError> {
    let is_text = matches!(opts.format, Format::Fixed | Format::Tab | Format::Csv);
    let show = |session: &mut StataSession| {
        if is_text {
            session.write_output_line("");
        }
        for line in text.lines() {
            session.write_output_line(&crate::byte_text::display_text(line));
        }
    };
    let Some(mut file) = using else {
        show(session);
        return Ok(());
    };
    if !opts.is_estout && Path::new(&file).extension().is_none() {
        // Without an option for it, the format comes from `style()`.
        file.push_str(match (opts.format_option, opts.format) {
            (Some("smcl"), _) => ".smcl",
            (Some(_), Format::Csv) => ".csv",
            (Some(_), Format::Tex) => ".tex",
            (Some(_), Format::Rtf) => ".rtf",
            (Some(_), Format::Html) => ".html",
            _ => ".txt",
        });
    }
    let path = match inner {
        Some(inner) if opts.append => {
            write_rtf_append_file(session, &file, text, inner, opts.replace)?
        }
        _ => write_table_file(session, &file, text, opts.replace, opts.append)?,
    };
    if opts.also_type {
        show(session);
    }
    session.write_output_line(&format!("(output written to {})", path.display()));
    Ok(())
}

/// Append an RTF table body into an existing `.rtf` file by inserting before its final `}`
/// while preserving any trailing content after that `}` (matching Stata `esttab ..., rtf append`).
fn write_rtf_append_file(
    session: &mut StataSession,
    raw: &str,
    full: &str,
    body: &str,
    replace: bool,
) -> Result<std::path::PathBuf, SessionError> {
    if replace {
        return Err(SessionError::syntax(
            "options replace and append may not be combined",
        ));
    }
    let resolved = session.resolve_write_path(raw)?;
    let existing = if let Some(fs) = session.memory_fs() {
        fs.read_bytes(&resolved).ok()
    } else {
        std::fs::read(&resolved).ok()
    };
    if let Some(bytes) = existing
        && let Ok(text) = std::str::from_utf8(&bytes)
        && let Some(pos) = text.rfind('}')
    {
        let prefix = text[..pos].trim_end_matches(['\r', '\n']);
        let suffix = &text[pos..];
        let trailing = if suffix.ends_with('\n') { "" } else { "\n" };
        let merged = format!("{prefix}\n{body}\n{suffix}{trailing}");
        return write_table_file(session, raw, &merged, true, false);
    }
    write_table_file(session, raw, full, false, true)
}

/// Write `text` to the `esttab` / `estout` output file `raw` through the workspace-root policy
/// (one confined descriptor; atomic replacement). `append` adds the table after the existing
/// contents (creating the file when absent); `replace` and `append` together are `r(198)`,
/// and an existing file without either is `r(602)` (black-box Stata 19.5 `esttab`). Returns
/// the resolved path for the confirmation line.
fn write_table_file(
    session: &mut StataSession,
    raw: &str,
    text: &str,
    replace: bool,
    append: bool,
) -> Result<std::path::PathBuf, SessionError> {
    use std::io::Read as _;
    if replace && append {
        return Err(SessionError::syntax(
            "options replace and append may not be combined",
        ));
    }
    if raw.trim().ends_with('.') {
        return Err(SessionError::runtime(
            198,
            format!("invalid filename `{raw}`"),
        ));
    }
    let resolved = session.resolve_write_path(raw)?;
    if let Some(fs) = session.memory_fs() {
        let mut bytes = Vec::new();
        if append {
            match fs.read_bytes(&resolved) {
                Ok(existing) => bytes = existing,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(SessionError::IoError {
                        message: format!("could not read {}: {err}", resolved.display()),
                        rc: 603,
                    });
                }
            }
        }
        let text_bytes = crate::byte_text::text_to_bytes(text);
        bytes.extend_from_slice(&text_bytes);
        fs.write_bytes(&resolved, &bytes, replace || append, false)
            .map_err(|err| match err.kind() {
                std::io::ErrorKind::AlreadyExists => SessionError::runtime(
                    602,
                    format!("file {} already exists", resolved.display()),
                ),
                _ => SessionError::IoError {
                    message: format!("could not write {}: {err}", resolved.display()),
                    rc: 603,
                },
            })?;
        return Ok(resolved);
    }
    let path = &session.lexical_path(raw);
    let mut bytes = Vec::new();
    if append {
        match session.open_read_confined(path) {
            Ok(mut opened) => {
                opened
                    .file
                    .read_to_end(&mut bytes)
                    .map_err(|err| SessionError::IoError {
                        message: format!("could not read {}: {err}", resolved.display()),
                        rc: 603,
                    })?;
            }
            Err(err) if err.io_kind() == Some(std::io::ErrorKind::NotFound) => {}
            Err(err) => return Err(crate::session::confined_open_error(&err, path)),
        }
    }
    let text_bytes = crate::byte_text::text_to_bytes(text);
    bytes.extend_from_slice(&text_bytes);
    let (dir, name) = session.open_parent_confined(path).map_err(|err| {
        if err.io_kind() == Some(std::io::ErrorKind::NotFound) {
            SessionError::IoError {
                message: format!("file {} could not be opened", resolved.display()),
                rc: 603,
            }
        } else {
            crate::session::confined_open_error(&err, path)
        }
    })?;
    dir.write_atomically(&name, &bytes, replace || append)
        .map_err(|err| match err.kind() {
            std::io::ErrorKind::AlreadyExists => {
                SessionError::runtime(602, format!("file {} already exists", resolved.display()))
            }
            _ => SessionError::IoError {
                message: format!("could not write {}: {err}", resolved.display()),
                rc: 603,
            },
        })?;
    Ok(resolved)
}

pub(crate) fn matrix_of(
    session: &StataSession,
    spec: &MatrixSpec,
    opts: &Opts,
) -> Result<StataMatrix, SessionError> {
    let mat = resolve_matrix_spec(session, spec)?;
    transform_matrix_rows(mat, &opts.rename, &opts.keep, &opts.drop, &opts.order)
}

fn set_matrix_returns(session: &mut StataSession, mat: StataMatrix) {
    let r = session.r_returns_mut();
    r.clear();
    r.set_matrix("coefs", mat);
}

/// Compute and set `r(coefs)` / `r(stats)` for a call that writes a table in plain text.
pub(crate) fn set_table_returns(
    session: &mut StataSession,
    mut call: Call,
) -> Result<(), SessionError> {
    if let Some(spec) = &call.matrix {
        let mat = matrix_of(session, spec, &call.opts)?;
        set_matrix_returns(session, mat);
        return Ok(());
    }
    estout_defaults(&mut call.opts);
    let plan = build_plan(session, &call.names, call.opts)?;
    set_returns(session, &plan);
    Ok(())
}

/// Black-box estout: the unnamed active results are called "active" in r(coefs)/r(stats).
fn returns_name(name: &str) -> String {
    if name == "." {
        "active".to_string()
    } else {
        name.to_string()
    }
}

fn stat_value(m: &Model, stat: &str, coef: &str) -> Option<StatVal> {
    if m.flagged(&m.suppressed, coef) {
        return None;
    }
    if m.has_coef(coef)
        && let Some(tc) = m.keys.get(coef).and_then(|k| m.transformed.get(k))
    {
        return match stat {
            "b" => m.stat("b", coef).map(|sv| match sv {
                StatVal::Finite(_) => tc.b.map_or(StatVal::Dot, StatVal::Finite),
                other => other,
            }),
            "se" => {
                let se = m.se(coef)?;
                if se == StatVal::Blank {
                    return Some(StatVal::Blank);
                }
                if se.as_finite().is_some() {
                    Some(tc.se.map_or(StatVal::Dot, StatVal::Finite))
                } else {
                    Some(StatVal::Dot)
                }
            }
            other => m.stat(other, coef),
        };
    }
    if !m.eform || m.has_transform {
        return m.stat(stat, coef);
    }
    if !m.has_coef(coef) {
        return None;
    }
    match stat {
        "b" => m.stat("b", coef).map(|sv| match sv {
            StatVal::Finite(v) => StatVal::Finite(v.exp()),
            other => other,
        }),
        "se" => {
            let se = m.se(coef)?;
            if se == StatVal::Blank {
                return Some(StatVal::Blank);
            }
            Some(match (m.b(coef), se.as_finite()) {
                (Some(b), Some(s)) if b.is_finite() && s.is_finite() => {
                    StatVal::Finite(b.exp() * s)
                }
                _ => StatVal::Dot,
            })
        }
        other => m.stat(other, coef),
    }
}

fn set_returns(session: &mut StataSession, plan: &Plan) {
    // Statistics per model column: the cell statistics, plus `p` when stars need it.
    let leaves = plan.cells.iter().flatten().flat_map(TableCell::leaves);
    let mut stat_list: Vec<String> = leaves
        .filter(|c| !c.scope.blank)
        .flat_map(|c| match c.stat.as_str() {
            "ci" => vec!["ci_l".to_string(), "ci_u".to_string()],
            stat => vec![stat.to_string()],
        })
        .collect();
    if plan.any_star() && !stat_list.iter().any(|s| s == "p") {
        stat_list.push("p".into());
    }
    let ncols = plan.models.len() * stat_list.len();
    let mut values = Vec::with_capacity(plan.coefs.len() * ncols);
    for coef in &plan.coefs {
        for m in &plan.models {
            for s in &stat_list {
                values.push(match plan.stat(m, s, coef) {
                    Some(StatVal::Finite(v)) => MatrixCell::Finite(v),
                    Some(StatVal::Dot) => MatrixCell::Missing(StataMissing::Dot),
                    Some(StatVal::Blank) | None => MatrixCell::Missing(StataMissing::Z),
                });
            }
        }
    }
    let mut col_stripes = Vec::with_capacity(ncols);
    for m in &plan.models {
        for s in &stat_list {
            col_stripes.push((returns_name(&m.name), s.clone()));
        }
    }
    let coefs_m = StataMatrix {
        rows: plan.coefs.len(),
        cols: ncols,
        row_stripes: plan
            .coefs
            .iter()
            .map(|c| {
                let (eq, term) = split_key(c);
                (eq.to_string(), term_label(term).to_string())
            })
            .collect(),
        col_stripes,
        values,
        notes: Default::default(),
    };
    let mut stats: Vec<&str> = Vec::new();
    for s in &plan.stats {
        match s.layout_cells.is_empty() {
            true => stats.push(&s.name),
            false => stats.extend(
                (s.layout_cells.iter())
                    .flat_map(|cell| &cell.stats)
                    .map(|(name, _)| name.as_str()),
            ),
        }
    }
    // The stars of a statistic come from the p-value of the model.
    stats.extend(plan.stats.iter().any(StatRow::has_star).then_some("p"));
    let mut named = HashSet::new();
    stats.retain(|name| named.insert(*name));
    let mut svals = Vec::new();
    for name in &stats {
        for m in &plan.models {
            let value = lookup_model_scalar(&m.store, name).filter(|v| v.is_finite());
            let is_text = m.store.get_macro(name).is_some_and(|t| !t.is_empty());
            let absent = MatrixCell::Missing(if is_text {
                StataMissing::Y
            } else {
                StataMissing::Z
            });
            svals.push(match m.store.get_scalar(name) {
                Some(StataScalar::Missing(code)) => MatrixCell::Missing(*code),
                _ => value.map_or(absent, MatrixCell::Finite),
            });
        }
    }
    let stats_m = StataMatrix {
        rows: stats.len(),
        cols: plan.models.len(),
        row_stripes: stats
            .iter()
            .map(|name| (String::new(), name.to_string()))
            .collect(),
        col_stripes: plan
            .models
            .iter()
            .map(|m| (String::new(), returns_name(&m.name)))
            .collect(),
        values: svals,
        notes: Default::default(),
    };
    let r = session.r_returns_mut();
    r.clear();
    if coefs_m.rows > 0 && coefs_m.cols > 0 {
        r.set_matrix("coefs", coefs_m);
    }
    if stats_m.rows > 0 && stats_m.cols > 0 {
        r.set_matrix("stats", stats_m);
    }
}

// ---------------------------------------------------------------------------------------------
// Labels
// ---------------------------------------------------------------------------------------------

fn coef_label(session: &StataSession, plan: &Plan, key: &str) -> String {
    let coef = term_label(split_key(key).1);
    let mut out = coef_label_base(session, plan, key, coef);
    if plan.opts.margin && !plan.opts.nodiscrete && plan.discrete_terms.contains(coef) {
        out.push_str(plan.opts.discrete_suffix());
    }
    out
}

fn coef_label_base(session: &StataSession, plan: &Plan, key: &str, coef: &str) -> String {
    let alone = plan.opts.lone_constant(&plan.coefs, key);
    if let Some(label) = alone.or_else(|| plan.opts.given_label(key, coef)) {
        return label;
    }
    if coef == "_cons" {
        return if plan.opts.label_defaults && plan.opts.varlabels.is_none() {
            "Constant".to_string()
        } else {
            coef.to_string()
        };
    }
    if !plan.opts.label {
        // Black-box: a HTML table names interactions by their labels only.
        if coef.contains('#')
            && plan.opts.format != Format::Html
            && let Some(sep) = plan.opts.interaction.as_deref()
        {
            return coef.replace('#', sep);
        }
        return coef.to_string();
    }
    let ds = session.dataset();
    let var_label = |var: &str| -> String {
        let raw = ds.variable(var).and_then(|v| v.label_raw_bytes());
        raw.filter(|raw| !raw.is_empty()).map_or_else(
            || var.to_string(),
            |raw| crate::byte_text::bytes_to_text(raw).into_owned(),
        )
    };
    let atom_label = |atom: &str| -> String {
        let Some((op, name)) = atom.split_once('.') else {
            return var_label(atom);
        };
        let Ok(level) = op.parse::<i64>() else {
            let op = op.strip_prefix('c').unwrap_or(op);
            let dot = if op.is_empty() { "" } else { "." };
            return format!("{op}{dot}{}", var_label(name));
        };
        let Some(var) = ds.variable(name) else {
            return atom.to_string();
        };
        // Black-box Stata 19.5 `esttab, label`: an unlabeled level prints as the variable label (or
        // name), an equals sign and the level (`g=1`). A level that the value label does not name
        // is its number, even if the dataset has no such value label.
        let Some(label) = var.value_label_name.as_deref() else {
            return format!("{}={level}", var_label(name));
        };
        let named = i32::try_from(level).ok();
        let named = named.and_then(|k| ds.value_label_entry_bytes(label, k));
        named.map_or_else(
            || level.to_string(),
            |raw| crate::byte_text::bytes_to_text(raw).into_owned(),
        )
    };
    if coef.contains('#') {
        let default_sep = match plan.opts.format {
            Format::Tex => " $\\times$ ",
            _ => " # ",
        };
        let sep = plan.opts.interaction.as_deref().unwrap_or(default_sep);
        coef.split('#')
            .map(atom_label)
            .collect::<Vec<_>>()
            .join(sep)
    } else {
        atom_label(coef)
    }
}

/// The place of equation `eq` in `eqlabels()` with `unstack`: that among the equations of the rows.
fn eq_place(plan: &Plan, eq: &str) -> Option<usize> {
    (plan.eqs.iter()).position(|own| *own == eq || (own.is_empty() && eq == "_"))
}

/// The title of equation `eq`: the one that `eqlabels()` has at `place`, or under `label` its
/// variable label, or its name. Black-box: the headings of a table are counted, so an equation that
/// `order()` splits has two places.
fn eq_title(session: &StataSession, plan: &Plan, place: Option<usize>, eq: &str) -> String {
    if let Some(title) = place.and_then(|i| plan.opts.eqlabels.get(i)) {
        return title.clone();
    }
    let var = (session.dataset().variable(eq)).filter(|_| plan.opts.label);
    var.and_then(|v| v.label_raw_bytes())
        .filter(|b| !b.is_empty())
        .map_or_else(
            || eq.to_string(),
            |b| crate::byte_text::bytes_to_text(b).into_owned(),
        )
}

fn depvar_title(session: &StataSession, plan: &Plan, m: &Model) -> String {
    // Black-box Stata 19.5 (`esttab` on `mvreg`/`sureg`/multi-depvar models): the model title
    // uses only the first whitespace-delimited variable name of `e(depvar)`.
    let full = depvar_of(&m.store);
    let dv = full.split_whitespace().next().unwrap_or("");
    if plan.opts.label && !dv.is_empty() {
        if let Some((ts_op, base)) = split_ts_prefix(dv) {
            if let Some(v) = session.dataset().variable(base)
                && let Some(raw) = v.label_raw_bytes()
                && !raw.is_empty()
            {
                let lbl = crate::byte_text::bytes_to_text(raw);
                return format!("{ts_op}.{lbl}");
            }
            return dv.to_string();
        }
        if let Some(v) = session.dataset().variable(dv)
            && let Some(raw) = v.label_raw_bytes()
            && !raw.is_empty()
        {
            return crate::byte_text::bytes_to_text(raw).into_owned();
        }
    }
    dv.to_string()
}

/// Split a label into one line per cell row (`wrap`): greedy word packing for every row but the
/// last, which takes the remainder.
fn wrap_label(label: &str, width: usize, rows: usize) -> Vec<String> {
    if rows <= 1 || label.chars().count() <= width {
        return vec![label.to_string()];
    }
    let words: Vec<&str> = label.split(' ').collect();
    let mut out = Vec::new();
    let mut idx = 0usize;
    while out.len() + 1 < rows && idx < words.len() {
        let mut line = words[idx].to_string();
        idx += 1;
        while idx < words.len() && line.chars().count() + 1 + words[idx].chars().count() <= width {
            line.push(' ');
            line.push_str(words[idx]);
            idx += 1;
        }
        out.push(line);
        let rest: String = words[idx..].join(" ");
        if rest.chars().count() <= width {
            break;
        }
    }
    if idx < words.len() {
        out.push(words[idx..].join(" "));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------------------------

fn render_tex(session: &StataSession, plan: &Plan) -> String {
    let o = &plan.opts;
    let html = o.format == Format::Html;
    // What stands around the cells of a row.
    let (begin, default_sep, end) = match html {
        true => ("<tr><td>", "</td><td>", "</td></tr>"),
        false => ("", "&", "\\\\"),
    };
    let sep = o.delimiter.as_deref().unwrap_or(default_sep);
    // A user `substitute()` list replaces the default escaping of `_`.
    let plain = o.plain;
    let layout = &plan.layout;
    let nmodels = plan.models.len();
    let ncols = layout.total();
    let html_row = |text: &str| format!("<tr><td colspan={}>{text}</td></tr>", ncols + 1);
    let (html_rule, html_gap) = (html_row("<hr>"), html_row("&nbsp;"));
    let any_star = plan.any_star();
    let any_stat_star = plan.stats.iter().any(StatRow::has_star);
    let any_table_star = any_star || any_stat_star;
    // The `\sym` wrapper is emitted unless stars are switched off (`nostar`); with `nostar` or
    // explicit `starlevels()` / `estout`, cells print raw star symbols without `\sym{}`.
    let sym_wrapper = (!plain || o.star_forced) && !o.nostar;
    let wrap_sym = (!plain || o.star_forced) && !o.nostar && !o.raw_stars;
    let symbol = |star: &str| match html {
        true => format!("<sup>{star}</sup>"),
        false => format!("\\sym{{{star}}}"),
    };
    let label_w = o.label_width();
    let dataset_vars: Vec<String> = if o.abbreviates() {
        session
            .dataset()
            .variables()
            .iter()
            .map(|v| v.name.clone())
            .collect()
    } else {
        Vec::new()
    };
    let width_cycle = o.num_widths();
    let any_nonzero_w = width_cycle.iter().any(|&w| w > 0);
    let star_w = if any_table_star && any_nonzero_w {
        plan.stars
            .iter()
            .map(|s| {
                if wrap_sym {
                    symbol(&s.symbol)
                } else {
                    s.symbol.clone()
                }
                .len()
            })
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    // The room for the number and for the stars in the column `i` of a model.
    let widths = layout.widths(&width_cycle, star_w);
    let num_w = |model: usize, i: usize| widths[layout.start(model) + i].0;
    let col_star_w = |model: usize, i: usize| widths[layout.start(model) + i].1;
    let pad_label = |s: &str| format!("{s:<label_w$}");
    let rule_top = if html {
        html_rule.as_str()
    } else if o.booktabs {
        "\\toprule"
    } else {
        "\\hline\\hline"
    };
    let rule_mid = if html {
        html_rule.as_str()
    } else if o.booktabs {
        "\\midrule"
    } else {
        "\\hline"
    };
    let rule_bot = if html {
        html_rule.as_str()
    } else if o.booktabs {
        "\\bottomrule"
    } else {
        "\\hline\\hline"
    };
    let colspec = o.column_types(&plan.cells);
    // Header cells span each model's columns (left-aligned, padded to the spanned width) when
    // the model titles are depvars or explicit `mtitles()`; with `nodepvars` / `nomtitles` they
    // sit in the model's first column (right-aligned, followed by the star field).
    let explicit_titles = o.mtitles.is_some();
    let names_mode = !explicit_titles && o.titled_by_name() && !o.mlabels_titles;
    let span_headers = !html && (!o.is_estout && !o.mlabels_active && !o.nomtitles && !names_mode)
        || (!o.is_estout && o.mlabels_span && !o.nomtitles);
    let span_w_at = |first_m: usize, count: usize| -> usize {
        if !any_nonzero_w || count == 0 {
            return 0;
        }
        let model_w = |m: usize| -> usize {
            let cols = 0..layout.width(m);
            cols.map(|i| num_w(m, i) + col_star_w(m, i)).sum()
        };
        let cells_w: usize = (first_m..first_m + count).map(model_w).sum();
        cells_w + (layout.span(first_m, count) - 1) * sep.len()
    };
    // `text` in the first cell of `count` models from `first_m` on, the rest empty.
    let fill = |text: String, first_m: usize, count: usize| -> String {
        let mut out = text + &" ".repeat(col_star_w(first_m, 0));
        for m in first_m..first_m + count {
            for i in usize::from(m == first_m)..layout.width(m) {
                out.push_str(sep);
                out.push_str(&" ".repeat(num_w(m, i) + col_star_w(m, i)));
            }
        }
        out
    };
    let legend = star_legend(&plan.stars, any_table_star, |l| match (html, wrap_sym) {
        (_, false) => format!("{} p<{}", l.symbol, l.text),
        (true, true) => format!("{} <i>p</i> < {}", symbol(&l.symbol), l.text),
        (false, true) => format!("{} \\(p<{}\\)", symbol(&l.symbol), l.text),
    });
    let counts = [ncols + 1, plan.orig_model_spans.len(), nmodels];
    let names = o.at_names(counts, &legend, &str::to_string);
    let mut lines: Vec<String> = Vec::new();

    // --- page preamble (`page` / `page(pkgs)`) --------------------------------------------
    let emit_page_head = o.page.is_some() && !o.fragment && o.prehead.is_none();
    let emit_page_foot = o.page.is_some() && !o.fragment && o.postfoot.is_none();
    if let Some(pkg_arg) = &o.page
        && emit_page_head
    {
        lines.push(format!("% {}", current_datetime_stamp(session)));
        lines.push("\\documentclass{article}".into());
        if let Some(raw_pkg) = pkg_arg {
            lines.push(format!("\\usepackage{{{raw_pkg}}}"));
        }
        if o.booktabs {
            lines.push("\\usepackage{booktabs}".into());
        }
        if o.longtable {
            lines.push("\\usepackage{longtable}".into());
        }
        lines.push("\\begin{document}".into());
        lines.push(String::new());
    }

    // --- head -----------------------------------------------------------------------------
    if let Some(pre) = &o.prehead {
        lines.extend(pre.iter().map(|s| names.all(s)));
    } else if o.fragment {
        // `fragment`: no table opening (environment, `\sym` definition, top rule).
    } else if html {
        lines.push("<table border=\"0\" width=\"*\">".into());
        if o.title.is_some() {
            lines.push(format!("<caption>{}</caption>", names.all("@title")));
        }
        if o.lines.unwrap_or(!plain) {
            lines.push(rule_top.into());
        }
    } else if o.longtable {
        if sym_wrapper || o.title.is_some() {
            lines.push("{".into());
        }
        if sym_wrapper {
            lines.push("\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}".into());
        }
        lines.push(format!(
            "\\begin{{longtable}}{{l*{{{nmodels}}}{{{colspec}}}}}"
        ));
        if o.title.is_some() {
            lines.push(format!("\\caption{{{}}}\\\\", names.all("@title")));
        }
        if o.lines.unwrap_or(!plain) {
            lines.push(format!(
                "{rule_top}\\endfirsthead{rule_mid}\\endhead{rule_mid}\\endfoot\\endlastfoot"
            ));
        }
    } else {
        if o.title.is_some() {
            lines.push("\\begin{table}[htbp]\\centering".into());
            if sym_wrapper {
                lines.push("\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}".into());
            }
            lines.push(format!("\\caption{{{}}}", names.all("@title")));
        } else if sym_wrapper {
            lines.push("{".into());
            lines.push("\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}".into());
        }
        if let Some(w) = &o.width {
            lines.push(format!(
                "\\begin{{tabular*}}{{{w}}}{{@{{\\hskip\\tabcolsep\\extracolsep\\fill}}l*{{{nmodels}}}{{{colspec}}}}}"
            ));
        } else {
            lines.push(format!(
                "\\begin{{tabular}}{{l*{{{nmodels}}}{{{colspec}}}}}"
            ));
        }
        if o.lines.unwrap_or(!plain) {
            lines.push(rule_top.into());
        }
    }

    // mgroups
    if let Some(g) = &o.mgroups {
        render_mgroups_lines(
            g,
            &plan.orig_model_spans,
            &|first_m, count| (layout.start(first_m), layout.span(first_m, count)),
            &|text, first_m, count| {
                let nw = num_w(first_m, 0);
                fill(format!("{text:>nw$}"), first_m, count)
            },
            sep,
            &pad_label,
            &span_w_at,
            &mut lines,
        );
    }

    // numbers (under `unstack`, each original model number spans its unstacked equation columns)
    let show_numbers = o.numbers.unwrap_or(!plain);
    if show_numbers {
        let mut first_m = 0usize;
        let mut cells = Vec::with_capacity(plan.orig_model_spans.len());
        for (i, &m_span) in plan.orig_model_spans.iter().enumerate() {
            let cols = if span_headers {
                layout.span(first_m, m_span)
            } else {
                1
            };
            let number = o.number_text(i + 1);
            let text = match html || o.is_estout {
                true => number,
                false => format!("\\multicolumn{{{cols}}}{{c}}{{{number}}}"),
            };
            cells.push(if span_headers {
                let w = span_w_at(first_m, m_span);
                format!("{text:<w$}")
            } else {
                let nw = num_w(first_m, 0);
                fill(format!("{text:>nw$}"), first_m, m_span)
            });
            first_m += m_span;
        }
        lines.push(format!(
            "{begin}{}{sep}{}{end}",
            pad_label(""),
            cells.join(sep)
        ));
    }

    // model titles (under `unstack`, each original model title spans its unstacked equation columns)
    if explicit_titles || o.mlabels_active || !o.nomtitles {
        let resolve_mtitle = |i: usize, m: &Model| {
            let stored = m.store.get_macro("_estimates_title");
            o.model_title(i, &m.orig_name, stored, || depvar_title(session, plan, m))
        };
        let has_unstack_spans = o.unstack && plan.orig_model_spans.iter().any(|&s| s > 1);
        let unstack_span_titles = has_unstack_spans
            && span_headers
            && !o.mlabels_active
            && o.mlabels_prefix.is_none()
            && o.mlabels_suffix.is_none();
        let affixed = o.mlabels_prefix.is_some() || o.mlabels_suffix.is_some() || o.mlabels_span;
        let mut first_m = 0usize;
        let mut cells = Vec::with_capacity(plan.orig_model_spans.len());
        for (i, &m_span) in plan.orig_model_spans.iter().enumerate() {
            let cols = layout.span(first_m, m_span);
            let (nw, span_w) = (num_w(first_m, 0), span_w_at(first_m, m_span));
            let raw_t = resolve_mtitle(i, &plan.models[first_m]);
            let title = |w: usize| {
                crate::estimation::estout::abbrev_row_label(
                    &raw_t,
                    w,
                    o.abbreviates(),
                    &dataset_vars,
                )
            };
            cells.push(if affixed && !unstack_span_titles {
                let title = title(if o.mlabels_span { span_w } else { nw });
                let text = o.with_affixes(&title, cols);
                if o.mlabels_span {
                    format!("{text:<span_w$}")
                } else {
                    fill(format!("{text:>nw$}"), first_m, m_span)
                }
            } else if span_headers {
                let text = format!("\\multicolumn{{{cols}}}{{c}}{{{}}}", title(span_w));
                format!("{text:<span_w$}")
            } else {
                fill(format!("{:>nw$}", title(nw)), first_m, m_span)
            });
            first_m += m_span;
        }
        let lhs_raw = crate::estimation::estout::abbrev_row_label(
            o.mlabels_lhs.as_deref().unwrap_or(""),
            label_w,
            o.abbreviates(),
            &dataset_vars,
        );
        let lhs = pad_label(&lhs_raw);
        lines.push(format!("{begin}{lhs}{sep}{}{end}", cells.join(sep)));
    }

    // equation labels (`unstack`): each column titled by its equation (suppressed by `eqlabels(none)`
    // or when every model had only a single unnamed equation).
    if o.unstack && !o.eqlabels_none && plan.eqs.iter().any(|eq| !eq.is_empty()) {
        let cells: Vec<String> = plan
            .models
            .iter()
            .enumerate()
            .map(|(mi, m)| {
                let nw0 = num_w(mi, 0);
                let raw_eq = m.unstack_eq.as_deref().unwrap_or("_");
                let eq_hdr = crate::estimation::estout::abbrev_row_label(
                    &eq_title(session, plan, eq_place(plan, raw_eq), raw_eq),
                    nw0,
                    o.abbreviates(),
                    &dataset_vars,
                );
                fill(format!("{eq_hdr:>nw0$}"), mi, 1)
            })
            .collect();
        lines.push(format!(
            "{begin}{}{sep}{}{end}",
            pad_label(""),
            cells.join(sep)
        ));
    }

    // column labels
    if let Some(labels) = o.column_labels(&plan.grid) {
        let mut cells = Vec::with_capacity(ncols);
        for mi in 0..nmodels {
            for (i, &c) in layout.cols(mi).iter().enumerate() {
                let (nw, sw) = (num_w(mi, i), col_star_w(mi, i));
                cells.push(format!("{:>nw$}{:sw$}", labels[c], ""));
            }
        }
        lines.push(format!(
            "{begin}{}{sep}{}{end}",
            pad_label(""),
            cells.join(sep)
        ));
    }

    let nrows = plan.cells.len();
    let section_gaps = o.has_gaps(&plan.cells);
    // `varlabels()` takes the gaps between coefficients away.
    let gaps = section_gaps && o.varlabels.is_none();
    let gap_line = if html {
        html_gap.as_str()
    } else if o.booktabs {
        "\\addlinespace"
    } else {
        "[1em]"
    };
    match &o.posthead {
        Some(p) => lines.extend(p.iter().map(|s| names.all(s))),
        None => {
            if o.lines.unwrap_or(!plain) {
                lines.push(rule_mid.into());
            } else if section_gaps {
                lines.push(gap_line.into());
            }
        }
    }

    // --- body -----------------------------------------------------------------------------
    let show_body_eq_headers =
        !o.eqlabels_none && !o.unstack && plan.coefs.iter().any(|c| !split_key(c).0.is_empty());
    let mut headings = 0..;
    let mut prev_eq: Option<&str> = None;
    for (ci, coef) in plan.coefs.iter().enumerate() {
        // Equation groups (several equations): a rule between groups, then a row naming it.
        let eq = split_key(coef).0;
        if show_body_eq_headers && prev_eq != Some(eq) {
            if ci > 0 {
                if o.eqlines.unwrap_or(!o.is_estout) && o.lines.unwrap_or(!plain) {
                    lines.push(rule_mid.into());
                } else if section_gaps {
                    lines.push(gap_line.into());
                }
            }
            // Among equations, what has none is in the equation `_`.
            let eq = if eq.is_empty() { "_" } else { eq };
            let eq_text = crate::estimation::estout::abbrev_row_label(
                &eq_title(session, plan, headings.next(), eq),
                label_w,
                o.abbreviates(),
                &dataset_vars,
            );
            let empty_cells = fill(" ".repeat(num_w(0, 0)), 0, nmodels);
            lines.push(format!(
                "{begin}{}{sep}{empty_cells}{end}",
                pad_label(&eq_text)
            ));
        }
        prev_eq = Some(eq);
        let coef_bare = term_label(split_key(coef).1);
        let raw_label = coef_label(session, plan, coef);
        let label = crate::estimation::estout::abbrev_row_label(
            &raw_label,
            label_w,
            o.abbreviates(),
            &dataset_vars,
        );
        let label_parts = if o.wrap {
            wrap_label(&label, label_w, nrows)
        } else {
            vec![label]
        };
        let refcat_row = o.refcat.as_ref().and_then(|rc| rc.row(coef_bare));
        let emit_refcat = |title: &str, text: &str, lines: &mut Vec<String>| {
            let has_active = |m: &Model| m.has_coef(coef) && !m.flagged(&m.suppressed, coef);
            let mut rcells = Vec::new();
            for (mi, m) in plan.models.iter().enumerate() {
                let nw0 = num_w(mi, 0);
                let show = has_active(m)
                    || (o.unstack
                        && !plan
                            .models
                            .iter()
                            .any(|other| other.unstack_eq == m.unstack_eq && has_active(other)));
                let raw_cell = if show { text } else { "" };
                rcells.push(fill(format!("{raw_cell:>nw0$}"), mi, 1));
            }
            let disp_title = crate::estimation::estout::abbrev_row_label(
                title,
                label_w,
                o.abbreviates(),
                &dataset_vars,
            );
            lines.push(format!(
                "{begin}{}{sep}{}{end}",
                pad_label(&disp_title),
                rcells.join(sep)
            ));
        };
        if let Some((title, text, false)) = refcat_row {
            emit_refcat(title, text, &mut lines);
            if gaps {
                lines.push(gap_line.into());
            }
        }
        let blist_prefix = o
            .blist
            .iter()
            .find(|(k, _)| k == coef || k == coef_bare)
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        let elist_suffix = o
            .elist
            .iter()
            .find(|(k, _)| k == coef || k == coef_bare)
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        // Stata pads raw variable/coefficient labels to `varwidth` before applying TeX
        // `substitute(_ \_)`, whereas `_cons` already enters as `\_cons` (6 chars -> 6 spaces).
        let pad_tex_label = |lab: &str| -> String {
            let padded = pad_label(lab);
            let is_wider = lab == "_cons" && o.substitute.is_none() && !o.is_estout && !html;
            match padded.strip_suffix(' ').filter(|_| is_wider) {
                Some(label) => label.to_string(),
                None => padded,
            }
        };
        let keys = block_keys(&plan.models, coef);
        let rows = layout.print(&plan.grid, &keys, " ", |mi, cell| {
            let (text, st) = plan.cell_text(&plan.models[mi], ci, cell);
            if st.is_empty() || !wrap_sym {
                (text, st)
            } else {
                (text, symbol(&st))
            }
        });
        for (ri, row) in rows.iter().enumerate() {
            let lab = label_parts.get(ri).cloned().unwrap_or_default();
            let mut cells = Vec::with_capacity(ncols);
            for (mi, own) in row.iter().enumerate() {
                for (i, (text, star)) in own.iter().enumerate() {
                    let (nw, sw) = (num_w(mi, i), col_star_w(mi, i));
                    cells.push(format!("{text:>nw$}{star:<sw$}"));
                }
            }
            let row_prefix = if ri == 0 { blist_prefix } else { "" };
            let row_suffix = if ri + 1 == rows.len() {
                elist_suffix
            } else {
                ""
            };
            lines.push(format!(
                "{row_prefix}{begin}{}{sep}{}{end}{row_suffix}",
                pad_tex_label(&lab),
                cells.join(sep)
            ));
        }
        if let Some((title, text, true)) = refcat_row {
            if gaps {
                lines.push(gap_line.into());
            }
            emit_refcat(title, text, &mut lines);
        }
        let same_eq = |next: &String| !show_body_eq_headers || split_key(next).0 == eq;
        if gaps && plan.coefs.get(ci + 1).is_some_and(same_eq) {
            lines.push(gap_line.into());
        }
    }

    // `indicate()` rows, each preceded by the body gap.
    for (ii, (label, texts)) in plan.indicators.iter().enumerate() {
        if gaps && (ii > 0 || !plan.coefs.is_empty()) {
            lines.push(gap_line.into());
        }
        let mut cells = Vec::new();
        for (mi, text) in texts.iter().enumerate() {
            let nw0 = num_w(mi, 0);
            cells.push(fill(format!("{text:>nw0$}"), mi, 1));
        }
        let disp_label = crate::estimation::estout::abbrev_row_label(
            label,
            label_w,
            o.abbreviates(),
            &dataset_vars,
        );
        lines.push(format!(
            "{begin}{}{sep}{}{end}",
            pad_label(&disp_label),
            cells.join(sep)
        ));
    }

    // --- foot -----------------------------------------------------------------------------
    // Also `stats( )`, which names none, parts them from the coefficients.
    let has_stats = !plan.stats.is_empty() || o.stats.is_some();
    // Without body rows (`cells(none)`) the head's rule already separates the statistics.
    let has_body = !plan.cells.is_empty();
    match &o.prefoot {
        Some(p) => lines.extend(p.iter().map(|s| names.all(s))),
        None => {
            if has_stats && has_body && o.lines.unwrap_or(!plain) {
                lines.push(rule_mid.into());
            } else if has_stats && has_body && section_gaps {
                lines.push(gap_line.into());
            }
        }
    }
    for s in &plan.stats {
        let raw_label = s.label();
        let format_stat_val =
            |m: &Model, sname: &str, fmt: Option<NumFmt>, is_def_obs: bool| -> String {
                stat_text(&m.store, sname, |v| {
                    let formatted = fmt_num(v, fmt.unwrap_or_default());
                    if is_def_obs {
                        formatted
                    } else if o.nolz {
                        o.marked(strip_leading_zero(formatted))
                    } else {
                        o.marked(formatted)
                    }
                })
            };
        let model_stat_star = |m: &Model, want_star: bool, text: &str| -> String {
            if !want_star || text.is_empty() {
                return String::new();
            }
            let p_opt = lookup_model_scalar(&m.store, "p").filter(|p| p.is_finite());
            let st = stars_for(p_opt, &plan.stars);
            if st.is_empty() || !wrap_sym {
                st
            } else {
                symbol(&st)
            }
        };
        let mut cells = Vec::new();
        let mut first = 0;
        for &span in &plan.orig_model_spans {
            // The statistics go on over the equations that stand side by side.
            let m = &plan.models[first];
            let own_text = |name: &str, fmt| format_stat_val(m, name, fmt, s.default_obs);
            let mut cols = 0..;
            let mut cell = |_| {
                let (text, has_star) = s.cell(cols.next().unwrap_or(0), own_text);
                let star = model_stat_star(m, has_star, &text);
                (text, star)
            };
            for mi in first..first + span {
                for (i, (text, star)) in layout.cells(mi, &mut cell).iter().enumerate() {
                    let (nw, sw) = (num_w(mi, i), col_star_w(mi, i));
                    cells.push(format!("{text:>nw$}{star:<sw$}"));
                }
            }
            first += span;
        }
        let disp_label = crate::estimation::estout::abbrev_row_label(
            raw_label,
            label_w,
            o.abbreviates(),
            &dataset_vars,
        );
        lines.push(format!(
            "{begin}{}{sep}{}{end}",
            pad_label(&disp_label),
            cells.join(sep)
        ));
    }
    if let Some(p) = &o.postfoot {
        lines.extend(p.iter().map(|s| names.all(s)));
    } else if o.fragment {
        // `fragment`: no table closing (bottom rule, notes, environment end).
    } else {
        if o.lines.unwrap_or(!plain) {
            lines.push(rule_bot.into());
        }
        let notes = o.notes(&names, any_star, any_table_star, &str::to_string);
        if html {
            if !notes.is_empty() {
                lines.push(format!("<tr><td colspan={}>", ncols + 1));
                lines.push(notes.join("\n<br />"));
                lines.push("</td></tr>".into());
            }
            lines.push("</table>".into());
        }
        for n in notes.into_iter().filter(|_| !html) {
            lines.push(format!(
                "\\multicolumn{{{}}}{{l}}{{\\footnotesize {n}}}\\\\",
                ncols + 1
            ));
        }
        if html {
            // The table is closed.
        } else if o.longtable {
            lines.push("\\end{longtable}".into());
            if sym_wrapper || o.title.is_some() {
                lines.push("}".into());
            }
        } else {
            if o.width.is_some() {
                lines.push("\\end{tabular*}".into());
            } else {
                lines.push("\\end{tabular}".into());
            }
            if o.title.is_some() {
                lines.push("\\end{table}".into());
            } else if sym_wrapper {
                lines.push("}".into());
            }
        }
    }
    if o.is_estout && o.legend == Some(true) && any_table_star {
        lines.push(star_legend(&plan.stars, true, StarLevel::plain_text));
    }
    if emit_page_foot {
        lines.push(String::new());
        lines.push("\\end{document}".into());
        lines.push(String::new());
    }
    o.substituted(lines.join("\n") + "\n")
}

// ---------------------------------------------------------------------------------------------
// Direct matrix export: `esttab matrix(name [, fmt(...) transpose])` / `estout matrix(...)`
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatrixSource {
    Matrix,
    E,
    R,
}

#[derive(Debug, Clone)]
pub(crate) struct MatrixSpec {
    source: MatrixSource,
    name: String,
    /// 2D matrix format specification: outer Vec cycles across columns (`col % fmts.len()`),
    /// inner Vec applies per row clamped to `.last()` (`fmt(0 2)` -> `[[0], [2]]`,
    /// `fmt("1 1 2")` -> `[[1, 1, 2]]`, `fmt("0 1 2" "2 0")` -> `[[0, 1, 2], [2, 0]]`).
    fmts: Vec<Vec<NumFmt>>,
    transpose: bool,
}

impl MatrixSpec {
    /// Column title header used by `esttab`/`estout`: `M` for `matrix(M)`, `e(b)` for `e(b)`,
    /// `r(C)` for `r(C)`.
    pub(crate) fn display_name(&self) -> String {
        match self.source {
            MatrixSource::Matrix => self.name.clone(),
            MatrixSource::E => format!("e({})", self.name),
            MatrixSource::R => format!("r({})", self.name),
        }
    }

    fn fmt_at(&self, row: usize, col: usize) -> NumFmt {
        if self.fmts.is_empty() {
            return NumFmt::General;
        }
        let col_group = &self.fmts[col % self.fmts.len()];
        col_group
            .get(row)
            .or_else(|| col_group.last())
            .copied()
            .unwrap_or(NumFmt::General)
    }

    /// Format a finite matrix cell at `(row, col)` using Stata 19.5's 2D `fmt(...)` rule.
    pub(crate) fn format_value(&self, v: f64, row: usize, col: usize) -> String {
        fmt_num(v, self.fmt_at(row, col))
    }
}

fn parse_matrix_head_spec(tok: &str) -> Result<Option<MatrixSpec>, SessionError> {
    let trimmed = tok.trim();
    let Some(open) = trimmed.find('(') else {
        return Ok(None);
    };
    if !trimmed.ends_with(')') {
        return Ok(None);
    }
    let head = trimmed[..open].trim().to_ascii_lowercase();
    let source = if opt_is(&head, "matrix", 1) {
        MatrixSource::Matrix
    } else if head == "e" {
        MatrixSource::E
    } else if head == "r" {
        MatrixSource::R
    } else {
        return Ok(None);
    };
    let inner = &trimmed[open + 1..trimmed.len() - 1];
    let (main, sub) = split_options(inner);
    let name = unquote(main).trim().to_string();
    if name.is_empty() {
        return Err(SessionError::syntax(format!(
            "{head}() requires a matrix name"
        )));
    }
    let mut fmts = Vec::new();
    let mut transpose = false;
    for s in parse_options(sub)? {
        let l = s.name.to_ascii_lowercase();
        if opt_is(&l, "fmt", 1) || l == "fmts" {
            for t in words(s.arg.as_deref().unwrap_or(""))? {
                let mut row_fmts = Vec::new();
                for w in t.split_whitespace() {
                    row_fmts.push(parse_fmt(w)?);
                }
                if !row_fmts.is_empty() {
                    fmts.push(row_fmts);
                }
            }
        } else if opt_is(&l, "transpose", 1) {
            transpose = true;
        }
    }
    Ok(Some(MatrixSpec {
        source,
        name,
        fmts,
        transpose,
    }))
}

fn resolve_matrix_spec(
    session: &StataSession,
    spec: &MatrixSpec,
) -> Result<StataMatrix, SessionError> {
    let mut mat = match spec.source {
        MatrixSource::Matrix => session.matrix(&spec.name).cloned(),
        MatrixSource::E => session.e_returns().get_matrix(&spec.name).cloned(),
        MatrixSource::R => session.r_returns().get_matrix(&spec.name).cloned(),
    }
    .ok_or_else(|| SessionError::runtime(111, format!("matrix {} not found", spec.name)))?;
    // A row or column without a name is known by its number.
    for (kind, stripes) in [("r", &mut mat.row_stripes), ("c", &mut mat.col_stripes)] {
        for (i, (_, name)) in stripes.iter_mut().enumerate() {
            if name.trim().is_empty() {
                *name = format!("{kind}{}", i + 1);
            }
        }
    }
    if !spec.transpose {
        return Ok(mat);
    }
    let mut values = Vec::with_capacity(mat.rows * mat.cols);
    for c in 0..mat.cols {
        for r in 0..mat.rows {
            values.push(mat.values[r * mat.cols + c]);
        }
    }
    Ok(StataMatrix {
        rows: mat.cols,
        cols: mat.rows,
        row_stripes: mat.col_stripes,
        col_stripes: mat.row_stripes,
        values,
        notes: Default::default(),
    })
}

fn transform_matrix_rows(
    mut mat: StataMatrix,
    rename: &[(String, String)],
    keep: &CoefNames,
    drop: &CoefNames,
    order: &CoefNames,
) -> Result<StataMatrix, SessionError> {
    if !rename.is_empty() {
        for (eq, name) in &mut mat.row_stripes {
            if let Some((_, to)) = rename.iter().find(|(old, _)| is_renamed(old, eq, name)) {
                *name = to.clone();
            }
        }
    }
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut keys: Vec<String> = Vec::with_capacity(mat.rows);
    for r in 0..mat.rows {
        let (eq, name) = mat.row_stripes.get(r).cloned().unwrap_or_default();
        let mut key = coef_key(&eq, &name);
        if at.contains_key(&key) {
            key = coef_key(&eq, &occurrence_key(&name, r));
        }
        at.insert(key.clone(), r);
        keys.push(key);
    }
    let selection = RowOptions {
        order,
        indicate: Vec::new(),
        keep,
        drop,
        drops_cons: false,
        unstack: false,
    };
    let columns = [(String::new(), keys.clone())];
    let table = select_rows(&keys, &HashSet::new(), &columns, &[1], &selection)?;
    let at: HashMap<String, usize> = (table.names_of("", &keys).into_iter())
        .flat_map(|(key, names)| names.into_iter().map(move |name| (name, key.clone())))
        .map(|(name, key)| (name, at[&key]))
        .collect();
    let keys = table.rows;
    // Among equations, what has none is in the equation `_`.
    let has_eqs = keys.iter().any(|key| !split_key(key).0.is_empty());
    let mut row_stripes = Vec::with_capacity(keys.len());
    let mut values = Vec::with_capacity(keys.len() * mat.cols);
    for key in &keys {
        let (eq, name) = split_key(key);
        let eq = if has_eqs && eq.is_empty() { "_" } else { eq };
        row_stripes.push((eq.to_string(), term_label(name).to_string()));
        match at.get(key) {
            Some(r) => values.extend_from_slice(&mat.values[r * mat.cols..][..mat.cols]),
            None => values.resize(
                values.len() + mat.cols,
                MatrixCell::Missing(StataMissing::Z),
            ),
        }
    }
    Ok(StataMatrix {
        rows: row_stripes.len(),
        cols: mat.cols,
        row_stripes,
        col_stripes: mat.col_stripes,
        values,
        notes: Default::default(),
    })
}

fn render_matrix_rtf_body(
    session: &StataSession,
    mat_name: &str,
    mat: &StataMatrix,
    spec: &MatrixSpec,
    o: &Opts,
) -> String {
    let plain = o.plain;
    let ncols = mat.cols;
    let use_lines = !plain && o.lines.unwrap_or(true);
    let var_w = o.label_width();
    let mod_w = o
        .modelwidth()
        .unwrap_or(if o.compress || o.plain { 9 } else { 12 });
    let first_w = var_w * 120 + 108;
    let mut cellx_stops = Vec::with_capacity(1 + ncols);
    cellx_stops.push(first_w);
    let mut running_x = first_w;
    for _ in 0..ncols {
        running_x += mod_w * 120 + 216;
        cellx_stops.push(running_x);
    }
    let col_align: String = match o.alignment.as_deref().map(str::trim) {
        Some(a) if a.eq_ignore_ascii_case("l") || a.eq_ignore_ascii_case("ql") => "\\ql".into(),
        Some(a) if a.eq_ignore_ascii_case("r") || a.eq_ignore_ascii_case("qr") => "\\qr".into(),
        Some(a) if a.eq_ignore_ascii_case("c") || a.eq_ignore_ascii_case("qc") => "\\qc".into(),
        Some(a) if a.starts_with('\\') => a.to_string(),
        _ => "\\qc".into(),
    };
    let build_row = |cells: &[String], top_border: bool, bot_border: bool| -> String {
        let mut s = String::from("{\\trowd\\trgaph108\\trleft-108");
        for &stop in &cellx_stops {
            if top_border {
                s.push_str("\\clbrdrt\\brdrw10\\brdrs");
            }
            if bot_border {
                s.push_str("\\clbrdrb\\brdrw10\\brdrs");
            }
            s.push_str(&format!("\\cellx{stop}"));
        }
        for (ci, content) in cells.iter().enumerate() {
            if ci == 0 {
                s.push_str(&format!("\\pard\\intbl\\ql {{{content}}}\\cell"));
            } else {
                s.push_str(&format!(" \\pard\\intbl{col_align} {{{content}}}\\cell"));
            }
        }
        s.push_str("\\row}");
        s
    };

    let mut lines: Vec<String> = Vec::new();
    if let Some(pre) = &o.prehead {
        lines.extend(pre.iter().cloned());
    } else if !o.fragment {
        if let Some(title) = &o.title
            && !title.is_empty()
        {
            lines.push(format!("{{\\pard\\keepn\\ql {}\\par}}", escape_rtf(title)));
        }
        lines.push("{".to_string());
    }
    let groups = rtf_groups(o, &[1], &|_, _| (0, ncols));
    let mut header_rows: Vec<Vec<String>> = Vec::new();
    header_rows.extend(groups.iter().map(|(_, row, _)| row.clone()));
    if o.numbers == Some(true) {
        let mut row = vec![String::new(); 1 + ncols];
        row[1] = escape_rtf(&o.number_text(1));
        header_rows.push(row);
    }
    if !o.nomtitles {
        let mut row = vec![escape_rtf(o.mlabels_lhs.as_deref().unwrap_or(""))];
        let raw0 = o.model_title(0, mat_name, None, || mat_name.to_string());
        row.push(escape_rtf(&o.with_affixes(&raw0, ncols)));
        if !o.mlabels_span {
            for _ in 1..ncols {
                row.push(String::new());
            }
        }
        header_rows.push(row);
    }
    if let Some(labels) = o.matrix_labels(mat) {
        let labels = labels.iter().map(|label| escape_rtf(label));
        header_rows.push(std::iter::once(String::new()).chain(labels).collect());
    }
    for (hi, hrow) in header_rows.iter().enumerate() {
        let row = build_row(hrow, hi == 0 && use_lines, false);
        match groups.as_ref().filter(|_| hi == 0) {
            Some((g, _, rules)) => lines.extend(g.lines(&row, ["", ""], rules)),
            None => lines.push(row),
        }
    }
    if let Some(post) = &o.posthead {
        lines.extend(post.iter().cloned());
    }
    let has_eqs = !o.eqlabels_none && mat.row_stripes.iter().any(|(eq, _)| !eq.is_empty());
    let mut prev_eq: Option<&str> = None;
    let mut body_rows: Vec<(bool, Vec<String>)> = Vec::new();
    for r in 0..mat.rows {
        let (eq, name) = mat
            .row_stripes
            .get(r)
            .map(|(e, n)| (e.as_str(), n.as_str()))
            .unwrap_or(("", ""));
        if has_eqs && prev_eq != Some(eq) {
            let mut erow = vec![escape_rtf(eq)];
            erow.extend((0..ncols).map(|_| String::new()));
            body_rows.push((true, erow));
            prev_eq = Some(eq);
        }
        let full_key = if eq.is_empty() {
            name.to_string()
        } else {
            format!("{eq}:{name}")
        };
        let refcat_row = o.refcat.as_ref().and_then(|rc| rc.row(name));
        let push_refcat = |title: &str, text: &str, out: &mut Vec<(bool, Vec<String>)>| {
            let mut rrow = Vec::with_capacity(1 + ncols);
            rrow.push(escape_rtf(title));
            for c in 0..ncols {
                rrow.push(if c == 0 {
                    escape_rtf(text)
                } else {
                    String::new()
                });
            }
            out.push((false, rrow));
        };
        if let Some((title, text, false)) = refcat_row {
            push_refcat(title, text, &mut body_rows);
        }
        let label = o.given_label(&full_key, name).unwrap_or_else(|| {
            if o.label
                && let Some(v) = session.dataset().variable(name)
                && let Some(raw) = v.label_raw_bytes()
                && !raw.is_empty()
            {
                crate::byte_text::bytes_to_text(raw).into_owned()
            } else {
                name.to_string()
            }
        });
        let mut row = vec![escape_rtf(&label)];
        for c in 0..ncols {
            let s = match mat.values[r * ncols + c] {
                MatrixCell::Finite(v) => o.marked(spec.format_value(v, r, c)),
                MatrixCell::Missing(StataMissing::Y | StataMissing::Z) => String::new(),
                MatrixCell::Missing(m) => m.as_str().to_string(),
            };
            row.push(escape_rtf(&s));
        }
        body_rows.push((false, row));
        if let Some((title, text, true)) = refcat_row {
            push_refcat(title, text, &mut body_rows);
        }
    }
    let body_len = body_rows.len();
    for (bi, (is_eq_hdr, brow)) in body_rows.iter().enumerate() {
        let top = (bi == 0 || *is_eq_hdr) && use_lines;
        let bot = bi + 1 == body_len && use_lines;
        lines.push(build_row(brow, top, bot));
    }
    if let Some(pre) = &o.prefoot {
        lines.extend(pre.iter().cloned());
    }
    if let Some(post) = &o.postfoot {
        lines.extend(post.iter().cloned());
    } else if !o.fragment {
        if let Some(custom) = &o.note {
            for line in custom {
                lines.push(format!("{{\\pard\\ql\\fs20 {}\\par}}", escape_rtf(line)));
            }
        }
        for line in &o.addnotes {
            lines.push(format!("{{\\pard\\ql\\fs20 {}\\par}}", escape_rtf(line)));
        }
        lines.push("}".to_string());
        lines.push("{\\pard \\par}".to_string());
    }
    lines.join("\n")
}

fn render_matrix_tex(
    session: &StataSession,
    mat_name: &str,
    mat: &StataMatrix,
    spec: &MatrixSpec,
    o: &Opts,
) -> String {
    let sep = o.delimiter.as_deref().unwrap_or("&");
    let plain = o.plain;
    let ncols = mat.cols;
    let label_w = o.label_width();
    let num_w = o.modelwidth().unwrap_or(if o.compress { 9 } else { 12 });
    let pad_label = |s: &str| format!("{s:<label_w$}");
    let rule_top = if o.booktabs {
        "\\toprule"
    } else {
        "\\hline\\hline"
    };
    let rule_mid = if o.booktabs { "\\midrule" } else { "\\hline" };
    let rule_bot = if o.booktabs {
        "\\bottomrule"
    } else {
        "\\hline\\hline"
    };
    let align = o.alignment.as_deref().unwrap_or("c");
    let names = o.at_names([ncols + 1, 1, 1], "", &str::to_string);
    let mut lines: Vec<String> = Vec::new();

    // --- page preamble (`page` / `page(pkgs)`) ---
    let emit_page_head = o.page.is_some() && !o.fragment && o.prehead.is_none();
    let emit_page_foot = o.page.is_some() && !o.fragment && o.postfoot.is_none();
    if let Some(pkg_arg) = &o.page
        && emit_page_head
    {
        lines.push(format!("% {}", current_datetime_stamp(session)));
        lines.push("\\documentclass{article}".into());
        if let Some(raw_pkg) = pkg_arg {
            lines.push(format!("\\usepackage{{{raw_pkg}}}"));
        }
        if o.booktabs {
            lines.push("\\usepackage{booktabs}".into());
        }
        if o.longtable {
            lines.push("\\usepackage{longtable}".into());
        }
        lines.push("\\begin{document}".into());
        lines.push(String::new());
    }

    // --- prehead ---
    if let Some(pre) = &o.prehead {
        lines.extend(pre.iter().map(|s| names.all(s)));
    } else if o.fragment {
        // fragment: no table opening
    } else if o.longtable {
        if o.title.is_some() {
            lines.push("{".into());
        }
        lines.push(format!("\\begin{{longtable}}{{l*{{{ncols}}}{{{align}}}}}"));
        if o.title.is_some() {
            lines.push(format!("\\caption{{{}}}\\\\", names.all("@title")));
        }
        if !plain {
            lines.push(format!(
                "{rule_top}\\endfirsthead{rule_mid}\\endhead{rule_mid}\\endfoot\\endlastfoot"
            ));
        }
    } else {
        if o.title.is_some() {
            lines.push("\\begin{table}[htbp]\\centering".into());
            lines.push(format!("\\caption{{{}}}", names.all("@title")));
        }
        let columns = format!("l*{{{ncols}}}{{{align}}}");
        lines.push(match &o.width {
            Some(w) => format!(
                "\\begin{{tabular*}}{{{w}}}{{@{{\\hskip\\tabcolsep\\extracolsep\\fill}}{columns}}}"
            ),
            None => format!("\\begin{{tabular}}{{{columns}}}"),
        });
        if !plain {
            lines.push(rule_top.into());
        }
    }

    // --- mgroups (a direct matrix export is 1 model with `cpm = ncols`) ---
    if let Some(g) = &o.mgroups {
        let span_w = |models: usize| {
            if num_w == 0 {
                0
            } else {
                models * (ncols * num_w + ncols.saturating_sub(1)) + models.saturating_sub(1)
            }
        };
        let span_w_at = |_first_m: usize, models: usize| span_w(models);
        render_mgroups_lines(
            g,
            &[1],
            &|_, _| (0, ncols),
            &|text, _, _| {
                let empty = format!("{sep}{:num_w$}", "");
                format!("{text:>num_w$}") + &empty.repeat(ncols.saturating_sub(1))
            },
            sep,
            &pad_label,
            &span_w_at,
            &mut lines,
        );
    }

    if o.numbers == Some(true) {
        let number = match &o.numbers_delims {
            None if !o.is_estout => format!("\\multicolumn{{1}}{{c}}{{{}}}", o.number_text(1)),
            _ => o.number_text(1),
        };
        let blanks = format!("{sep}{:num_w$}", "").repeat(ncols - 1);
        lines.push(format!(
            "{}{sep}{number:>num_w$}{blanks}\\\\",
            pad_label("")
        ));
    }

    // --- model title row (direct matrix export is 1 model with `cpm = ncols`) ---
    if !o.nomtitles {
        let raw0 = o.model_title(0, mat_name, None, || mat_name.to_string());
        let span_w = if num_w == 0 {
            0
        } else {
            ncols * num_w + ncols.saturating_sub(1) * sep.len()
        };
        let cells: Vec<String> = if !o.is_estout
            && !o.mlabels_active
            && (o.mtitles.is_some() || o.mlabels_titles)
            && o.mlabels_prefix.is_none()
            && o.mlabels_suffix.is_none()
        {
            let disp_t =
                crate::estimation::estout::abbrev_row_label(&raw0, span_w, o.abbreviates(), &[]);
            let raw_mc = format!("\\multicolumn{{{ncols}}}{{c}}{{{disp_t}}}");
            vec![format!("{raw_mc:<span_w$}")]
        } else if o.mlabels_prefix.is_some() || o.mlabels_suffix.is_some() || o.mlabels_span {
            let abbrev_w = if o.mlabels_span { span_w } else { num_w };
            let disp_t =
                crate::estimation::estout::abbrev_row_label(&raw0, abbrev_w, o.abbreviates(), &[]);
            let text = o.with_affixes(&disp_t, ncols);
            if o.mlabels_span {
                vec![format!("{text:<span_w$}")]
            } else {
                let mut out = Vec::with_capacity(ncols);
                out.push(format!("{text:>num_w$}"));
                for _ in 1..ncols {
                    out.push(format!("{:>num_w$}", ""));
                }
                out
            }
        } else {
            let disp_t =
                crate::estimation::estout::abbrev_row_label(&raw0, num_w, o.abbreviates(), &[]);
            let mut out = Vec::with_capacity(ncols);
            out.push(format!("{disp_t:>num_w$}"));
            for _ in 1..ncols {
                out.push(format!("{:>num_w$}", ""));
            }
            out
        };
        let lhs_raw = crate::estimation::estout::abbrev_row_label(
            o.mlabels_lhs.as_deref().unwrap_or(""),
            label_w,
            o.abbreviates(),
            &[],
        );
        let lhs = pad_label(&lhs_raw);
        lines.push(format!("{lhs}{sep}{}\\\\", cells.join(sep)));
    }

    // --- column labels row ---
    let labels = o.matrix_labels(mat);
    if let Some(labels) = &labels {
        let cells = labels.iter().map(|label| format!("{label:>num_w$}"));
        let cells = cells.collect::<Vec<_>>().join(sep);
        lines.push(format!("{}{sep}{cells}\\\\", pad_label("")));
    }

    // --- posthead ---
    match &o.posthead {
        Some(p) => lines.extend(p.iter().map(|s| names.all(s))),
        None => {
            if o.lines.unwrap_or(!plain) {
                lines.push(rule_mid.into());
            } else if !plain && o.booktabs && o.lines == Some(false) {
                lines.push("\\addlinespace".into());
            }
        }
    }

    // --- body ---
    let has_eqs = !o.eqlabels_none && mat.row_stripes.iter().any(|(eq, _)| !eq.is_empty());
    let empty_cells = vec![format!("{:>num_w$}", ""); ncols].join(sep);
    let mut prev_eq: Option<&str> = None;

    for r in 0..mat.rows {
        let (eq, name) = mat
            .row_stripes
            .get(r)
            .map(|(e, n)| (e.as_str(), n.as_str()))
            .unwrap_or(("", ""));
        if has_eqs && prev_eq != Some(eq) {
            if prev_eq.is_some() && !o.is_estout && !plain {
                lines.push(rule_mid.into());
            }
            lines.push(format!("{}{sep}{}\\\\", pad_label(eq), empty_cells));
            prev_eq = Some(eq);
        }
        let full_key = if eq.is_empty() {
            name.to_string()
        } else {
            format!("{eq}:{name}")
        };
        let refcat_row = o.refcat.as_ref().and_then(|rc| rc.row(name));
        let emit_refcat = |title: &str, text: &str, out: &mut Vec<String>| {
            let rcells: Vec<String> = (0..ncols)
                .map(|c| {
                    let s = if c == 0 { text } else { "" };
                    format!("{s:>num_w$}")
                })
                .collect();
            out.push(format!("{}{sep}{}\\\\", pad_label(title), rcells.join(sep)));
        };
        if let Some((title, text, false)) = refcat_row {
            emit_refcat(title, text, &mut lines);
        }
        let label = o.given_label(&full_key, name).unwrap_or_else(|| {
            if o.label
                && let Some(v) = session.dataset().variable(name)
                && let Some(raw) = v.label_raw_bytes()
                && !raw.is_empty()
            {
                crate::byte_text::bytes_to_text(raw).into_owned()
            } else {
                name.to_string()
            }
        });
        let blist_prefix = o
            .blist
            .iter()
            .find(|(k, _)| k == &full_key || k == name)
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        let elist_suffix = o
            .elist
            .iter()
            .find(|(k, _)| k == &full_key || k == name)
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        let mut cells = Vec::with_capacity(ncols);
        for c in 0..ncols {
            let s = match mat.values[r * ncols + c] {
                MatrixCell::Finite(v) => o.marked(spec.format_value(v, r, c)),
                MatrixCell::Missing(StataMissing::Y | StataMissing::Z) => String::new(),
                MatrixCell::Missing(m) => m.as_str().to_string(),
            };
            cells.push(format!("{s:>num_w$}"));
        }
        lines.push(format!(
            "{blist_prefix}{}{sep}{}\\\\{elist_suffix}",
            pad_label(&label),
            cells.join(sep)
        ));
        if let Some((title, text, true)) = refcat_row {
            emit_refcat(title, text, &mut lines);
        }
    }

    // --- prefoot / postfoot ---
    if let Some(p) = &o.prefoot {
        lines.extend(p.iter().map(|s| names.all(s)));
    }
    if let Some(p) = &o.postfoot {
        lines.extend(p.iter().map(|s| names.all(s)));
    } else if o.fragment {
        // fragment: no closing
    } else {
        if !plain {
            lines.push(rule_bot.into());
        }
        if let Some(custom) = &o.note {
            for line in custom {
                lines.push(
                    format!(
                        "\\multicolumn{{{}}}{{l}}{{\\footnotesize {}}}",
                        ncols + 1,
                        names.own(line)
                    ) + "\\\\",
                );
            }
        }
        for line in &o.addnotes {
            lines.push(
                format!(
                    "\\multicolumn{{{}}}{{l}}{{\\footnotesize {}}}",
                    ncols + 1,
                    names.all(line)
                ) + "\\\\",
            );
        }
        if o.longtable {
            lines.push("\\end{longtable}".into());
            if o.title.is_some() {
                lines.push("}".into());
            }
        } else {
            if o.width.is_some() {
                lines.push("\\end{tabular*}".into());
            } else {
                lines.push("\\end{tabular}".into());
            }
            if o.title.is_some() {
                lines.push("\\end{table}".into());
            }
        }
    }
    if emit_page_foot {
        lines.push(String::new());
        lines.push("\\end{document}".into());
        lines.push(String::new());
    }
    o.substituted(lines.join("\n") + "\n")
}

pub(crate) fn current_datetime_stamp(session: &StataSession) -> String {
    let date = match crate::runtime::ado_spine::c_value(session, "current_date") {
        Some(crate::dataset::StataValue::Str(s)) => s.trim().to_string(),
        _ => "01 Jan 2026".to_string(),
    };
    let time = match crate::runtime::ado_spine::c_value(session, "current_time") {
        Some(crate::dataset::StataValue::Str(s)) => s.trim().to_string(),
        _ => "00:00:00".to_string(),
    };
    format!("{date} {time}")
}

fn rtf_preamble(session: &StataSession) -> String {
    let date = match crate::runtime::ado_spine::c_value(session, "current_date") {
        Some(crate::dataset::StataValue::Str(s)) => s,
        _ => "01 Jan 2026".to_string(),
    };
    let time = match crate::runtime::ado_spine::c_value(session, "current_time") {
        Some(crate::dataset::StataValue::Str(s)) => s,
        _ => "00:00:00".to_string(),
    };
    let dparts: Vec<&str> = date.split_whitespace().collect();
    let dy = dparts.first().copied().unwrap_or("01");
    let mo = match dparts.get(1).copied().unwrap_or("Jan") {
        "Jan" => "01",
        "Feb" => "02",
        "Mar" => "03",
        "Apr" => "04",
        "May" => "05",
        "Jun" => "06",
        "Jul" => "07",
        "Aug" => "08",
        "Sep" => "09",
        "Oct" => "10",
        "Nov" => "11",
        "Dec" => "12",
        _ => "01",
    };
    let yr = dparts.get(2).copied().unwrap_or("2026");
    let tparts: Vec<&str> = time.trim().split(':').collect();
    let hr = tparts.first().copied().unwrap_or("00");
    let min = tparts.get(1).copied().unwrap_or("00");
    format!(
        "{{\\rtf1\\ansi\\deff0 {{\\fonttbl\\f0\\fnil Times New Roman;}}\n\
         {{\\info {{\\author .}}{{\\company .}}{{\\title .}}{{\\creatim\\yr{yr}\\mo{mo}\\dy{dy}\\hr{hr}\\min{min}}}}}\n\
         \\deflang1033\\plain\\fs24\n\
         {{\\footer\\pard\\qc\\plain\\f0\\fs24\\chpgn\\par}}"
    )
}

/// Encode text for Stata `esttab, rtf`: ASCII characters (`< 128`) pass through verbatim so user
/// RTF markup (`{\b Title}`, `{\i Note}`) is preserved exactly as in Stata, while non-ASCII
/// characters are encoded as signed 16-bit UTF-16 `\u<i16>?` escape sequences.
fn escape_rtf(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if (ch as u32) < 128 {
            out.push(ch);
        } else if (ch as u32) >= 0x10_FF00 {
            // Black-box Stata 19.5 (`esttab, rtf`): invalid-UTF-8 raw bytes map to `\u-3?`
            // (U+FFFD in signed 16-bit RTF Unicode escape).
            out.push_str("\\u-3?");
        } else {
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf).iter().copied() {
                out.push_str(&format!("\\u{}?", unit as i16));
            }
        }
    }
    out
}

/// `mgroups()`, its cells and the lines of `erepeat()` below them.
fn rtf_groups<'a>(
    o: &'a Opts,
    spans: &[usize],
    place: &dyn Fn(usize, usize) -> (usize, usize),
) -> Option<(&'a Mgroups, Vec<String>, String)> {
    let g = o.mgroups.as_ref()?;
    let (groups, rules) = g.groups(spans, place, &|label, _, _| label.into())?;
    let mut row = vec![escape_rtf(g.lhs.as_deref().unwrap_or(""))];
    for (first, count, text) in groups {
        row.push(escape_rtf(&text));
        let blanks = if g.span { 0 } else { place(first, count).1 - 1 };
        row.extend(std::iter::repeat_n(String::new(), blanks));
    }
    Some((g, row, rules))
}

/// Render the RTF body of a single `esttab` table (without outer `{\rtf1...}` preamble or final
/// document `}`), so both fresh writes and `append` produce exact Stata `estout` RTF structure.
fn render_rtf_body(session: &StataSession, plan: &Plan) -> String {
    let o = &plan.opts;
    let plain = o.plain;
    let nmodels = plan.models.len();
    let layout = &plan.layout;
    let total_cols = layout.total();
    let any_star = plan.any_star();
    let any_stat_star = plan.stats.iter().any(StatRow::has_star);
    let any_table_star = any_star || any_stat_star;
    let use_lines = o.lines.unwrap_or(!plain);

    let var_w = o.label_width();
    let width_cycle = o.num_widths();
    let first_w = var_w * 120 + 108;
    // Black-box Stata 19.5 `esttab, rtf`: each data column width is `mod_w * 120 + 216` plus
    // 360 twips (`3 * 120`) when that column carries significance stars (body cells or stats).
    let mut cellx_stops: Vec<usize> = Vec::with_capacity(1 + total_cols);
    cellx_stops.push(first_w);
    let mut running_x = first_w;
    for (number, stars) in layout.widths(&width_cycle, 3) {
        running_x += (number + stars) * 120 + 216;
        cellx_stops.push(running_x);
    }
    let cellx = |ci: usize| -> usize { cellx_stops[ci] };
    let col_align: String = match o.alignment.as_deref().map(str::trim) {
        Some(a) if a.eq_ignore_ascii_case("l") || a.eq_ignore_ascii_case("ql") => "\\ql".into(),
        Some(a) if a.eq_ignore_ascii_case("r") || a.eq_ignore_ascii_case("qr") => "\\qr".into(),
        Some(a) if a.eq_ignore_ascii_case("c") || a.eq_ignore_ascii_case("qc") => "\\qc".into(),
        Some(a) if a.starts_with('\\') => a.to_string(),
        _ => "\\qc".into(),
    };

    let build_row = |cells: &[String], top_border: bool, bot_border: bool| -> String {
        let mut s = String::from("{\\trowd\\trgaph108\\trleft-108");
        for ci in 0..=total_cols {
            if top_border {
                s.push_str("\\clbrdrt\\brdrw10\\brdrs");
            }
            if bot_border {
                s.push_str("\\clbrdrb\\brdrw10\\brdrs");
            }
            s.push_str(&format!("\\cellx{}", cellx(ci)));
        }
        if let Some(delim) = &o.delimiter {
            s.push_str(&format!(
                "\\pard\\intbl\\ql {{{}}}\\cell",
                cells.join(delim)
            ));
        } else {
            for (ci, content) in cells.iter().enumerate() {
                if ci == 0 {
                    s.push_str(&format!("\\pard\\intbl\\ql {{{content}}}\\cell"));
                } else {
                    s.push_str(&format!(" \\pard\\intbl{col_align} {{{content}}}\\cell"));
                }
            }
        }
        s.push_str("\\row}");
        s
    };
    let build_gap_row = || -> String {
        let mut s = String::from("{\\trowd\\trgaph108\\trleft-108");
        for ci in 0..=total_cols {
            s.push_str(&format!("\\cellx{}", cellx(ci)));
        }
        for _ in 0..=total_cols {
            s.push_str("\\pard\\intbl\\ql\\cell");
        }
        s.push_str("\\row}");
        s
    };

    // Black-box Stata 19.5 (`esttab` RTF): `starlevels(...)`, `nostar` (with `stats(..., star)`),
    // and `estout` emit raw star symbols without `{\super ...}` and plain `* p<0.10, ...` legends;
    // `esttab`'s default or `star(...)` wraps stars in `{\super ...}` and uses `{\i p} < ...`.
    let wrap_rtf_stars = (!plain || o.star_forced) && !o.nostar && !o.raw_stars && !o.is_estout;
    let rtf_star_legend = star_legend(&plan.stars, any_table_star, |l| {
        let (symbol, text) = (escape_rtf(&l.symbol), escape_rtf(&l.text));
        match wrap_rtf_stars {
            true => format!("{{\\super {symbol}}} {{\\i p}} < {text}"),
            false => format!("{symbol} p<{text}"),
        }
    });
    let counts = [total_cols + 1, plan.orig_model_spans.len(), nmodels];
    let names = o.at_names(counts, &rtf_star_legend, &|text| escape_rtf(text));
    let mut lines: Vec<String> = Vec::new();
    if let Some(pre) = &o.prehead {
        lines.extend(pre.iter().map(|s| names.all(&escape_rtf(s))));
    } else if !o.fragment {
        if o.title.is_some() {
            lines.push(format!(
                "{{\\pard\\keepn\\ql {}\\par}}",
                names.all("@title")
            ));
        }
        lines.push("{".to_string());
    }

    // The empty cells after the first one of `count` models from `first_m` on.
    let blanks = |first_m: usize, count: usize| {
        std::iter::repeat_n(String::new(), layout.span(first_m, count) - 1)
    };

    // --- Header rows ---
    let mut header_rows: Vec<Vec<String>> = Vec::new();
    let groups = rtf_groups(o, &plan.orig_model_spans, &|first_m, count| {
        (layout.start(first_m), layout.span(first_m, count))
    });
    header_rows.extend(groups.iter().map(|(_, row, _)| row.clone()));

    let show_numbers = o.numbers.unwrap_or(!plain);
    if show_numbers {
        let mut row = vec![String::new()];
        let mut first_m = 0usize;
        for (idx, &m_span) in plan.orig_model_spans.iter().enumerate() {
            row.push(escape_rtf(&o.number_text(idx + 1)));
            if !o.mlabels_span {
                row.extend(blanks(first_m, m_span));
            }
            first_m += m_span;
        }
        header_rows.push(row);
    }

    if o.mtitles.is_some() || o.mlabels_active || !o.nomtitles {
        let mut row = vec![escape_rtf(o.mlabels_lhs.as_deref().unwrap_or(""))];
        let mut first_m = 0usize;
        for (i, &m_span) in plan.orig_model_spans.iter().enumerate() {
            let m = &plan.models[first_m];
            let stored = m.store.get_macro("_estimates_title");
            let title = o.model_title(i, &m.orig_name, stored, || depvar_title(session, plan, m));
            let text = o.with_affixes(&title, layout.span(first_m, m_span));
            row.push(escape_rtf(&text));
            if !o.mlabels_span {
                row.extend(blanks(first_m, m_span));
            }
            first_m += m_span;
        }
        header_rows.push(row);
    }

    if o.unstack && !o.eqlabels_none && plan.eqs.iter().any(|eq| !eq.is_empty()) {
        let mut row = vec![String::new()];
        for (mi, m) in plan.models.iter().enumerate() {
            let raw_eq = m.unstack_eq.as_deref().unwrap_or("_");
            row.push(escape_rtf(&eq_title(
                session,
                plan,
                eq_place(plan, raw_eq),
                raw_eq,
            )));
            row.extend(blanks(mi, 1));
        }
        header_rows.push(row);
    }

    if let Some(labels) = o.column_labels(&plan.grid) {
        let cols = (0..nmodels).flat_map(|mi| layout.cols(mi));
        let mut row = vec![String::new()];
        row.extend(cols.map(|&c| escape_rtf(&labels[c])));
        header_rows.push(row);
    }

    let section_gaps = o.has_gaps(&plan.cells);
    let gaps = section_gaps && o.varlabels.is_none();
    for (hi, hrow) in header_rows.iter().enumerate() {
        let row = build_row(hrow, hi == 0 && use_lines, false);
        match groups.as_ref().filter(|_| hi == 0) {
            Some((g, _, rules)) => lines.extend(g.lines(&row, ["", ""], rules)),
            None => lines.push(row),
        }
    }
    if let Some(post) = &o.posthead {
        lines.extend(post.iter().map(|s| names.all(&escape_rtf(s))));
    } else if !use_lines && section_gaps && !header_rows.is_empty() {
        lines.push(build_gap_row());
    }

    // --- Body rows ---
    enum RtfBodyRow {
        Data { cells: Vec<String>, force_top: bool },
        Gap,
    }
    let show_body_eq_headers =
        !o.eqlabels_none && !o.unstack && plan.coefs.iter().any(|c| !split_key(c).0.is_empty());
    let mut body_rows: Vec<RtfBodyRow> = Vec::new();
    let mut headings = 0..;
    let mut prev_eq: Option<&str> = None;

    for (ci, coef) in plan.coefs.iter().enumerate() {
        let eq = split_key(coef).0;
        if show_body_eq_headers && prev_eq != Some(eq) {
            let mut eq_top = false;
            if ci > 0 {
                if use_lines && o.eqlines.unwrap_or(true) {
                    eq_top = true;
                } else if section_gaps {
                    body_rows.push(RtfBodyRow::Gap);
                }
            }
            // Among equations, what has none is in the equation `_`.
            let eq = if eq.is_empty() { "_" } else { eq };
            let mut erow = vec![escape_rtf(&eq_title(session, plan, headings.next(), eq))];
            erow.resize(1 + total_cols, String::new());
            body_rows.push(RtfBodyRow::Data {
                cells: erow,
                force_top: eq_top,
            });
        }
        prev_eq = Some(eq);

        let label = coef_label(session, plan, coef);
        let coef_bare = term_label(split_key(coef).1);
        let refcat_row = o.refcat.as_ref().and_then(|rc| rc.row(coef_bare));
        let push_refcat = |title: &str, text: &str, out: &mut Vec<RtfBodyRow>| {
            let has_active = |m: &Model| m.has_coef(coef) && !m.flagged(&m.suppressed, coef);
            let mut rrow = Vec::with_capacity(1 + total_cols);
            rrow.push(escape_rtf(title));
            for (mi, m) in plan.models.iter().enumerate() {
                let show = has_active(m)
                    || (o.unstack
                        && !plan
                            .models
                            .iter()
                            .any(|other| other.unstack_eq == m.unstack_eq && has_active(other)));
                rrow.push(if show {
                    escape_rtf(text)
                } else {
                    String::new()
                });
                rrow.extend(blanks(mi, 1));
            }
            out.push(RtfBodyRow::Data {
                cells: rrow,
                force_top: false,
            });
        };
        if let Some((title, text, false)) = refcat_row {
            push_refcat(title, text, &mut body_rows);
            if gaps {
                body_rows.push(RtfBodyRow::Gap);
            }
        }

        let glue = if o.onecell { "\\line " } else { " " };
        let keys = block_keys(&plan.models, coef);
        let rows = layout.print(&plan.grid, &keys, glue, |mi, cell| {
            let (text, star) = plan.cell_text(&plan.models[mi], ci, cell);
            let star = escape_rtf(&star);
            if star.is_empty() || !wrap_rtf_stars {
                (escape_rtf(&text), star)
            } else {
                (escape_rtf(&text), format!("{{\\super {star}}}"))
            }
        });
        for (ri, printed) in rows.into_iter().enumerate() {
            let mut row = Vec::with_capacity(1 + total_cols);
            row.push(if ri == 0 {
                escape_rtf(&label)
            } else {
                String::new()
            });
            row.extend(
                printed
                    .into_iter()
                    .flatten()
                    .map(|(text, star)| text + &star),
            );
            body_rows.push(RtfBodyRow::Data {
                cells: row,
                force_top: false,
            });
        }

        if let Some((title, text, true)) = refcat_row {
            if gaps {
                body_rows.push(RtfBodyRow::Gap);
            }
            push_refcat(title, text, &mut body_rows);
        }
        if gaps
            && ci + 1 < plan.coefs.len()
            && (!show_body_eq_headers || split_key(&plan.coefs[ci + 1]).0 == eq)
        {
            body_rows.push(RtfBodyRow::Gap);
        }
    }

    for (ii, (ind_lbl, texts)) in plan.indicators.iter().enumerate() {
        if gaps && (ii > 0 || !plan.coefs.is_empty()) {
            body_rows.push(RtfBodyRow::Gap);
        }
        let mut row = Vec::with_capacity(1 + total_cols);
        row.push(escape_rtf(ind_lbl));
        for (mi, t) in texts.iter().enumerate() {
            row.push(escape_rtf(t));
            row.extend(blanks(mi, 1));
        }
        body_rows.push(RtfBodyRow::Data {
            cells: row,
            force_top: false,
        });
    }

    let first_body_idx = body_rows
        .iter()
        .position(|r| matches!(r, RtfBodyRow::Data { .. }));
    let last_body_idx = body_rows
        .iter()
        .rposition(|r| matches!(r, RtfBodyRow::Data { .. }));
    let has_body = first_body_idx.is_some();
    for (bi, brow) in body_rows.iter().enumerate() {
        match brow {
            RtfBodyRow::Gap => lines.push(build_gap_row()),
            RtfBodyRow::Data { cells, force_top } => {
                let top = use_lines && (Some(bi) == first_body_idx || *force_top);
                let bot = use_lines && Some(bi) == last_body_idx;
                lines.push(build_row(cells, top, bot));
            }
        }
    }

    if let Some(pref) = &o.prefoot {
        lines.extend(pref.iter().map(|s| names.all(&escape_rtf(s))));
    }

    // --- Stats rows ---
    if !plan.stats.is_empty() || o.stats.is_some() {
        if o.prefoot.is_none() && !use_lines && section_gaps && has_body {
            lines.push(build_gap_row());
        }
        for (si, s) in plan.stats.iter().enumerate() {
            let mut row = Vec::with_capacity(1 + total_cols);
            row.push(escape_rtf(s.label()));
            let fmt_stat_val =
                |m: &Model, sname: &str, fmt: Option<NumFmt>, default_obs: bool| -> String {
                    stat_text(&m.store, sname, |v| {
                        let formatted = fmt_num(v, fmt.unwrap_or_default());
                        if default_obs {
                            formatted
                        } else if o.nolz {
                            o.marked(strip_leading_zero(formatted))
                        } else {
                            o.marked(formatted)
                        }
                    })
                };
            let stat_star = |m: &Model, text: &str, starred: bool| -> String {
                let star = if starred && !text.is_empty() {
                    let p_val = lookup_model_scalar(&m.store, "p").filter(|p| p.is_finite());
                    stars_for(p_val, &plan.stars)
                } else {
                    String::new()
                };
                match wrap_rtf_stars && !star.is_empty() {
                    true => format!("{{\\super {}}}", escape_rtf(&star)),
                    false => escape_rtf(&star),
                }
            };
            let mut first_m = 0usize;
            for &m_span in &plan.orig_model_spans {
                let m = &plan.models[first_m];
                let mut cols = 0..;
                let mut cell = |_| {
                    let own_text = |name: &str, fmt| fmt_stat_val(m, name, fmt, s.default_obs);
                    let (text, has_star) = s.cell(cols.next().unwrap_or(0), own_text);
                    (escape_rtf(&text), stat_star(m, &text, has_star))
                };
                let cells = (first_m..first_m + m_span).flat_map(|mi| layout.cells(mi, &mut cell));
                row.extend(cells.map(|(text, star)| text + &star));
                first_m += m_span;
            }
            let is_last = si + 1 == plan.stats.len();
            let top = use_lines && si == 0 && plan.stats.len() > 1;
            let bot = use_lines && is_last;
            lines.push(build_row(&row, top, bot));
        }
    }

    // --- Notes / postfoot ---
    if let Some(postf) = &o.postfoot {
        lines.extend(postf.iter().map(|s| names.all(&escape_rtf(s))));
    } else if !o.fragment {
        let notes = o.notes(&names, any_star, any_table_star, &escape_rtf);
        for n in notes {
            lines.push(format!("{{\\pard\\ql\\fs20 {n}\\par}}"));
        }

        lines.push("}".to_string());
        lines.push("{\\pard \\par}".to_string());
    }
    lines.join("\n")
}

/// `place(m, n)` is the first column and the number of columns of `n` models from `m` on, `fill`
/// puts a text into the first of them.
#[allow(clippy::too_many_arguments)]
fn render_mgroups_lines(
    g: &Mgroups,
    orig_model_spans: &[usize],
    place: &dyn Fn(usize, usize) -> (usize, usize),
    fill: &dyn Fn(&str, usize, usize) -> String,
    sep: &str,
    pad_label: &dyn Fn(&str) -> String,
    span_w_at: &dyn Fn(usize, usize) -> usize,
    lines: &mut Vec<String>,
) {
    let Some((groups, rules)) = g.groups(orig_model_spans, place, &|label, _, _| label.into())
    else {
        return;
    };
    let cells = groups.iter().map(|(first, count, text)| match g.span {
        true => format!("{text:<0$}", span_w_at(*first, *count)),
        false => fill(text, *first, *count),
    });
    let cells: Vec<String> = cells.collect();
    let row = pad_label(g.lhs.as_deref().unwrap_or("")) + sep + &cells.join(sep);
    lines.extend(g.lines(&row, ["", "\\\\"], &rules));
}
