//! Plain-text rendering of SMCL, the markup that `display` and Mata's `printf()` / `display()`
//! interpret on their way to the results window.
//!
//! Every rule here was measured by running synthetic calls in Stata 19.5 and reading back the text
//! they print. A directive that Stata does not know, or whose arguments it does not accept, is
//! printed as written while the text inside it is still read (`{x{c |}}` prints `{x|}`), so TeX and
//! other text with braces passes through. Fonts and colours print nothing.

/// A paragraph is at least this wide, whatever its margins.
const MIN_PARAGRAPH: usize = 20;
/// Largest count or column of `{hline}`, `{space}`, `{col}`, `{center}` and the like.
const MAX_COUNT: usize = 255;
/// Largest count of `{dup}`.
const MAX_DUP: usize = 999;
/// Directives nested deeper than this print as written.
const MAX_DEPTH: usize = 64;
/// Work one call may spend on directives before the rest prints as written: nested `{dup}`,
/// alignment and the search for a name in nested braces would otherwise multiply without end.
const MIN_BUDGET: usize = 1 << 20;

/// Fonts and colours, which print nothing but the text they hold.
const STYLES: &str = "bf it sf txt text res result err error inp input com cmd command hi hilite \
    red green yellow white";
/// Links, which print their text or else what they refer to.
const LINKS: &str = "help helpb browse view stata search net dialog";
/// `{c a'}`, `{c TLC}`, ...: the names of `{c }` and the character each prints in a text log.
const CHARACTERS: &str = "| | - - + + TT - BT - LT | RT | TLC + TRC + BLC + BRC + S| $ 'g ` -( { )- } \
    a' á a'g à a^ â a~ ã a: ä ae æ c, ç e' é e'g è e^ ê e: ë i' í i'g ì i^ î i: ï n~ ñ o' ó o'g ò \
    o^ ô o~ õ o: ö o/ ø ss ß u' ú u'g ù u^ û u: ü y' ý y: ÿ A' Á A'g À A^ Â A~ Ã A: Ä AE Æ C, Ç \
    C= € E' É E'g È E^ Ê E: Ë I' Í I'g Ì I^ Î I: Ï L- £ N~ Ñ O' Ó O'g Ò O^ Ô O~ Õ O: Ö O/ Ø U' Ú \
    U'g Ù U^ Û U: Ü Y' Ý Y= ¥";
/// Characters 128 to 159 of Windows code page 1252, which `{c #}` uses.
const CP1252: &str = "€\u{81}‚ƒ„…†‡ˆ‰Š‹Œ\u{8d}Ž\u{8f}\u{90}‘’“”•–—˜™š›œ\u{9d}žŸ";

/// A line break that a directive takes away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Swallow {
    Nothing,
    /// The break directly behind `{p_end}` or `{asis}`.
    Adjacent,
    /// The next break, whatever stands before it (`{...}`, `{.-}`).
    Next,
}

/// An open `{p}` paragraph: words are placed one by one and wrapped at `limit`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Paragraph {
    /// Indentation of the line about to start, and of the lines after it.
    indent: usize,
    hang: usize,
    /// Last column a word may reach.
    limit: usize,
    /// The word being read; a later call may still add to it.
    word: String,
    /// Blanks since the last placed word (a line break counts as two), and that word's end.
    blanks: usize,
    last: char,
    /// Neither text nor a directive since the last line break: a second one ends the paragraph.
    blank_line: bool,
}

/// The text printed so far, which knows the column that the next character goes to.
#[derive(Debug, Clone, Default)]
pub(super) struct Printed {
    text: String,
    /// The first `measured` bytes of `text` end at `column`. A loop that prints one dot at a time
    /// would otherwise read its whole line again for every dot.
    measured: usize,
    column: usize,
}

impl Printed {
    pub fn as_str(&self) -> &str {
        &self.text
    }

    pub fn push_str(&mut self, text: &str) {
        self.text.push_str(text);
    }

    pub fn clear(&mut self) {
        self.text.clear();
        (self.measured, self.column) = (0, 0);
    }

    pub fn take(&mut self) -> String {
        std::mem::take(self).text
    }

    /// Characters on the last, still open line.
    fn column(&mut self) -> usize {
        let new = &self.text[self.measured..];
        let (line, start) = match new.rfind('\n') {
            Some(at) => (&new[at + 1..], 0),
            None => (new, self.column),
        };
        self.column = line.chars().fold(start, advance);
        self.measured = self.text.len();
        self.column
    }
}

/// What one `display` leaves for the next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SmclState {
    /// `c(linesize)`
    pub linesize: usize,
    /// `{asis}` is in force: only `{smcl}` at the end of a line is read.
    asis: bool,
    swallow: Swallow,
    paragraph: Option<Paragraph>,
}

impl SmclState {
    pub const fn new(linesize: usize) -> Self {
        Self {
            linesize,
            asis: false,
            swallow: Swallow::Nothing,
            paragraph: None,
        }
    }

    /// Nothing from an earlier call changes how text without braces prints.
    fn is_plain(&self) -> bool {
        self.swallow == Swallow::Nothing && self.paragraph.is_none()
    }

    /// Render `text`, which follows what is `printed`. `as_is` text (`display _asis`, Mata
    /// `display(s, 1)`) has no directives.
    pub fn render(&mut self, printed: &mut Printed, text: &str, as_is: bool) -> String {
        if self.is_plain() && !text.contains(['{', '\t']) {
            return text.to_string();
        }
        let budget = MIN_BUDGET.max(4 * text.len());
        let mut renderer = Renderer::new(self, printed.column(), budget);
        if as_is && !renderer.state.asis {
            renderer.plain(text);
        } else {
            renderer.render(text, 0);
        }
        renderer.out
    }

    /// End what is pending before output that does not come from `display`; returns the text that
    /// closes an open paragraph.
    pub fn leave(&mut self, printed: &mut Printed) -> String {
        if self.is_plain() {
            return String::new();
        }
        let mut renderer = Renderer::new(self, printed.column(), MIN_BUDGET);
        renderer.end_paragraph();
        renderer.state.swallow = Swallow::Nothing;
        renderer.out
    }
}

/// The column after `ch` is printed at column `col` (both count from 0).
fn advance(col: usize, ch: char) -> usize {
    match ch {
        '\n' => 0,
        '\t' => (col / 8 + 1) * 8,
        // The width `udstrlen()` gives.
        '\u{2E80}'.. if ch != '\u{FFFD}' => col + 2,
        _ => col + 1,
    }
}

struct Renderer<'a> {
    state: &'a mut SmclState,
    out: String,
    /// Characters on the current line.
    col: usize,
    budget: usize,
    /// Inside `{bind:}`: blanks do not end a word.
    bound: bool,
}

impl<'a> Renderer<'a> {
    const fn new(state: &'a mut SmclState, col: usize, budget: usize) -> Self {
        Self {
            state,
            out: String::new(),
            col,
            budget,
            bound: false,
        }
    }

    /// Print one character where it stands.
    fn put(&mut self, ch: char) {
        let next = advance(self.col, ch);
        if ch == '\t' {
            self.out.extend(std::iter::repeat_n(' ', next - self.col));
        } else {
            self.out.push(ch);
        }
        self.col = next;
    }

    /// Print `count` copies of a character that a directive draws; blanks among them do not wrap.
    fn fill(&mut self, ch: char, count: usize) {
        self.budget = self.budget.saturating_sub(count);
        if let Some(p) = &mut self.state.paragraph {
            p.word.extend(std::iter::repeat_n(ch, count));
        } else if count > 0 {
            self.settle();
            (0..count).for_each(|_| self.put(ch));
        }
    }

    /// Something other than a line break follows `{p_end}` or `{asis}`.
    fn settle(&mut self) {
        if self.state.swallow == Swallow::Adjacent {
            self.state.swallow = Swallow::Nothing;
        }
    }

    fn plain(&mut self, text: &str) {
        text.chars().for_each(|ch| self.text(ch));
    }

    /// Print one character of the caller's text.
    fn text(&mut self, ch: char) {
        let Some(p) = &mut self.state.paragraph else {
            if ch == '\n' && self.state.swallow != Swallow::Nothing {
                self.state.swallow = Swallow::Nothing;
            } else {
                self.settle();
                self.put(ch);
            }
            return;
        };
        if !matches!(ch, ' ' | '\t' | '\n') || (self.bound && ch != '\n') {
            p.word.push(ch);
            p.blank_line = false;
        } else if ch == '\n' && p.blank_line {
            self.end_paragraph();
            self.put('\n');
        } else {
            p.blank_line = ch == '\n';
            let blanks = 1 + usize::from(p.blank_line);
            self.place_word();
            if let Some(p) = &mut self.state.paragraph {
                p.blanks += blanks;
            }
        }
    }

    /// Move the paragraph's current word to the page, on a new line if it does not fit.
    fn place_word(&mut self) {
        let Some(p) = self.state.paragraph.as_mut().filter(|p| !p.word.is_empty()) else {
            return;
        };
        let word = std::mem::take(&mut p.word);
        // Two blanks (or a line break) stay two behind the end of a sentence.
        let gap = 1 + usize::from(p.blanks >= 2 && ".?!:".contains(p.last));
        p.last = word.chars().next_back().unwrap_or(' ');
        p.blanks = 0;
        let limit = p.limit;
        let mut indent = std::mem::replace(&mut p.indent, p.hang);
        if self.col > 0 && self.col + gap + word.chars().fold(0, advance) > limit {
            self.put('\n');
        } else if self.col > 0 {
            indent = gap;
        }
        (0..indent).for_each(|_| self.put(' '));
        word.chars().for_each(|ch| self.put(ch));
    }

    fn fresh_line(&mut self) {
        if self.col > 0 {
            self.put('\n');
        }
    }

    /// End an open paragraph and its line; whether there was one.
    fn end_paragraph(&mut self) -> bool {
        self.place_word();
        let open = self.state.paragraph.take().is_some();
        if open {
            self.fresh_line();
        }
        open
    }

    /// `{smcl}` and `{asis}` start a line and leave a blank one behind an open paragraph.
    fn switch_mode(&mut self, asis: bool) {
        if self.end_paragraph() {
            self.put('\n');
        }
        self.fresh_line();
        self.state.asis = asis;
    }

    fn render(&mut self, text: &str, depth: usize) {
        if depth > 0 {
            self.budget = self.budget.saturating_sub(text.len());
        }
        let closing = matching_braces(text);
        let mut at = 0;
        while let Some(ch) = text[at..].chars().next() {
            let end = closing[at];
            if ch == '{' && end > 0 {
                // `{smcl}` counts at the end of a line only, in as-is mode too.
                if depth == 0 && text[at..].starts_with("{smcl}\n") {
                    self.switch_mode(false);
                    at = end + 2;
                    continue;
                }
                if !self.state.asis && self.budget > 0 && depth < MAX_DEPTH {
                    self.budget = self.budget.saturating_sub(1 + (end - at) / 64);
                    if self.directive(&text[at + 1..end], depth).is_some() {
                        if let Some(p) = &mut self.state.paragraph {
                            p.blank_line = false;
                        }
                        at = end + 1;
                        continue;
                    }
                }
            }
            self.text(ch);
            at += ch.len_utf8();
        }
    }

    /// Carry out the directive between a pair of braces; `None` prints it as written.
    fn directive(&mut self, inner: &str, depth: usize) -> Option<()> {
        let inner = inner.trim_start_matches(' ');
        if let Some(comment) = inner.strip_prefix('*') {
            return (comment.is_empty() || comment.starts_with([' ', ':'])).then_some(());
        }
        let name = &inner[..inner.find([' ', ':']).unwrap_or(inner.len())];
        let rest = &inner[name.len()..];
        if matches!(name, "c" | "char") {
            self.fill(character(rest.trim())?, 1);
            return Some(());
        }
        if name == "opt" {
            // The colon marks the shortest abbreviation.
            let text = rest.trim_matches([' ', '"']);
            if text.is_empty() || text.starts_with(':') {
                return None;
            }
            let open = text.find('(').unwrap_or(text.len());
            self.render(&(text[..open].replace(':', "") + &text[open..]), depth + 1);
            return Some(());
        }
        let (shown, body) = split_body(rest)?;
        let flow = self.state.paragraph.is_some();
        match (name, shown.trim_end(), body) {
            (style, "", body) if listed(STYLES, style) => {
                self.render(body.unwrap_or(""), depth + 1);
            }
            ("ul", "", Some(body)) => self.render(body, depth + 1),
            ("ul", "on" | "off", None) | ("reset", "", None) => {}
            ("cmdab", "", Some(body)) => self.render(&body.replace(':', ""), depth + 1),
            (link, target, body) if listed(LINKS, link) && !target.is_empty() => match body {
                Some(body) => self.render(body, depth + 1),
                None => self.plain(shown),
            },
            // In a paragraph there is no line to fill: `{hline}` and `{col}` print as written.
            ("hline", "", None) if !flow => {
                self.fill('-', self.state.linesize.saturating_sub(self.col));
            }
            ("hline", args, None) => {
                let count = match args.strip_prefix('-') {
                    Some(_) if flow => return None,
                    Some(less) => {
                        let taken = number(less, MAX_COUNT)? + self.col;
                        self.state.linesize.checked_sub(taken)?
                    }
                    None => number(args.strip_prefix('+').unwrap_or(args), MAX_COUNT)?,
                };
                self.fill('-', count);
            }
            ("space", args, None) => self.fill(' ', number(args, MAX_COUNT)?),
            ("col", args, None) if !flow => {
                let column = number(args.strip_prefix('-').unwrap_or(args), MAX_COUNT)?;
                if !args.starts_with('-') {
                    self.fill(' ', column.saturating_sub(self.col + 1));
                }
            }
            ("tab" | "...", "", None) if flow => {}
            ("tab", "", None) => self.fill(' ', advance(self.col, '\t') - self.col),
            ("...", "", None) => self.state.swallow = Swallow::Next,
            ("dup", args, Some(body)) => {
                for _ in 0..number(args, MAX_DUP)? {
                    if self.budget > 0 {
                        self.render(body, depth + 1);
                    }
                }
            }
            ("bind", "", Some(body)) => {
                let outer = std::mem::replace(&mut self.bound, true);
                self.render(body, depth + 1);
                self.bound = outer;
            }
            (".-", "", None) => {
                self.place_word();
                self.fresh_line();
                (0..self.state.linesize).for_each(|_| self.put('-'));
                self.put('\n');
                self.state.swallow = Swallow::Next;
            }
            ("break", "", None) if depth == 0 => {
                self.place_word();
                self.fresh_line();
            }
            ("asis", "", None) if depth == 0 => {
                self.switch_mode(true);
                self.state.swallow = Swallow::Adjacent;
            }
            ("p_end", "", None) if flow && depth == 0 => {
                self.end_paragraph();
                self.state.swallow = Swallow::Adjacent;
            }
            (_, args, None) if depth == 0 => self.start_paragraph(name, args)?,
            (_, args, Some(body)) => self.align(name, args, body, depth)?,
            _ => return None,
        }
        Some(())
    }

    /// `{p # # # #}` (first indent, later indents, right margin, width) and its named forms.
    fn start_paragraph(&mut self, name: &str, args: &str) -> Option<()> {
        let args = match (name, args) {
            ("p", args) => args,
            ("pstd", "") => "4 4 2",
            ("phang", "") => "4 8 2",
            ("psee", "") => "4 13 2",
            ("pmore" | "pin", "") => "8 8 2",
            ("phang2", "") => "8 12 2",
            ("pmore2" | "pin2", "") => "12 12 2",
            ("phang3", "") => "12 16 2",
            ("pmore3" | "pin3", "") => "16 16 2",
            _ => return None,
        };
        let mut shape = [0; 4];
        for (at, word) in args.split_whitespace().enumerate() {
            *shape.get_mut(at)? = number(word, if at == 3 { MAX_DUP } else { MAX_COUNT })?;
        }
        let [first, hang, right, width] = shape;
        self.end_paragraph();
        self.fresh_line();
        let width = match width {
            0 => self.state.linesize,
            width => width.max(MIN_PARAGRAPH),
        };
        let hang = hang.min(width - MIN_PARAGRAPH);
        self.state.swallow = Swallow::Nothing;
        self.state.paragraph = Some(Paragraph {
            indent: first.min(width - MIN_PARAGRAPH),
            hang,
            limit: width.saturating_sub(right).max(hang + MIN_PARAGRAPH),
            ..Paragraph::default()
        });
        Some(())
    }

    /// `{center #:}`, `{ralign #:}`, `{title:}`, ...: the text is measured as if it stood alone at
    /// column 1. In a paragraph only the text prints.
    fn align(&mut self, name: &str, args: &str, body: &str, depth: usize) -> Option<()> {
        let field = match (name, args) {
            ("center" | "centre" | "rcenter" | "rcentre" | "right" | "title", "") => None,
            ("center" | "centre" | "rcenter" | "rcentre" | "lalign" | "ralign", args) => {
                Some(number(args, MAX_COUNT)?)
            }
            _ => return None,
        };
        if self.state.paragraph.is_some() {
            self.render(body, depth + 1);
            return Some(());
        }
        let mut alone = SmclState::new(self.state.linesize);
        let mut measure = Renderer::new(&mut alone, 0, self.budget);
        measure.render(body, depth + 1);
        let width = measure.col;
        self.budget = measure.budget;
        let start = self.col;
        let room = field.unwrap_or_else(|| self.state.linesize.saturating_sub(start));
        let slack = room.saturating_sub(width);
        let left = match name {
            "lalign" | "title" => 0,
            "right" | "ralign" => slack,
            "rcenter" | "rcentre" => slack.div_ceil(2),
            _ => slack / 2,
        };
        self.fill(' ', left);
        self.render(body, depth + 1);
        if field.is_some() {
            self.fill(' ', slack - left);
        } else if name == "title" && self.col > start {
            // The heading is underlined on a line of its own.
            let width = self.col - start;
            self.put('\n');
            self.fill(' ', start);
            self.fill('-', width);
        }
        Some(())
    }
}

/// For the position of every `{`, that of the `}` that closes it on the same line (0 if none does).
fn matching_braces(text: &str) -> Vec<usize> {
    let mut closing = vec![0; text.len()];
    let mut open = Vec::new();
    for (at, byte) in text.bytes().enumerate() {
        match byte {
            b'{' => open.push(at),
            b'}' => {
                if let Some(start) = open.pop() {
                    closing[start] = at;
                }
            }
            b'\n' => open.clear(),
            _ => {}
        }
    }
    closing
}

/// Split ` args:text`, or ` "args":text` with only blanks around the quotes.
fn split_body(rest: &str) -> Option<(&str, Option<&str>)> {
    let rest = rest.trim_start_matches(' ');
    for (open, close) in [("`\"", "\"'"), ("\"", "\"")] {
        if let Some(quoted) = rest.strip_prefix(open) {
            let (args, after) = quoted.split_once(close)?;
            let after = after.trim_start_matches(' ');
            let body = after.strip_prefix(':');
            return (body.is_some() || after.is_empty()).then_some((args, body));
        }
    }
    let split = rest.split_once(':');
    Some(split.map_or((rest, None), |(args, body)| (args, Some(body))))
}

fn listed(names: &str, name: &str) -> bool {
    names.split(' ').any(|known| known == name)
}

fn number(digits: &str, most: usize) -> Option<usize> {
    let digits = digits.trim();
    let valid = digits.bytes().all(|b| b.is_ascii_digit());
    digits.parse().ok().filter(|&n| valid && n <= most)
}

/// The character `{c name}` prints.
pub(crate) fn character(name: &str) -> Option<char> {
    let mut table = CHARACTERS.split_whitespace();
    while let (Some(key), Some(shown)) = (table.next(), table.next()) {
        if key == name {
            return shown.chars().next();
        }
    }
    let code = match name.strip_prefix("0x") {
        Some(hex) if hex.len() == 2 => usize::from_str_radix(hex, 16).ok()?,
        Some(_) => return None,
        None => number(name, MAX_COUNT)?,
    };
    match code {
        0 => Some(' '),
        128..=159 => CP1252.chars().nth(code - 128),
        _ => char::from_u32(u32::try_from(code).ok()?),
    }
}

#[cfg(test)]
mod tests {
    use super::{Printed, SmclState, advance};

    /// However the text comes in, and whether or not somebody asks for the column in between, it
    /// is that of the last line read as a whole.
    #[test]
    fn the_column_is_that_of_the_whole_last_line() {
        let pieces = [
            ".",
            "",
            "\n",
            "ab\ncd",
            "\t",
            "é",
            "日本",
            "x\t",
            "\n\n",
            "\u{FFFD}",
            "\r",
            "123456789",
        ];
        let mut printed = Printed::default();
        let mut state = 1_u64;
        for step in 0..20_000 {
            // xorshift
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let draw = usize::try_from(state >> 32).unwrap();
            match draw % 101 {
                0 => printed.clear(),
                1 => _ = printed.take(),
                draw => printed.push_str(pieces[draw % pieces.len()]),
            }
            if draw % 3 > 0 {
                let line = printed.as_str().rsplit('\n').next().unwrap();
                let column = line.chars().fold(0, advance);
                assert_eq!(printed.column(), column, "step {step}");
            }
        }
    }

    /// Text nobody would write on purpose must neither stop the session nor flood it.
    #[test]
    fn runaway_and_broken_markup_ends() {
        let nest = |open: &str, times| open.repeat(times) + "é" + &"}".repeat(times);
        for text in [
            nest("{bf:", 20_000),
            nest("{center 9:", 60),
            nest("{dup 999:", 60),
            nest("{", 100_000),
            nest("{dup 999:{ralign 255:", 30),
            "{p}".to_string() + &nest("{dup 999:{space 255}", 12),
            "é{日本{c ".repeat(20_000),
        ] {
            let mut state = SmclState::new(80);
            let mut printed = Printed::default();
            printed.push_str("ab");
            let shown =
                state.render(&mut printed, &text, false) + &state.leave(&mut Printed::default());
            assert!(shown.len() < 20_000_000, "{}", shown.len());
        }
    }
}
