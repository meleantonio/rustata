use std::collections::VecDeque;
use std::rc::Rc;

use crate::commands::input::ends_rows;
use crate::session::{ProgramClass, ProgramLine, SessionError, UserProgram};

/// Logical item yielded incrementally from raw Stata source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceItem {
    DefineProgram(UserProgram),
    Statement { line_number: usize, text: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DelimiterMode {
    Cr,
    Semicolon,
}

/// The text of the statement that is being read, line by line, and how far it was searched for `;`.
#[derive(Clone, Default)]
struct StatementBuffer {
    text: String,
    search: SemicolonSearch,
}

impl std::ops::Deref for StatementBuffer {
    type Target = str;

    fn deref(&self) -> &str {
        &self.text
    }
}

impl StatementBuffer {
    fn push(&mut self, ch: char) {
        self.text.push(ch);
    }

    fn push_str(&mut self, text: &str) {
        self.text.push_str(text);
    }

    fn clear(&mut self) {
        self.text.clear();
        self.search = SemicolonSearch::default();
    }

    fn take(&mut self) -> String {
        self.search = SemicolonSearch::default();
        std::mem::take(&mut self.text)
    }

    /// Where [`find_unquoted_semicolon`] finds the `;`. Each call reads only what is new, so that a
    /// statement of thousands of lines is read once.
    fn find_semicolon(&mut self) -> Option<usize> {
        self.search.next_in(&self.text)
    }

    /// Remove the statement that ends with the `;` at `semicolon`.
    fn remove_through(&mut self, semicolon: usize) {
        self.text.drain(..=semicolon);
        self.search = SemicolonSearch::default();
    }
}

/// Streaming cursor over raw Stata source so earlier statements execute and commit mutations
/// before later syntax/program errors in the same script are reached.
#[derive(Clone)]
pub struct SourceCursor {
    source_name: String,
    lines: Rc<[String]>,
    cursor: usize,
    /// Remainder of a physical line pushed back after a `#delimit ;` `program define ...;`
    /// header or `end;` terminator so trailing statements/directives on the same line execute
    /// with the original 1-based line number preserved.
    pushback_line: Option<(usize, String)>,
    delimit: DelimiterMode,
    block_comment_depth: usize,
    /// Quote state carried across physical lines inside `#delimit ;` mode so wrapped string
    /// literals keep `//`, `/*`, `///`, `#delimit`, and `end;` literal (black-box Stata 19.5).
    semi_in_quote: bool,
    semi_compound_depth: usize,
    buffer: StatementBuffer,
    buffer_start_line: Option<usize>,
    pending: VecDeque<SourceItem>,
    /// Whether the lines are rows of data, which open neither a program nor a Mata block.
    in_rows: bool,
}

impl SourceCursor {
    #[must_use]
    pub fn new(source_name: &str, raw_source: &str) -> Self {
        Self::with_delimit(source_name, raw_source, false)
    }

    #[must_use]
    pub fn with_delimit(source_name: &str, raw_source: &str, delimit_semicolon: bool) -> Self {
        Self {
            source_name: source_name.to_string(),
            lines: source_lines(raw_source)
                .into_iter()
                .map(|line| expand_tabs(&strip_stata_source_control_chars(line)))
                .collect(),
            cursor: 0,
            pushback_line: None,
            delimit: if delimit_semicolon {
                DelimiterMode::Semicolon
            } else {
                DelimiterMode::Cr
            },
            block_comment_depth: 0,
            semi_in_quote: false,
            semi_compound_depth: 0,
            buffer: StatementBuffer::default(),
            buffer_start_line: None,
            pending: VecDeque::new(),
            in_rows: false,
        }
    }

    /// The next line as a row of data for `input`. Comments, `///`, `#delimit` and lines that begin
    /// with `#` count as everywhere (black-box Stata 19.5).
    pub(crate) fn next_row(&mut self) -> Result<Option<String>, SessionError> {
        self.in_rows = true;
        let item = self.next_item();
        self.in_rows = false;
        Ok(item?.map(|item| match item {
            SourceItem::Statement { text, .. } => text,
            SourceItem::DefineProgram(program) => program.render_definition(),
        }))
    }

    /// Read the rows behind `input` up to their `end`. r(612) when the file ends first.
    pub(crate) fn skip_input_rows(&mut self) -> Result<(), SessionError> {
        while let Some(row) = self.next_row()? {
            if ends_rows(&row) {
                return Ok(());
            }
        }
        let message = "unexpected end of file: the rows of `input` need an `end`";
        Err(SessionError::runtime(612, message))
    }

    /// Read the lines of a Python block up to its `end`; `false` when the file ends first.
    pub(crate) fn skip_python_block(&mut self) -> bool {
        std::iter::from_fn(|| self.next_physical_line()).any(|(_, line)| line.trim_end() == "end")
    }

    fn next_physical_line(&mut self) -> Option<(usize, String)> {
        if let Some(pushed) = self.pushback_line.take() {
            return Some(pushed);
        }
        if self.cursor >= self.lines.len() {
            return None;
        }
        let line_no = self.cursor + 1;
        let raw_line = self.lines[self.cursor].clone();
        self.cursor += 1;
        Some((line_no, raw_line))
    }

    /// Yield the next logical statement or `program define ... end` block.
    pub fn next_item(&mut self) -> Result<Option<SourceItem>, SessionError> {
        loop {
            if let Some(item) = self.pending.pop_front() {
                return Ok(Some(item));
            }

            let Some((line_no, raw_line)) = self.next_physical_line() else {
                let trailing = self.buffer.trim().to_string();
                self.buffer.clear();
                let start_line = self
                    .buffer_start_line
                    .take()
                    .unwrap_or(self.lines.len().max(1));
                // Black-box Stata 19.5: under `#delimit ;`, an unterminated trailing fragment
                // at EOF (with no terminating `;`) is silently discarded rather than executed.
                if self.delimit == DelimiterMode::Cr
                    && !trailing.is_empty()
                    && !trailing.starts_with('*')
                {
                    return Ok(Some(SourceItem::Statement {
                        line_number: start_line,
                        text: trailing,
                    }));
                }
                return Ok(None);
            };

            if self.block_comment_depth == 0 && self.buffer.trim().is_empty() {
                let raw_trimmed = raw_line.trim();
                let mut probe_depth = 0usize;
                let (probe_cleaned, probe_cont) =
                    strip_line_comments_and_continuation(&raw_line, &mut probe_depth);
                let trimmed = probe_cleaned.trim();
                let clear_empty_cont = |this: &mut Self| {
                    this.buffer.clear();
                    this.buffer_start_line = None;
                    this.semi_in_quote = false;
                    this.semi_compound_depth = 0;
                };
                let try_delimit = |this: &mut SourceCursor,
                                   raw_trimmed_s: &str,
                                   trimmed_s: &str,
                                   raw_full: &str,
                                   depth_before_line: usize,
                                   p_depth: usize|
                 -> Result<
                    Option<(DelimiterMode, Option<String>)>,
                    SessionError,
                > {
                    if this.delimit == DelimiterMode::Semicolon
                        && let Some(semi_pos) =
                            find_first_raw_semicolon(raw_full, depth_before_line)
                    {
                        let before = &raw_full[..=semi_pos];
                        let after = &raw_full[semi_pos + 1..];
                        let mut d = depth_before_line;
                        let (before_clean, _) =
                            strip_line_comments_and_continuation(before, &mut d);
                        if let Some(new_mode) = parse_delimit_directive_with_comments(
                            before.trim(),
                            &mut this.block_comment_depth,
                        )? {
                            let tail = (!after.trim().is_empty()).then(|| after.to_string());
                            return Ok(Some((new_mode, tail)));
                        }
                        if d == 0
                            && before_clean.trim().starts_with('#')
                            && let Some(new_mode) = parse_delimit_directive_with_comments(
                                before_clean.trim(),
                                &mut this.block_comment_depth,
                            )?
                        {
                            let tail = (!after.trim().is_empty()).then(|| after.to_string());
                            return Ok(Some((new_mode, tail)));
                        }
                    }
                    if let Some(new_mode) = parse_delimit_directive_with_comments(
                        raw_trimmed_s,
                        &mut this.block_comment_depth,
                    )? {
                        return Ok(Some((new_mode, None)));
                    }
                    if p_depth == 0
                        && trimmed_s.starts_with('#')
                        && let Some(new_mode) = parse_delimit_directive_with_comments(
                            trimmed_s,
                            &mut this.block_comment_depth,
                        )?
                    {
                        return Ok(Some((new_mode, None)));
                    }
                    Ok(None)
                };
                if let Some((new_mode, tail)) =
                    try_delimit(self, raw_trimmed, trimmed, &raw_line, 0, probe_depth)?
                {
                    clear_empty_cont(self);
                    self.delimit = new_mode;
                    if let Some(t) = tail {
                        self.pushback_line = Some((line_no, t));
                    }
                    continue;
                }
                // Black-box Stata 19.5: lines beginning with `#` other than `#delimit` (e.g.
                // `#review` or author-written `#...` banners) are ignored in do-files and programs.
                if raw_trimmed.starts_with('#') || (probe_depth == 0 && trimmed.starts_with('#')) {
                    clear_empty_cont(self);
                    continue;
                }
                if (probe_depth == 0
                    || (self.delimit == DelimiterMode::Semicolon
                        && find_unquoted_semicolon(trimmed).is_some()))
                    && !self.in_rows
                    && looks_like_program_define_start(trimmed)
                {
                    let saved_cursor = self.cursor;
                    let mut full_header = trimmed.to_string();
                    let mut cont = probe_cont;
                    let mut h_depth = probe_depth;
                    let mut last_line_no = line_no;
                    let mut last_raw_line = raw_line.clone();
                    let mut last_depth_before = 0usize;
                    while self.cursor < self.lines.len()
                        && match self.delimit {
                            // In `#delimit ;` mode, stop joining as soon as an unquoted `;`
                            // terminates the header — do NOT swallow the next line when `///` or
                            // `/* ...` follows the header's `;` (black-box Stata 19.5).
                            DelimiterMode::Semicolon => {
                                find_unquoted_semicolon(&full_header).is_none()
                            }
                            DelimiterMode::Cr => cont || h_depth > 0,
                        }
                    {
                        last_depth_before = h_depth;
                        last_line_no = self.cursor + 1;
                        let next_line = self.lines[self.cursor].clone();
                        self.cursor += 1;
                        let (next_cleaned, next_cont) =
                            strip_line_comments_and_continuation(&next_line, &mut h_depth);
                        last_raw_line = next_line;
                        if !next_cleaned.is_empty() {
                            if !full_header.is_empty()
                                && !full_header.ends_with(' ')
                                && !next_cleaned.starts_with(' ')
                            {
                                full_header.push(' ');
                            }
                            full_header.push_str(&next_cleaned);
                        }
                        cont = next_cont;
                    }
                    let (header_for_parse, raw_tail_after_semi) = if self.delimit
                        == DelimiterMode::Semicolon
                        && let Some(semi) = find_unquoted_semicolon(&full_header)
                    {
                        let raw_tail = find_first_raw_semicolon(&last_raw_line, last_depth_before)
                            .map(|pos| last_raw_line[pos + 1..].to_string())
                            .filter(|s| !s.trim().is_empty());
                        (full_header[..semi].trim(), raw_tail)
                    } else {
                        (full_header.trim(), None)
                    };
                    // A header with a macro in it is an ordinary statement until it runs
                    // ([`Self::define_program`]).
                    if !header_for_parse.contains(['`', '$'])
                        && let Some(header) =
                            parse_program_define_header(header_for_parse, line_no, self.delimit)?
                    {
                        clear_empty_cont(self);
                        if let Some(tail) = raw_tail_after_semi {
                            self.pushback_line = Some((last_line_no, tail));
                        }
                        let program = self.collect_definition(header, line_no)?;
                        return Ok(Some(SourceItem::DefineProgram(program)));
                    }
                    self.cursor = saved_cursor;
                }
                if self.delimit == DelimiterMode::Cr
                    && probe_depth == 0
                    && !probe_cont
                    && !self.in_rows
                    && crate::runtime::mata_runtime::prefixed_block_opener(trimmed).is_some()
                {
                    clear_empty_cont(self);
                    return Ok(Some(SourceItem::Statement {
                        line_number: line_no,
                        text: self.collect_mata_block(probe_cleaned),
                    }));
                }
                if self.delimit == DelimiterMode::Cr
                    && probe_depth == 0
                    && !probe_cont
                    && let Some((_, depth)) =
                        crate::runtime::mata_runtime::prefixed_brace_opener(trimmed)
                            .filter(|_| !self.in_rows)
                {
                    clear_empty_cont(self);
                    return Ok(Some(SourceItem::Statement {
                        line_number: line_no,
                        text: self.collect_mata_brace_block(probe_cleaned, depth),
                    }));
                }
            }

            let raw_depth_before = self.block_comment_depth;
            let raw_in_quote_before = self.semi_in_quote;
            let raw_compound_before = self.semi_compound_depth;
            let (cleaned, line_continues) = if self.delimit == DelimiterMode::Semicolon {
                strip_line_comments_with_quote_state(
                    &raw_line,
                    &mut self.block_comment_depth,
                    &mut self.semi_in_quote,
                    &mut self.semi_compound_depth,
                    true,
                )
            } else {
                strip_line_comments_and_continuation(&raw_line, &mut self.block_comment_depth)
            };
            // A `/* ... */` comment that spans a line break joins the lines it spans (the
            // `cmd a /*` + `*/ b` continuation idiom of unmodified community ados).
            let line_continues = line_continues || self.block_comment_depth > 0;

            if self.buffer_start_line.is_none() && !cleaned.trim().is_empty() {
                self.buffer_start_line = Some(line_no);
            }

            if !cleaned.is_empty() {
                if !self.buffer.is_empty()
                    && !self.buffer.ends_with(' ')
                    && !cleaned.starts_with(' ')
                {
                    self.buffer.push(' ');
                }
                self.buffer.push_str(&cleaned);
            }

            match self.delimit {
                DelimiterMode::Cr => {
                    if line_continues {
                        continue;
                    }
                    let stmt = self.buffer.trim().to_string();
                    let start_line = self.buffer_start_line.take().unwrap_or(line_no);
                    self.buffer.clear();
                    if !stmt.is_empty() && !stmt.starts_with('*') {
                        if let Some(new_mode) = parse_delimit_directive(&stmt)? {
                            self.delimit = new_mode;
                            continue;
                        }
                        if self.in_rows {
                            return Ok(Some(SourceItem::Statement {
                                line_number: start_line,
                                text: stmt,
                            }));
                        }
                        if crate::runtime::mata_runtime::prefixed_block_opener(&stmt).is_some() {
                            return Ok(Some(SourceItem::Statement {
                                line_number: start_line,
                                text: self.collect_mata_block(stmt),
                            }));
                        }
                        if let Some((_, depth)) =
                            crate::runtime::mata_runtime::prefixed_brace_opener(&stmt)
                        {
                            return Ok(Some(SourceItem::Statement {
                                line_number: start_line,
                                text: self.collect_mata_brace_block(stmt, depth),
                            }));
                        }
                        if crate::runtime::mata_runtime::mata_header_expects_brace(&stmt)
                            && let Some((combined, depth)) =
                                self.try_fold_next_line_mata_brace(&stmt)
                        {
                            return Ok(Some(SourceItem::Statement {
                                line_number: start_line,
                                text: self.collect_mata_brace_block(combined, depth),
                            }));
                        }
                        return Ok(Some(SourceItem::Statement {
                            line_number: start_line,
                            text: stmt,
                        }));
                    }
                }
                DelimiterMode::Semicolon => {
                    let mut semi_idx_on_line = 0usize;
                    loop {
                        // Black-box Stata 19.5: even inside `*` star comments under `#delimit ;`,
                        // double-quoted semicolons (`* note "a;b" more;`) do not end the comment
                        // (single apostrophes like `don't` are unquoted in Stata). Drain complete
                        // `;`-terminated statements even when `///` follows `;` on the same line
                        // (e.g. `return scalar v = 64; /// note`).
                        let Some(semi_idx) = self.buffer.find_semicolon() else {
                            break;
                        };
                        let nth_semi = semi_idx_on_line;
                        semi_idx_on_line += 1;
                        let head = self.buffer[..semi_idx].trim().to_string();
                        let start_line = self.buffer_start_line.unwrap_or(line_no);
                        // What is left of the line waits until the statements before it ran, as
                        // `input` reads rows: `mata:;` may be one, and behind `end;` none follow.
                        let opens_mata =
                            || crate::runtime::mata_runtime::prefixed_block_opener(&head).is_some();
                        let ends = self.in_rows && ends_rows(&head);
                        let wait_from = if ends {
                            Some(nth_semi)
                        } else if !self.in_rows && !self.pending.is_empty() && opens_mata() {
                            Some(nth_semi - 1)
                        } else {
                            None
                        };
                        let semicolon = wait_from.and_then(|nth| {
                            find_nth_raw_semicolon(
                                &raw_line,
                                raw_depth_before,
                                raw_in_quote_before,
                                raw_compound_before,
                                nth,
                            )
                        });
                        if let Some(at) = semicolon {
                            if ends {
                                self.pending.push_back(SourceItem::Statement {
                                    line_number: start_line,
                                    text: head,
                                });
                            }
                            self.pushback_line = Some((line_no, raw_line[at + 1..].to_string()));
                            self.buffer.clear();
                            self.buffer_start_line = None;
                            self.block_comment_depth = 0;
                            self.semi_in_quote = false;
                            self.semi_compound_depth = 0;
                            return Ok(self.pending.pop_front());
                        }
                        self.buffer.remove_through(semi_idx);
                        if self.buffer.trim().is_empty() {
                            self.buffer.clear();
                            self.buffer_start_line = None;
                        } else {
                            self.buffer_start_line = Some(line_no);
                        }
                        if !head.is_empty() && !head.starts_with('*') {
                            if let Some(new_mode) = parse_delimit_directive(&head)? {
                                self.delimit = new_mode;
                                if new_mode == DelimiterMode::Cr {
                                    self.semi_in_quote = false;
                                    self.semi_compound_depth = 0;
                                    if !self.buffer.trim().is_empty() {
                                        let tail = self.buffer.take();
                                        self.buffer_start_line = None;
                                        self.pushback_line = Some((line_no, tail));
                                    }
                                    break;
                                }
                            } else if !self.in_rows
                                && crate::runtime::mata_runtime::prefixed_block_opener(&head)
                                    .is_some()
                            {
                                // `#delimit ;` Mata block (`mata:;`, `mata;`, `m:;`, `capture mata:;`,
                                // etc.): slice the verbatim remainder of the current physical line
                                // after the closing `;` as the first line inside the Mata block,
                                // followed by subsequent raw lines up to `end` (keeping
                                // `DelimiterMode::Semicolon` active afterwards, black-box Stata 19.5).
                                let raw_tail = find_nth_raw_semicolon(
                                    &raw_line,
                                    raw_depth_before,
                                    raw_in_quote_before,
                                    raw_compound_before,
                                    nth_semi,
                                )
                                .map(|pos| raw_line[pos + 1..].to_string())
                                .unwrap_or_else(|| self.buffer.take());
                                self.buffer.clear();
                                self.buffer_start_line = None;
                                self.block_comment_depth = 0;
                                self.semi_in_quote = false;
                                self.semi_compound_depth = 0;
                                let mut block = head;
                                let mut comment_depth = 0u32;
                                let mut closed_on_tail = false;
                                if !raw_tail.trim().is_empty() {
                                    block.push('\n');
                                    block.push_str(&raw_tail);
                                    let code = crate::runtime::mata_runtime::scan_mata_comment_line(
                                        &raw_tail,
                                        &mut comment_depth,
                                    );
                                    if crate::runtime::mata_runtime::is_block_end(&code) {
                                        self.block_comment_depth = comment_depth as usize;
                                        closed_on_tail = true;
                                    }
                                }
                                if !closed_on_tail {
                                    block =
                                        self.collect_mata_block_with_depth(block, comment_depth);
                                }
                                self.pending.push_back(SourceItem::Statement {
                                    line_number: start_line,
                                    text: block,
                                });
                                return Ok(self.pending.pop_front());
                            } else {
                                self.pending.push_back(SourceItem::Statement {
                                    line_number: start_line,
                                    text: head,
                                });
                            }
                        }
                    }
                    if self.buffer.is_empty() {
                        self.semi_in_quote = false;
                        self.semi_compound_depth = 0;
                    }
                    if line_continues {
                        continue;
                    }
                    // Handle `#delimit cr` (without trailing `;`) appearing on the same physical
                    // line after a `;`-terminated statement (e.g. `local a = 1; #delimit cr`).
                    if !self.semi_in_quote
                        && self.semi_compound_depth == 0
                        && !self.buffer.trim().is_empty()
                        && let Some(new_mode) = parse_delimit_directive(self.buffer.trim())?
                    {
                        self.delimit = new_mode;
                        self.buffer.clear();
                        self.buffer_start_line = None;
                        self.semi_in_quote = false;
                        self.semi_compound_depth = 0;
                    }
                }
            }
        }
    }

    /// Collect a `mata` / `mata:` block (possibly behind `capture` / `quietly` / `noisily`
    /// prefixes) verbatim (Mata has its own comment and line rules), from its opener through
    /// the line closing the block (`end`, `end;`, `end * ...`, etc., outside multi-line
    /// `/* ... */` comments) or the end of the source.
    fn collect_mata_block(&mut self, opener: String) -> String {
        self.collect_mata_block_with_depth(opener, 0)
    }

    fn collect_mata_block_with_depth(&mut self, opener: String, mut comment_depth: u32) -> String {
        let mut text = opener;
        while let Some((_, line)) = self.next_physical_line() {
            text.push('\n');
            text.push_str(&line);
            let code =
                crate::runtime::mata_runtime::scan_mata_comment_line(&line, &mut comment_depth);
            if crate::runtime::mata_runtime::is_block_end(&code) {
                self.block_comment_depth = comment_depth as usize;
                break;
            }
        }
        text
    }

    /// Collect a brace-delimited one-shot Mata statement (`mata{` ... `}`) from its opener
    /// (leaving `depth` braces open) through the line holding the matching `}`.
    fn collect_mata_brace_block(&mut self, opener: String, depth: usize) -> String {
        let mut text = opener;
        let mut depth = i64::try_from(depth).unwrap_or(i64::MAX);
        let mut in_comment = false;
        while self.cursor < self.lines.len() && depth > 0 {
            let line = &self.lines[self.cursor];
            self.cursor += 1;
            text.push('\n');
            text.push_str(line);
            depth += crate::runtime::mata_runtime::mata_brace_delta(line, &mut in_comment);
        }
        text
    }

    /// When a CR-mode `mata <header>` / `m <header>` line has its opening `{` on a following
    /// physical line (with optional blank / `//` / `/* ... */` gap lines between them), fold the
    /// `{` line (including any `/* ... */` multi-line block comment or `///` continuation opened
    /// on the `{` line itself) onto `stmt` and return `(combined, open_depth)` matching Stata 19.5.
    fn try_fold_next_line_mata_brace(&mut self, stmt: &str) -> Option<(String, usize)> {
        if self.pushback_line.is_some() || self.block_comment_depth > 0 {
            return None;
        }
        let mut peek = self.cursor;
        let mut peek_depth = 0usize;
        while peek < self.lines.len() {
            match crate::runtime::mata_runtime::scan_gap_line_for_brace(
                &self.lines[peek],
                &mut peek_depth,
            ) {
                crate::runtime::mata_runtime::GapScan::CommentOrBlank => {
                    peek += 1;
                }
                crate::runtime::mata_runtime::GapScan::BraceAt(offset) => {
                    let mut brace_depth = 0usize;
                    let (first_seg, mut brace_cont) =
                        crate::runtime::mata_runtime::scan_stata_outer_cont(
                            &self.lines[peek][offset..],
                            &mut brace_depth,
                        );
                    let mut brace_line = first_seg.trim_end().to_string();
                    let mut end_peek = peek;
                    while (brace_cont || brace_depth > 0) && end_peek + 1 < self.lines.len() {
                        end_peek += 1;
                        let (seg, next_cont) = crate::runtime::mata_runtime::scan_stata_outer_cont(
                            &self.lines[end_peek],
                            &mut brace_depth,
                        );
                        if !seg.trim().is_empty() {
                            brace_line.push(' ');
                            brace_line.push_str(seg.trim());
                        }
                        brace_cont = next_cont;
                    }
                    if brace_depth != 0 {
                        return None;
                    }
                    let combined = format!("{stmt} {brace_line}");
                    if let Some((_, depth)) =
                        crate::runtime::mata_runtime::prefixed_brace_opener(&combined)
                    {
                        self.cursor = end_peek + 1;
                        return Some((combined, depth));
                    }
                    if crate::runtime::mata_runtime::mata_brace_delta(&brace_line, &mut false) == 0
                    {
                        self.cursor = end_peek + 1;
                        return Some((combined, 0));
                    }
                    return None;
                }
                crate::runtime::mata_runtime::GapScan::OtherCode => return None,
            }
        }
        None
    }

    /// Read the rest of the definition that `header`, the last line read, starts: a `program define`
    /// that runs as an ordinary statement (behind `capture`, or with a name from a macro).
    pub(crate) fn define_program(&mut self, header: &str) -> Result<UserProgram, SessionError> {
        let line_no = self.cursor;
        let Some(header) = parse_program_define_header(header, line_no, DelimiterMode::Cr)? else {
            return Err(SessionError::syntax("invalid program definition"));
        };
        if self.delimit == DelimiterMode::Semicolon || !self.pending.is_empty() {
            // What follows the header on its line, read with it, is the start of the body.
            let mut rest = String::new();
            for item in self.pending.drain(..) {
                if let SourceItem::Statement { text, .. } = item {
                    rest = rest + &text + "; ";
                }
            }
            if self.delimit == DelimiterMode::Cr {
                self.delimit = DelimiterMode::Semicolon;
                rest += "#delimit cr";
                if let Some((_, tail)) = self.pushback_line.take() {
                    rest = rest + "; " + &tail;
                }
            }
            rest += &self.buffer.take();
            rest += &" /*".repeat(std::mem::take(&mut self.block_comment_depth));
            self.buffer_start_line = None;
            self.semi_in_quote = false;
            self.semi_compound_depth = 0;
            self.pushback_line = (!rest.trim().is_empty()).then_some((line_no, rest));
        }
        self.collect_definition(header, line_no)
    }

    fn collect_definition(
        &mut self,
        (name, class, sortpreserve, byable): ProgramDefineHeader,
        line_no: usize,
    ) -> Result<UserProgram, SessionError> {
        let mut program = self.collect_program(name, class, line_no)?;
        if sortpreserve {
            crate::runtime::mark_sortpreserve(&mut program);
        }
        if let Some(mode) = byable {
            crate::runtime::mark_byable(&mut program, mode);
        }
        Ok(program)
    }

    fn collect_program(
        &mut self,
        name: String,
        class: ProgramClass,
        definition_line: usize,
    ) -> Result<UserProgram, SessionError> {
        let mut body_lines = Vec::new();
        let initial_delimit = self.delimit;
        let mut body_comment_depth = 0usize;
        let mut body_continuing = false;
        let mut semi_state = SemiBodyState::default();
        while let Some((line_no, raw_line)) = self.next_physical_line() {
            if self.delimit == DelimiterMode::Semicolon {
                match scan_semicolon_program_line(
                    &raw_line,
                    body_lines.len(),
                    &mut body_comment_depth,
                    &mut semi_state,
                )? {
                    SemiLineResult::Closed {
                        raw_before_end,
                        raw_after_end_semi,
                        truncate_body_to,
                    } => {
                        if let Some(trunc) = truncate_body_to {
                            body_lines.truncate(trunc);
                        }
                        if !raw_before_end.is_empty() {
                            body_lines.push(ProgramLine {
                                line_number: line_no,
                                raw_source: raw_before_end.to_string(),
                            });
                        }
                        if !raw_after_end_semi.trim().is_empty() {
                            self.pushback_line = Some((line_no, raw_after_end_semi.to_string()));
                        }
                        self.block_comment_depth = body_comment_depth;
                        return Ok(UserProgram {
                            name,
                            class,
                            delimit_semicolon: initial_delimit == DelimiterMode::Semicolon,
                            source_name: self.source_name.clone(),
                            definition_line,
                            lines: body_lines,
                        });
                    }
                    SemiLineResult::Continue {
                        new_delimit_semicolon,
                        split_at,
                        pushback_tail,
                    } => {
                        if let Some(is_semi) = new_delimit_semicolon {
                            // Black-box Stata 19.5: `#delimit` inside `program define ... end`
                            // persists for subsequent lines/programs after `end;`.
                            self.delimit = if is_semi {
                                DelimiterMode::Semicolon
                            } else {
                                DelimiterMode::Cr
                            };
                            if !is_semi {
                                semi_state.reset();
                                body_continuing = false;
                            }
                        }
                        if let Some(tail) = pushback_tail {
                            let head_end = split_at.unwrap_or(raw_line.len());
                            body_lines.push(ProgramLine {
                                line_number: line_no,
                                raw_source: raw_line[..head_end].to_string(),
                            });
                            self.pushback_line = Some((line_no, tail.to_string()));
                        } else if let Some(split_pos) = split_at {
                            body_lines.push(ProgramLine {
                                line_number: line_no,
                                raw_source: raw_line[..split_pos].to_string(),
                            });
                            semi_state.stmt_start_body_idx = Some(body_lines.len());
                            body_lines.push(ProgramLine {
                                line_number: line_no,
                                raw_source: raw_line[split_pos..].to_string(),
                            });
                        } else {
                            body_lines.push(ProgramLine {
                                line_number: line_no,
                                raw_source: raw_line,
                            });
                        }
                    }
                }
                continue;
            }

            let depth_before = body_comment_depth;
            let (cleaned, line_cont) =
                strip_line_comments_and_continuation(&raw_line, &mut body_comment_depth);
            let trimmed = cleaned.trim();
            let at_stmt_start = !body_continuing && (depth_before == 0 || body_comment_depth == 0);
            if at_stmt_start {
                if let Some(new_mode) = parse_delimit_directive_with_comments(trimmed, &mut 0usize)?
                {
                    // Black-box Stata 19.5: `#delimit` inside `program define ... end` persists
                    // for subsequent lines/programs in the enclosing do-file after `end;`.
                    self.delimit = new_mode;
                    if new_mode == DelimiterMode::Semicolon {
                        semi_state.reset();
                        body_continuing = false;
                        body_lines.push(ProgramLine {
                            line_number: line_no,
                            raw_source: raw_line,
                        });
                        continue;
                    }
                } else if starts_with_end_word(trimmed) {
                    self.block_comment_depth = body_comment_depth;
                    return Ok(UserProgram {
                        name,
                        class,
                        delimit_semicolon: initial_delimit == DelimiterMode::Semicolon,
                        source_name: self.source_name.clone(),
                        definition_line,
                        lines: body_lines,
                    });
                } else if body_comment_depth == 0
                    && parse_program_define_header(trimmed, line_no, self.delimit)?.is_some()
                {
                    return Err(SessionError::ProgramError {
                        message: format!("nested program definition at line {line_no}"),
                        rc: 198,
                    });
                }
            }
            body_continuing =
                (line_cont || body_comment_depth > 0) && (!trimmed.is_empty() || body_continuing);
            body_lines.push(ProgramLine {
                line_number: line_no,
                raw_source: raw_line,
            });
        }
        Err(SessionError::ProgramError {
            message: format!("unterminated program `{name}` defined at line {definition_line}"),
            rc: 198,
        })
    }
}

/// Split raw do-file / ado-file source into physical lines. Stata ends a line at `\n`, `\r\n`
/// or a lone `\r` (classic Mac OS line endings): black-box verified against Stata 19.5, where
/// a CR-only do-file runs statement by statement instead of as one (comment) line.
#[must_use]
pub fn source_lines(raw_source: &str) -> Vec<&str> {
    let bytes = raw_source.as_bytes();
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\n' => {
                lines.push(&raw_source[start..i]);
                i += 1;
                start = i;
            }
            b'\r' => {
                lines.push(&raw_source[start..i]);
                i += if bytes.get(i + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                };
                start = i;
            }
            _ => i += 1,
        }
    }
    if start < bytes.len() {
        lines.push(&raw_source[start..]);
    }
    lines
}

/// Strip ASCII control characters `0x00..=0x1F` (except `\t`, `\n`, `\r`) and raw `0xFF` bytes
/// (escaped as `U+10FFFF` by [`crate::byte_text::bytes_to_text`]) from a physical source line,
/// matching black-box Stata 19.5's `.do` file reader (`0x7F` DEL and runtime `char(27)` are
/// preserved).
fn strip_stata_source_control_chars(line: &str) -> std::borrow::Cow<'_, str> {
    let is_stripped =
        |ch: char| ((ch as u32) < 0x20 && !matches!(ch, '\t' | '\n' | '\r')) || ch == '\u{10FFFF}';
    if !line.chars().any(is_stripped) {
        return std::borrow::Cow::Borrowed(line);
    }
    let filtered: String = line.chars().filter(|&ch| !is_stripped(ch)).collect();
    std::borrow::Cow::Owned(filtered)
}

/// Expand each tab of a physical source line to spaces up to the next multiple-of-8 column.
///
/// Black-box Stata 19.5: the do-file reader does this before anything else, so a tab inside a
/// string literal becomes spaces whose count depends on the tab's column in the physical line
/// (`local a "x<TAB>y"` stores `x` + 6 spaces + `y`; no `char(9)` survives), and a `///`
/// continuation line keeps its expanded leading whitespace.
fn expand_tabs(line: &str) -> String {
    if !line.contains('\t') {
        return line.to_string();
    }
    let mut out = String::with_capacity(line.len() + 16);
    let mut col = 0usize;
    for ch in line.chars() {
        if ch == '\t' {
            let next = (col / 8 + 1) * 8;
            out.extend(std::iter::repeat_n(' ', next - col));
            col = next;
        } else {
            out.push(ch);
            col += 1;
        }
    }
    out
}

fn parse_delimit_directive(trimmed: &str) -> Result<Option<DelimiterMode>, SessionError> {
    let mut depth = 0usize;
    parse_delimit_directive_with_comments(trimmed, &mut depth)
}

fn parse_delimit_directive_with_comments(
    trimmed: &str,
    block_comment_depth: &mut usize,
) -> Result<Option<DelimiterMode>, SessionError> {
    let Some(after_hash) = trimmed.strip_prefix('#') else {
        return Ok(None);
    };
    let after_hash = after_hash.trim_start();
    let kw_end = after_hash
        .find(|c: char| !c.is_ascii_alphabetic())
        .unwrap_or(after_hash.len());
    let kw = &after_hash[..kw_end];
    if kw.is_empty() || !"delimit".starts_with(kw) {
        return Ok(None);
    }
    let rest = &after_hash[kw_end..];
    if !rest.is_empty()
        && !rest
            .chars()
            .next()
            .is_some_and(|c| c.is_whitespace() || c == ';')
    {
        return Ok(None);
    }
    // Strip trailing `// ...` and `/* ... */` comments on the `#delimit` directive line.
    let (cleaned, _) = strip_line_comments_and_continuation(rest, block_comment_depth);
    // Black-box Stata 19.5: `#delimit cr` (exact lowercase `cr`, delimited by any non-identifier
    // character or end-of-line: whitespace, `;`, `,`, `)`, `+`, `/`, etc.) switches to `Cr` mode;
    // any other argument (`;`, empty, `; junk`, `CR`, `cra`, `foo`) switches to `Semicolon` mode.
    // From `cr` mode the entire physical line is consumed; from `;` mode callers end the directive
    // at the first unquoted `;` and push back the trailing text for execution in the new mode.
    let trimmed_clean = cleaned.trim();
    let first_end = trimmed_clean
        .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .unwrap_or(trimmed_clean.len());
    if &trimmed_clean[..first_end] == "cr" {
        Ok(Some(DelimiterMode::Cr))
    } else {
        Ok(Some(DelimiterMode::Semicolon))
    }
}

fn strip_line_comments_and_continuation(
    line: &str,
    block_comment_depth: &mut usize,
) -> (String, bool) {
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    strip_line_comments_with_quote_state(
        line,
        block_comment_depth,
        &mut in_quotes,
        &mut compound_depth,
        false,
    )
}

pub(crate) fn strip_line_comments_with_quote_state(
    line: &str,
    block_comment_depth: &mut usize,
    in_quotes: &mut bool,
    compound_depth: &mut usize,
    semicolon_mode: bool,
) -> (String, bool) {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;

    while i < bytes.len() {
        if *block_comment_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                *block_comment_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                *block_comment_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        if !*in_quotes && bytes[i..].starts_with(b"`\"") {
            *compound_depth += 1;
            out.push_str("`\"");
            i += 2;
            continue;
        }
        if *compound_depth > 0 && bytes[i..].starts_with(b"\"'") {
            *compound_depth -= 1;
            out.push_str("\"'");
            i += 2;
            continue;
        }
        if *compound_depth == 0 && bytes[i] == b'"' {
            *in_quotes = !*in_quotes;
            out.push('"');
            i += 1;
            continue;
        }

        if !*in_quotes {
            if semicolon_mode && bytes[i] == b';' {
                // Black-box Stata 19.5: under `#delimit ;`, an unquoted `;` ends the statement
                // even inside an open `` `" `` compound quote, resetting compound state.
                *compound_depth = 0;
            }
            if *compound_depth == 0 {
                if i + 2 < bytes.len()
                    && bytes[i] == b'/'
                    && bytes[i + 1] == b'/'
                    && bytes[i + 2] == b'/'
                    && (i == 0 || bytes[i - 1].is_ascii_whitespace())
                {
                    // Black-box Stata 19.5: everything before `///` (trailing blanks included) is
                    // kept, and the next physical line is appended verbatim.
                    return (out, true);
                }
                if i + 1 < bytes.len()
                    && bytes[i] == b'/'
                    && bytes[i + 1] == b'/'
                    && (i == 0 || bytes[i - 1].is_ascii_whitespace())
                {
                    break;
                }
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    *block_comment_depth = 1;
                    i += 2;
                    continue;
                }
            }
        }

        let ch = line[i..].chars().next().expect("valid UTF-8 char boundary");
        out.push(ch);
        i += ch.len_utf8();
    }

    (out, false)
}

/// A search for the first `;` outside quotes. The text may grow at its end between two calls: the
/// search goes on where it stopped, with the quotes that were open there.
#[derive(Clone, Copy, Default)]
struct SemicolonSearch {
    at: usize,
    in_quotes: bool,
    compound_depth: usize,
}

impl SemicolonSearch {
    fn next_in(&mut self, text: &str) -> Option<usize> {
        let bytes = text.as_bytes();
        while let Some(&byte) = bytes.get(self.at) {
            let next = bytes.get(self.at + 1).copied();
            let (opens, closes) = (
                !self.in_quotes && byte == b'`',
                self.compound_depth > 0 && byte == b'"',
            );
            if opens && next == Some(b'"') {
                self.compound_depth += 1;
                self.at += 2;
            } else if closes && next == Some(b'\'') {
                self.compound_depth -= 1;
                self.at += 2;
            } else if (opens || closes) && next.is_none() {
                // The other half of the quote may still come.
                return None;
            } else if self.compound_depth == 0 && byte == b'"' {
                self.in_quotes = !self.in_quotes;
                self.at += 1;
            } else if !self.in_quotes && byte == b';' {
                return Some(self.at);
            } else {
                self.at += 1;
            }
        }
        None
    }
}

pub(crate) fn find_unquoted_semicolon(text: &str) -> Option<usize> {
    SemicolonSearch::default().next_in(text)
}

/// A parsed `program define` header: name, class, `sortpreserve`, and `byable()` mode.
type ProgramDefineHeader = (
    String,
    ProgramClass,
    bool,
    Option<crate::runtime::ByableMode>,
);

/// The name of the program that `header` starts to define, `None` when it is no definition.
pub(crate) fn program_define_name(header: &str) -> Result<Option<String>, SessionError> {
    parse_program_define_header(header, 0, DelimiterMode::Cr).map(|parsed| parsed.map(|p| p.0))
}

fn parse_program_define_header(
    trimmed: &str,
    line_no: usize,
    delimit: DelimiterMode,
) -> Result<Option<ProgramDefineHeader>, SessionError> {
    let header_src = if delimit == DelimiterMode::Semicolon {
        trimmed.trim_end_matches(';').trim_end()
    } else {
        trimmed
    };
    let (main_part, opt_part) = match header_src.split_once(',') {
        Some((main, opts)) => (main.trim(), Some(opts.trim())),
        None => (header_src, None),
    };

    let mut parts = main_part.split_whitespace();
    let Some(first) = parts.next() else {
        return Ok(None);
    };
    let first_lower = first.to_ascii_lowercase();
    if !matches!(
        first_lower.as_str(),
        "pr" | "pro" | "prog" | "progr" | "progra" | "program"
    ) {
        return Ok(None);
    }
    let Some(second) = parts.next() else {
        return Ok(None);
    };
    // The subcommands are lower case: `program Drop` defines a program.
    let name_token = if matches!(second, "de" | "def" | "defi" | "defin" | "define") {
        let Some(name_tok) = parts.next() else {
            return Err(SessionError::ProgramError {
                message: format!("invalid program definition at line {line_no}: `{trimmed}`"),
                rc: 198,
            });
        };
        name_tok
    } else if is_program_subcommand(second) {
        return Ok(None);
    } else {
        second
    };

    if parts.next().is_some() {
        return Err(SessionError::ProgramError {
            message: format!("invalid program definition at line {line_no}: `{trimmed}`"),
            rc: 101,
        });
    }

    if !is_valid_stata_name(name_token) {
        return Err(SessionError::ProgramError {
            message: format!("invalid program name `{name_token}` at line {line_no}"),
            rc: 198,
        });
    }

    let mut class = ProgramClass::NClass;
    let mut class_seen = false;
    let mut sortpreserve = false;
    let mut byable = None;
    let mut properties_seen = false;
    if let Some(opts) = opt_part {
        for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
            let raw = opt.name.as_str();
            match (raw, opt.arg.is_some()) {
                (name, false) if crate::runtime::parse_program_class_option(name).is_some() => {
                    if class_seen {
                        return Err(SessionError::ProgramError {
                            message: format!(
                                "duplicate program class option `{}` at line {line_no}",
                                opt.raw
                            ),
                            rc: 198,
                        });
                    }
                    class = crate::runtime::parse_program_class_option(name).unwrap();
                    class_seen = true;
                }
                (name, false) if crate::runtime::is_sortpreserve_option(name) => {
                    if sortpreserve {
                        return Err(SessionError::ProgramError {
                            message: format!(
                                "duplicate sortpreserve option `{}` at line {line_no}",
                                opt.raw
                            ),
                            rc: 198,
                        });
                    }
                    sortpreserve = true;
                }
                (name, true) if crate::runtime::is_byable_option(name) => {
                    if byable.is_some() {
                        return Err(SessionError::ProgramError {
                            message: format!(
                                "duplicate byable option `{}` at line {line_no}",
                                opt.raw
                            ),
                            rc: 198,
                        });
                    }
                    let arg = opt.arg.as_deref().unwrap_or("");
                    byable = Some(crate::runtime::parse_byable_option(arg).ok_or_else(|| {
                        SessionError::ProgramError {
                            message: format!("invalid byable({arg}) at line {line_no}"),
                            rc: 198,
                        }
                    })?);
                }
                (name, true) if crate::runtime::is_properties_option(name) => {
                    if properties_seen {
                        return Err(SessionError::ProgramError {
                            message: format!(
                                "duplicate properties option `{}` at line {line_no}",
                                opt.raw
                            ),
                            rc: 198,
                        });
                    }
                    properties_seen = true;
                }
                _ => {
                    return Err(SessionError::ProgramError {
                        message: format!(
                            "unsupported program option `{}` at line {line_no}",
                            opt.raw
                        ),
                        rc: 198,
                    });
                }
            }
        }
    }

    // Program names are case-sensitive (black-box Stata 19.5: `program define fooB` is called
    // as `fooB`; `foob` is an unrecognized command).
    Ok(Some((name_token.to_string(), class, sortpreserve, byable)))
}

fn looks_like_program_define_start(trimmed: &str) -> bool {
    let mut parts = trimmed.split_whitespace();
    let Some(first) = parts.next() else {
        return false;
    };
    if !matches!(
        first,
        "pr" | "pro" | "prog" | "progr" | "progra" | "program"
    ) {
        return false;
    }
    let Some(second) = parts.next() else {
        return false;
    };
    !is_program_subcommand(second)
}

/// A word behind `program` that does not define a program of that name.
fn is_program_subcommand(word: &str) -> bool {
    matches!(word, "drop" | "di" | "dir" | "l" | "li" | "lis" | "list")
}

/// True if `seg` (already comment-stripped) begins with lowercase `end` followed by EOL or any
/// non-identifier, non-`.` character (matching Stata 19.5: `end`, `end;`, `end,`, `end foo`,
/// `end/*` close `program define`; `END` and `end.x` do not).
pub(crate) fn starts_with_end_word(seg: &str) -> bool {
    let s = seg.trim_start();
    s == "end"
        || s.strip_prefix("end")
            .and_then(|rest| rest.chars().next())
            .is_some_and(|c| !c.is_ascii_alphanumeric() && c != '_' && c != '.')
}

/// Cross-line statement state inside a `#delimit ;` `program define ... end` body, shared by
/// `.do` (`SourceCursor::collect_program`) and `.ado` (`parse_ado_programs`) scanners.
/// Carries string quote state across physical lines so wrapped `"..."` and `` `"..."' `` literals
/// keep `//`, `/*`, `///`, `#delimit`, and `end;` literal (black-box Stata 19.5).
#[derive(Default)]
pub(crate) struct SemiBodyState {
    pub(crate) stmt_buf: String,
    pub(crate) stmt_start_body_idx: Option<usize>,
    pub(crate) in_quote: bool,
    pub(crate) compound: usize,
}

impl SemiBodyState {
    pub(crate) fn reset(&mut self) {
        self.stmt_buf.clear();
        self.stmt_start_body_idx = None;
        self.in_quote = false;
        self.compound = 0;
    }
}

pub(crate) enum SemiLineResult<'a> {
    Continue {
        new_delimit_semicolon: Option<bool>,
        /// Byte offset in `raw_line` splitting a completed `;`-statement prefix from a newly
        /// opened trailing statement on the same line (e.g. `di "ok"; end` followed by `;` on the
        /// next line), or the end of a `;`-terminated `#delimit` directive before `pushback_tail`.
        split_at: Option<usize>,
        /// Trailing raw text after a `;`-terminated `#delimit` directive on the same line, to be
        /// re-scanned in the new delimiter mode (e.g. `#delimit cr; global B 7` or
        /// `#delimit ; global A 5 ;`).
        pushback_tail: Option<&'a str>,
    },
    Closed {
        raw_before_end: &'a str,
        raw_after_end_semi: &'a str,
        truncate_body_to: Option<usize>,
    },
}

/// Find the first unquoted, uncommented `;` in a raw line starting at block comment nesting
/// `initial_depth`.
pub(crate) fn find_first_raw_semicolon(raw_line: &str, initial_depth: usize) -> Option<usize> {
    find_nth_raw_semicolon(raw_line, initial_depth, false, 0, 0)
}

/// Find the `nth` (0-based) unquoted, uncommented `;` in a raw line starting at the given
/// comment / quote / compound-quote state (mirroring `strip_line_comments_with_quote_state`
/// in semicolon mode).
pub(crate) fn find_nth_raw_semicolon(
    raw_line: &str,
    initial_depth: usize,
    initial_in_quote: bool,
    initial_compound: usize,
    nth: usize,
) -> Option<usize> {
    let bytes = raw_line.as_bytes();
    let mut depth = initial_depth;
    let mut in_quote = initial_in_quote;
    let mut compound = initial_compound;
    let mut seen = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if depth > 0 {
            if bytes[i..].starts_with(b"/*") {
                depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"*/") {
                depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if !in_quote && bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i..].starts_with(b"\"'") {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote {
            if compound == 0 {
                if bytes[i..].starts_with(b"/*") {
                    depth = 1;
                    i += 2;
                    continue;
                }
                if bytes[i..].starts_with(b"//") && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
                    return None;
                }
            }
            if bytes[i] == b';' {
                if seen == nth {
                    return Some(i);
                }
                seen += 1;
                compound = 0;
            }
        }
        i += 1;
    }
    None
}

/// Scan one physical line inside a `#delimit ;` `program define` body. Carries open statements
/// across physical lines so continuation lines beginning with a variable named `end` (e.g.
/// `gen dur =\n end - start;`) do NOT close the program, while `end\n;`, `end; stmt;`,
/// `end; #delimit cr`, `stmt; /// note\nend;`, and `end /* multi\nline */ ;` all match Stata 19.5.
pub(crate) fn scan_semicolon_program_line<'a>(
    raw_line: &'a str,
    body_len: usize,
    comment_depth: &mut usize,
    state: &mut SemiBodyState,
) -> Result<SemiLineResult<'a>, SessionError> {
    if state.stmt_buf.trim().is_empty()
        && *comment_depth == 0
        && !state.in_quote
        && state.compound == 0
    {
        if let Some(semi_pos) = find_first_raw_semicolon(raw_line, 0) {
            let before = &raw_line[..=semi_pos];
            let after = &raw_line[semi_pos + 1..];
            let mut probe_depth = 0usize;
            let (probe_cleaned, _) = strip_line_comments_and_continuation(before, &mut probe_depth);
            if let Some(mode) =
                parse_delimit_directive_with_comments(probe_cleaned.trim(), &mut 0usize)?
            {
                *comment_depth = probe_depth;
                state.reset();
                let pushback_tail = (!after.trim().is_empty()).then_some(after);
                return Ok(SemiLineResult::Continue {
                    new_delimit_semicolon: Some(mode == DelimiterMode::Semicolon),
                    split_at: pushback_tail.map(|_| semi_pos + 1),
                    pushback_tail,
                });
            }
        }
        let mut probe_depth = 0usize;
        let (probe_cleaned, _) = strip_line_comments_and_continuation(raw_line, &mut probe_depth);
        if let Some(mode) =
            parse_delimit_directive_with_comments(probe_cleaned.trim(), &mut 0usize)?
        {
            *comment_depth = probe_depth;
            state.reset();
            return Ok(SemiLineResult::Continue {
                new_delimit_semicolon: Some(mode == DelimiterMode::Semicolon),
                split_at: None,
                pushback_tail: None,
            });
        }
    }

    let bytes = raw_line.as_bytes();
    let mut last_completed_semi_end = 0usize;
    let mut saw_any_completed_semi = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if *comment_depth > 0 {
            if bytes[i..].starts_with(b"/*") {
                *comment_depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"*/") {
                *comment_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if !state.in_quote && bytes[i..].starts_with(b"`\"") {
            state.compound += 1;
            state.stmt_buf.push_str("`\"");
            i += 2;
            continue;
        }
        if state.compound > 0 && bytes[i..].starts_with(b"\"'") {
            state.compound -= 1;
            state.stmt_buf.push_str("\"'");
            i += 2;
            continue;
        }
        if state.compound == 0 && bytes[i] == b'"' {
            state.in_quote = !state.in_quote;
            state.stmt_buf.push('"');
            i += 1;
            continue;
        }
        if !state.in_quote {
            if state.compound == 0 {
                if bytes[i..].starts_with(b"/*") {
                    *comment_depth = 1;
                    i += 2;
                    continue;
                }
                if bytes[i..].starts_with(b"//") && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
                    break;
                }
            }
            if bytes[i] == b';' {
                if starts_with_end_word(&state.stmt_buf) {
                    let raw_before = raw_line[..last_completed_semi_end].trim();
                    let raw_after = &raw_line[i + 1..];
                    let trunc = state.stmt_start_body_idx;
                    state.reset();
                    return Ok(SemiLineResult::Closed {
                        raw_before_end: raw_before,
                        raw_after_end_semi: raw_after,
                        truncate_body_to: trunc,
                    });
                }
                if let Some(mode) =
                    parse_delimit_directive_with_comments(state.stmt_buf.trim(), &mut 0usize)?
                {
                    let after = &raw_line[i + 1..];
                    state.reset();
                    let pushback_tail = (!after.trim().is_empty()).then_some(after);
                    return Ok(SemiLineResult::Continue {
                        new_delimit_semicolon: Some(mode == DelimiterMode::Semicolon),
                        split_at: pushback_tail.map(|_| i + 1),
                        pushback_tail,
                    });
                }
                state.reset();
                last_completed_semi_end = i + 1;
                saw_any_completed_semi = true;
                i += 1;
                continue;
            }
        }
        let ch = raw_line[i..].chars().next().expect("valid UTF-8");
        state.stmt_buf.push(ch);
        i += ch.len_utf8();
    }

    if (saw_any_completed_semi || state.stmt_start_body_idx.is_none())
        && *comment_depth == 0
        && !state.in_quote
        && state.compound == 0
        && !state.stmt_buf.trim().is_empty()
        && let Some(mode) =
            parse_delimit_directive_with_comments(state.stmt_buf.trim(), &mut 0usize)?
    {
        state.reset();
        return Ok(SemiLineResult::Continue {
            new_delimit_semicolon: Some(mode == DelimiterMode::Semicolon),
            split_at: None,
            pushback_tail: None,
        });
    }

    if !state.stmt_buf.trim().is_empty() {
        if !state.stmt_buf.ends_with(' ') {
            state.stmt_buf.push(' ');
        }
        if state.stmt_start_body_idx.is_none() {
            if saw_any_completed_semi {
                return Ok(SemiLineResult::Continue {
                    new_delimit_semicolon: None,
                    split_at: Some(last_completed_semi_end),
                    pushback_tail: None,
                });
            }
            state.stmt_start_body_idx = Some(body_len);
        }
    }

    Ok(SemiLineResult::Continue {
        new_delimit_semicolon: None,
        split_at: None,
        pushback_tail: None,
    })
}

pub(crate) fn is_valid_stata_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(first) if first.is_alphabetic() || first == '_')
        && chars.all(|c| !c.is_ascii() || c.is_ascii_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_source_items(name: &str, source: &str) -> Result<Vec<SourceItem>, SessionError> {
        let mut cursor = SourceCursor::new(name, source);
        std::iter::from_fn(|| cursor.next_item().transpose()).collect()
    }

    /// `capture` / `quietly` / `noisily` `mata[:]` openers collect the whole block (through its
    /// `end`) as one statement, like a bare `mata:` opener.
    #[test]
    fn prefixed_mata_block_is_one_statement() {
        let src =
            "capture mata:\nx = 1\nundefined()\nend\nqui mata\ny = 2\nend\ncapture mata: z = 3\n";
        let items = parse_source_items("t.do", src).unwrap();
        let texts: Vec<&str> = items
            .iter()
            .map(|item| match item {
                SourceItem::Statement { text, .. } => text.as_str(),
                SourceItem::DefineProgram(_) => "<program>",
            })
            .collect();
        assert_eq!(
            texts,
            vec![
                "capture mata:\nx = 1\nundefined()\nend",
                "qui mata\ny = 2\nend",
                "capture mata: z = 3",
            ]
        );
    }

    /// Black-box Stata 19.5: `/* ... */` block comments nest both on a single line and across lines.
    #[test]
    fn nested_block_comments_match_stata() {
        let src = "display \"1\"\n/* outer /* inner */ still outer */\ndisplay \"2\"\n/* outer\n/* inner */\nstill outer */\ndisplay \"/* literal */\"\n";
        let items = parse_source_items("t.do", src).unwrap();
        let texts: Vec<&str> = items
            .iter()
            .map(|item| match item {
                SourceItem::Statement { text, .. } => text.as_str(),
                SourceItem::DefineProgram(_) => "<program>",
            })
            .collect();
        assert_eq!(
            texts,
            vec![
                "display \"1\"",
                "display \"2\"",
                "display \"/* literal */\"",
            ]
        );
    }

    /// Black-box Stata 19.5: `.do` file reader strips ASCII control chars `0x00..=0x1F` (except
    /// `\t`/`\n`/`\r`) and raw `0xFF` bytes (escaped as `U+10FFFF`), while preserving UTF-8 `ÿ`
    /// (`U+00FF`).
    #[test]
    fn source_control_chars_strip_raw_0xff_only() {
        let raw = crate::byte_text::bytes_to_text(b"estimates clear\xff\x0c\n");
        let items = parse_source_items("t.do", &raw).unwrap();
        assert_eq!(
            items,
            vec![SourceItem::Statement {
                line_number: 1,
                text: "estimates clear".to_string(),
            }]
        );
        let utf8_y = "display \"ÿ\"\n";
        let items_y = parse_source_items("y.do", utf8_y).unwrap();
        assert_eq!(
            items_y,
            vec![SourceItem::Statement {
                line_number: 1,
                text: "display \"ÿ\"".to_string(),
            }]
        );
    }

    /// `#delimit ;` `mata:;` / `mata;` / `m:;` / prefixed / inline-tail /
    /// multi-line comment blocks collect verbatim through `end` while keeping `#delimit ;` active.
    #[test]
    fn delimit_semicolon_mata_blocks_and_multiline_comment_end() {
        let src = concat!(
            "#delimit ;\n",
            "local a = 1; mata:; x = \"a;b\"\n",
            "/*\n",
            "end\n",
            "*/\n",
            "y = 2\n",
            "end * done\n",
            "local b = 3;\n",
            "mata:; /*\n",
            "end\n",
            "*/\n",
            "z = 4\n",
            "end;\n",
            "mata:; end;\n",
            "local c = 5;\n",
            "#delimit cr\n",
            "mata:\n",
            "/*\n",
            "still comment\n",
            "*/ end\n",
            "display \"after\"\n",
        );
        let items = parse_source_items("m13.do", src).unwrap();
        let texts: Vec<&str> = items
            .iter()
            .map(|item| match item {
                SourceItem::Statement { text, .. } => text.as_str(),
                SourceItem::DefineProgram(_) => "<program>",
            })
            .collect();
        assert_eq!(
            texts,
            vec![
                "local a = 1",
                "mata:\n x = \"a;b\"\n/*\nend\n*/\ny = 2\nend * done",
                "local b = 3",
                "mata:\n /*\nend\n*/\nz = 4\nend;",
                "mata:\n end;",
                "local c = 5",
                "mata:\n/*\nstill comment\n*/ end",
                "display \"after\"",
            ]
        );
    }

    /// A `;` is found in the same place whether the text comes in one piece or in many.
    #[test]
    fn a_semicolon_is_found_in_a_text_that_grows() {
        fn in_one_piece(text: &str) -> Option<usize> {
            let bytes = text.as_bytes();
            let (mut quoted, mut depth, mut i) = (false, 0, 0);
            while i < bytes.len() {
                if !quoted && bytes[i..].starts_with(b"`\"") {
                    depth += 1;
                    i += 1;
                } else if depth > 0 && bytes[i..].starts_with(b"\"'") {
                    depth -= 1;
                    i += 1;
                } else if depth == 0 && bytes[i] == b'"' {
                    quoted = !quoted;
                } else if !quoted && bytes[i] == b';' {
                    return Some(i);
                }
                i += 1;
            }
            None
        }

        let pieces = [
            "`", "\"", "'", ";", "`\"", "\"'", " ", "a", "é", "/*", "\"a;b\"",
        ];
        let mut state = 1u64;
        let mut random = |below: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as usize % below
        };
        let mut found = 0;
        for _ in 0..20_000 {
            let mut buffer = StatementBuffer::default();
            for _ in 0..12 {
                buffer.push_str(pieces[random(pieces.len())]);
                if random(2) == 0 {
                    continue;
                }
                while let Some(at) = buffer.find_semicolon() {
                    assert_eq!(Some(at), in_one_piece(&buffer), "{}", &*buffer);
                    buffer.remove_through(at);
                    found += 1;
                }
                assert_eq!(None, in_one_piece(&buffer), "{}", &*buffer);
            }
        }
        assert!(found > 10_000, "{found}");
    }

    /// `;` inside comments and quotes that are open for several lines ends nothing.
    #[test]
    fn statements_of_many_lines_end_at_their_own_semicolon() {
        let src = concat!(
            "#delimit ;\n",
            "local a /* ; one\n",
            "; two */ 1 // ; three\n",
            "  + 2 /// ; four\n",
            "  + 3\n",
            ";\n",
            "local b \"x;\n",
            "y /* ; */\" `\"p \"q\"\n",
            "r\"' ; local c 1; local d\n",
            "2;\n",
            "* a star; local e 3;\n",
            "* \"a;b\n",
            "c\" d; local f 4;\n",
            "#delimit cr\n",
            "local g 5\n",
        );
        let texts: Vec<String> = parse_source_items("long.do", src)
            .unwrap()
            .into_iter()
            .map(|item| match item {
                SourceItem::Statement { text, .. } => text,
                SourceItem::DefineProgram(program) => program.name,
            })
            .collect();
        assert_eq!(
            texts,
            [
                "local a  1   + 2   + 3",
                "local b \"x; y /* ; */\" `\"p \"q\" r\"'",
                "local c 1",
                "local d 2",
                "local e 3",
                "local f 4",
                "local g 5",
            ]
        );
    }
}
