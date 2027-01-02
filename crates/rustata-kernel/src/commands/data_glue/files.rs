//! File commands of the data glue, every path confined by the session's `WorkspaceRootPolicy`
//! ([`StataSession::resolve_read_path`] / [`StataSession::resolve_write_path`]):
//!
//! - `postfile`/`post`/`postclose`/`postutil`: a handle accumulates typed observations and
//!   `postclose` commits a genuine release-118 `.dta`. A failing `post` (wrong number of
//!   expressions `r(198)`, string/numeric mismatch `r(109)`) closes the handle, so later
//!   `post`/`postclose` fail with `r(111)`;
//! - `insheet` (lowercased names labelled with the original header; the first row is read as
//!   names only when some column has text there over numeric data; the smallest integer type,
//!   `double` for integers beyond `long`, `float` otherwise; `r(18)` with data in memory,
//!   `r(102)`/`r(103)` for a varlist narrower/wider than the file);
//! - `outfile` (free format: each value in its display-format width, two blanks apart, strings
//!   and value labels quoted; `comma` format);
//! - `filefilter` (byte-pattern substitution with the `\n \r \t \BS \Q \LQ \RQ \U \W \M \$
//!   \###d \##h` escapes, `r(occurrences)`, `r(bytes_from)`, `r(bytes_to)`);
//! - `copy` (also from a web address), `saveold` (`.dta` releases 114/115/117/118 by `version()`), `dtaversion`, and
//!   `sysuse` (a `.dta` on the ado path, `r(fn)`).

use std::ops::Range;
use std::path::{Path, PathBuf};

use dta::stata::dta::release::Release;

use super::opt_is;
use crate::byte_text::truncate_label_bytes;
use crate::commands::io::{Offsets, push_delimited_number};
use crate::commands::{
    eval_row_mask, extract_if_in, is_reserved_stata_name, is_valid_stata_name_syntax,
    is_valid_stata_varname, parse_options, resolve_varlist, split_options, split_quoted_tokens,
    unquote_stata_string,
};
use crate::dataset::{
    ColumnData, FixedStrColumn, StataDataset, StataNum, StataStorageType, StataValue,
    StataVariable, StrLValue,
};
use crate::runtime::ado_loader::is_stata_installation_dir;
use crate::runtime::expr::{eval_expr, parse_expr};
use crate::runtime::expr_ext::{format_display, format_display_padded};
use crate::session::{CancelToken, SessionError, StataMissing, StataScalar, StataSession};

fn not_found(path: &Path) -> SessionError {
    SessionError::IoError {
        message: format!("file {} not found", path.display()),
        rc: 601,
    }
}

fn already_exists(path: &Path) -> SessionError {
    SessionError::IoError {
        message: format!("file {} already exists", path.display()),
        rc: 602,
    }
}

fn io_error(path: &Path, err: &std::io::Error) -> SessionError {
    SessionError::IoError {
        message: format!("{}: {err}", path.display()),
        rc: 603,
    }
}

use crate::commands::io::resolve_classic_default_ext;

fn value_text(value: &StataValue) -> Option<String> {
    match value {
        StataValue::Numeric(_) => None,
        StataValue::Str(s) | StataValue::StrL(StrLValue::Text(s)) => Some(s.clone()),
        StataValue::StrBytes(b) | StataValue::StrL(StrLValue::Binary(b)) => {
            Some(crate::byte_text::bytes_to_text(b).into_owned())
        }
    }
}

/// Split `using` off a command body: `(before, filename, after)`.
fn split_using(main: &str) -> Result<(String, String, String), SessionError> {
    let tokens = split_quoted_tokens(main)?;
    let Some(pos) = tokens.iter().position(|t| t.eq_ignore_ascii_case("using")) else {
        return Err(SessionError::syntax("using required"));
    };
    let Some(file) = tokens.get(pos + 1) else {
        return Err(SessionError::syntax("invalid file specification"));
    };
    Ok((
        tokens[..pos].join(" "),
        unquote_stata_string(file)?,
        tokens[pos + 2..].join(" "),
    ))
}

// =============================================================================================
// postfile / post / postclose / postutil
// =============================================================================================

/// An open `postfile` handle.
#[derive(Debug, Clone)]
pub(crate) struct PostHandle {
    path: PathBuf,
    names: Vec<String>,
    columns: Vec<ColumnData>,
    n_obs: usize,
    replace: bool,
}

impl PostHandle {
    /// The values of `exprs`, one for each variable and of its type.
    fn values<E>(
        &self,
        exprs: &[E],
        evaluate: impl Fn(&E) -> Result<StataValue, SessionError>,
    ) -> Result<Vec<StataValue>, SessionError> {
        if exprs.len() != self.names.len() {
            return Err(SessionError::syntax(format!(
                "post: {} expressions for {} variables",
                exprs.len(),
                self.names.len()
            )));
        }
        let mut values = Vec::with_capacity(exprs.len());
        for (expr, column) in exprs.iter().zip(&self.columns) {
            let value = evaluate(expr)?;
            let is_string = matches!(
                column.storage_type(),
                StataStorageType::Str(_) | StataStorageType::StrL
            );
            let is_text = !matches!(value, StataValue::Numeric(_));
            if is_string != is_text {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            values.push(value);
        }
        Ok(values)
    }

    fn add_row(&mut self, values: Vec<StataValue>) -> Result<(), SessionError> {
        let row = self.n_obs;
        for (column, value) in self.columns.iter_mut().zip(values) {
            column.extend_missing(1);
            column.set_value(row, value)?;
        }
        self.n_obs += 1;
        Ok(())
    }

    fn dataset(&self) -> Result<StataDataset, SessionError> {
        let mut ds = StataDataset::with_obs(self.n_obs);
        for (name, column) in self.names.iter().zip(&self.columns) {
            ds.add_variable(StataVariable::new(name.clone(), column.clone()))?;
        }
        Ok(ds)
    }

    fn commit(&self, session: &StataSession) -> Result<(), SessionError> {
        if session.fs_is_dir(&self.path) {
            return Err(SessionError::IoError {
                message: format!("file {} could not be opened", self.path.display()),
                rc: 603,
            });
        }
        session.fs_write_dta(&self.dataset()?, &self.path, self.replace)
    }
}

fn parse_storage_type(token: &str) -> Option<Result<StataStorageType, SessionError>> {
    let lower = token.to_ascii_lowercase();
    Some(Ok(match lower.as_str() {
        "byte" => StataStorageType::Byte,
        "int" => StataStorageType::Int,
        "long" => StataStorageType::Long,
        "float" => StataStorageType::Float,
        "double" => StataStorageType::Double,
        "strl" => {
            return Some(Err(SessionError::runtime(
                109,
                "strL variables not allowed in postfile",
            )));
        }
        other => {
            let width = other.strip_prefix("str")?.parse::<u16>().ok()?;
            if !(1..=2045).contains(&width) {
                return Some(Err(SessionError::syntax(format!("{token} invalid type"))));
            }
            StataStorageType::Str(width)
        }
    }))
}

/// The typed newvarlist of `postfile`: `[type] name ...` where a type may also
/// distribute over a parenthesised group, `type(name ...)` (a space before the
/// parenthesis is allowed, the group may be empty, and a name may follow the
/// closing parenthesis directly). Untyped names default to `float`; a type that
/// names nothing is r(198).
fn postfile_newvars(spec: &str) -> Result<Vec<(String, StataStorageType)>, SessionError> {
    let mut out = Vec::new();
    let mut pending: Option<(String, StataStorageType)> = None;
    let mut rest = spec.trim_start();
    while !rest.is_empty() {
        let end = rest
            .find(|c: char| c.is_whitespace() || c == '(' || c == ')')
            .unwrap_or(rest.len());
        if end == 0 {
            // A bare parenthesis outside a typed group.
            let token: String = rest.split_whitespace().next().unwrap_or(rest).to_string();
            return Err(SessionError::syntax(format!("{token} invalid name")));
        }
        let word = &rest[..end];
        let after = rest[end..].trim_start();
        if after.starts_with('(') {
            let Some(kind) = parse_storage_type(word) else {
                return Err(SessionError::syntax(format!("{word}( invalid name")));
            };
            let kind = kind?;
            if let Some((dangling, _)) = pending.take() {
                return Err(SessionError::syntax(format!("{dangling} invalid name")));
            }
            let Some(close) = after.find(')') else {
                return Err(SessionError::syntax("unmatched parenthesis"));
            };
            for name in after[1..close].split_whitespace() {
                out.push((postfile_name(name)?, kind));
            }
            rest = after[close + 1..].trim_start();
            continue;
        }
        rest = after;
        if let Some(kind) = parse_storage_type(word) {
            if let Some((dangling, _)) = pending.take() {
                return Err(SessionError::syntax(format!("{dangling} invalid name")));
            }
            pending = Some((word.to_string(), kind?));
            continue;
        }
        let kind = pending
            .take()
            .map(|(_, kind)| kind)
            .unwrap_or(StataStorageType::Float);
        out.push((postfile_name(word)?, kind));
    }
    if let Some((dangling, _)) = pending {
        return Err(SessionError::syntax(format!(
            "{dangling} found where name expected"
        )));
    }
    Ok(out)
}

fn postfile_name(word: &str) -> Result<String, SessionError> {
    if parse_storage_type(word).is_some() || !is_valid_stata_name_syntax(word) {
        return Err(SessionError::syntax(format!("{word} invalid name")));
    }
    Ok(word.to_string())
}

/// `postfile postname newvarlist using filename [, every(#) replace]`.
fn exec_postfile(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut replace = false;
    for opt in parse_options(opts_raw)? {
        match opt.name.as_str() {
            "replace" if opt.arg.is_none() => replace = true,
            n if opt_is(n, "every", 5) && opt.arg.is_some() => {}
            other => return Err(SessionError::option_not_allowed(other)),
        }
    }
    let (before, file, after) = split_using(main)?;
    if !after.trim().is_empty() {
        return Err(SessionError::syntax(format!("{} invalid", after.trim())));
    }
    let before = before.trim_start();
    let (handle, spec) = before
        .split_once(char::is_whitespace)
        .unwrap_or((before, ""));
    if handle.is_empty() {
        return Err(SessionError::syntax("postname required"));
    }
    if session.data_glue_state().posts.contains_key(handle) {
        return Err(SessionError::runtime(
            110,
            format!("postname {handle} already in use"),
        ));
    }
    let mut names: Vec<String> = Vec::new();
    let mut columns: Vec<ColumnData> = Vec::new();
    for (name, kind) in postfile_newvars(spec)? {
        if names.contains(&name) {
            return Err(SessionError::runtime(
                110,
                format!("{name} already defined"),
            ));
        }
        names.push(name);
        columns.push(ColumnData::empty_of_type(kind, 0));
    }
    if names.is_empty() {
        return Err(SessionError::syntax("varlist required"));
    }
    let (disk_path, _) = resolve_classic_default_ext(&file, ".dta");
    let path = session.resolve_write_path(disk_path)?;
    if session.fs_is_dir(&path) {
        return Err(SessionError::IoError {
            message: format!("file {} could not be opened", path.display()),
            rc: 603,
        });
    }
    if !replace && session.fs_exists(&path) {
        return Err(already_exists(&path));
    }
    session.data_glue_state_mut().posts.insert(
        handle.to_string(),
        PostHandle {
            path,
            names,
            columns,
            n_obs: 0,
            replace,
        },
    );
    Ok(())
}

/// The parenthesised expressions of `post postname (exp) (exp) ...`.
pub(crate) fn post_expressions(text: &str) -> Result<Vec<String>, SessionError> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] != b'(' {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(text[start..i].to_string());
            continue;
        }
        let start = i + 1;
        let mut depth = 0usize;
        let mut in_quote = false;
        let mut compound = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'`' && bytes.get(i + 1) == Some(&b'"') {
                compound += 1;
                i += 2;
                continue;
            }
            if compound > 0 && b == b'"' && bytes.get(i + 1) == Some(&b'\'') {
                compound -= 1;
                i += 2;
                continue;
            }
            if compound == 0 && b == b'"' {
                in_quote = !in_quote;
            } else if compound == 0 && !in_quote {
                if b == b'(' {
                    depth += 1;
                } else if b == b')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
            i += 1;
        }
        if i >= bytes.len() {
            return Err(SessionError::syntax("unmatched parenthesis"));
        }
        out.push(text[start..i].to_string());
        i += 1;
    }
    Ok(out)
}

/// `post postname (exp) (exp) ...`.
pub(crate) fn exec_post(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let rest = rest.trim();
    let (handle, exprs) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    let exprs = post_expressions(exprs);
    let exprs = exprs.as_deref().map_err(Clone::clone);
    post_row(session, handle, exprs, |session, source| {
        eval_expr(&parse_expr(source)?, session, None)
    })
}

/// Add the values of `exprs` to the file behind `handle`; any failure closes it.
pub(crate) fn post_row<E>(
    session: &mut StataSession,
    handle: &str,
    exprs: Result<&[E], SessionError>,
    evaluate: impl Fn(&StataSession, &E) -> Result<StataValue, SessionError>,
) -> Result<(), SessionError> {
    let not_found = || SessionError::runtime(111, format!("postfile {handle} not found"));
    let post = session.data_glue_state().posts.get(handle);
    let post = post.ok_or_else(not_found)?;
    let values = exprs.and_then(|exprs| post.values(exprs, |expr| evaluate(session, expr)));
    let posts = &mut session.data_glue_state_mut().posts;
    let result = values.and_then(|values| {
        let post = posts.get_mut(handle).ok_or_else(not_found)?;
        post.add_row(values)
    });
    if result.is_err()
        && let Some(post) = posts.remove(handle)
    {
        let _ = post.commit(session);
    }
    result
}

/// `postclose postname`: commit the handle's `.dta`.
fn exec_postclose(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let handle = rest.trim();
    let Some(post) = session.data_glue_state_mut().posts.remove(handle) else {
        return Err(SessionError::runtime(
            111,
            format!("postfile {handle} not found"),
        ));
    };
    post.commit(session)
}

/// `postutil dir` lists the open handles; `postutil clear` closes them all.
fn exec_postutil(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let sub = rest.trim().to_ascii_lowercase();
    match sub.as_str() {
        "dir" | "" => {
            let lines: Vec<String> = session
                .data_glue_state()
                .posts
                .iter()
                .map(|(name, post)| format!("  {name} on {}", post.path.display()))
                .collect();
            if lines.is_empty() {
                session.write_output_line("  (no postfiles open)");
            }
            for line in lines {
                session.write_output_line(&line);
            }
            Ok(())
        }
        "clear" => {
            let posts = std::mem::take(&mut session.data_glue_state_mut().posts);
            for post in posts.values() {
                let _ = post.commit(session);
            }
            Ok(())
        }
        other => Err(SessionError::syntax(format!("{other} invalid subcommand"))),
    }
}

// =============================================================================================
// insheet
// =============================================================================================

/// One `insheet` field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct InsheetField<'a> {
    /// The field's text: an unquoted field without its surrounding ASCII spaces (Stata 19.5
    /// reads `1, b` as `b`; only `0x20` is trimmed, so a tab in a comma file, NBSP `U+00A0`,
    /// `U+2003` and other Unicode white space stay: `Paris` and `Paris\u{a0}` are distinct
    /// keys), a quoted field's content verbatim (`" b"` stays ` b`, `""` unescaped).
    text: &'a [u8],
    /// Bytes the field occupies in a string column: an unquoted field's UNtrimmed length (a
    /// `b  ` cell makes the column `str3` though it stores `b`), a quoted field's content length.
    width: usize,
}

/// The fields of an `insheet` file: their bytes one after the other in one buffer, without
/// delimiters, line ends and quotes. Nothing is allocated per field.
struct InsheetTable {
    text: Vec<u8>,
    /// Where field `i` ends in `text`.
    field_ends: Offsets,
    /// Whether field `i` began with a quote.
    quoted: Vec<bool>,
    /// The number of fields up to and including row `i`.
    row_ends: Offsets,
    /// The fields of the longest row.
    n_cols: usize,
}

impl InsheetTable {
    /// Splits `text` into rows of fields following Stata 19.5's legacy `insheet` quote machine:
    /// blank lines are skipped; `\n`, `\r` and `\r\n` end a row outside quotes; an opening `"`
    /// anywhere outside quotes discards any bytes already accumulated in that field (such as a
    /// leading UTF-8 BOM, spaces, or prefix text) and enters quoted mode, where `\n`/`\r`/`\r\n`
    /// become an ASCII space and the next `"` closes quoted mode back into the field (so trailing
    /// characters after the closing quote append, and a subsequent `"` resets again).
    ///
    /// The fields are written to the front of the same buffer. No field needs more bytes than it
    /// was read from, so writing cannot overtake reading.
    fn parse(text: Vec<u8>, delimiter: u8, cancel: &CancelToken) -> Result<Self, SessionError> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum State {
            StartRow,
            InField,
            InQuoted,
        }
        let mut table = Self {
            text,
            field_ends: Offsets::default(),
            quoted: Vec::new(),
            row_ends: Offsets::default(),
            n_cols: 0,
        };
        let mut state = State::StartRow;
        // The field being read is `start..at`, the next byte to read is at `i`.
        let (mut start, mut at, mut i) = (0, 0, 0);
        let mut quoted = false;
        while i < table.text.len() {
            let b = table.text[i];
            i += 1;
            let newline = b == b'\n' || b == b'\r';
            if state == State::StartRow {
                if newline {
                    continue;
                }
                state = State::InField;
            }
            let mut kept = b;
            if state == State::InQuoted {
                if b == b'"' {
                    state = State::InField;
                    continue;
                }
                if newline {
                    while matches!(table.text.get(i), Some(b'\r' | b'\n')) {
                        i += 1;
                    }
                    kept = b' ';
                }
            } else if b == b'"' {
                at = start;
                quoted = true;
                state = State::InQuoted;
                continue;
            } else if b == delimiter || newline {
                table.field_ends.push(at);
                table.quoted.push(std::mem::take(&mut quoted));
                start = at;
                if b != delimiter {
                    table.end_row();
                    if table.n_rows().is_multiple_of(CANCEL_STRIDE) {
                        cancel.check()?;
                    }
                    state = State::StartRow;
                }
                continue;
            }
            table.text[at] = kept;
            at += 1;
        }
        if state != State::StartRow {
            table.field_ends.push(at);
            table.quoted.push(quoted);
            table.end_row();
        }
        Ok(table)
    }

    fn end_row(&mut self) {
        self.row_ends.push(self.field_ends.len());
        let fields = self.row_ends.span(self.n_rows() - 1);
        self.n_cols = self.n_cols.max(fields.len());
    }

    fn n_rows(&self) -> usize {
        self.row_ends.len()
    }

    /// Field `col` of a row, empty if the row is shorter.
    #[inline]
    fn field(&self, row: usize, col: usize) -> InsheetField<'_> {
        let fields = self.row_ends.span(row);
        let field = fields.start + col;
        if field >= fields.end {
            return InsheetField::default();
        }
        let all = &self.text[self.field_ends.span(field)];
        let mut text = all;
        if !self.quoted[field] {
            while let [b' ', rest @ ..] | [rest @ .., b' '] = text {
                text = rest;
            }
        }
        InsheetField {
            text,
            width: all.len(),
        }
    }

    /// The columns of the rows `rows`: numeric when every cell is a number or missing
    /// ([`insheet_number`]; `.a`-`.z` keep their tags), stored in the widest type any finite value
    /// needs ([`insheet_value_type`]; `byte` when all are missing), else `None`.
    ///
    /// The rows are read in blocks, all columns of a block after each other: one column at a time
    /// would fetch the whole text from main memory again for every column.
    fn numeric_columns(
        &self,
        rows: Range<usize>,
        double: bool,
        cancel: &CancelToken,
    ) -> Result<Vec<Option<ColumnData>>, SessionError> {
        let new_column = |kind| ColumnData::with_capacity_for_concat(kind, rows.len(), 0);
        let mut columns: Vec<Option<ColumnData>> = (0..self.n_cols)
            .map(|_| Some(new_column(StataStorageType::Byte)))
            .collect();
        for block in self.blocks(rows.clone()) {
            cancel.check()?;
            for (col, slot) in columns.iter_mut().enumerate() {
                let Some(column) = slot else { continue };
                for row in block.clone() {
                    let Some(number) = insheet_number(self.field(row, col).text) else {
                        *slot = None;
                        break;
                    };
                    let kind = match number {
                        StataNum::Finite(v) => insheet_value_type(v, double),
                        StataNum::Missing(_) => StataStorageType::Byte,
                    };
                    if numeric_rank(kind) > numeric_rank(column.storage_type()) {
                        // A narrower type may have rounded the cells so far (`-0` as well), so they
                        // are read again.
                        *column = new_column(kind);
                        for row in rows.start..row {
                            if let Some(number) = insheet_number(self.field(row, col).text) {
                                push_delimited_number(column, number);
                            }
                        }
                    }
                    push_delimited_number(column, number);
                }
            }
        }
        Ok(columns)
    }

    /// The columns of the rows `rows` that are not in `columns` yet, as strings. A string column is
    /// as wide as its widest text or number cell ([`InsheetField::width`]); a missing cell does not
    /// widen it, so its `.a` is cut to the width (`b` / `.a` reads as `str1` `"b"` / `"."`).
    fn add_string_columns(
        &self,
        rows: Range<usize>,
        columns: &mut [Option<ColumnData>],
        cancel: &CancelToken,
    ) -> Result<(), SessionError> {
        let mut texts: Vec<(usize, usize)> = (0..columns.len())
            .filter(|&col| columns[col].is_none())
            .map(|col| (col, 0))
            .collect();
        if texts.is_empty() {
            return Ok(());
        }
        for block in self.blocks(rows.clone()) {
            cancel.check()?;
            for (col, width) in &mut texts {
                for row in block.clone() {
                    let field = self.field(row, *col);
                    if field.width > *width && !is_missing(field.text) {
                        *width = field.width;
                    }
                }
            }
        }
        let mut strings: Vec<FixedStrColumn> = texts
            .iter()
            .map(|(_, width)| {
                FixedStrColumn::with_capacity(*width.clamp(&1, &2045) as u16, rows.len())
            })
            .collect();
        for block in self.blocks(rows) {
            cancel.check()?;
            for ((col, _), strings) in texts.iter().zip(&mut strings) {
                for row in block.clone() {
                    strings.push_bytes(self.field(row, *col).text);
                }
            }
        }
        for ((col, _), strings) in texts.iter().zip(strings) {
            columns[*col] = Some(ColumnData::Str(strings));
        }
        Ok(())
    }

    /// Parts of `rows` whose fields stay in the cache.
    fn blocks(&self, rows: Range<usize>) -> impl Iterator<Item = Range<usize>> + use<> {
        let len = (32 * 1024 / self.n_cols.max(1)).max(1);
        rows.clone()
            .step_by(len)
            .map(move |start| start..rows.end.min(start + len))
    }
}

/// `insheet` looks at the cancel token once per this many rows.
const CANCEL_STRIDE: usize = 4096;

/// Whether the NUL-terminated bytes contain any valid multibyte UTF-8 sequence (excluding invalid
/// non-UTF-8 bytes such as Latin-1 `0xE9`). Stata 19.5's `insheet` preserves header casing when a
/// header contains any valid non-ASCII UTF-8 character (including a UTF-8 BOM `\u{feff}` or
/// accented letter) even without `, case`.
fn has_valid_non_ascii_utf8(text: &[u8]) -> bool {
    let before_nul = text.split(|&b| b == 0).next().unwrap_or(&[]);
    (before_nul.utf8_chunks()).any(|chunk| chunk.valid().bytes().any(|b| !b.is_ascii()))
}

/// Whether `insheet` reads the text as a missing value.
fn is_missing(text: &[u8]) -> bool {
    // The other numbers have a digit.
    text.len() <= 2 && matches!(insheet_number(text), Some(StataNum::Missing(_)))
}

/// A field as a number (`None` for text), as Stata 19.5's `insheet` reads it from the field's
/// text ([`InsheetField::text`], so an unquoted field has already lost its surrounding blanks):
/// an empty field is `.` (a quoted `"  "` is text); `.` and the extended missing values
/// `.a`-`.z` keep their exact tags (lowercase only, and only as the whole text: `.A`, `.aa`,
/// `-.a`, `._` and a quoted `" .a"` are text, while an unquoted ` .b ` is `.b`); other numbers
/// may start with ASCII spaces (a quoted `" 7"` is 7; `"7 "`, a tab- or NBSP-led `"\t7"` are
/// text) and use Fortran `d`/`D` exponents (`1d2` is 100).
fn insheet_number(text: &[u8]) -> Option<StataNum> {
    let text = std::str::from_utf8(text).ok()?;
    if text.is_empty() {
        return Some(StataNum::Missing(StataMissing::Dot));
    }
    if let Some(tag) = StataMissing::parse_tag(text) {
        return Some(StataNum::Missing(tag));
    }
    let t = text.trim_start_matches(' ');
    if !t
        .bytes()
        .all(|b| b.is_ascii_digit() || b"+-.eEdD".contains(&b))
    {
        return None;
    }
    let number = if t.contains(['d', 'D']) {
        t.replace(['d', 'D'], "e").parse::<f64>()
    } else {
        t.parse::<f64>()
    };
    (number.ok())
        .filter(|v| v.is_finite())
        .map(StataNum::Finite)
}

/// The narrowest storage type `insheet` gives one finite value: the smallest integer type for
/// an integer in `long` range, `double` for an integer beyond it (so `12345678901` keeps every
/// digit), and `float` (`double` with the option) for a fractional value.
fn insheet_value_type(v: f64, double: bool) -> StataStorageType {
    if v.fract() != 0.0 {
        if double {
            StataStorageType::Double
        } else {
            StataStorageType::Float
        }
    } else if (-127.0..=100.0).contains(&v) {
        StataStorageType::Byte
    } else if (-32_767.0..=32_740.0).contains(&v) {
        StataStorageType::Int
    } else if (-2_147_483_647.0..=2_147_483_620.0).contains(&v) {
        StataStorageType::Long
    } else {
        StataStorageType::Double
    }
}

/// Rank of a numeric storage type in the `byte < int < long < float < double` widening order.
fn numeric_rank(kind: StataStorageType) -> u8 {
    match kind {
        StataStorageType::Byte => 0,
        StataStorageType::Int => 1,
        StataStorageType::Long => 2,
        StataStorageType::Float => 3,
        _ => 4,
    }
}

/// Whether the first row holds variable names (without `names` / `nonames`): some column has a
/// first-row field that is text (a blank field counts as text there, while `.` and `.a`-`.z` do not)
/// over data cells that are all numbers or missing, which are the columns in `data`. A one-row file
/// therefore reads as names unless every field is a number or missing value, and an all-text file
/// (`Boston,MA` / `Newark,NJ`) reads as data.
fn insheet_has_header(table: &InsheetTable, data: &[Option<ColumnData>]) -> bool {
    (data.iter().enumerate())
        .any(|(col, data)| data.is_some() && is_header_text(table.field(0, col).text))
}

fn is_header_text(text: &[u8]) -> bool {
    text.is_empty() || insheet_number(text).is_none()
}

/// The variable name `insheet` derives from a header field: characters other than Unicode
/// letters, ASCII digits, and `_` dropped, leading ASCII digits stripped (`12ab3` -> `ab3`),
/// lowercased unless `, case` is set or the raw header bytes contain valid non-ASCII UTF-8
/// (such as a UTF-8 BOM `\u{feff}` or accented letter — never raw invalid Latin-1 bytes), at
/// most 32 Unicode characters. `None` when nothing usable is left.
fn insheet_name(header: &[u8], keep_case: bool, has_valid_non_ascii_utf8: bool) -> Option<String> {
    let cleaned: String = String::from_utf8_lossy(header)
        .trim()
        .chars()
        .filter(|c| c.is_alphabetic() || c.is_ascii_digit() || *c == '_')
        .skip_while(char::is_ascii_digit)
        .collect();
    let name = if keep_case || has_valid_non_ascii_utf8 {
        cleaned
    } else {
        cleaned.to_ascii_lowercase()
    };
    let name: String = name.chars().take(32).collect();
    is_valid_stata_name_syntax(&name).then_some(name)
}

/// `insheet [varlist] using filename [, tab comma delimiter("c") clear case names nonames
/// double]`.
///
/// Like Stata 19.5, `clear` empties memory before anything else is checked, so a later failure
/// (bad option, `if`/`in` qualifiers `r(101)`, no `using` `r(100)`, missing file, a varlist of
/// the wrong width) leaves no data behind. An explicit varlist must name exactly one variable
/// per column: too few is `r(102)`, too many `r(103)`, a repeated name `r(110)`; a reserved
/// header name (`if`, `byte`, `_n`, ...) is `r(198)`.
fn exec_insheet(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let options = parse_options(opts_raw)?;
    let clear = options
        .iter()
        .any(|opt| opt.raw_name == "clear" && opt.arg.is_none());
    if clear {
        session.set_dataset(StataDataset::new());
    }
    let mut keep_case = false;
    let mut names_opt: Option<bool> = None;
    let mut double = false;
    let mut delimiter: Option<u8> = None;
    for opt in options {
        match (opt.raw_name.as_str(), opt.arg.as_deref()) {
            ("clear", None) => {}
            (n, None) if opt_is(n, "comma", 1) && delimiter != Some(b'\t') => {
                delimiter = Some(b',');
            }
            (n, None) if opt_is(n, "case", 2) => keep_case = true,
            (n, None) if opt_is(n, "names", 1) => names_opt = Some(true),
            (n, None) if opt_is(n, "nonames", 3) => names_opt = Some(false),
            (n, None) if opt_is(n, "double", 1) => double = true,
            (n, None) if opt_is(n, "tab", 1) && delimiter != Some(b',') => {
                delimiter = Some(b'\t');
            }
            (n, Some(arg)) if opt_is(n, "delimiter", 5) => {
                let text = unquote_stata_string(arg)?;
                let [byte] = text.as_bytes() else {
                    return Err(SessionError::syntax("delimiter() requires one character"));
                };
                delimiter = Some(*byte);
            }
            (other, _) => return Err(SessionError::option_not_allowed(other)),
        }
    }
    // `if` / `in` anywhere (even as a would-be variable name) is a qualifier insheet rejects.
    let tokens = split_quoted_tokens(main)?;
    if let Some(keyword) = tokens.iter().find(|t| matches!(t.as_str(), "if" | "in")) {
        return Err(SessionError::runtime(101, format!("{keyword} not allowed")));
    }
    if !tokens.iter().any(|t| t.eq_ignore_ascii_case("using")) {
        return Err(SessionError::runtime(100, "using required"));
    }
    let (varlist, file, after) = split_using(main)?;
    if !after.trim().is_empty() {
        return Err(SessionError::syntax(format!("{} invalid", after.trim())));
    }
    let ds = session.dataset();
    if !clear && (ds.n_vars() > 0 || ds.n_obs() > 0) {
        return Err(SessionError::runtime(
            18,
            "you must start with an empty dataset",
        ));
    }
    let explicit: Vec<String> = varlist.split_whitespace().map(str::to_string).collect();
    for (i, name) in explicit.iter().enumerate() {
        if !is_valid_stata_varname(name) {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
        if explicit[..i].contains(name) {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    let (disk_path, _) = resolve_classic_default_ext(&file, ".raw");
    let path = session.resolve_read_path(disk_path)?;
    if !session.fs_exists(&path) {
        return Err(not_found(&path));
    }
    let bytes = session
        .fs_read_bytes(&path)
        .map_err(|err| io_error(&path, &err))?;
    // Black-box Stata 19.5: unlike `import delimited`, legacy `insheet` does not strip a leading
    // UTF-8 BOM (`0xEF 0xBB 0xBF`): `insheet_name` drops the non-ASCII BOM when deriving the
    // variable name while preserving the raw header (including `\u{feff}`) in the variable label,
    // and keeps the BOM bytes verbatim in data cells under `nonames` or headerless imports.
    let delimiter = delimiter.unwrap_or_else(|| {
        let first = bytes.split(|&b| b == b'\n').next().unwrap_or(&[]);
        if first.contains(&b'\t') { b'\t' } else { b',' }
    });
    let cancel = session.cancel_token().clone();
    let table = InsheetTable::parse(bytes, delimiter, &cancel)?;
    let n_cols = table.n_cols;
    if !explicit.is_empty() {
        match explicit.len().cmp(&n_cols) {
            std::cmp::Ordering::Less => {
                return Err(SessionError::runtime(102, "too few variables specified"));
            }
            std::cmp::Ordering::Greater => {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            std::cmp::Ordering::Equal => {}
        }
    }
    let n_rows = table.n_rows();
    // Without text in the first row, no field there can be a name.
    let may_have_header = n_rows > 0
        && names_opt
            .unwrap_or_else(|| (0..n_cols).any(|col| is_header_text(table.field(0, col).text)));
    let mut data_rows = usize::from(may_have_header)..n_rows;
    let mut columns = table.numeric_columns(data_rows.clone(), double, &cancel)?;
    if may_have_header && names_opt.is_none() && !insheet_has_header(&table, &columns) {
        data_rows = 0..n_rows;
        columns = table.numeric_columns(data_rows.clone(), double, &cancel)?;
    }
    table.add_string_columns(data_rows.clone(), &mut columns, &cancel)?;
    let has_header = data_rows.start == 1;
    let mut out = StataDataset::with_obs(data_rows.len());
    let mut used: Vec<String> = Vec::new();
    for (col, column) in columns.into_iter().flatten().enumerate() {
        // The fields that the first row has.
        let header = (has_header && col < table.row_ends.get(0)).then(|| {
            // Black-box Stata 19.5: a header ends at its first NUL byte (`\0aa\0` names `v1`).
            let text = table.field(0, col).text;
            text.split(|&b| b == 0).next().unwrap_or(text)
        });
        let mut name = if let Some(name) = explicit.get(col) {
            name.clone()
        } else {
            let derived =
                header.and_then(|h| insheet_name(h, keep_case, has_valid_non_ascii_utf8(h)));
            if let Some(name) = derived.as_deref()
                && is_reserved_stata_name(name)
            {
                return Err(SessionError::syntax(format!("{name} invalid name")));
            }
            derived.unwrap_or_else(|| format!("v{}", col + 1))
        };
        if used.iter().any(|u| u == &name) {
            name = format!("v{}", col + 1);
        }
        used.push(name.clone());
        let mut var = StataVariable::new(name.clone(), column);
        if explicit.is_empty()
            && let Some(h) = header
            && h != name.as_bytes()
        {
            // A quoted header keeps its blanks in the label (`" .a"` labels `a` as ` .a`).
            var.set_label_bytes(Some(truncate_label_bytes(h, 80)));
        }
        out.add_variable(var)?;
    }
    if out.n_vars() > 0 {
        out.mark_dirty();
    } else {
        out.mark_clean();
    }
    session.set_dataset(out);
    Ok(())
}

// =============================================================================================
// outfile
// =============================================================================================

/// The display width of a format (`%9.0g` -> 9, `%-12s` -> 12).
fn format_width(fmt: &str) -> usize {
    let digits: String = fmt
        .trim_start_matches('%')
        .trim_start_matches(['-', '~'])
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().unwrap_or(9)
}

/// Resolve `outfile`'s varlist while preserving repeated variables in exact user order
/// (`outfile s1 s2 s1 using ...` emits `s1`, `s2`, `s1` on every row, matching Stata).
fn resolve_outfile_varlist(
    dataset: &crate::dataset::StataDataset,
    raw: &str,
) -> Result<Vec<String>, SessionError> {
    let cleaned = raw.replace(['(', ')'], " ");
    let raw_toks: Vec<&str> = cleaned.split_whitespace().collect();
    if raw_toks.is_empty() {
        return Ok(dataset.variables().iter().map(|v| v.name.clone()).collect());
    }
    // Re-join spaced range syntax (`v1 - v2`, `v1- v2`, `v1 -v2`) identically to `resolve_varlist`.
    let mut items: Vec<String> = Vec::with_capacity(raw_toks.len());
    let mut i = 0usize;
    while i < raw_toks.len() {
        let tok = raw_toks[i];
        if tok == "-" && !items.is_empty() && i + 1 < raw_toks.len() {
            let prev = items.last_mut().expect("non-empty items");
            prev.push('-');
            prev.push_str(raw_toks[i + 1]);
            i += 2;
        } else if tok.ends_with('-') && tok.len() > 1 && i + 1 < raw_toks.len() {
            items.push(format!("{tok}{}", raw_toks[i + 1]));
            i += 2;
        } else if tok.starts_with('-') && tok.len() > 1 && !items.is_empty() {
            let prev = items.last_mut().expect("non-empty items");
            prev.push_str(tok);
            i += 1;
        } else {
            items.push(tok.to_string());
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.extend(resolve_varlist(dataset, &item, false)?);
    }
    Ok(out)
}

/// `outfile [varlist] using filename [if] [in] [, comma noquote nolabel replace runtogether wide]`.
fn exec_outfile(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (varlist, file, after) = split_using(main)?;
    let (leftover, if_expr, in_range) = extract_if_in(&after)?;
    if !leftover.trim().is_empty() {
        return Err(SessionError::syntax(format!("{} invalid", leftover.trim())));
    }
    // Black-box StataNow/SE 19.5 precedence: varlist (`r(111)`) -> empty `using ""` (`r(198)`)
    // -> `if`/`in` (`r(111)`) -> options (`r(198)`).
    let names = resolve_outfile_varlist(session.dataset(), &varlist)?;
    if file.trim().is_empty() {
        return Err(SessionError::syntax("invalid file specification"));
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let (mut comma, mut quote, mut labels, mut replace, mut wide, mut runtogether) =
        (false, true, true, false, false, false);
    let mut unimpl_opt: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        match opt.name.as_str() {
            n if opt_is(n, "comma", 1) => comma = true,
            n if opt_is(n, "noquote", 3) => quote = false,
            n if opt_is(n, "nolabel", 3) => labels = false,
            "replace" => {
                if opt.raw_name != "replace" || opt.arg.is_some() {
                    return Err(SessionError::option_not_allowed(&opt.raw_name));
                }
                if replace {
                    return Err(SessionError::syntax("option replace repeated"));
                }
                replace = true;
            }
            // Rustata never wraps long lines, which is `wide`'s layout.
            n if opt_is(n, "wide", 1) => wide = true,
            "runtogether" => {
                if opt.raw_name != "runtogether" || opt.arg.is_some() {
                    return Err(SessionError::option_not_allowed(&opt.raw_name));
                }
                if runtogether {
                    return Err(SessionError::syntax("option runtogether repeated"));
                }
                runtogether = true;
            }
            n if opt_is(n, "dictionary", 4) || n == "missing" => {
                if unimpl_opt.is_none() {
                    unimpl_opt = Some(n.to_string());
                }
            }
            other => return Err(SessionError::option_not_allowed(other)),
        }
    }
    if runtogether {
        if comma || !quote || !labels || wide || unimpl_opt.is_some() {
            return Err(SessionError::syntax(
                "option runtogether may not be combined with other options except replace",
            ));
        }
    } else if let Some(n) = unimpl_opt {
        return Err(SessionError::not_implemented(format!("outfile, {n}")));
    }
    if runtogether {
        let ds = session.dataset();
        for name in &names {
            if let Some(var) = ds.variable(name)
                && !matches!(var.data(), ColumnData::Str(_) | ColumnData::StrL(_))
            {
                return Err(SessionError::runtime(109, "type mismatch"));
            }
        }
    }
    let (disk_path, _) = resolve_classic_default_ext(&file, ".raw");
    let path = session.resolve_write_path(disk_path)?;
    if session.fs_is_dir(&path) {
        return Err(SessionError::IoError {
            message: format!("file {} could not be opened", path.display()),
            rc: 603,
        });
    }
    if !replace && session.fs_exists(&path) {
        return Err(already_exists(&path));
    }
    let ds = session.dataset();
    let vars: Vec<&StataVariable> = names.iter().filter_map(|n| ds.variable(n)).collect();
    if runtogether {
        let mut raw_out: Vec<u8> = Vec::new();
        for row in (0..ds.n_obs()).filter(|&r| mask[r]) {
            for var in &vars {
                match var.data() {
                    ColumnData::Str(col) => {
                        if let Some(bytes) = col.get_bytes(row) {
                            raw_out.extend_from_slice(bytes);
                        }
                    }
                    ColumnData::StrL(col) => {
                        if let Some(val) = col.get(row) {
                            raw_out.extend_from_slice(val.as_bytes());
                        }
                    }
                    _ => return Err(SessionError::runtime(109, "type mismatch")),
                }
            }
            raw_out.push(b'\n');
        }
        return session
            .fs_write_bytes(&path, &raw_out, replace, false)
            .map_err(|err| match err.kind() {
                std::io::ErrorKind::AlreadyExists => already_exists(&path),
                _ => io_error(&path, &err),
            });
    }
    let mut text = String::new();
    for row in (0..ds.n_obs()).filter(|&r| mask[r]) {
        let mut fields: Vec<String> = Vec::with_capacity(vars.len());
        for var in &vars {
            let value = var.data().get(row).ok_or_else(|| {
                SessionError::runtime(198, format!("observation {row} out of range"))
            })?;
            let default_fmt = var.storage_type().default_format();
            let effective_fmt = if var.display_format.trim().is_empty() {
                default_fmt.as_str()
            } else {
                var.display_format.as_str()
            };
            let width = format_width(effective_fmt);
            let field = match value {
                StataValue::Numeric(n) => {
                    let label = match (labels, n, var.value_label_name.as_ref()) {
                        (true, StataNum::Finite(v), Some(set)) if v.fract() == 0.0 => ds
                            .value_label_entry_bytes(set, v as i32)
                            .map(|b| crate::byte_text::bytes_to_text(b).into_owned()),
                        _ => None,
                    };
                    if let Some(label) = label {
                        let q = if quote { format!("\"{label}\"") } else { label };
                        if comma {
                            q
                        } else {
                            let pad = (width + 2)
                                .saturating_sub(crate::byte_text::text_to_bytes(&q).len());
                            format!("{q}{}", " ".repeat(pad))
                        }
                    } else if comma {
                        match n {
                            StataNum::Missing(_) => String::new(),
                            StataNum::Finite(_) => format_display(n, effective_fmt)
                                .or_else(|| format_display(n, &default_fmt))
                                .unwrap_or_default()
                                .trim()
                                .to_string(),
                        }
                    } else {
                        format_display_padded(n, effective_fmt)
                            .or_else(|| format_display_padded(n, &default_fmt))
                            .unwrap_or_default()
                    }
                }
                other => {
                    let s = value_text(&other).unwrap_or_default();
                    let q = if quote { format!("\"{s}\"") } else { s };
                    if comma {
                        q
                    } else {
                        let pad =
                            (width + 2).saturating_sub(crate::byte_text::text_to_bytes(&q).len());
                        format!("{q}{}", " ".repeat(pad))
                    }
                }
            };
            fields.push(field);
        }
        let line = fields.join(if comma { "," } else { "  " });
        text.push_str(line.trim_end());
        text.push('\n');
    }
    let raw_out = crate::byte_text::text_to_bytes(&text);
    session
        .fs_write_bytes(&path, &raw_out, replace, false)
        .map_err(|err| match err.kind() {
            std::io::ErrorKind::AlreadyExists => already_exists(&path),
            _ => io_error(&path, &err),
        })
}

// =============================================================================================
// filefilter
// =============================================================================================

/// Decode a `filefilter` pattern: `\n \r \t \BS \Q \LQ \RQ \U \W \M \$ \###d \##h`.
fn decode_filter_pattern(text: &str) -> Result<Vec<u8>, SessionError> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let invalid = || SessionError::syntax(format!("invalid filefilter pattern {text}"));
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            out.push(bytes[i]);
            i += 1;
            continue;
        }
        let tail = &bytes[i + 1..];
        let (decoded, used): (Vec<u8>, usize) = if tail.starts_with(b"BS") {
            (b"\\".to_vec(), 2)
        } else if tail.starts_with(b"LQ") {
            (b"`".to_vec(), 2)
        } else if tail.starts_with(b"RQ") {
            (b"'".to_vec(), 2)
        } else if tail.len() >= 4 && tail[..3].iter().all(u8::is_ascii_digit) && tail[3] == b'd' {
            let value: u32 = std::str::from_utf8(&tail[..3])
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or_else(invalid)?;
            (vec![u8::try_from(value).map_err(|_| invalid())?], 4)
        } else if tail.len() >= 3 && tail[..2].iter().all(u8::is_ascii_hexdigit) && tail[2] == b'h'
        {
            let value = std::str::from_utf8(&tail[..2])
                .ok()
                .and_then(|s| u8::from_str_radix(s, 16).ok())
                .ok_or_else(invalid)?;
            (vec![value], 3)
        } else {
            match tail.first() {
                Some(b'n' | b'U') => (b"\n".to_vec(), 1),
                Some(b'r' | b'M') => (b"\r".to_vec(), 1),
                Some(b't') => (b"\t".to_vec(), 1),
                Some(b'W') => (b"\r\n".to_vec(), 1),
                Some(b'Q') => (b"\"".to_vec(), 1),
                Some(b'$') => (b"$".to_vec(), 1),
                _ => return Err(invalid()),
            }
        };
        out.extend_from_slice(&decoded);
        i += 1 + used;
    }
    Ok(out)
}

/// `filefilter oldfile newfile, from(pattern) to(pattern) [replace]`.
fn exec_filefilter(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (mut from, mut to, mut replace) = (None, None, false);
    for opt in parse_options(opts_raw)? {
        match (opt.name.as_str(), opt.arg) {
            ("from", Some(arg)) => from = Some(unquote_stata_string(&arg)?),
            ("to", Some(arg)) => to = Some(unquote_stata_string(&arg)?),
            ("replace", None) => replace = true,
            (other, _) => return Err(SessionError::option_not_allowed(other)),
        }
    }
    let (Some(from), Some(to)) = (from, to) else {
        return Err(SessionError::syntax("options from() and to() required"));
    };
    let from = decode_filter_pattern(&from)?;
    let to = decode_filter_pattern(&to)?;
    let tokens = split_quoted_tokens(main)?;
    let [old, new] = tokens.as_slice() else {
        return Err(SessionError::syntax(
            "filefilter requires oldfile and newfile",
        ));
    };
    let input = session.resolve_read_path(unquote_stata_string(old)?)?;
    let output = session.resolve_write_path(unquote_stata_string(new)?)?;
    if !session.fs_is_file(&input) {
        return Err(not_found(&input));
    }
    if !replace && session.fs_exists(&output) {
        return Err(already_exists(&output));
    }
    let data = session
        .fs_read_bytes(&input)
        .map_err(|err| io_error(&input, &err))?;
    let mut out = Vec::with_capacity(data.len());
    let mut occurrences = 0u64;
    let mut i = 0;
    while i < data.len() {
        if !from.is_empty() && data[i..].starts_with(&from) {
            out.extend_from_slice(&to);
            occurrences += 1;
            i += from.len();
        } else {
            out.push(data[i]);
            i += 1;
        }
    }
    session
        .fs_write_bytes(&output, &out, true, false)
        .map_err(|err| io_error(&output, &err))?;
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("occurrences", StataScalar::from_f64(occurrences as f64));
    r.set_scalar("bytes_from", StataScalar::from_f64(from.len() as f64));
    r.set_scalar("bytes_to", StataScalar::from_f64(to.len() as f64));
    Ok(())
}

// =============================================================================================
// copy / saveold / dtaversion / sysuse
// =============================================================================================

/// What stands behind the scheme of a web address (`http://`, `https://`).
fn after_web_scheme(name: &str) -> Option<&str> {
    ["http://", "https://"].into_iter().find_map(|scheme| {
        let start = name.get(..scheme.len())?;
        (start.eq_ignore_ascii_case(scheme)).then(|| &name[scheme.len()..])
    })
}

/// Whether `name` is an address and not a file, also one that only Stata can reach.
pub(crate) fn is_web_address(name: &str) -> bool {
    after_web_scheme(name).is_some()
        || (name.get(..6)).is_some_and(|start| start.eq_ignore_ascii_case("ftp://"))
}

pub(crate) fn writes_to_the_web() -> SessionError {
    SessionError::runtime(633, "may not write files over Internet")
}

/// What `copy, text` makes of a file: every `\r\n` and `\r` is a line end, and the last line
/// gets one if it has none (black-box Stata 19.5 on Linux).
fn with_plain_line_ends(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'\r' => out.push(b'\n'),
            b'\n' if i > 0 && bytes[i - 1] == b'\r' => {}
            _ => out.push(b),
        }
    }
    if out.last().is_some_and(|&b| b != b'\n') {
        out.push(b'\n');
    }
    out
}

/// `copy fromfile tofile [, replace public text binary]`, where `fromfile` may be a web address.
fn exec_copy(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (mut replace, mut text) = (false, false);
    for opt in parse_options(opts_raw)? {
        match opt.name.as_str() {
            "replace" => replace = true,
            name if opt_is(name, "text", 1) => text = true,
            name if name == "binary" || opt_is(name, "public", 3) => {}
            other => return Err(SessionError::option_not_allowed(other)),
        }
    }
    let tokens = split_quoted_tokens(main)?;
    let [from, to] = tokens.as_slice() else {
        return Err(SessionError::syntax("copy requires a source and a target"));
    };
    let (from, to) = (unquote_stata_string(from)?, unquote_stata_string(to)?);
    if after_web_scheme(&to).is_some() {
        return Err(writes_to_the_web());
    }
    if after_web_scheme(&from).is_some() {
        return copy_from_web(session, &from, &to, replace, text);
    }
    if is_web_address(&from) {
        return Err(SessionError::not_implemented("copy from ftp://"));
    }
    let from = session.resolve_read_path(from)?;
    if !session.fs_is_file(&from) {
        return Err(not_found(&from));
    }
    let mut target = session.lexical_path(to);
    if session.fs_is_dir(&target)
        && let Some(name) = from.file_name()
    {
        target = target.join(name);
    }
    session.authorize_path(&target, crate::session::PathAccess::Write)?;
    if !replace && session.fs_exists(&target) {
        return Err(already_exists(&target));
    }
    let unreadable = |err| io_error(&from, &err);
    let mut bytes = Vec::new();
    if session.memory_fs().is_some() {
        bytes = session.fs_read_bytes(&from).map_err(unreadable)?;
    } else {
        let mut file = (session.open_read_confined(&from))
            .map_err(|err| crate::session::confined_open_error(&err, &from))?
            .file;
        if !text {
            return write_copy(session, &target, replace, file);
        }
        std::io::Read::read_to_end(&mut file, &mut bytes).map_err(unreadable)?;
    }
    if text {
        bytes = with_plain_line_ends(&bytes);
    }
    write_copy(session, &target, replace, bytes.as_slice())
}

/// Writes the target of `copy`. A protected file is r(608).
fn write_copy(
    session: &StataSession,
    target: &Path,
    replace: bool,
    from: impl std::io::Read,
) -> Result<(), SessionError> {
    let written = session.fs_write_from(target, replace, false, from);
    written.map_err(|err| match err.downcast::<SessionError>() {
        Ok(err) => err,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => already_exists(target),
        Err(err)
            if err.kind() == std::io::ErrorKind::PermissionDenied && session.fs_exists(target) =>
        {
            SessionError::runtime(608, format!("file {} is read-only", target.display()))
        }
        Err(err) => io_error(target, &err),
    })
}

/// `copy` from a web address.
///
/// Black-box Stata 19.5: a target that ends with a slash is a folder, and the file gets everything
/// behind the last slash of the address as its name, also a query. Any other folder is in the way.
/// A target that may not be written is refused before the download. When the download fails, Stata
/// has deleted the file that `replace` names; here it stays.
fn copy_from_web(
    session: &mut StataSession,
    url: &str,
    to: &str,
    replace: bool,
    text: bool,
) -> Result<(), SessionError> {
    if to.is_empty() {
        return Err(SessionError::syntax("copy requires a source and a target"));
    }
    let mut target = session.lexical_path(to);
    if to == "." || to.ends_with('/') || (cfg!(windows) && to.ends_with('\\')) {
        let name = after_web_scheme(url).and_then(|rest| rest.rsplit('/').next());
        if let Some(name) = name.filter(|name| !matches!(*name, "" | "." | ".."))
            && !name.contains('\\')
        {
            target = target.join(name);
        }
    }
    session.authorize_path(&target, crate::session::PathAccess::Write)?;
    if !replace && session.fs_exists(&target) {
        return Err(already_exists(&target));
    }
    if session.fs_is_dir(&target) {
        return Err(SessionError::IoError {
            message: format!("{} is a folder", target.display()),
            rc: 608,
        });
    }
    if (target.parent()).is_some_and(|parent| !session.fs_is_dir(parent)) {
        return Err(SessionError::IoError {
            message: format!("file {} could not be opened", target.display()),
            rc: 603,
        });
    }
    let mut bytes = crate::commands::pkg_mirror::download(session, url)?;
    if text {
        bytes = with_plain_line_ends(&bytes);
    }
    write_copy(session, &target, replace, bytes.as_slice())
}

/// `saveold filename [, version(#) replace nolabel all]`: release 117 by default, 115 for
/// `version(12)`, 114 for 11, 118 for 14 and later.
fn exec_saveold(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (mut replace, mut nolabel) = (false, false);
    let mut release = Release::V117;
    for opt in parse_options(opts_raw)? {
        match (opt.name.as_str(), opt.arg.as_deref()) {
            ("replace", None) => replace = true,
            ("nolabel", None) => nolabel = true,
            ("all", None) => return Err(SessionError::not_implemented("saveold, all")),
            (n, Some(arg)) if opt_is(n, "version", 1) => {
                release = match arg.trim().parse::<u32>() {
                    Ok(11) => Release::V114,
                    Ok(12) => Release::V115,
                    Ok(13) => Release::V117,
                    Ok(14..=19) => Release::V118,
                    _ => {
                        return Err(SessionError::syntax(format!(
                            "version({}) invalid; may specify version 11 through 19",
                            arg.trim()
                        )));
                    }
                };
            }
            (other, _) => return Err(SessionError::option_not_allowed(other)),
        }
    }
    let file = unquote_stata_string(main.trim())?;
    if file.is_empty() {
        return Err(SessionError::syntax("filename required"));
    }
    if is_web_address(&file) {
        return Err(writes_to_the_web());
    }
    let (disk_path, recorded_path) = resolve_classic_default_ext(&file, ".dta");
    let path = session.resolve_write_path(disk_path)?;
    if session.fs_is_dir(&path) {
        return Err(SessionError::IoError {
            message: format!("file {} could not be opened", path.display()),
            rc: 603,
        });
    }
    if nolabel {
        // `nolabel` omits the value labels and their attachments.
        let mut ds = session.dataset().clone();
        let names: Vec<String> = ds.variables().iter().map(|v| v.name.clone()).collect();
        for name in names {
            ds.set_variable_value_label(&name, None)?;
        }
        ds.clear_value_labels();
        session.fs_write_dta_release(&ds, &path, replace, release)?;
    } else if session.dataset().value_labels().is_empty() {
        session.fs_write_dta_release(session.dataset(), &path, replace, release)?;
    } else {
        // Black-box Stata 19.5: `saveold` drops unattached (orphan) value-label tables just like
        // `save` without `orphans`, while preserving tables attached in any `label language`
        // (`<var>[_lang_l_<lang>]`).
        let attached = crate::commands::io::attached_value_label_names(session.dataset());
        let has_orphan = session
            .dataset()
            .value_labels()
            .keys()
            .any(|name| !attached.contains(name.as_str()));
        if has_orphan {
            let mut to_write = session.dataset().clone();
            to_write.retain_value_labels(|name| attached.contains(name));
            session.fs_write_dta_release(&to_write, &path, replace, release)?;
        } else {
            session.fs_write_dta_release(session.dataset(), &path, replace, release)?;
        }
    }
    let file_date = crate::runtime::ado_spine::current_filedate();
    session.record_saved_dta_filedate(&path, file_date.clone());
    session.dataset_mut().set_source_path(Some(recorded_path));
    session.dataset_mut().set_file_date(Some(file_date));
    session.dataset_mut().mark_clean();
    session.write_output_line(&format!("file {} saved", path.display()));
    Ok(())
}

/// The `.dta` release number of the file's first bytes.
fn dta_release_of(bytes: &[u8]) -> Option<u32> {
    if let Some(rest) = bytes.strip_prefix(b"<stata_dta><header><release>") {
        return std::str::from_utf8(rest.get(..3)?).ok()?.parse().ok();
    }
    bytes.first().map(|&b| u32::from(b))
}

/// `dtaversion filename`: `r(version)`.
fn exec_dtaversion(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // The name is used as typed (no `.dta` default).
    let file = unquote_stata_string(rest.trim())?;
    let path = session.resolve_read_path(&file)?;
    if !session.fs_is_file(&path) {
        return Err(not_found(&path));
    }
    let bytes = session
        .fs_read_bytes(&path)
        .map_err(|err| io_error(&path, &err))?;
    let Some(version) = dta_release_of(&bytes) else {
        return Err(SessionError::runtime(610, "file not Stata format"));
    };
    session.write_output_line(&format!(
        "  (file {} is .dta-format {version})",
        path.display()
    ));
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("version", StataScalar::from_f64(f64::from(version)));
    Ok(())
}

/// `sysuse filename [, clear]`: load the `.dta` found first along the ado path.
fn exec_sysuse(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let options = parse_options(opts_raw)?;
    let mut words = main.split_whitespace();
    if words.next() == Some("dir") {
        session.r_returns_mut().clear();
        if let Some(word) = words.next() {
            return Err(SessionError::runtime(101, format!("{word} not allowed")));
        }
        let names: Vec<&str> = options.iter().map(|opt| opt.raw_name.as_str()).collect();
        return match names[..] {
            [] => sysuse_dir(session, false),
            ["all"] if options[0].arg.is_none() => sysuse_dir(session, true),
            _ => Err(SessionError::syntax(
                "sysuse dir allows only the option all",
            )),
        };
    }
    let (mut clear, mut replace) = (false, false);
    for opt in options {
        match opt.raw_name.as_str() {
            "clear" if opt.arg.is_none() && !clear => clear = true,
            "replace" if opt.arg.is_none() && !replace => replace = true,
            other => return Err(SessionError::option_not_allowed(other)),
        }
    }
    // Black-box Stata 19.5: `sysuse` appends `.dta` whenever the name does not already end with
    // case-sensitive `.dta` (it does not apply classic dot-stripping or dotfile rules).
    let raw_file = crate::commands::webuse::one_file_name(main)?;
    let file = if raw_file.ends_with(".dta") {
        raw_file
    } else {
        format!("{raw_file}.dta")
    };
    if Path::new(&file).components().count() != 1 {
        return Err(SessionError::syntax(format!(
            "{file} invalid; omit the path"
        )));
    }
    session.r_returns_mut().clear();
    let cwd = if session.is_virtual_fs() {
        Some(session.working_directory().to_path_buf())
    } else {
        std::fs::canonicalize(session.working_directory()).ok()
    };
    // Black-box Stata 19.5: `sysuse mydata` also finds `m/mydata.dta` in a folder of the ado path;
    // the folder is the first letter as typed.
    let letter_file = file.chars().next().map(|letter| format!("{letter}/{file}"));
    let found = crate::runtime::ado_loader::ado_search_dirs(session)
        .into_iter()
        .find_map(|dir| {
            let letter_file = letter_file.as_deref();
            let letter_file = letter_file.filter(|rel| may_offer(session, &dir.join(rel)));
            [Some(file.as_str()), letter_file]
                .into_iter()
                .flatten()
                .find(|rel| session.fs_is_file(&dir.join(rel)))
                .map(|rel| (dir.clone(), rel.to_string()))
        });
    let Some((parent, file)) = found else {
        // The message itself stays: the workbench goes by it.
        session.write_output_line(
            "Stata's example datasets, such as auto.dta, belong to StataCorp and are not included.",
        );
        session.write_output_line(
            "To open a dataset of your own: use \"mydata.dta\", clear. sysuse dir lists what sysuse finds.",
        );
        return Err(SessionError::IoError {
            message: format!("file \"{file}\" not found"),
            rc: 601,
        });
    };
    let found = parent.join(&file);
    let parent = Some(parent.as_path())
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let found_dir_key = if session.is_virtual_fs() {
        if parent == Path::new(".") {
            cwd.clone()
        } else {
            Some(parent.to_path_buf())
        }
    } else {
        std::fs::canonicalize(parent).ok()
    };
    let in_cwd = found_dir_key.is_some() && found_dir_key == cwd;
    let resolve_entry_key = |path: &Path| -> Option<PathBuf> {
        if let Some(mem_fs) = session.memory_fs() {
            mem_fs
                .resolve_confined(session.working_directory(), path)
                .ok()
        } else {
            std::fs::canonicalize(session.resolve_os_path(path)).ok()
        }
    };
    let found_abs_text = if !session.is_virtual_fs() && !found.is_absolute() {
        std::fs::canonicalize(&found)
            .unwrap_or_else(|_| found.clone())
            .display()
            .to_string()
    } else {
        found.display().to_string()
    };
    // Match the winning `adopath` entry in search order so relative `adopath + <dir>` entries
    // record `<dir>/<file>` (matching live StataNow/SE 19.5 for `c(filename)`/`r(fn)` and keeping
    // subsequent `save, replace` in place without doubling `working_directory`).
    let mut matched_paths: Option<(String, String)> = None;
    if found_dir_key.is_some() {
        let sysdirs = session.ado_sysdirs();
        for entry in session.ado_path() {
            match entry {
                crate::session::AdoPathEntry::Base => {}
                crate::session::AdoPathEntry::Site => {
                    if let Some(site_dir) = session.site_ado_dir()
                        && resolve_entry_key(site_dir) == found_dir_key
                    {
                        matched_paths = Some((found_abs_text.clone(), found_abs_text.clone()));
                        break;
                    }
                }
                crate::session::AdoPathEntry::Cwd => {
                    if in_cwd {
                        let rel = format!("./{file}");
                        matched_paths = Some((rel.clone(), rel));
                        break;
                    }
                }
                crate::session::AdoPathEntry::Personal => {
                    if let Some(d) = sysdirs.personal.as_deref()
                        && resolve_entry_key(d) == found_dir_key
                    {
                        matched_paths = Some((found_abs_text.clone(), found_abs_text.clone()));
                        break;
                    }
                }
                crate::session::AdoPathEntry::Plus => {
                    if let Some(d) = sysdirs.plus.as_deref()
                        && resolve_entry_key(d) == found_dir_key
                    {
                        matched_paths = Some((found_abs_text.clone(), found_abs_text.clone()));
                        break;
                    }
                }
                crate::session::AdoPathEntry::Oldplace => {
                    if let Some(d) = sysdirs.oldplace.as_deref()
                        && resolve_entry_key(d) == found_dir_key
                    {
                        matched_paths = Some((found_abs_text.clone(), found_abs_text.clone()));
                        break;
                    }
                }
                crate::session::AdoPathEntry::Dir(raw) => {
                    if resolve_entry_key(Path::new(raw)) == found_dir_key {
                        let trimmed = raw.trim_end_matches(['/', '\\']);
                        let recorded = if Path::new(raw).is_absolute() {
                            if trimmed.is_empty() {
                                format!("/{file}")
                            } else {
                                format!("{trimmed}/{file}")
                            }
                        } else {
                            let prefix = if trimmed.is_empty() { "." } else { trimmed };
                            format!("{prefix}/{file}")
                        };
                        matched_paths = Some((recorded.clone(), recorded));
                        break;
                    }
                }
            }
        }
    }
    let (fn_text, use_path) = matched_paths.unwrap_or_else(|| {
        if in_cwd {
            let rel = format!("./{file}");
            (rel.clone(), rel)
        } else {
            (found_abs_text.clone(), found_abs_text)
        }
    });
    // Black-box Stata 19.5: `r(fn)` is there whether or not the file is then loaded.
    session.r_returns_mut().set_macro("fn", fn_text.clone());
    crate::commands::io::use_file(session, use_path, clear || replace, false)?;
    session.dataset_mut().set_source_path(Some(fn_text));
    Ok(())
}

/// Whether `sysuse` may name the dataset at `path`, wherever links lead: not one inside a Stata
/// installation, nor one outside the folder that the session is confined to.
fn may_offer(session: &StataSession, path: &Path) -> bool {
    if session.is_virtual_fs() {
        return true;
    }
    let Ok(real) = std::fs::canonicalize(path) else {
        return false;
    };
    !real.parent().is_some_and(is_stata_installation_dir) && session.resolve_read_path(path).is_ok()
}

/// `sysuse dir [, all]`: the names of the datasets in the folders of the ado path and in their
/// folders of one character. Black-box Stata 19.5: names with `_` are left out unless `all`;
/// `r(files)` has each name once, in the order of its bytes.
fn sysuse_dir(session: &mut StataSession, all: bool) -> Result<(), SessionError> {
    use rustata_mata::MataHost as _;

    let mut names = std::collections::BTreeSet::new();
    for mut dir in crate::runtime::ado_loader::ado_search_dirs(session) {
        // The working folder may come without a name.
        if dir.as_os_str().is_empty() {
            dir.push(".");
        }
        // A folder outside the one that the session is confined to is not read.
        if session.resolve_dir_path(&dir).is_err() {
            continue;
        }
        // A folder that cannot be read has nothing to offer.
        let folders = session.fs_list_dir(&dir, "dirs").unwrap_or_default();
        let folders = folders.iter().filter(|name| name.chars().count() == 1);
        for folder in folders.map(|name| dir.join(name)).chain([dir.clone()]) {
            if session.resolve_dir_path(&folder).is_err() {
                continue;
            }
            let files = session.fs_list_dir(&folder, "files").unwrap_or_default();
            names.extend(files.into_iter().filter(|name| {
                let stem = name.strip_suffix(".dta");
                stem.is_some_and(|stem| all || !stem.contains('_'))
                    && may_offer(session, &folder.join(name))
            }));
        }
    }
    if names.is_empty() {
        session
            .write_output_line("There are no datasets on the ado path. adopath shows its folders.");
        return Ok(());
    }
    let longest = names.iter().map(|name| name.chars().count()).max();
    let width = longest.unwrap_or(0) + 2;
    let per_line = (session.linesize() / width).max(1);
    let names: Vec<String> = names.into_iter().collect();
    for line in names.chunks(per_line) {
        let line: String = line.iter().map(|name| format!("{name:<width$}")).collect();
        session.write_output_line(line.trim_end());
    }
    let listed = names.iter().map(|name| {
        let name = crate::byte_text::bytes_to_text(name.as_bytes());
        match all {
            false => format!(" \"{name}\""),
            true if name.contains(' ') => format!("\"{name}\""),
            true => name.into_owned(),
        }
    });
    let listed = listed.collect::<Vec<_>>().join(if all { " " } else { "" });
    session.r_returns_mut().set_macro("files", listed);
    Ok(())
}

// =============================================================================================
// dispatch
// =============================================================================================

/// Convert SMCL-formatted log text into plain text (for `translate ... .smcl .log/.txt`).
fn smcl_to_plain_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed == "{smcl}" || trimmed == "{com}{sf}{ul off}{txt}{.-}" || trimmed == "{.-}" {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut col = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'{'
                && let Some(rel_close) = line[i + 1..].find('}')
            {
                let inner = &line[i + 1..i + 1 + rel_close];
                let inner_trim = inner.trim();
                let (tag, arg) = match inner_trim.find(|c: char| c.is_whitespace() || c == ':') {
                    Some(p) => (&inner_trim[..p], inner_trim[p..].trim()),
                    None => (inner_trim, ""),
                };
                match tag {
                    "txt" | "text" | "res" | "result" | "err" | "error" | "inp" | "input"
                    | "com" | "cmd" | "sf" | "bf" | "it" | "ul" | "smcl" | "p" | "p_end"
                    | "pstd" | "pmore" | "p2colset" | "p2colreset" | "p2line" | "title"
                    | "break" | "..." | ".-" | "hi" | "hilite" => {
                        if let Some(rest) = arg.strip_prefix(':') {
                            out.push_str(rest);
                            col += rest.chars().count();
                        }
                    }
                    "hline" => {
                        let n = arg.parse::<usize>().unwrap_or(78).min(200);
                        for _ in 0..n {
                            out.push('-');
                        }
                        col += n;
                    }
                    "space" => {
                        let n = arg.parse::<usize>().unwrap_or(1).min(200);
                        for _ in 0..n {
                            out.push(' ');
                        }
                        col += n;
                    }
                    "col" => {
                        if let Ok(target) = arg.parse::<usize>() {
                            let target0 = target.saturating_sub(1);
                            while col < target0 {
                                out.push(' ');
                                col += 1;
                            }
                        }
                    }
                    "c" => {
                        let ch = match arg {
                            "|" => '|',
                            "-" => '-',
                            "+" | "TT" | "BT" | "LT" | "RT" | "TLC" | "TRC" | "BLC" | "BRC" => '+',
                            _ => ' ',
                        };
                        out.push(ch);
                        col += 1;
                    }
                    "ralign" | "lalign" | "center" => {
                        if let Some((w_str, text)) = arg.split_once(':') {
                            let w = w_str.trim().parse::<usize>().unwrap_or(0);
                            let len = text.chars().count();
                            let pad = w.saturating_sub(len);
                            match tag {
                                "ralign" => {
                                    for _ in 0..pad {
                                        out.push(' ');
                                    }
                                    out.push_str(text);
                                }
                                "lalign" => {
                                    out.push_str(text);
                                    for _ in 0..pad {
                                        out.push(' ');
                                    }
                                }
                                _ => {
                                    let left = pad / 2;
                                    let right = pad - left;
                                    for _ in 0..left {
                                        out.push(' ');
                                    }
                                    out.push_str(text);
                                    for _ in 0..right {
                                        out.push(' ');
                                    }
                                }
                            }
                            col += len.max(w);
                        }
                    }
                    _ => {
                        if let Some(rest) = arg.strip_prefix(':') {
                            out.push_str(rest);
                            col += rest.chars().count();
                        }
                    }
                }
                i = i + 1 + rel_close + 1;
                continue;
            }
            let ch = line[i..].chars().next().expect("valid utf-8");
            out.push(ch);
            col += 1;
            i += ch.len_utf8();
        }
        out.push('\n');
    }
    out
}

/// `translate filename_in filename_out [, replace translator(name) linesize(#)]`.
fn exec_translate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut replace = false;
    let mut translator: Option<String> = None;
    let mut seen_linesize = false;
    let mut seen_name = false;
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if lower == "replace" {
            opt.no_arg()?;
            if replace {
                return Err(SessionError::syntax(
                    "option replace specified more than once",
                ));
            }
            replace = true;
        } else if opt_is(&lower, "translator", 5) {
            if translator.is_some() {
                return Err(SessionError::syntax(
                    "option translator() specified more than once",
                ));
            }
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("translator() requires a translator name"))?;
            translator = Some(arg.to_ascii_lowercase());
        } else if opt_is(&lower, "linesize", 4) {
            if seen_linesize {
                return Err(SessionError::syntax(
                    "option linesize() specified more than once",
                ));
            }
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("linesize() requires an integer"))?;
            let ls: usize = arg
                .parse()
                .map_err(|_| SessionError::syntax(format!("invalid linesize({arg})")))?;
            if !(20..=255).contains(&ls) {
                return Err(SessionError::syntax(
                    "linesize() must be between 20 and 255",
                ));
            }
            seen_linesize = true;
        } else if lower == "name" {
            if seen_name {
                return Err(SessionError::syntax(
                    "option name() specified more than once",
                ));
            }
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("name() requires a graph name"))?;
            let _ = arg;
            seen_name = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let tokens = split_quoted_tokens(main)?;
    if tokens.len() > 2 {
        return Err(SessionError::runtime(
            101,
            "translate takes exactly two filenames",
        ));
    }
    let [from_raw, to_raw] = tokens.as_slice() else {
        return Err(SessionError::syntax(
            "translate requires input and output filenames",
        ));
    };
    let from = session.resolve_read_path(unquote_stata_string(from_raw)?)?;
    if !session.fs_is_file(&from) {
        return Err(not_found(&from));
    }
    let target = session.resolve_write_path(unquote_stata_string(to_raw)?)?;
    let from_ext = from
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let to_ext = target
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // Validate translator strictly BEFORE touching or replacing the output file:
    // - Explicit `translator(name)` must name a supported plain-text/SMCL translator
    //   (known binary translators like `smcl2pdf`/`smcl2ps`/`log2pdf` return not-implemented;
    //   unknown names return `r(111)` matching Stata).
    // - Without an explicit translator, infer strictly from `(from_ext, to_ext)` so unsupported
    //   destinations like `.xlsx` or `.csv` fail with `r(111)` instead of overwriting them.
    let resolved_translator = if let Some(t) = translator.as_deref() {
        match t {
            "smcl2txt" | "smcl2log" | "smcl2pdf" | "log2pdf" | "txt2pdf" => t.to_string(),
            "smcl2ps" | "smcl2prn" | "log2ps" | "log2prn" | "txt2ps" | "txt2prn" | "graph2pdf"
            | "graph2ps" | "graph2prn" | "results2pdf" | "viewer2pdf" => {
                return Err(SessionError::not_implemented(format!(
                    "translate translator({t}) is not implemented"
                )));
            }
            other => {
                return Err(SessionError::runtime(
                    111,
                    format!("translator {other} not found"),
                ));
            }
        }
    } else {
        match (from_ext.as_str(), to_ext.as_str()) {
            ("smcl", "txt" | "log") => "smcl2txt".to_string(),
            ("smcl", "pdf") => "smcl2pdf".to_string(),
            ("log", "pdf") => "log2pdf".to_string(),
            ("txt", "pdf") => "txt2pdf".to_string(),
            ("smcl" | "log" | "txt" | "gph", "ps" | "eps") | ("gph", "pdf") => {
                return Err(SessionError::not_implemented(format!(
                    "translate to `.{to_ext}` format is not implemented"
                )));
            }
            ("", _) | (_, "") => {
                return Err(SessionError::runtime(
                    198,
                    "translate: file extension or translator() required",
                ));
            }
            _ => {
                return Err(SessionError::runtime(
                    111,
                    format!("translator {from_ext}2{to_ext} not found"),
                ));
            }
        }
    };
    // Black-box Stata 19.5: PDF translators (`smcl2pdf`, `log2pdf`, `txt2pdf`) reject
    // `linesize()` with `r(198)` before touching the destination file (whereas `name()` is accepted).
    if resolved_translator.ends_with("2pdf") && seen_linesize {
        return Err(SessionError::runtime(198, "option linesize() not allowed"));
    }
    // Black-box Stata 19.5: PDF translators (`smcl2pdf`, `log2pdf`, `txt2pdf`) overwrite an
    // existing target `.pdf` even without `replace`, whereas text translators (`smcl2txt` etc.)
    // require `replace` and otherwise fail with `r(602)`.
    if !replace && !resolved_translator.ends_with("2pdf") && session.fs_exists(&target) {
        return Err(already_exists(&target));
    }
    let bytes = session
        .fs_read_bytes(&from)
        .map_err(|err| io_error(&from, &err))?;
    let is_smcl = from_ext == "smcl" || resolved_translator.starts_with("smcl");
    let is_pdf = resolved_translator.ends_with("2pdf");
    let out_bytes = if is_pdf {
        let raw_text = String::from_utf8_lossy(&bytes);
        let plain = if is_smcl {
            smcl_to_plain_text(&raw_text)
        } else {
            raw_text.into_owned()
        };
        render_text_to_pdf(&plain)
    } else if is_smcl {
        let raw_text = String::from_utf8_lossy(&bytes);
        smcl_to_plain_text(&raw_text).into_bytes()
    } else {
        bytes
    };
    session
        .fs_write_bytes(&target, &out_bytes, true, false)
        .map_err(|err| io_error(&target, &err))?;
    Ok(())
}

/// Render plain text lines into a minimal standards-compliant PDF 1.4 document using built-in
/// Courier font (multi-page, proper xref byte offsets, readable by any PDF viewer).
fn render_text_to_pdf(text: &str) -> Vec<u8> {
    const LINES_PER_PAGE: usize = 60;
    const FONT_SIZE: usize = 9;
    const LINE_HEIGHT: usize = 11;
    let lines: Vec<&str> = if text.is_empty() {
        vec![""]
    } else {
        text.lines().collect()
    };
    let pages: Vec<&[&str]> = lines.chunks(LINES_PER_PAGE).collect();
    let n_pages = pages.len().max(1);

    let escape_pdf = |s: &str| -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '(' => out.push_str("\\("),
                ')' => out.push_str("\\)"),
                c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
                '\t' => out.push_str("    "),
                _ => out.push(' '),
            }
        }
        out
    };

    let mut objects: Vec<Vec<u8>> = Vec::with_capacity(3 + 2 * n_pages);
    objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    let kids: String = (0..n_pages)
        .map(|p| format!("{} 0 R", 4 + 2 * p))
        .collect::<Vec<_>>()
        .join(" ");
    objects.push(format!("<< /Type /Pages /Kids [ {kids} ] /Count {n_pages} >>").into_bytes());
    objects.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec());

    for (p, chunk) in pages.iter().enumerate() {
        let content_id = 5 + 2 * p;
        let page_obj = format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        );
        objects.push(page_obj.into_bytes());
        let mut stream = format!("BT\n/F1 {FONT_SIZE} Tf\n40 750 Td\n{LINE_HEIGHT} TL\n");
        for (i, line) in chunk.iter().enumerate() {
            let esc = escape_pdf(line);
            if i == 0 {
                stream.push_str(&format!("({esc}) Tj\n"));
            } else {
                stream.push_str(&format!("T* ({esc}) Tj\n"));
            }
        }
        stream.push_str("ET\n");
        let content_obj = format!(
            "<< /Length {} >>\nstream\n{}endstream",
            stream.len(),
            stream
        );
        objects.push(content_obj.into_bytes());
    }

    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
    let mut offsets: Vec<usize> = Vec::with_capacity(objects.len() + 1);
    offsets.push(0);
    for (idx, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        let num = idx + 1;
        pdf.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref_offset = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for &off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    pdf
}

/// Execute `type filename [, asis lines(#) showtabs starbang smcl]`.
pub fn exec_type(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut asis = false;
    let mut showtabs = false;
    let mut starbang = false;
    let mut max_lines: Option<usize> = None;
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        match lower.as_str() {
            "asis" => asis = true,
            "showtabs" => showtabs = true,
            "starbang" => starbang = true,
            "smcl" => asis = false,
            "lines" if opt.arg.is_some() => {
                let n = opt
                    .arg
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| SessionError::syntax("lines() invalid"))?;
                max_lines = Some(n);
            }
            other => {
                return Err(SessionError::option_not_allowed(other));
            }
        }
    }
    let tokens = split_quoted_tokens(main.trim())?;
    if tokens.len() != 1 {
        return Err(SessionError::syntax("type requires a single filename"));
    }
    let path = session.resolve_read_path(unquote_stata_string(&tokens[0])?)?;
    if !session.fs_is_file(&path) {
        return Err(not_found(&path));
    }
    let bytes = session
        .fs_read_bytes(&path)
        .map_err(|err| io_error(&path, &err))?;
    let raw = String::from_utf8_lossy(&bytes);
    let is_smcl = !asis
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("smcl"));
    let text = if is_smcl {
        smcl_to_plain_text(&raw)
    } else {
        raw.into_owned()
    };
    let mut emitted = 0usize;
    for line in text.lines() {
        if starbang && !line.trim_start().starts_with("*!") {
            continue;
        }
        if let Some(limit) = max_lines
            && emitted >= limit
        {
            break;
        }
        if showtabs {
            session.write_output_line(&line.replace('\t', "<T>"));
        } else {
            session.write_output_line(line);
        }
        emitted += 1;
    }
    Ok(())
}

pub(super) fn is_file_command(cmd: &str) -> bool {
    matches!(
        cmd,
        "postfile"
            | "post"
            | "postclose"
            | "postutil"
            | "insheet"
            | "outfile"
            | "filefilter"
            | "copy"
            | "unzipfile"
            | "saveold"
            | "dtaversion"
            | "sysuse"
            | "translate"
    )
}

pub(super) fn exec_file_command(
    session: &mut StataSession,
    cmd: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match cmd {
        "postfile" => exec_postfile(session, rest),
        "post" => exec_post(session, rest),
        "postclose" => exec_postclose(session, rest),
        "postutil" => exec_postutil(session, rest),
        "insheet" => exec_insheet(session, rest),
        "outfile" => exec_outfile(session, rest),
        "filefilter" => exec_filefilter(session, rest),
        "copy" => exec_copy(session, rest),
        "unzipfile" => super::unzip::exec_unzipfile(session, rest),
        "saveold" => exec_saveold(session, rest),
        "dtaversion" => exec_dtaversion(session, rest),
        "sysuse" => exec_sysuse(session, rest),
        "translate" => exec_translate(session, rest),
        other => Err(SessionError::not_implemented(other.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Black-box Stata 19.5: without a dataset `r()` is empty. The browser version has no folders
    /// of packages, but it lists its own files.
    #[test]
    fn sysuse_dir_without_datasets_and_in_the_browser() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(folder.path());
        let script = "sysdir set PLUS p\nsysdir set PERSONAL q\nset obs 2\ngen x = 1\nsummarize x";
        session.run_script(script).unwrap();
        session.take_output();
        session.run_script("sysuse dir").unwrap();
        assert!(session.take_output().starts_with("There are no datasets"));
        assert_eq!(session.r_returns().get_macro("files"), None);
        assert!(session.r_returns().get_scalar("N").is_none());

        let mut session = StataSession::with_memory_fs("test", crate::session::MemoryFs::new());
        let script = "set obs 2\ngen x = 1\nsave mine\nmkdir s\nsave s/second\nsysuse dir\nsysuse second, clear";
        session.run_script(script).unwrap();
        assert!(session.take_output().contains("mine.dta    second.dta\n"));
        let error = session.run_script("sysuse auto").unwrap_err();
        assert_eq!(error.rc(), 601);
        assert!(error.to_string().contains("file \"auto.dta\" not found"));
        let shown = session.take_output();
        assert!(shown.contains("belong to StataCorp and are not included"));
    }

    /// The search never leads into a Stata installation, nor out of the folder that a session is
    /// confined to. A link to a dataset right in a folder of the ado path is the user's own choice:
    /// `sysuse` opens it as `use` does, but `sysuse dir` does not list it.
    #[cfg(unix)]
    #[test]
    fn sysuse_and_its_list_do_not_follow_links_out() {
        let folder = tempfile::tempdir().unwrap();
        let at = |name: &str| folder.path().join(name);
        for dir in ["stata19/ado/base/z", "work/y", "other"] {
            std::fs::create_dir_all(at(dir)).unwrap();
        }
        let mut session = StataSession::new(at("work"));
        let script = "sysdir set PLUS p\nsysdir set PERSONAL q\nsysdir set OLDPLACE q\n\
            set obs 2\ngen x = 1\nsave own\nadopath + ../stata19\n\
            adopath + ../stata19/ado/base\nadopath + ../stata19/ado/base/z\nadopath + linked";
        std::fs::write(at("stata19/stata.lic"), "x").unwrap();
        for (link, target) in [
            ("work/linked", "stata19/ado/base/z"),
            ("work/z", "stata19/ado/base/z"),
            ("work/y/yy.dta", "stata19/ado/base/z/zz.dta"),
            ("work/direct.dta", "stata19/ado/base/z/zz.dta"),
            ("work/o", "other"),
            ("work/stray.dta", "other/oo.dta"),
        ] {
            std::os::unix::fs::symlink(at(target), at(link)).unwrap();
        }
        session.run_script(script).unwrap();
        for copy in ["stata19/ado/base/z/zz.dta", "other/oo.dta"] {
            std::fs::copy(at("work/own.dta"), at(copy)).unwrap();
        }
        let policy = crate::session::WorkspaceRootPolicy::confined(at("work")).unwrap();
        for (policy, listed, codes) in [
            (None, "oo.dta     own.dta    stray.dta\n", "601 601 0 0 0 "),
            (Some(policy), "own.dta\n", "601 601 603 601 603 "),
        ] {
            if let Some(policy) = policy {
                session.set_workspace_policy(policy);
            }
            session.take_output();
            session.run_script("sysuse dir, all").unwrap();
            assert_eq!(session.take_output(), listed);
            let script = "foreach file in zz yy direct oo stray {\ncapture sysuse `file', clear\n\
                display _rc \" \" _continue\n}";
            session.run_script(script).unwrap();
            assert_eq!(session.take_output(), codes);
        }
    }

    /// Black-box Stata 19.5: `copy, replace` makes a new file, so the target of a link and the other
    /// names of a file keep what they had.
    #[cfg(unix)]
    #[test]
    fn copy_replaces_a_link_and_not_its_target() {
        use std::os::unix::fs::{PermissionsExt as _, symlink};
        for (confined, options) in [(false, ""), (false, " text"), (true, ""), (true, " text")] {
            let tmp = tempfile::tempdir().unwrap();
            let dir = std::fs::canonicalize(tmp.path()).unwrap();
            let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
            for (name, text) in [("new", "new\n"), ("master", "old\n"), ("safe", "old\n")] {
                std::fs::write(dir.join(name), text).unwrap();
            }
            symlink("master", dir.join("link")).unwrap();
            std::fs::hard_link(dir.join("master"), dir.join("hard")).unwrap();
            symlink("safe", dir.join("protected")).unwrap();
            let read_only = std::fs::Permissions::from_mode(0o444);
            std::fs::set_permissions(dir.join("safe"), read_only).unwrap();
            let mut session = StataSession::new(&dir);
            if confined {
                let policy = crate::session::WorkspaceRootPolicy::confined(&dir).unwrap();
                session.set_workspace_policy(policy);
            }
            let mut copy = |to: &str| {
                let done = session.eval(&format!("copy new {to}, replace{options}"));
                done.map_or_else(|err| err.rc(), |_| 0)
            };
            assert_eq!(["link", "hard", "new"].map(&mut copy), [0; 3]);
            assert_eq!(["link", "hard", "new"].map(read), ["new\n"; 3]);
            assert_eq!(read("master"), "old\n");
            assert!(!dir.join("link").is_symlink());
            assert_eq!((copy("protected"), read("safe").as_str()), (608, "old\n"));
            assert_eq!(copy("nowhere/new"), 603);
            assert_eq!([copy(&"n".repeat(250)), copy(&"n".repeat(250))], [0; 2]);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 7);
        }
    }

    /// `copy, replace` puts the file into the folder that the link is in, whatever other links are
    /// there.
    #[cfg(unix)]
    #[test]
    fn copy_over_a_link_stays_in_its_folder() {
        use std::os::unix::fs::symlink;
        for planted in [".", "..", "sub/other", "nowhere", "../granted"] {
            let tmp = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(tmp.path()).unwrap();
            let work = base.join("work");
            std::fs::create_dir_all(work.join("sub")).unwrap();
            for name in ["new", "master", "sub/other", "../granted"] {
                std::fs::write(work.join(name), name).unwrap();
            }
            symlink(planted, work.join(".rustata-copy")).unwrap();
            symlink("master", work.join("link")).unwrap();
            symlink("../granted", work.join("to_granted")).unwrap();
            symlink("../master", work.join("sub/link")).unwrap();
            let mut session = StataSession::new(&work);
            let policy = crate::session::WorkspaceRootPolicy::confined(&work).unwrap();
            session.set_workspace_policy(policy);
            session.grant_workspace_file(&base.join("granted")).unwrap();
            for to in ["link", "sub/link", "to_granted"] {
                session.eval(&format!("copy new {to}, replace")).unwrap();
                assert!(!work.join(to).is_symlink(), "{to}");
                assert_eq!(std::fs::read(work.join(to)).unwrap(), b"new");
            }
            for name in ["master", "sub/other", "../granted"] {
                assert_eq!(std::fs::read(work.join(name)).unwrap(), name.as_bytes());
            }
            session.eval("copy new ../granted, replace").unwrap();
            assert_eq!(std::fs::read(base.join("granted")).unwrap(), b"new");
            assert!(session.eval("copy new ../other, replace").is_err());
            let count = |dir: &Path| std::fs::read_dir(dir).unwrap().count();
            assert_eq!((count(&base), count(&work.join("sub"))), (2, 2));
        }
    }

    /// `file/` is no name for a file (black-box Stata 19.5: r(603)).
    #[cfg(unix)]
    #[test]
    fn copy_to_a_file_with_a_slash_is_refused() {
        use std::os::unix::fs::{PermissionsExt as _, symlink};
        for confined in [false, true] {
            let tmp = tempfile::tempdir().unwrap();
            let dir = std::fs::canonicalize(tmp.path()).unwrap();
            for name in ["new", "old", "safe"] {
                std::fs::write(dir.join(name), name).unwrap();
            }
            let read_only = std::fs::Permissions::from_mode(0o444);
            std::fs::set_permissions(dir.join("safe"), read_only).unwrap();
            symlink("old", dir.join("link")).unwrap();
            symlink("safe", dir.join("safe_link")).unwrap();
            let mut session = StataSession::new(&dir);
            if confined {
                let policy = crate::session::WorkspaceRootPolicy::confined(&dir).unwrap();
                session.set_workspace_policy(policy);
            }
            for to in ["old", "safe", "link", "safe_link", "missing"] {
                for end in ["/\"", "/.\"", "/\", replace"] {
                    let refused = session.eval(&format!("copy new \"{to}{end}"));
                    assert_eq!(refused.unwrap_err().rc(), 603, "{to}{end}");
                }
            }
            for name in ["old", "safe"] {
                assert_eq!(std::fs::read_to_string(dir.join(name)).unwrap(), name);
            }
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 5);
        }
    }

    #[test]
    fn filter_escapes_decode() {
        assert_eq!(
            decode_filter_pattern(r"a\n\r\t\BS\Q\LQ\RQ\U\W\M\$\065d\41h").unwrap(),
            b"a\n\r\t\\\"`'\n\r\n\r$AA".to_vec()
        );
        assert_eq!(decode_filter_pattern(r"\x").unwrap_err().rc(), 198);
    }

    #[test]
    fn release_of_header() {
        assert_eq!(
            dta_release_of(b"<stata_dta><header><release>117</release>"),
            Some(117)
        );
        assert_eq!(dta_release_of(&[115, 2, 1]), Some(115));
    }

    fn insheet_table(text: &[u8], delimiter: u8) -> InsheetTable {
        InsheetTable::parse(text.to_vec(), delimiter, &CancelToken::new()).unwrap()
    }

    fn texts(table: &InsheetTable) -> Vec<Vec<(&str, bool, usize)>> {
        (0..table.n_rows())
            .map(|row| {
                let fields = table.row_ends.span(row);
                (fields.clone())
                    .map(|i| {
                        let field = table.field(row, i - fields.start);
                        let text = std::str::from_utf8(field.text).unwrap();
                        (text, table.quoted[i], field.width)
                    })
                    .collect()
            })
            .collect()
    }

    /// The columns of all rows
    fn insheet_columns(table: &InsheetTable) -> Vec<ColumnData> {
        let (rows, cancel) = (0..table.n_rows(), CancelToken::new());
        let mut columns = table.numeric_columns(rows.clone(), false, &cancel).unwrap();
        table
            .add_string_columns(rows, &mut columns, &cancel)
            .unwrap();
        columns.into_iter().flatten().collect()
    }

    #[test]
    fn insheet_records_follow_stata_quote_machine_and_remember_quotes() {
        // Verified against live Stata 19.5 `insheet, comma nonames`: an opening `"` anywhere
        // outside quotes clears prior field bytes (including BOM/spaces/prefix text), a closing
        // `"` returns to unquoted mode, and `\n`/`\r\n` inside quotes becomes `' '`.
        let records = insheet_table(
            b"a, b ,\"c,d\"\r\n\n\"x\"\"y\",\" q \"z,e\"f\n\"multi\nline\",\"\",last",
            b',',
        );
        assert_eq!(
            texts(&records),
            vec![
                vec![("a", false, 1), ("b", false, 3), ("c,d", true, 3)],
                vec![("y", true, 1), (" q z", true, 4), ("f multi", true, 7)],
                vec![(",last", true, 5)],
            ]
        );
        let records_closed = insheet_table(
            b"\xEF\xBB\xBF\"id\",abc\"def\"ghi,\"foo\"bar\"baz\"\r\n\"multi\r\n\r\nline\",\"\",last",
            b',',
        );
        assert_eq!(
            texts(&records_closed),
            vec![
                vec![("id", true, 2), ("defghi", true, 6), ("baz", true, 3)],
                vec![("multi line", true, 10), ("", true, 0), ("last", false, 4)],
            ]
        );
        // Header non-ASCII UTF-8 detection excludes raw invalid Latin-1 bytes (`0xE9`) and
        // discards pre-quote BOM bytes before checking valid multibyte UTF-8.
        let headers = insheet_table(
            b"\xEF\xBB\xBFID,\xEF\xBB\xBF\"ID\",caf\xC3\xA9ID,caf\xE9ID,\xEF\xBB\xBFcaf\xE9ID",
            b',',
        );
        let derived: Vec<Option<String>> = (0..headers.n_cols)
            .map(|col| headers.field(0, col).text)
            .map(|text| insheet_name(text, false, has_valid_non_ascii_utf8(text)))
            .collect();
        assert_eq!(
            derived,
            vec![
                Some("ID".to_string()),
                Some("id".to_string()),
                Some("caf\u{00E9}ID".to_string()),
                Some("cafid".to_string()),
                Some("cafID".to_string()),
            ]
        );
        assert_eq!(
            texts(&insheet_table(b"a,", b',')),
            vec![vec![("a", false, 1), ("", false, 0)]]
        );
        assert_eq!(insheet_table(b"\n\r\n", b',').n_rows(), 0);
        assert_eq!(
            texts(&insheet_table(b"a\tb c\n", b'\t')),
            vec![vec![("a", false, 1), ("b c", false, 3)]]
        );
    }

    #[test]
    fn insheet_numbers_keep_extended_missing_tags() {
        let number = |s: &str| insheet_number(insheet_table(s.as_bytes(), b',').field(0, 0).text);
        let quoted = |s: &str| number(&format!("\"{s}\""));
        for (letter, tag) in ('a'..='z').zip([
            StataMissing::A,
            StataMissing::B,
            StataMissing::C,
            StataMissing::D,
            StataMissing::E,
            StataMissing::F,
            StataMissing::G,
            StataMissing::H,
            StataMissing::I,
            StataMissing::J,
            StataMissing::K,
            StataMissing::L,
            StataMissing::M,
            StataMissing::N,
            StataMissing::O,
            StataMissing::P,
            StataMissing::Q,
            StataMissing::R,
            StataMissing::S,
            StataMissing::T,
            StataMissing::U,
            StataMissing::V,
            StataMissing::W,
            StataMissing::X,
            StataMissing::Y,
            StataMissing::Z,
        ]) {
            let text = format!(".{letter}");
            assert_eq!(number(&text), Some(StataNum::Missing(tag)));
            assert_eq!(number(&format!("  {text} ")), Some(StataNum::Missing(tag)));
            assert_eq!(quoted(&text), Some(StataNum::Missing(tag)));
            assert_eq!(quoted(&format!(" {text}")), None);
            assert_eq!(number(&text.to_ascii_uppercase()), None);
        }
        for text in [".aa", "-.a", "+.a", "._", ".a.", ".a1", ". a", "..", "NA"] {
            assert_eq!(number(text), None, "{text}");
        }
        assert_eq!(number("."), Some(StataNum::Missing(StataMissing::Dot)));
        assert_eq!(number(" "), Some(StataNum::Missing(StataMissing::Dot)));
        assert_eq!(quoted(" 7"), Some(StataNum::Finite(7.0)));
        assert_eq!(quoted("7 "), None);
        assert_eq!(quoted("  "), None);
        assert_eq!(quoted(" ."), None);
        assert_eq!(quoted(""), Some(StataNum::Missing(StataMissing::Dot)));
        assert_eq!(number("1d2"), Some(StataNum::Finite(100.0)));
        assert_eq!(number(".e"), Some(StataNum::Missing(StataMissing::E)));
        assert_eq!(number(".d"), Some(StataNum::Missing(StataMissing::D)));
    }

    #[test]
    fn insheet_header_rule_counts_blank_but_not_missing_values_as_text() {
        let has_header = |s: &str| {
            let table = insheet_table(s.as_bytes(), b',');
            let data = table.numeric_columns(1..table.n_rows(), false, &CancelToken::new());
            insheet_has_header(&table, &data.unwrap())
        };
        // The review's repro: `.a` in the data keeps `x` as a header.
        assert!(has_header("x\n1\n.a\n"));
        assert!(has_header("x\n.a\n.b\n.\n"));
        // `.` and `.a` in the first row are values, a blank first-row field is text.
        assert!(!has_header(".\n1\n"));
        assert!(!has_header(".a\n1\n"));
        assert!(!has_header(".a,.b\n1,2\n"));
        assert!(has_header(",\n1,2\n"));
        // Text data keeps the first row as data.
        assert!(!has_header("x\n.a\nabc\n"));
        assert!(!has_header("x\n.A\n1\n"));
    }

    #[test]
    fn insheet_string_columns_cut_missing_cells_to_the_width() {
        let columns = insheet_columns(&insheet_table(b"b,1\n.a,2\n .z ,3\nbb  ,.\n", b','));
        let ColumnData::Str(col) = &columns[0] else {
            panic!("a text column is a string column");
        };
        assert_eq!(
            col.width(),
            4,
            "an unquoted cell widens by its untrimmed length"
        );
        let values: Vec<String> = col
            .iter()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .collect();
        assert_eq!(values, ["b", ".a", ".z", "bb"]);
        let narrow = insheet_columns(&insheet_table(b"b\n.a\n", b','));
        let ColumnData::Str(col) = &narrow[0] else {
            panic!("a text column is a string column");
        };
        assert_eq!(col.width(), 1);
        let values: Vec<String> = col
            .iter()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .collect();
        assert_eq!(values, ["b", "."]);
    }
}
