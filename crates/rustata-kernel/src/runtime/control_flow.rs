//! Control flow: brace blocks (`foreach`, `forvalues`, `while`, `if`/`else if`/`else`, and
//! `quietly`/`capture`/`noisily` blocks), single-line `if`/`else`, `continue [, break]`, nested
//! scripts (`do`, `run`, `include`), `args`, `error`, and `preserve`/`restore`.
//!
//! A do-file or program is read line by line ([`LineStream`]): what an `if`, prefix or `frame`
//! block holds runs as it is read. A loop body is collected first as raw (unexpanded) items, so its
//! macros expand freshly on every iteration.

use std::borrow::Cow;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::commands::{abbreviated_variable_index, is_valid_stata_name_syntax};
use crate::dataset::StataNum;
use crate::session::{
    ProgramClass, RestoreMode, SessionError, StataScalar, StataSession, UserProgram,
    format_macro_number,
};

use crate::estimation::fvcmd::{check_raw_blanks, unabbreviated_terms};
use crate::estimation::postest::matching_close;

use super::expr::{eval_scalar_expr, parse_expr};
use super::macros::{expand_line_mut_cow, unquoted_elements};
use super::source::{SourceCursor, SourceItem, is_valid_stata_name, program_define_name};
use super::stmt_cache::line_plan::{Filled, Header, HeaderPlan, forget_text};
use super::stmt_cache::{CachedStmtSlot, try_exec_cached, validate_num_atom};
use super::{
    ExecCtx, Flow, PrefixKind, ends_with_operator, execute_expanded, execute_source_at_depth,
    execute_statement, expand_statement, failed_command, peel_prefixes, with_prefixes,
};

/// A stream of source items a brace block can be collected from.
pub(crate) trait ItemSource {
    fn next_item(&mut self) -> Result<Option<SourceItem>, SessionError>;
}

impl ItemSource for SourceCursor {
    fn next_item(&mut self) -> Result<Option<SourceItem>, SessionError> {
        Self::next_item(self)
    }
}

/// The lines of a do-file or program while it runs. Black-box Stata 19.5 reads them
/// one by one: `{` opens a block once its header holds, the next `}` closes the innermost one, and
/// what a false `if` or an error under `capture` leaves of a block is skipped by its raw text. So a
/// header that fails under `capture` opens nothing: its lines run, and its `}` closes the block
/// around it.
#[derive(Clone)]
pub(crate) struct LineStream {
    source: Lines,
    /// On the first call of a program.
    first_call: Option<FirstCall>,
    /// The lines in place of `source` once that call has a long loop that runs line by line.
    stored: OnceCell<Lines>,
    /// What the lines of such a loop remember while it runs.
    known: RefCell<Option<Rc<KnownLines>>>,
    /// Lines to read before those of `source`.
    unread: RefCell<VecDeque<SourceItem>>,
    /// Number of blocks opened and not closed yet.
    open: Cell<usize>,
    /// Whether the block that is skipped next is a loop straight from a do-file, and the number of
    /// open blocks around the one behind whose braces text may follow ([`tolerates_text`]).
    skipped: Cell<(bool, Option<usize>)>,
    /// Every line read, for the transcript.
    record: Option<RefCell<Vec<SourceItem>>>,
    /// Whether these are the lines of a do-file, where `input` finds its rows.
    of_do_file: bool,
}

#[derive(Clone)]
struct FirstCall {
    program: Arc<StoredProgram>,
    /// How many of its lines were read.
    read: Cell<usize>,
    /// The passes of the loop that starts here.
    passes: Cell<u8>,
}

/// After so many passes of a loop that runs line by line, the first call of a program reads all lines
/// that are left, to remember what they do. For a short loop at the start of a long program that costs
/// more than it saves.
const PASSES_BEFORE: u8 = 16;

/// After so many calls of a program its lines outside of loops remember what they do.
const CALLS_BEFORE: u8 = 3;

/// After so many calls it is clear which of them have anything to remember.
const CALLS_TO_LEARN: u8 = 16;

/// As the number of calls: none of its lines has.
const NOTHING_KNOWN: u8 = u8::MAX;

#[derive(Clone)]
enum Lines {
    /// Read from the text, one by one.
    Text(RefCell<SourceCursor>),
    /// Those of a program, read at an earlier call, and the number of the next one.
    Stored(Arc<StoredProgram>, Cell<usize>),
}

/// A program of the session, with its lines as an earlier call read them. Its text never changes,
/// and what was read of it goes when the program does.
pub struct StoredProgram {
    program: UserProgram,
    /// How often it was called before, up to [`CALLS_TO_LEARN`] and one more, or [`NOTHING_KNOWN`]. The
    /// first call reads the text as it runs: most programs of a large `.ado` file are called once or
    /// never, and end before their last line.
    calls: AtomicU8,
    lines: OnceLock<Vec<Result<SourceItem, SessionError>>>,
    /// Its loops that ran, by the number of their first line. One that is running is not here.
    loops: Mutex<HashMap<usize, StoredLoop>>,
    /// The same for the loops that run line by line.
    known: Mutex<HashMap<usize, KnownCells>>,
    /// The same for its lines outside of loops. A call that runs beside or inside another one finds
    /// nothing here.
    own: Mutex<Option<KnownCells>>,
}

struct StoredLoop {
    plan: RefCell<HeaderPlan>,
    body: Vec<BlockItem>,
    /// The number of the line behind its `}`.
    end: usize,
}

impl StoredProgram {
    pub(crate) fn new(program: UserProgram) -> Self {
        Self {
            program,
            calls: AtomicU8::new(0),
            lines: OnceLock::new(),
            loops: Mutex::default(),
            known: Mutex::default(),
            own: Mutex::default(),
        }
    }

    /// The `lines` of a loop as those of a program without a name.
    fn of_lines(lines: Vec<SourceItem>) -> Self {
        let program = Self::new(UserProgram {
            name: String::new(),
            class: ProgramClass::default(),
            delimit_semicolon: false,
            source_name: String::new(),
            definition_line: 0,
            lines: Vec::new(),
        });
        Self {
            lines: OnceLock::from(lines.into_iter().map(Ok).collect::<Vec<_>>()),
            ..program
        }
    }

    fn cursor(&self) -> SourceCursor {
        let lines = self.program.lines.iter();
        let text: Vec<&str> = lines.map(|line| line.raw_source.as_str()).collect();
        let program = &self.program;
        SourceCursor::with_delimit(&program.name, &text.join("\n"), program.delimit_semicolon)
    }

    /// What its lines remember, for a call after `calls` others.
    fn own_lines(&self, calls: u8) -> Option<KnownLines> {
        let lines = match calls {
            ..CALLS_BEFORE | NOTHING_KNOWN => return None,
            CALLS_BEFORE => self.lines().iter().map(|_| OnceCell::new()).collect(),
            _ => self.own.lock().ok()?.take()?,
        };
        Some(KnownLines {
            first: 0,
            lines,
            end: Cell::new(0),
            is_loop: false,
            around: None,
        })
    }

    /// Leave what its lines remember to later calls, unless that is nothing for each of them.
    fn keep_own_lines(&self, lines: KnownCells) {
        let mut known = lines.iter().filter_map(OnceCell::get);
        if self.calls.load(Ordering::Relaxed) > CALLS_TO_LEARN
            && known.all(|line| matches!(**line, KnownLine::Other))
        {
            self.calls.store(NOTHING_KNOWN, Ordering::Relaxed);
        } else if let Ok(mut own) = self.own.lock() {
            *own = Some(lines);
        }
    }

    fn lines(&self) -> &[Result<SourceItem, SessionError>] {
        self.lines.get_or_init(|| {
            let mut cursor = self.cursor();
            std::iter::from_fn(|| cursor.next_item().transpose()).collect()
        })
    }
}

impl std::ops::Deref for StoredProgram {
    type Target = UserProgram;

    fn deref(&self) -> &UserProgram {
        &self.program
    }
}

impl std::fmt::Debug for StoredProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.program.fmt(f)
    }
}

/// The lines of a loop that runs line by line, because it depends on a macro whether one of them opens
/// a block ([`is_unsure`]): what the items of any other loop remember, from line `first` on. Or those
/// of a whole program.
pub(super) struct KnownLines {
    first: usize,
    lines: KnownCells,
    /// The line behind the last one that anything may be known of.
    end: Cell<usize>,
    is_loop: bool,
    /// Those of the program around this loop.
    around: Option<Rc<Self>>,
}

/// What is remembered of the line that a stream reads next, and whether it is in a loop.
pub(super) struct NextLine<'a>(&'a OnceCell<Box<KnownLine>>, bool);

impl KnownLines {
    pub(super) fn next(&self, stream: &LineStream) -> Option<NextLine<'_>> {
        let at = stream.stored_line();
        let at = at.filter(|_| stream.unread.borrow().is_empty())?;
        let at = at.checked_sub(self.first)?;
        let line = self.lines.get(at)?;
        self.end.set(self.end.get().max(at + 1));
        Some(NextLine(line, self.is_loop))
    }

    /// The lines without what depends on the data and the settings of a run.
    fn into_lines(mut self) -> KnownCells {
        let used = &mut self.lines[..self.end.get()];
        for line in used.iter_mut().filter_map(OnceCell::get_mut) {
            line.forget(self.is_loop);
        }
        self.lines
    }
}

impl NextLine<'_> {
    /// Run the line, whose text is `raw`, or return `None`, with nothing done, where [`exec_line`]
    /// has to.
    pub(super) fn exec(
        &self,
        session: &mut StataSession,
        ctx: ExecCtx<'_>,
        stream: &LineStream,
        line_number: usize,
        raw: &str,
    ) -> Option<Result<Flow, SessionError>> {
        let Self(line, is_loop) = self;
        let known = line.get_or_init(|| Box::new(KnownLine::new(raw.trim(), *is_loop)));
        exec_known_line(session, ctx, stream, line_number, raw, known)
    }
}

type KnownCells = Vec<OnceCell<Box<KnownLine>>>;

/// What is remembered of a line. Each form does what [`exec_line`] does, or leaves the line to it
/// before anything has happened.
enum KnownLine {
    /// Without a brace of its own, so that it opens a block only with one from a macro.
    Statement(RefCell<CachedStmtSlot>),
    /// `if exp {`, `else if exp {` or `else {`.
    Branch(RefCell<HeaderPlan>),
    /// Any other header with macros, and the text that they made of it last, with whether that
    /// opens a block that is no loop.
    Header(Filled, RefCell<(String, bool)>),
    /// Any other line.
    Other,
}

impl KnownLine {
    /// Outside of a loop only what later calls can use is worth remembering.
    fn new(line: &str, is_loop: bool) -> Self {
        if super::mata_runtime::is_block_statement(line) {
            return Self::Other;
        }
        let Some(open) = find_top_level_open_brace(line) else {
            let slot = if is_loop {
                Some(CachedStmtSlot::uncompiled())
            } else {
                CachedStmtSlot::lasting(line)
            };
            return slot.map_or(Self::Other, |slot| Self::Statement(RefCell::new(slot)));
        };
        if open + 1 != line.len() {
            return Self::Other;
        }
        let word = leading_word(peel_prefixes(&line[..open]).1).0;
        if matches!(word, "if" | "else") {
            return Self::Branch(RefCell::default());
        }
        // A loop is no plain block, whatever its macros hold.
        if is_block_only_command(word) {
            return Self::Other;
        }
        Filled::new(line).map_or(Self::Other, |filled| {
            Self::Header(filled, RefCell::default())
        })
    }

    /// Drop what depends on the data and the settings of a run, and its long texts.
    fn forget(&mut self, is_loop: bool) {
        match self {
            // The plan did not fit: outside of a loop nothing else is remembered.
            Self::Statement(cache) if !is_loop && !cache.borrow().is_lasting() => {
                *self = Self::Other;
            }
            Self::Statement(cache) => cache.get_mut().forget(),
            Self::Branch(plan) => plan.get_mut().forget(),
            Self::Header(_, last) => forget_text(&mut last.get_mut().0),
            Self::Other => {}
        }
    }
}

/// Whether `line`, a header without macros in stored code, opens a block that is neither a loop nor
/// behind an `else`, by the rules from version 8 on.
fn opens_plain_block(line: &str) -> bool {
    let at = guarded(line, false);
    let word = leading_word(peel_prefixes(line).1).0;
    find_top_level_open_brace(line).is_some_and(|open| open + 1 == line.len())
        && !(word.eq_ignore_ascii_case("else") || at.loops() || at.legacy)
        && classify_any_line(line, false, true).is_some()
}

impl LineStream {
    pub(crate) fn new(source: SourceCursor, record: bool) -> Self {
        Self::from_lines(Lines::Text(RefCell::new(source)), record)
    }

    /// The lines of `program` for a call. Under a name that is not valid they are those of a
    /// do-file ([`in_stored_code`]), where the lines behind a `program define` are its text.
    pub(crate) fn of_program(program: &Arc<StoredProgram>) -> Self {
        let calls = program.calls.load(Ordering::Relaxed);
        if calls <= CALLS_TO_LEARN {
            program.calls.store(calls + 1, Ordering::Relaxed);
        }
        let is_stored = is_valid_stata_name(&program.name);
        let lines = if calls > 0 && is_stored {
            let lines = Lines::Stored(Arc::clone(program), Cell::new(0));
            Self {
                known: RefCell::new(program.own_lines(calls).map(Rc::new)),
                ..Self::from_lines(lines, false)
            }
        } else {
            Self {
                first_call: is_stored.then(|| FirstCall {
                    program: Arc::clone(program),
                    read: Cell::new(0),
                    passes: Cell::new(0),
                }),
                ..Self::new(program.cursor(), false)
            }
        };
        lines.of_command()
    }

    /// These lines as those of a program or of Mata's `stata()`.
    pub(crate) fn of_command(self) -> Self {
        Self {
            of_do_file: false,
            ..self
        }
    }

    fn from_lines(source: Lines, record: bool) -> Self {
        Self {
            source,
            first_call: None,
            stored: OnceCell::new(),
            known: RefCell::default(),
            unread: RefCell::default(),
            open: Cell::new(0),
            skipped: Cell::default(),
            record: record.then(RefCell::default),
            of_do_file: true,
        }
    }

    fn of(lines: Vec<SourceItem>) -> Self {
        let lines = Arc::new(StoredProgram::of_lines(lines));
        Self::from_lines(Lines::Stored(lines, Cell::new(0)), false)
    }

    fn lines(&self) -> &Lines {
        self.stored.get().unwrap_or(&self.source)
    }

    /// One more pass of the loop that begins at `start`, where the lines are now.
    fn count_pass(&self, start: &Self) {
        let Some(FirstCall {
            program,
            read,
            passes,
        }) = &start.first_call
        else {
            return;
        };
        if passes.get() == PASSES_BEFORE {
            return;
        }
        let is_stored = self.stored.get().is_some();
        passes.set(if is_stored {
            PASSES_BEFORE
        } else {
            passes.get() + 1
        });
        if passes.get() == PASSES_BEFORE {
            let lines = || Lines::Stored(Arc::clone(program), read.clone());
            self.stored.get_or_init(lines);
            self.know_lines();
        }
    }

    /// What the lines of the loop or the program that is running remember.
    pub(super) fn known_lines(&self) -> Option<Rc<KnownLines>> {
        self.known.borrow().clone()
    }

    fn knows_loop(&self) -> bool {
        self.known
            .borrow()
            .as_ref()
            .is_some_and(|known| known.is_loop)
    }

    /// Remember what the lines from here on do, for the passes of a loop that runs line by line, unless
    /// a loop around it does so already.
    fn know_lines(&self) {
        if self.knows_loop() {
            return;
        }
        let Lines::Stored(program, at) = self.lines() else {
            return;
        };
        let first = at.get();
        let known = program.known.lock().ok();
        let mut lines = known
            .and_then(|mut known| known.remove(&first))
            .unwrap_or_default();
        let end = Cell::new(lines.len());
        lines.resize_with(program.lines().len() - first, OnceCell::new);
        let around = self.known.take();
        self.known.replace(Some(Rc::new(KnownLines {
            first,
            lines,
            end,
            is_loop: true,
            around,
        })));
    }

    /// Leave what the lines of a loop remember to later calls.
    fn keep_lines(&self) {
        if !self.knows_loop() {
            return;
        }
        let known = self.known.take().and_then(Rc::into_inner);
        if let (Some(mut known), Lines::Stored(program, _)) = (known, self.lines()) {
            self.known.replace(known.around.take());
            let (first, end) = (known.first, known.end.get());
            let mut lines = known.into_lines();
            lines.truncate(end);
            if let Ok(mut all) = program.known.lock() {
                all.insert(first, lines);
            }
        }
    }

    /// The source text of the lines read since the last call (when recorded).
    pub(crate) fn take_text(&self) -> String {
        let lines = self.record.as_ref().map(RefCell::take).unwrap_or_default();
        let text = lines.into_iter().map(|item| match item {
            SourceItem::Statement { text, .. } => text,
            SourceItem::DefineProgram(program) => program.render_definition(),
        });
        text.collect::<Vec<_>>().join("\n")
    }

    pub(crate) fn next(&self) -> Result<Option<Cow<'_, SourceItem>>, SessionError> {
        if let Some(item) = self.unread.borrow_mut().pop_front() {
            return Ok(Some(Cow::Owned(item)));
        }
        let item = match self.lines() {
            Lines::Text(source) => {
                let item = source.borrow_mut().next_item();
                if let (Some(call), Err(_) | Ok(Some(_))) = (&self.first_call, &item) {
                    call.read.set(call.read.get() + 1);
                }
                item?.map(Cow::Owned)
            }
            Lines::Stored(program, at) => match program.lines().get(at.get()) {
                Some(line) => {
                    at.set(at.get() + 1);
                    Some(Cow::Borrowed(line.as_ref().map_err(Clone::clone)?))
                }
                None => None,
            },
        };
        if let (Some(record), Some(item)) = (&self.record, &item) {
            record.borrow_mut().push(item.clone().into_owned());
        }
        Ok(item)
    }

    /// The next line as a row of data ([`SourceCursor::next_row`]).
    fn next_row(&self) -> Result<Option<String>, SessionError> {
        if let Some(SourceItem::Statement { text, .. }) = self.unread.borrow_mut().pop_front() {
            return Ok(Some(text));
        }
        let Lines::Text(source) = self.lines() else {
            return Ok(None);
        };
        let row = source.borrow_mut().next_row()?;
        if let (Some(record), Some(row)) = (&self.record, &row) {
            record.borrow_mut().push(SourceItem::Statement {
                line_number: 0,
                text: row.clone(),
            });
        }
        Ok(row)
    }

    /// The body of the loop whose lines come next, if an earlier call left it, with the stream
    /// moved behind them.
    fn take_loop(&self) -> Option<(RefCell<HeaderPlan>, Vec<BlockItem>)> {
        let Lines::Stored(program, at) = self.lines() else {
            return None;
        };
        let known = program.loops.lock().ok()?.remove(&at.get())?;
        at.set(known.end);
        Some((known.plan, known.body))
    }

    /// Leave the `plan` and the `body` of the loop from `start` up to line `end` to later calls,
    /// without what its statements remember of this one.
    fn keep_loop(
        &self,
        start: &Self,
        end: Option<usize>,
        mut plan: RefCell<HeaderPlan>,
        mut body: Vec<BlockItem>,
    ) {
        if let (Lines::Stored(program, _), Some(end)) = (start.lines(), end)
            && let Some(first) = start.stored_line()
            && let Ok(mut loops) = program.loops.lock()
        {
            plan.get_mut().forget();
            forget_plans(&mut body);
            loops.insert(first, StoredLoop { plan, body, end });
        }
    }

    /// The number of the next line of a program read before.
    fn stored_line(&self) -> Option<usize> {
        match self.lines() {
            Lines::Stored(_, at) => Some(at.get()),
            Lines::Text(_) => None,
        }
    }

    /// Go back to where the lines were when `start` was copied from them.
    fn go_to(&self, start: &Self) {
        match (self.lines(), start.lines()) {
            (Lines::Text(source), Lines::Text(text)) => {
                source.replace(text.borrow().clone());
                if let (Some(call), Some(start)) = (&self.first_call, &start.first_call) {
                    call.read.set(start.read.get());
                }
            }
            (Lines::Stored(_, at), Lines::Stored(_, start)) => at.set(start.get()),
            (Lines::Stored(_, at), Lines::Text(_)) if start.first_call.is_some() => {
                // A loop inside the one from `start` has read the lines that were left.
                let read = start.first_call.as_ref().map(|call| call.read.get());
                at.set(read.unwrap_or_default());
            }
            _ => unreachable!("`start` is a copy of this stream"),
        }
        self.unread.replace(start.unread.borrow().clone());
        self.open.set(start.open.get());
        if let (Some(record), Some(lines)) = (&self.record, &start.record) {
            record.replace(lines.borrow().clone());
        }
    }

    /// Define the program whose `header` is the line that is running.
    fn define(&self, session: &mut StataSession, header: &str) -> Result<(), SessionError> {
        let Lines::Text(source) = self.lines() else {
            return Err(SessionError::not_implemented(header));
        };
        let program = source.borrow_mut().define_program(header);
        let program = program.map_err(|_| SessionError::runtime(612, "unexpected end of file"))?;
        if let Some(record) = &self.record {
            // The line itself is there already.
            let definition = program.render_definition();
            let mut lines: Vec<&str> = definition.split('\n').collect();
            lines.remove(usize::from(program.delimit_semicolon));
            record.borrow_mut().push(SourceItem::Statement {
                line_number: 0,
                text: lines.join("\n"),
            });
        }
        session.register_program(program)
    }

    /// Skip to the end of every block opened since there were `depth` of them; `false` when the
    /// lines run out first, unless the block [`tolerates_text`]. After an error under `capture`
    /// (`failed`), text may follow the brace of a block that is open already if it comes next, or
    /// right behind the brace of another one.
    fn skip_to(&self, depth: usize, stored: bool, failed: bool) -> Result<bool, SessionError> {
        let mut result = Ok(true);
        let (counted, inside) = self.skipped.take();
        let mut next_closes = failed;
        // For each block opened on the way: is it (in) a loop straight from a do-file, which is
        // skipped by counting its braces (`} else {` leaves it open), and may text follow its `}`?
        let mut blocks: Vec<(bool, bool)> = Vec::new();
        while self.open.get() > depth {
            let item = self.next();
            let text = match item.as_ref().map(Option::as_deref) {
                Ok(Some(SourceItem::Statement { text, .. })) => text,
                Ok(None) if counted => return Err(unclosed_text()),
                Ok(None) => {
                    self.open.set(depth);
                    return result.map(|_| inside == Some(depth));
                }
                // A program, or a line that would be an error if it ran.
                Ok(Some(SourceItem::DefineProgram(_))) | Err(_) => continue,
            };
            let line = text.trim();
            let closes = line.starts_with('}');
            let outer = (counted, inside.is_some_and(|open| self.open.get() > open));
            let (counted, tolerant) = blocks.last().copied().unwrap_or(outer);
            let net = if counted {
                net_braces(line)
            } else {
                -i32::from(closes)
            };
            if (closes || net < 0) && line != "}" && !tolerant && !next_closes {
                result = Err(text_behind_brace());
            }
            next_closes = failed && closes && blocks.is_empty();
            for _ in net..0 {
                self.open.set(self.open.get() - 1);
                blocks.pop();
                if self.open.get() == depth || !blocks.last().unwrap_or(&outer).0 {
                    break;
                }
            }
            if closes && !counted || net < 0 {
                continue;
            }
            let block = match counted {
                true => Ok((net > 0).then(|| (true, tolerates_text(line)))),
                false => skipped_line_opens(line, stored),
            };
            match block {
                Ok(Some((is_loop, tolerates))) => {
                    let opened = net.max(1) as usize;
                    self.open.set(self.open.get() + opened);
                    let block = (is_loop && !stored, tolerates || tolerant);
                    blocks.resize(blocks.len() + opened, block);
                }
                Ok(None) => {}
                Err(err) => result = Err(err),
            }
        }
        result
    }
}

/// How many blocks `line` opens and leaves open, by its braces outside quotes; negative when it
/// closes more.
fn net_braces(line: &str) -> i32 {
    let mut net = 0;
    visit_outside_quotes(line, |_, byte| {
        net += i32::from(byte == b'{') - i32::from(byte == b'}');
    });
    net
}

impl ItemSource for &LineStream {
    fn next_item(&mut self) -> Result<Option<SourceItem>, SessionError> {
        Ok(self.next()?.map(Cow::into_owned))
    }
}

thread_local! {
    /// The lines of the sources that are running, the innermost one last, and their depths.
    static RUNNING: RefCell<Vec<(usize, Rc<LineStream>)>> = const { RefCell::new(Vec::new()) };
}

/// Leaves what the lines of a program remember to later calls, when dropped.
pub(super) struct ProgramLines<'a>(pub(super) &'a LineStream);

impl Drop for ProgramLines<'_> {
    fn drop(&mut self) {
        let known = self.0.known.take().and_then(Rc::into_inner);
        if let (Some(known), Lines::Stored(program, _)) = (known, self.0.lines())
            && !known.is_loop
        {
            program.keep_own_lines(known.into_lines());
        }
    }
}

/// Makes the lines of a source those that [`begin_definition`] and [`next_row_of_do_file`] read,
/// until dropped.
pub(crate) struct RunningLines;

impl RunningLines {
    pub(crate) fn set(depth: usize, lines: &Rc<LineStream>) -> Self {
        RUNNING.with_borrow_mut(|running| running.push((depth, Rc::clone(lines))));
        Self
    }
}

impl Drop for RunningLines {
    fn drop(&mut self) {
        RUNNING.with_borrow_mut(Vec::pop);
    }
}

/// The next row for `input`, `None` at the end of the file. Black-box Stata 19.5: they are the lines
/// that follow in the do-file, also when a loop, a program or Mata asks for them.
pub(crate) fn next_row_of_do_file() -> Result<Option<String>, SessionError> {
    let lines = RUNNING.with_borrow(|running| {
        let do_file = running.iter().rev().find(|(_, lines)| lines.of_do_file);
        do_file.map(|(_, lines)| Rc::clone(lines))
    });
    lines.map_or(Ok(None), |lines| lines.next_row())
}

/// Run `program define`, whose command line is `header`. Black-box Stata 19.5: it is an ordinary
/// command straight from a do-file, so it works behind `capture`, `if exp` or a macro, and the
/// lines after it are read as the program only when the header holds. Anywhere else it is r(199).
pub(crate) fn begin_definition(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    header: &str,
) -> Result<(), SessionError> {
    let Some(name) = program_define_name(header)? else {
        return Err(SessionError::syntax("program name expected"));
    };
    if session.program(&name).is_some() {
        let message = format!("program {name} already defined");
        return Err(SessionError::runtime(110, message));
    }
    match RUNNING.with_borrow(|running| running.last().cloned()) {
        Some((depth, lines)) if depth == ctx.depth && !in_stored_code(session, ctx) => {
            lines.define(session, header)
        }
        _ => Err(SessionError::not_implemented(header)),
    }
}

fn unclosed_block() -> SessionError {
    SessionError::syntax("unexpected end of file: open brace `{` never closed")
}

/// [`unclosed_block`] where the lines are read before they run.
fn unclosed_text() -> SessionError {
    SessionError::runtime(612, "unexpected end of file: open brace `{` never closed")
}

fn text_behind_brace() -> SessionError {
    SessionError::syntax("`}` must appear alone on its line")
}

/// Whether `line` opens a block where lines are skipped. Black-box Stata 19.5 looks at its raw
/// text: prefixes only, `if` with anything behind it (`if 1 display 1 {`), a loop, `frame ... {`,
/// and an `else` before one of these, but no word that a macro supplies; one glued to the word of
/// a loop, `if` or scope (`whi`x'le 1 {`) just ends it there. Straight from a do-file
/// (not `stored`), `else forvalues ... {` and `version #: forvalues ... {` are r(198) even here, as
/// is text behind the brace of a prefix block (behind an `if` it makes an ordinary line). The
/// result tells whether the block is a loop, and whether it [`tolerates_text`].
fn skipped_line_opens(line: &str, stored: bool) -> Result<Option<(bool, bool)>, SessionError> {
    let (head, junk) = match line.strip_suffix('{') {
        Some(head) => (head, false),
        None => match find_top_level_open_brace(line) {
            Some(brace) => (&line[..brace], true),
            None => return Ok(None),
        },
    };
    let (mut rest, mut captured, mut first, mut in_frame) = (head, false, true, false);
    let valid = loop {
        let (prefixes, tail) = peel_prefixes(rest);
        captured |= prefixes.contains(&PrefixKind::Capture);
        let tail = tail.trim();
        let (word, after) = leading_word(tail);
        let cut = word.split(['`', '$']).next().unwrap_or(word);
        let glued = cut == "if" || is_block_only_command(cut) || is_scope_word(cut);
        match if glued { cut } else { word } {
            "" if junk && in_frame => return Ok(None),
            "" => break !junk,
            "break" => rest = after,
            "else" => {
                first = false;
                rest = after;
            }
            word if is_scope_word(word) => {
                (first, in_frame) = (false, word == "frame");
                let Some((_, command)) = after.split_once(':') else {
                    return Ok((!junk && word == "frame").then_some((false, captured)));
                };
                rest = command;
            }
            "if" => return Ok((!junk).then_some((false, captured))),
            word if is_block_only_command(word) => {
                if stored || !junk && first {
                    return Ok((!junk).then_some((true, captured || !is_while(word))));
                }
                break false;
            }
            _ if tail.starts_with('{') => break false,
            _ => return Ok(None),
        }
    };
    if valid || captured {
        return Ok(valid.then_some((false, captured)));
    }
    Err(SessionError::syntax(format!(
        "invalid block header `{line}`"
    )))
}

/// What the braces of a block hold.
enum Body<'a> {
    /// Items read beforehand: a loop body, or a block at the top level of an `.ado` file. `entered`
    /// is set once the header holds.
    Items {
        items: &'a [BlockItem],
        entered: Cell<bool>,
    },
    /// Lines still to be read, for a loop those behind its `start` on every pass. `text` follows the
    /// brace that opens them.
    Lines {
        stream: &'a LineStream,
        start: Option<&'a LineStream>,
        text: bool,
    },
}

impl Body<'_> {
    /// One more pass of a loop whose lines are where it starts.
    fn count_pass(&self) {
        if let Self::Lines {
            stream,
            start: Some(start),
            ..
        } = self
        {
            stream.count_pass(start);
        }
    }

    /// The header holds: the block is open.
    fn enter(&self) {
        match self {
            Self::Items { entered, .. } => entered.set(true),
            Self::Lines { stream, .. } => stream.open.set(stream.open.get() + 1),
        }
    }

    fn run(&self, session: &mut StataSession, ctx: ExecCtx<'_>) -> Result<Flow, SessionError> {
        match self {
            Self::Items { items, .. } => run_items(session, ctx, items),
            Self::Lines { stream, start, .. } => {
                let Some(start) = start else {
                    return run_lines(session, ctx, stream);
                };
                if stream.open.get() == start.open.get() {
                    stream.go_to(start);
                    self.count_pass();
                    self.enter();
                }
                stream.skipped.take();
                let flow = run_lines(session, ctx, stream)?;
                if matches!(flow, Flow::LoopContinue | Flow::LoopBreak)
                    && !stream.skip_to(start.open.get(), true, false)?
                {
                    return Err(unclosed_block());
                }
                Ok(flow)
            }
        }
    }

    /// Leave the blocks in which a pass of a loop stopped: the next one starts at the first line.
    fn go_back(&self) {
        if let Self::Lines {
            stream,
            start: Some(start),
            ..
        } = self
        {
            stream.open.set(start.open.get());
        }
    }

    /// Skip the block behind an `else` or a condition that does not apply, whose own header is
    /// `inner`, in `stored` code or not. Black-box Stata 19.5: with text behind its own brace,
    /// `if 0 if 1 { text` is a line and opens nothing.
    fn skip(&self, inner: &str, stored: bool) -> Result<Flow, SessionError> {
        let tolerant = tolerates_text(inner);
        match self {
            Self::Items { items, .. } => {
                if !tolerant && matches!(items.last(), Some(BlockItem::TextBehindBrace)) {
                    return Err(text_behind_brace());
                }
            }
            Self::Lines { text: true, .. } if !inner.is_empty() => return Ok(Flow::Normal),
            Self::Lines { stream, .. } => {
                let inside = tolerant.then(|| stream.open.get());
                stream.skipped.set((!stored && starts_loop(inner), inside));
            }
        }
        self.enter();
        Ok(Flow::Normal)
    }
}

/// Whether text may follow the `}` of a block that is skipped: that of a `foreach` or `forvalues`,
/// or of a block behind `capture`.
fn tolerates_text(header: &str) -> bool {
    let (prefixes, rest) = peel_prefixes(header);
    let (word, tail) = leading_word(rest);
    prefixes.contains(&PrefixKind::Capture)
        || !is_while(word) && is_block_only_command(word)
        || word == "else" && tolerates_text(tail)
        || is_scope_word(word) && tail.split_once(':').is_some_and(|x| tolerates_text(x.1))
}

/// [`with_prefixes`] for a block: what `run` leaves of it is skipped under the same prefixes.
fn with_block_prefixes(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    prefixes: &[PrefixKind],
    body: &Body<'_>,
    run: impl FnOnce(&mut StataSession) -> Result<Flow, SessionError>,
) -> Result<Flow, SessionError> {
    let Body::Lines { stream, start, .. } = body else {
        return with_prefixes(session, prefixes, run);
    };
    let depth = stream.open.get();
    let stored = start.is_some() || in_stored_code(session, ctx);
    let flow = with_prefixes(session, prefixes, |session| {
        let flow = run(session)?;
        if flow == Flow::Normal && !stream.skip_to(depth, stored, false)? {
            return Err(unclosed_block());
        }
        Ok(flow)
    })?;
    // `capture` ended the block with an error; a later one in what is skipped takes its place, and
    // ends an outer `capture` that has no error of its own.
    if flow == Flow::Normal
        && let Err(err) = stream.skip_to(depth, stored, true)
    {
        let captures = prefixes.iter().filter(|p| **p == PrefixKind::Capture);
        session.set_last_rc(if captures.count() > 1 { 0 } else { err.rc() });
    }
    if flow != Flow::Normal && prefixes.contains(&PrefixKind::Capture) {
        stream.skipped.set((false, Some(depth)));
    }
    Ok(flow)
}

/// Run the lines of an open block up to the `}` that closes it.
fn run_lines(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    stream: &LineStream,
) -> Result<Flow, SessionError> {
    let legacy = is_legacy_brace_version(session);
    let known = stream.known_lines();
    loop {
        let known = known.as_ref().and_then(|known| known.next(stream));
        let item = stream.next()?.ok_or_else(unclosed_block)?;
        let (line_number, text) = match &*item {
            SourceItem::Statement { line_number, text } => (*line_number, text),
            SourceItem::DefineProgram(program) => {
                let result = session.register_program(program.clone());
                failed_command::note(session, "program", &result);
                result?;
                continue;
            }
        };
        session.check_cancelled()?;
        let line = text.trim();
        if line.starts_with('}') {
            stream.open.set(stream.open.get() - 1);
            if line != "}" && !legacy {
                return Err(text_behind_brace());
            }
            return Ok(Flow::Normal);
        }
        let done = known.and_then(|known| known.exec(session, ctx, stream, line_number, text));
        let result = done.unwrap_or_else(|| exec_line(session, ctx, stream, line_number, text));
        failed_command::note_statement(session, text, &result);
        let flow = result?;
        if flow != Flow::Normal {
            return Ok(flow);
        }
    }
}

/// [`exec_line`] with what is `known` of the line, or `None`, with nothing done, where that has to
/// read it.
fn exec_known_line(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    stream: &LineStream,
    line_number: usize,
    raw: &str,
    known: &KnownLine,
) -> Option<Result<Flow, SessionError>> {
    if let KnownLine::Statement(cache) = known {
        let mut slot = cache.try_borrow_mut().ok()?;
        return try_exec_cached(session, ctx, line_number, raw, &mut slot, Some(stream));
    }
    if is_legacy_brace_version(session) {
        return None;
    }
    let header = raw.trim().strip_suffix('{')?.trim_end();
    match known {
        KnownLine::Branch(plan) => {
            let (prefixes, header) = peel_prefixes(header);
            let tested = plan.try_borrow_mut().ok()?.test_line(header, session)?;
            let body = Body::Lines {
                stream,
                start: None,
                text: false,
            };
            let again = Cell::new(false);
            Some(with_block_prefixes(
                session,
                ctx,
                &prefixes,
                &body,
                |session| exec_tested_block(session, ctx, tested?, header, &body, &again),
            ))
        }
        KnownLine::Header(filled, last) => {
            let text = filled.text(session)?;
            let mut last = last.try_borrow_mut().ok()?;
            if last.0 != text {
                *last = (text, false);
                last.1 = opens_plain_block(&last.0);
            }
            let opens = last.1;
            drop(last);
            opens.then(|| exec_line_block(session, ctx, stream, (header, false, false), None, None))
        }
        KnownLine::Statement(_) | KnownLine::Other => None,
    }
}

/// Run the line `raw` of `stream`, and the block it opens.
pub(crate) fn exec_line(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    stream: &LineStream,
    line_number: usize,
    raw: &str,
) -> Result<Flow, SessionError> {
    let line = raw.trim();
    if super::mata_runtime::is_block_statement(line) {
        return super::mata_runtime::exec_block(session, ctx, raw);
    }
    if let Some(flow) = exec_brace_line(session, ctx, stream, line_number, line, line) {
        return flow;
    }
    match expand_statement(session, raw)? {
        None => Ok(Flow::Normal),
        Some(Cow::Borrowed(raw)) => execute_expanded(session, ctx, line_number, raw),
        Some(Cow::Owned(expanded)) => {
            exec_expanded_line(session, ctx, stream, line_number, line, &expanded)
        }
    }
}

/// Run the line `raw` of `stream`, whose macros made it `expanded`, and the block it opens.
pub(super) fn exec_expanded_line(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    stream: &LineStream,
    line_number: usize,
    raw: &str,
    expanded: &str,
) -> Result<Flow, SessionError> {
    // A macro may supply the header (`` `cond' { ``), but straight from a do-file no loop without
    // an `if exp` before it.
    if expanded.contains('{')
        && let at = guarded(expanded, false)
        && (in_stored_code(session, ctx) || !at.loops() || at.ifs > 0 && !at.repeats())
        && let Some(flow) = exec_brace_line(
            session,
            ctx,
            stream,
            line_number,
            raw.trim(),
            expanded.trim(),
        )
    {
        return flow;
    }
    execute_expanded(session, ctx, line_number, expanded)
}

/// Run the block that `line` opens in `stream` or, below version 8, holds; `written` is that line
/// before a macro supplied its header.
fn exec_brace_line(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    stream: &LineStream,
    line_number: usize,
    written: &str,
    line: &str,
) -> Option<Result<Flow, SessionError>> {
    if !line.contains('{') {
        return None;
    }
    let legacy = is_legacy_brace_version(session);
    let settled = settle(session, line)?;
    let (raw, line) = (line, &*settled);
    // An `else if` that does not apply is skipped, whatever its header holds. From version 8 on only
    // a `{` at the end of its line opens a block, below it one that no `}` follows, and never two.
    let at = guarded(line, legacy);
    let word = leading_word(peel_prefixes(line).1).0;
    let skipped = session.else_skip() && word == "else" && at.ifs > 0;
    let stored = in_stored_code(session, ctx) || skipped;
    let opens = |at: usize, byte| {
        byte == b'{' && find_outside_quotes(&line[at..], |_, byte| byte == b'}').is_none()
    };
    let ends = legacy || line.ends_with('{');
    if skipped && !(ends && find_outside_quotes(line, opens).is_some()) {
        return None;
    }
    if at.is_error(stored) {
        if !line.ends_with('{') {
            return None;
        }
        // Whether or not an `if` or `else` before it applies.
        let prefixes = vec![PrefixKind::Capture; at.captures];
        return Some(with_prefixes(session, &prefixes, |_| {
            Err(SessionError::syntax(format!(
                "invalid block header `{line}`"
            )))
        }));
    }
    let statement = |text| SourceItem::Statement { line_number, text };
    // Skipped code follows the version around it.
    let rules = if skipped { legacy } else { at.legacy };
    let kind = if skipped {
        let header = &line[..find_top_level_open_brace(line)?];
        BraceLine::MultiLine {
            header,
            first_stmt: None,
        }
    } else {
        classify_any_line(line, rules, stored)?
    };
    let loops = at.loops();
    let (BraceLine::SingleLine { header, .. } | BraceLine::MultiLine { header, .. }) = kind;
    let header = match settled {
        // Every pass of a `while` expands its header anew.
        Cow::Borrowed(_) if stored && written != line && at.repeats() => written,
        Cow::Borrowed(_) => header,
        Cow::Owned(_) => raw[..find_top_level_open_brace(raw)?].trim_end(),
    };
    // No macro supplies the word of a loop straight from a do-file.
    if loops && !stored && leading_word(peel_prefixes(header).1).0.contains(['`', '$']) {
        return None;
    }
    match kind {
        BraceLine::SingleLine { body, .. } => {
            let again = loops && !stored;
            let prefixes = peel_prefixes(if again { header } else { "" }).0;
            Some(with_prefixes(session, &prefixes, |session| {
                if again {
                    check_loop_parentheses(header)?;
                }
                let body = (!body.is_empty()).then(|| statement(body));
                let items = compile_block(body.as_slice(), stored || loops, rules)?;
                exec_compiled_block(session, ctx, header, &RefCell::default(), &items, true)
            }))
        }
        BraceLine::MultiLine { first_stmt, .. } => {
            let first = first_stmt.map(statement);
            let legacy = rules.then_some(stored);
            let header = (header, loops, !line.ends_with('{'));
            Some(exec_line_block(session, ctx, stream, header, first, legacy))
        }
    }
}

/// Run the block that `header`, which `loops` or not, opens in `stream`. Below version 8 its lines
/// are read beforehand (`legacy`, which says whether they count as stored code), and the `first` of
/// them may stand behind the brace. From version 8 on `text` there is ignored, or an error.
fn exec_line_block(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    stream: &LineStream,
    (header, loops, text): (&str, bool, bool),
    first: Option<SourceItem>,
    legacy: Option<bool>,
) -> Result<Flow, SessionError> {
    let stored = in_stored_code(session, ctx);
    let word = leading_word(peel_prefixes(header).1).0;
    let do_file = !stored && is_block_only_command(word);
    if legacy.map_or(do_file, |stored| loops && !stored) {
        return exec_do_file_loop(session, ctx, stream, header, first, legacy.is_some());
    }
    let start = (legacy.is_some() || stored && loops).then(|| stream.clone());
    if let Some(start) = &start
        && (legacy.is_some() || !text)
    {
        if let Some(first) = first {
            stream.unread.borrow_mut().push_front(first);
        }
        let (legacy, stored) = (legacy.is_some(), legacy.unwrap_or(true));
        let known = if legacy { None } else { stream.take_loop() };
        let items = match known {
            Some(known) => Some(known),
            None => {
                let read = collect_body(&mut &*stream, loops, legacy, stored);
                let (lines, unsure) = read.map_err(|err| match err.rc() {
                    612 if !legacy => unclosed_block(),
                    _ => err,
                })?;
                let sure = legacy || !unsure;
                sure.then(|| compile_block(&lines, stored, legacy))
                    .transpose()?
                    .map(|items| (RefCell::default(), items))
            }
        };
        if let Some((plan, items)) = items {
            let end = stream.stored_line().filter(|_| !legacy);
            let body = Body::Items {
                items: &items,
                entered: Cell::new(false),
            };
            let flow = exec_block_passes(session, ctx, header, &plan, &body);
            if !entered(&body) && matches!(flow, Ok(Flow::Normal) | Err(_)) {
                // The header failed and opened nothing.
                stream.go_to(start);
            }
            stream.keep_loop(start, end, plan, items);
            return flow;
        }
        stream.go_to(start);
    }
    let is_known = stream.knows_loop();
    if start.is_some() {
        stream.know_lines();
    }
    let start = start.map(|_| stream.clone());
    let body = Body::Lines {
        stream,
        start: start.as_ref(),
        text,
    };
    let flow = exec_block_passes(session, ctx, header, &RefCell::default(), &body);
    drop(start);
    if !is_known {
        stream.keep_lines();
    }
    flow
}

/// Run a loop straight from a do-file. Black-box Stata 19.5 reads the whole loop, up to the line
/// where the braces balance, r(612) without it, and runs that text like a program of its own:
/// `capture foreach` captures twice, so `_rc` ends 0 when the inner one took the error of the body,
/// lines behind the loop (`} else {` ends one) run once, and a clean `exit` ends only the text. Below
/// version 8 (`legacy`) its end closes every block, and `first` may stand behind the brace.
fn exec_do_file_loop(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    stream: &LineStream,
    header: &str,
    first: Option<SourceItem>,
    legacy: bool,
) -> Result<Flow, SessionError> {
    let loop_depth = BEHIND_LOOP;
    let ctx = ExecCtx { loop_depth, ..ctx };
    let flow = with_prefixes(session, &peel_prefixes(header).0, |session| {
        check_loop_parentheses(header)?;
        if !legacy {
            let start = stream.clone();
            let (lines, unsure) = collect_body(&mut &*stream, true, false, false)?;
            if !unsure {
                let items = compile_block(&lines, true, false)?;
                return exec_compiled_block(
                    session,
                    ctx,
                    header,
                    &RefCell::default(),
                    &items,
                    false,
                );
            }
            stream.go_to(&start);
        }
        let mut open = 1;
        if let Some(SourceItem::Statement { text, .. }) = &first {
            open += net_braces(text);
        }
        let mut lines = Vec::new();
        while open > 0 {
            let item = stream.next()?.ok_or_else(unclosed_text)?.into_owned();
            let SourceItem::Statement { text, .. } = &item else {
                // Black-box Stata 19.5: the `end` of a program stops the loop that holds it.
                return Err(SessionError::runtime(1, "--Break--"));
            };
            open += net_braces(text);
            lines.push(item);
        }
        let lines = LineStream::of(lines);
        let mut flow = if legacy {
            let header = (header, true, false);
            exec_line_block(session, ctx, &lines, header, first, Some(true))?
        } else {
            lines.know_lines();
            let body = Body::Lines {
                stream: &lines,
                start: Some(&lines.clone()),
                text: false,
            };
            exec_block_passes(session, ctx, header, &RefCell::default(), &body)?
        };
        while flow == Flow::Normal
            && let Some(item) = lines.next()?
            && let SourceItem::Statement { line_number, text } = &*item
        {
            flow = exec_line(session, ctx, &lines, *line_number, text)?;
        }
        Ok(flow)
    })?;
    Ok(match flow {
        Flow::Exit(0) => Flow::Normal,
        _ => flow,
    })
}

/// Pre-structured item inside a collected brace block (`OPT-12`, `OPT-23`), eliminating
/// per-iteration `SourceItem` cloning, `block_header` reparsing, nested `collect_block`
/// allocations, and repeated command/expression parsing via per-statement plan caching.
pub(crate) enum BlockItem {
    Statement {
        line_number: usize,
        text: String,
        cache: RefCell<CachedStmtSlot>,
    },
    MataBlock {
        raw: String,
    },
    Block {
        header: String,
        plan: RefCell<HeaderPlan>,
        body: Vec<BlockItem>,
        /// Its braces are on one line.
        closed: bool,
    },
    DefineProgram(UserProgram),
    /// The end of a block with text behind its `}`: r(198), once the block has run.
    TextBehindBrace,
}

/// Whether the session's active `version` is `< 8` (pre-Stata 8 legacy brace rules, where
/// single-line `if cond { stmt }`, `header { first_stmt`, and `stmt }` closing braces on the
/// same line as a statement are valid).
pub(crate) fn is_legacy_brace_version(session: &StataSession) -> bool {
    session.version_num() < 8.0
}

/// Classification of a brace-bearing line for block parsing.
pub(crate) enum BraceLine<'a> {
    /// Complete single-line legacy block `header { body }` (balanced on one line).
    SingleLine { header: &'a str, body: String },
    /// Multi-line block opener `header { [first_stmt]`.
    MultiLine {
        header: &'a str,
        first_stmt: Option<String>,
    },
}

/// Find the byte index of the first unquoted, non-`${global}` `{` in `line`.
fn find_top_level_open_brace(line: &str) -> Option<usize> {
    // A macro can make the line very long.
    if !line.contains('{') {
        return None;
    }
    find_outside_quotes(line, |at, byte| byte == b'{' && !line[..at].ends_with('$'))
}

/// Where, below version 8, a `}` that nothing on `line` opened ends the block. Black-box Stata 19.5
/// ignores the text behind it.
fn find_close_brace(line: &str) -> Option<usize> {
    let (mut open, mut close) = (0usize, None);
    visit_outside_quotes(line, |at, byte| match byte {
        b'{' => open += 1,
        b'}' if open > 0 => open -= 1,
        b'}' => close = close.or(Some(at)),
        _ => {}
    });
    close
}

fn is_valid_header_prefix(header: &str, trailing_brace: bool) -> bool {
    let mut rest = header;
    loop {
        let (word, after) = leading_word(rest);
        if word.is_empty() || !is_prefix_word(word) {
            break;
        }
        rest = after.trim_start().trim_start_matches(':').trim_start();
    }
    if rest.is_empty() {
        return true;
    }
    let (word, after) = leading_word(rest);
    let lower = word.to_ascii_lowercase();
    if is_block_only_command(word) {
        return true;
    }
    if is_scope_word(word) {
        return match after.split_once(':') {
            Some((_, inner)) => is_valid_header_prefix(inner, trailing_brace),
            None => word == "frame" && !after.trim().is_empty(),
        };
    }
    if lower == "if" {
        return !trailing_brace || opens_if_block(after.trim());
    }
    if lower == "else" {
        // `else if exp {`, `else quietly {`, `else forvalues ... {`, `else quietly if exp {`.
        let inner = leading_word(peel_prefixes(after).1).0;
        return !inner.eq_ignore_ascii_case("else")
            && is_valid_header_prefix(after.trim(), trailing_brace);
    }
    false
}

/// Whether `word` may stand before a block with a colon: `version #:`, `frame name:`.
fn is_scope_word(word: &str) -> bool {
    matches!(word, "vers" | "versi" | "versio" | "version" | "frame")
}

/// Whether `text`, which follows an `else`, starts a loop (`forvalues ...`, `quietly while ...`).
fn starts_loop(text: &str) -> bool {
    is_block_only_command(leading_word(peel_prefixes(text).1).0)
}

/// What a block header holds behind all its prefixes, `if exp`, `else` and scopes.
#[derive(Default)]
struct Guarded<'a> {
    rest: &'a str,
    /// How many `capture` are among the prefixes, and whether one stands behind the last `if exp`.
    captures: usize,
    captured: bool,
    /// An `else`, `version #:` or `frame name:` is the last of them, prefixes aside.
    scoped: bool,
    /// How many `if exp` are among them, and whether one is the very last.
    ifs: usize,
    condition: bool,
    /// The number of a `version #:` among them is a macro.
    unknown: bool,
    /// The brace rules are those below version 8, as a `version #:` among them says.
    legacy: bool,
    /// What it holds depends on what its macros hold.
    unsure: bool,
    /// Something follows the brace.
    text: bool,
}

impl Guarded<'_> {
    /// Whether the block is a loop body. Below version 8 no loop may follow an `if exp`.
    fn loops(&self) -> bool {
        starts_loop(self.rest) && !(self.legacy && self.condition)
    }

    /// Whether it is a `while`, whose header is expanded anew for each pass.
    fn repeats(&self) -> bool {
        is_while(leading_word(self.rest).0)
    }

    /// Whether the header is an error. Black-box Stata 19.5: straight from a do-file (not
    /// `stored`), that of a loop right behind an `else` or a scope, or with text behind its brace.
    /// The line opens no block: behind a `capture` the lines after it run as ordinary ones, and the
    /// next `}` closes the block around it.
    fn is_error(&self, stored: bool) -> bool {
        !stored && (self.scoped || self.text && !self.legacy) && starts_loop(self.rest)
    }
}

/// Read `header` up to its brace, if it still has one.
fn guarded(header: &str, legacy: bool) -> Guarded<'_> {
    let open = find_top_level_open_brace(header);
    let mut at = Guarded {
        rest: &header[..open.unwrap_or(header.len())],
        text: open.is_some_and(|open| open + 1 < header.len()),
        legacy,
        ..Guarded::default()
    };
    loop {
        let (prefixes, rest) = peel_prefixes(at.rest);
        let captures = prefixes.iter().filter(|p| **p == PrefixKind::Capture);
        at.captures += captures.count();
        at.captured |= prefixes.contains(&PrefixKind::Capture);
        at.condition &= prefixes.is_empty();
        at.rest = rest;
        let (word, tail) = leading_word(rest);
        if word.eq_ignore_ascii_case("if") {
            (at.scoped, at.condition, at.captured) = (false, true, false);
            at.ifs += 1;
            let tail = tail.trim_start();
            let (exp, unsure) = condition_extent(tail, at.legacy);
            at.unsure |= unsure;
            at.rest = tail[exp.len()..].trim_start();
            // Below version 8 nothing may follow it ([`exec_if_block`]).
            if at.legacy && !at.rest.is_empty() {
                return at;
            }
            continue;
        }
        at.rest = if word.eq_ignore_ascii_case("else") {
            tail
        } else if is_scope_word(word)
            && let Some((scope, inner)) = tail.split_once(':')
        {
            if word != "frame" {
                match super::version_number(scope) {
                    Ok((number, false)) => at.legacy = number < 8.0,
                    Ok(_) => {}
                    Err(_) => (at.unknown, at.unsure) = (true, true),
                }
            }
            inner
        } else {
            // Behind `version` or `frame`, a macro may hold the colon.
            let text = if is_scope_word(word) { tail } else { word };
            at.unsure |= text.contains(['`', '$']);
            return at;
        };
        (at.scoped, at.condition) = (true, false);
    }
}

/// The condition at the start of `text`, and whether that is `unsure`: a macro beside a blank may hold
/// an operator (`if 1 `op' x {`), or end the condition before a command (`if `flag' myprogram {`).
fn condition_extent(text: &str, legacy: bool) -> (&str, bool) {
    let unsure = Cell::new(false);
    let exp = extent(text, |before, after, nested| {
        let operator = before.ends_with(is_operator_char) || starts_with_binary_operator(after);
        if nested || operator || after.is_empty() {
            return false;
        }
        let sets_macro = ["loc", "gl"].iter().any(|word| after.starts_with(word));
        let beside = ends_in_macro(before) || after.starts_with(['`', '$', ')', ']', '!', '~']);
        unsure.set(unsure.get() || beside);
        !beside || is_valid_header_prefix(after, true) || legacy && sets_macro
    });
    (exp, unsure.get())
}

fn ends_in_macro(text: &str) -> bool {
    text.trim_end_matches(|c: char| c.is_ascii_alphanumeric() || c == '_')
        .ends_with(['$', '}'])
        || text.ends_with('\'') && !text.ends_with("\"'")
}

/// `line`, which is about to run, with the macros of its header expanded where they may decide how
/// it reads. The block itself expands the header as written, on every pass, so what an inline
/// expression changes is put back.
fn settle<'a>(session: &StataSession, line: &'a str) -> Option<Cow<'a, str>> {
    let open = find_top_level_open_brace(line)?;
    let head = &line[..open];
    let word = leading_word(peel_prefixes(head).1).0;
    let decides = matches!(word, "if" | "else") || is_scope_word(word);
    if !(word.contains(['`', '$']) || decides && head.contains(['`', '$'])) {
        return Some(Cow::Borrowed(line));
    }
    let (rng, captures) = (session.rng_state(), session.last_regex_captures());
    let head = super::macros::expand_line(session, head).unwrap_or_else(|_| head.into());
    session.set_rng_state(rng);
    session.set_last_regex_captures(captures);
    let settled = format!("{head}{}", &line[open..]);
    (find_top_level_open_brace(&settled) == Some(head.len())).then_some(Cow::Owned(settled))
}

/// Whether the text between `if` and `{` opens a block: a condition, or a condition followed by
/// prefix words or another block header. Black-box Stata 19.5 runs `if exp forvalues i = 1/3 {`,
/// `if exp capture foreach x in a b {`, `if exp if exp {` and `if exp frame name {` as that block
/// under the condition; an `else` there is an error or skips it ([`exec_if_block`]).
pub(super) fn opens_if_block(text: &str) -> bool {
    is_valid_header_prefix(&text[condition_extent(text, false).0.len()..], true)
}

/// [`classify_line`] for a line that is not stored code (the top level of an `.ado` file).
pub(crate) fn classify_brace_line(raw: &str, legacy_braces: bool) -> Option<BraceLine<'_>> {
    classify_line(raw.trim(), legacy_braces, false).map(|line| line.0)
}

/// Classify a statement line as a single-line legacy brace block or a multi-line block opener.
fn classify_any_line(raw: &str, legacy_braces: bool, stored: bool) -> Option<BraceLine<'_>> {
    let trimmed = raw.trim();
    if legacy_braces && let Some(open_idx) = find_top_level_open_brace(trimmed) {
        let header = trimmed[..open_idx].trim_end();
        let after_open = trimmed[open_idx + 1..].trim();
        let at = guarded(header, true);
        if at.condition || is_valid_header_prefix(header, after_open.is_empty()) {
            // The `capture` of a header takes the error of the statement behind the brace, too,
            // unless that is the block of an `if` or a loop and both end on the line.
            let again = |text: &str, closed: bool| {
                let block = closed && find_top_level_open_brace(text).is_some() && {
                    let inner = guarded(text, true);
                    inner.ifs > 0 || inner.loops()
                };
                let captured = guarded(header, false).captured && !starts_loop(at.rest);
                let once = !captured || block || text.is_empty();
                format!("{}{text}", if once { "" } else { "capture " })
            };
            if let Some(close_rel) = find_close_brace(after_open) {
                let body = after_open[..close_rel].trim();
                let body = again(body, true);
                return Some(BraceLine::SingleLine { header, body });
            }
            let comment = ["*", "//", "/*"].iter().any(|c| after_open.starts_with(c));
            let command = !after_open.is_empty() && !comment;
            let first_stmt = command.then(|| again(after_open, false));
            return Some(BraceLine::MultiLine { header, first_stmt });
        }
    }
    block_header(trimmed, stored).map(|header| BraceLine::MultiLine {
        header,
        first_stmt: None,
    })
}

/// The block that a line opens, or holds, where it is `stored` code ([`in_stored_code`]) or not,
/// whether it is a loop, and whether the brace rules below version 8 apply to it.
fn classify_line(
    line: &str,
    legacy_braces: bool,
    stored: bool,
) -> Option<(BraceLine<'_>, bool, bool)> {
    if !line.contains('{') {
        return None;
    }
    let at = guarded(line, legacy_braces);
    // Errors where the line runs: a block closed on it by the rules from version 8 on and, below
    // that, `if exp command {`, which a `capture` takes.
    let command = starts_word(at.rest) && !is_valid_header_prefix(at.rest, true);
    let fails = at.legacy && at.condition && command && (at.captures > 0 || at.unknown);
    let modern = !legacy_braces || leading_word(peel_prefixes(line).1).0 == "else";
    let closed = modern && !at.legacy && !line.ends_with('{') && net_braces(line) == 0;
    if fails && line.ends_with('{') || closed || at.is_error(stored) {
        return None;
    }
    let kind = classify_any_line(line, at.legacy, stored)?;
    Some((kind, at.loops(), at.legacy))
}

/// Structure `items` from `pos` up to the `}` that closes them (`nested`) or to their end. `stored`
/// says whether they are stored code ([`in_stored_code`]).
fn compile_block_items(
    items: &[SourceItem],
    pos: &mut usize,
    nested: bool,
    stored: bool,
    legacy_braces: bool,
) -> Result<Vec<BlockItem>, SessionError> {
    let mut out = Vec::new();
    while *pos < items.len() {
        let item = &items[*pos];
        *pos += 1;
        match item {
            SourceItem::DefineProgram(program) => {
                out.push(BlockItem::DefineProgram(program.clone()));
            }
            SourceItem::Statement { line_number, text } => {
                let trimmed = text.trim();
                let statement = |text: &str| BlockItem::Statement {
                    line_number: *line_number,
                    text: text.to_string(),
                    cache: RefCell::new(CachedStmtSlot::uncompiled()),
                };
                if trimmed.starts_with('}') {
                    let text = trimmed != "}" && !legacy_braces;
                    out.extend(text.then_some(BlockItem::TextBehindBrace));
                    return Ok(out);
                }
                if super::mata_runtime::is_block_statement(trimmed) {
                    out.push(BlockItem::MataBlock { raw: text.clone() });
                    continue;
                }
                if let Some((kind, loops, legacy)) = classify_line(trimmed, legacy_braces, stored) {
                    let stored = stored || loops;
                    let (header, body, closed) = match kind {
                        BraceLine::SingleLine { header, body } => {
                            let body = (!body.is_empty()).then_some(SourceItem::Statement {
                                line_number: *line_number,
                                text: body,
                            });
                            (
                                header,
                                compile_block(body.as_slice(), stored, legacy)?,
                                true,
                            )
                        }
                        BraceLine::MultiLine { header, first_stmt } => {
                            let mut body = Vec::from_iter(first_stmt.as_deref().map(statement));
                            body.extend(compile_block_items(items, pos, true, stored, legacy)?);
                            (header, body, false)
                        }
                    };
                    out.push(BlockItem::Block {
                        header: header.to_string(),
                        plan: RefCell::default(),
                        body,
                        closed,
                    });
                    continue;
                }
                if legacy_braces && let Some(close_idx) = find_close_brace(trimmed) {
                    let before = trimmed[..close_idx].trim_end();
                    out.extend((!before.is_empty()).then(|| statement(before)));
                    return Ok(out);
                }
                out.push(statement(text));
            }
        }
    }
    if nested && !legacy_braces {
        return Err(unclosed_text());
    }
    Ok(out)
}

/// Drop what `items` remember of the data and the settings of a run, and its long texts.
fn forget_plans(items: &mut [BlockItem]) {
    for item in items {
        match item {
            BlockItem::Statement { cache, .. } => cache.get_mut().forget(),
            BlockItem::Block { plan, body, .. } => {
                plan.get_mut().forget();
                forget_plans(body);
            }
            _ => {}
        }
    }
}

fn run_items(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    items: &[BlockItem],
) -> Result<Flow, SessionError> {
    for item in items {
        let (written, result) = match item {
            BlockItem::DefineProgram(program) => {
                let result = session.register_program(program.clone());
                ("program", result.map(|()| Flow::Normal))
            }
            BlockItem::TextBehindBrace => return Err(text_behind_brace()),
            BlockItem::MataBlock { raw } => {
                session.check_cancelled()?;
                let result = super::mata_runtime::exec_block(session, ctx, raw);
                (raw.as_str(), result)
            }
            BlockItem::Block {
                header,
                plan,
                body,
                closed,
            } => {
                session.check_cancelled()?;
                let result = exec_compiled_block(session, ctx, header, plan, body, *closed);
                (header.as_str(), result)
            }
            BlockItem::Statement {
                line_number,
                text,
                cache,
            } => {
                session.check_cancelled()?;
                let result = if let Ok(mut slot) = cache.try_borrow_mut()
                    && let Some(result) =
                        try_exec_cached(session, ctx, *line_number, text, &mut slot, None)
                {
                    result
                } else {
                    execute_statement(session, ctx, *line_number, text)
                };
                (text.as_str(), result)
            }
        };
        failed_command::note_statement(session, written, &result);
        let flow = result?;
        if flow != Flow::Normal {
            return Ok(flow);
        }
    }
    Ok(Flow::Normal)
}

const FORVALUES_WORDS: [&str; 6] = [
    "forv",
    "forva",
    "forval",
    "forvalu",
    "forvalue",
    "forvalues",
];

#[inline]
fn is_prefix_word(word: &str) -> bool {
    super::classify_prefix_word(word).is_some()
}

/// First word of `input`, split at whitespace, `(` or `:`. The keywords `if` and `while` also end
/// where a condition is glued on (black-box Stata 19.5: `else if"`x'" == "a" {`, `if!missing(x) {`,
/// `while-1 {`; a glued digit, `.` or macro reference makes another word: r(199)).
pub(crate) fn leading_word(input: &str) -> (&str, &str) {
    let trimmed = input.trim_start();
    let end = trimmed.find(|c: char| !c.is_ascii_alphabetic());
    let (head, glued) = trimmed.split_at(end.unwrap_or(trimmed.len()));
    if (glued.starts_with(['"', '!', '~', '-', '+', '[']) || glued.starts_with("`\""))
        && (head.eq_ignore_ascii_case("if") || is_while(head))
    {
        return (head, glued);
    }
    match trimmed.find(|c: char| c.is_whitespace() || c == '(' || c == ':') {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    }
}

/// Commands that are only valid as brace-block headers (`foreach x in a b` without `{`: r(198)).
pub(crate) fn is_block_only_command(word: &str) -> bool {
    word == "foreach" || is_while(word) || FORVALUES_WORDS.contains(&word)
}

/// Black-box Stata 19.5 takes `wh` and longer for `while`.
fn is_while(word: &str) -> bool {
    word.len() > 1 && "while".starts_with(word)
}

/// If the raw statement opens a brace block, return its header (the text before the final `{`).
///
/// A block header ends with `{` and, after any `quietly`/`capture`/`noisily` prefixes, is either
/// empty (a prefix block) or starts with `foreach`, `forvalues`, `while`, `if`, or `else`.
fn block_header(raw: &str, stored: bool) -> Option<&str> {
    let trimmed = raw.trim();
    let before_last = trimmed.strip_suffix('{');
    let (header, trailing_brace) = match before_last {
        Some(header) if !header.contains('{') => (header.trim_end(), true),
        // The text behind the first brace may end in another one (`if 1 {{`).
        _ => match header_before_trailing_text(trimmed, stored) {
            Some(header) => (header, false),
            None => (before_last?.trim_end(), true),
        },
    };
    is_valid_header_prefix(header, trailing_brace).then_some(header)
}

/// The header of a line with text behind its `{`. Black-box Stata 19.5 ignores the text behind the
/// brace of an `if exp`, whatever stands before the `if` (`if `x' {  /// note` continued onto a
/// `*** note ***` line, `version 14: if 1 {junk`) and, in `stored` code, of a `while`, while that of
/// any other block is r(198).
fn header_before_trailing_text(line: &str, stored: bool) -> Option<&str> {
    let open = find_top_level_open_brace(line)?;
    let head = line[..open].trim_end();
    let at = guarded(head, false);
    let ignored = match leading_word(at.rest).0 {
        "" => at.condition,
        word if is_while(word) => stored,
        _ => false,
    };
    ignored.then_some(head)
}

/// [`collect_body`] of a block that is not stored code (the top level of an `.ado` file).
pub(crate) fn collect_block(
    source: &mut dyn ItemSource,
    legacy_braces: bool,
) -> Result<Vec<SourceItem>, SessionError> {
    collect_body(source, false, legacy_braces, false).map(|body| body.0)
}

/// Collect the raw body of a block, which `loops` or not, up to its matching `}`. `stored` says
/// whether its header is stored code ([`in_stored_code`]). The result tells whether that stopped at
/// a line that [`is_unsure`], for the loop to be run line by line.
fn collect_body(
    source: &mut dyn ItemSource,
    loops: bool,
    legacy_braces: bool,
    stored: bool,
) -> Result<(Vec<SourceItem>, bool), SessionError> {
    // One entry per open brace: whether the lines inside it are stored code, and whether the rules
    // below version 8 apply to them.
    let mut open = vec![(stored || loops, legacy_braces)];
    let mut body = Vec::new();
    let mut first_line = None;
    let (legacy, rereads) = (legacy_braces, stored || loops);
    loop {
        let first = first_line.take().map(|line| Ok(Some(line)));
        let Some(item) = first.unwrap_or_else(|| source.next_item())? else {
            // Below version 8 the end of a program closes its blocks, and that of a do-file those
            // that are not in a loop.
            let legacy = open.iter().all(|block| block.1);
            if legacy && (stored || !open.iter().any(|block| block.0)) {
                return Ok((body, false));
            }
            return Err(unclosed_text());
        };
        if let SourceItem::Statement { line_number, text } = &item {
            let trimmed = text.trim();
            let statement = |text: &str| SourceItem::Statement {
                line_number: *line_number,
                text: text.to_string(),
            };
            let (stored, legacy_braces) = open.last().copied().unwrap_or((stored, legacy_braces));
            if rereads && !legacy && is_unsure(trimmed) {
                return Ok((body, true));
            }
            if trimmed.starts_with('}') {
                open.pop();
                if open.is_empty() {
                    // Text behind the brace is an error at the end of the block's first pass, but
                    // below version 8 it is ignored.
                    body.extend((trimmed != "}" && !legacy).then_some(item));
                    return Ok((body, false));
                }
            } else if let Some((kind, loops, legacy)) =
                classify_line(trimmed, legacy_braces, stored)
            {
                // One that is balanced on its line stays as it is.
                if let BraceLine::MultiLine { header, first_stmt } = kind {
                    open.push((stored || loops, legacy));
                    if let Some(first) = first_stmt {
                        body.push(statement(&format!("{header} {{")));
                        // It may open a block, too.
                        first_line = Some(statement(&first));
                        continue;
                    }
                }
            } else if legacy_braces && let Some(close_idx) = find_close_brace(trimmed) {
                let before = trimmed[..close_idx].trim_end();
                body.extend((!before.is_empty()).then(|| statement(before)));
                open.pop();
                if open.is_empty() {
                    return Ok((body, false));
                }
                body.push(statement("}"));
                continue;
            }
        }
        body.push(item);
    }
}

/// Whether `line` opens a block is known only where it runs or is skipped: that depends on what its
/// macros hold or, with text behind the brace or a command before it, on the conditions of the line
/// ([`Body::skip`]) and on a `continue` before it ([`skipped_line_opens`]). Text behind a `}` is an
/// error only where that closes a block that ran.
fn is_unsure(line: &str) -> bool {
    let Some(open) = find_top_level_open_brace(line).filter(|_| !line.starts_with('}')) else {
        // Only a macro can hold the brace of a loop.
        return line.starts_with('}') && line != "}" || starts_loop(line);
    };
    let at = guarded(line, false);
    let command = at.ifs > 0 && !is_valid_header_prefix(at.rest, true);
    at.unsure && line.contains(['`', '$'])
        || command && line.ends_with('{')
        || open + 1 < line.len() && header_before_trailing_text(line, true).is_some()
}

/// Execute a collected brace block (structuring nested blocks once up front).
pub(crate) fn exec_block(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    header: &str,
    body: &[SourceItem],
) -> Result<Flow, SessionError> {
    let legacy = guarded(header, is_legacy_brace_version(session)).legacy;
    let stored = in_stored_code(session, ctx) || guarded(header, legacy).loops();
    let block = compile_block(body, stored, legacy)?;
    exec_compiled_block(session, ctx, header, &RefCell::default(), &block, false)
}

/// Structure the collected `lines` of a block.
fn compile_block(
    lines: &[SourceItem],
    stored: bool,
    legacy_braces: bool,
) -> Result<Vec<BlockItem>, SessionError> {
    compile_block_items(lines, &mut 0, false, stored, legacy_braces)
}

fn exec_compiled_block(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    header: &str,
    plan: &RefCell<HeaderPlan>,
    items: &[BlockItem],
    closed: bool,
) -> Result<Flow, SessionError> {
    let body = Body::Items {
        items,
        entered: Cell::new(false),
    };
    let flow = exec_block_passes(session, ctx, header, plan, &body)?;
    if flow == Flow::Exit(0) && !in_stored_code(session, ctx) && guarded(header, false).loops() {
        // As behind [`exec_do_file_loop`].
        return Ok(Flow::Normal);
    }
    if flow != Flow::Normal || closed || entered(&body) {
        return Ok(flow);
    }
    // The header failed under `capture` and opened nothing: its lines run up to the `}`.
    let ([lines @ .., BlockItem::TextBehindBrace] | lines) = items;
    match run_items(session, ctx, lines)? {
        Flow::Normal => Err(SessionError::runtime(199, "unexpected `}`")),
        flow => Ok(flow),
    }
}

/// Whether the header of a collected block held in its last pass.
fn entered(body: &Body<'_>) -> bool {
    !matches!(body, Body::Items { entered, .. } if !entered.get())
}

fn exec_block_passes(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    header: &str,
    plan: &RefCell<HeaderPlan>,
    body: &Body<'_>,
) -> Result<Flow, SessionError> {
    let (prefixes, rest) = peel_prefixes(header);
    let rest = rest.trim();
    // Of the lines still to be read, only those of a loop run again.
    let only_while = matches!(body, Body::Lines { .. });
    repeat_block(session, ctx, &prefixes, body, |session, again| {
        let tested = plan.borrow_mut().test(rest, only_while, session);
        match tested {
            Some(tested) => exec_tested_block(session, ctx, tested?, rest, body, again),
            None => exec_block_kind(session, ctx, rest, body, again),
        }
    })
}

/// [`exec_block_kind`] behind a `header` that was read before, which says `tested`.
fn exec_tested_block(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    tested: Header,
    header: &str,
    body: &Body<'_>,
    again: &Cell<bool>,
) -> Result<Flow, SessionError> {
    match tested {
        Header::Else => exec_expanded_block(session, ctx, "else", "", body, again),
        Header::Passed => body.skip("if", in_stored_code(session, ctx)),
        Header::If { holds, behind } => {
            let behind = &header[header.len() - behind..];
            if !holds {
                session.set_else_skip(false);
                return body.skip(behind, in_stored_code(session, ctx));
            }
            run_branch(session, |session| {
                with_block_prefixes(session, ctx, &peel_prefixes(behind).0, body, |session| {
                    body.enter();
                    body.run(session, ctx)
                })
            })
        }
        Header::While(holds) => run_while_pass(session, ctx, holds, body, again),
    }
}

/// Run a block, and run it again while a pass of its `while` sets `again` ([`exec_while_pass`]).
/// The prefixes apply to each pass: black-box Stata 19.5, `capture while exp {` goes on after an
/// error (or `exit 5`) in its body.
fn repeat_block(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    prefixes: &[PrefixKind],
    body: &Body<'_>,
    run: impl Fn(&mut StataSession, &Cell<bool>) -> Result<Flow, SessionError>,
) -> Result<Flow, SessionError> {
    loop {
        let again = Cell::new(false);
        match body {
            Body::Items { entered, .. } => entered.set(false),
            Body::Lines { stream, start, .. } => {
                start.inspect(|start| stream.go_to(start));
            }
        }
        let flow =
            with_block_prefixes(session, ctx, prefixes, body, |session| run(session, &again))?;
        if !again.get() || flow != Flow::Normal {
            return Ok(flow);
        }
        // Cancellation is honoured on every pass, even of an empty body.
        session.check_cancelled()?;
    }
}

fn exec_block_kind(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    raw_header: &str,
    body: &Body<'_>,
    again: &Cell<bool>,
) -> Result<Flow, SessionError> {
    let (word, raw_tail) = leading_word(raw_header);
    if !in_stored_code(session, ctx) && is_block_only_command(word) {
        check_loop_parentheses(raw_tail)?;
    }
    if word.contains(['`', '$']) {
        let expanded = expand_line_mut_cow(session, raw_header)?;
        return exec_inner_block(session, ctx, expanded.trim(), body, again);
    }
    let expanded = expand_line_mut_cow(session, raw_tail)?;
    exec_expanded_block(session, ctx, word, expanded.trim(), body, again)
}

/// Run a block other than `if`, `else` and `while`, one pass of a `foreach` or `forvalues`, a
/// do-file or a program. Black-box Stata 19.5: an `else` in it may belong to the `if` before it,
/// but what it tests is forgotten at its end, reached or not, so an `else` after it (or in the
/// next pass) belongs to that same `if`.
pub(crate) fn keep_else_state<T>(
    session: &mut StataSession,
    run: impl FnOnce(&mut StataSession) -> T,
) -> T {
    let else_skip = session.else_skip();
    let result = run(session);
    session.set_else_skip(else_skip);
    result
}

/// Run what the true condition of an `if` or `while` guards. Black-box Stata 19.5: no `else` in it
/// or after it applies to that condition, even when it failed under `capture if 1 {`.
pub(super) fn run_branch(
    session: &mut StataSession,
    run: impl FnOnce(&mut StataSession) -> Result<Flow, SessionError>,
) -> Result<Flow, SessionError> {
    session.set_else_skip(true);
    let result = run(session);
    session.set_else_skip(true);
    result
}

/// Whether statements run from a program or a loop body, where Stata reads a block header piece
/// by piece, rather than straight from a do-file. A program body runs under the program's bare
/// name; a do-file that a program runs (`do`, `run`, `include`) runs under its path and is not
/// stored code.
pub(crate) fn in_stored_code(session: &StataSession, ctx: ExecCtx<'_>) -> bool {
    ctx.loop_depth > 0 || (session.in_program() && is_valid_stata_name(ctx.source_name))
}

/// Call `visit` with the position and value of every byte of `text` outside string literals.
pub(crate) fn visit_outside_quotes(text: &str, mut visit: impl FnMut(usize, u8)) {
    let bytes = text.as_bytes();
    let (mut in_quotes, mut compound_depth) = (false, 0usize);
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quotes && bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
        } else if compound_depth > 0 {
            let closes = bytes[i..].starts_with(b"\"'");
            compound_depth -= usize::from(closes);
            i += 1 + usize::from(closes);
        } else {
            if bytes[i] == b'"' {
                in_quotes = !in_quotes;
            } else if !in_quotes {
                visit(i, bytes[i]);
            }
            i += 1;
        }
    }
}

fn starts_word(text: &str) -> bool {
    text.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
}

/// The first byte of `text` outside string literals that `is_it` accepts.
pub(crate) fn find_outside_quotes(
    text: &str,
    mut is_it: impl FnMut(usize, u8) -> bool,
) -> Option<usize> {
    let mut found = None;
    visit_outside_quotes(text, |at, byte| {
        if found.is_none() && is_it(at, byte) {
            found = Some(at);
        }
    });
    found
}

/// r(100) for a loop header with more openings than closings, or the reverse. Black-box Stata
/// 19.5 counts `(` and `[` together, outside quotes, on the header as written in a do-file, on
/// the loop behind a do-file's `if exp`, and on every expanded `foreach` header.
fn check_loop_parentheses(header: &str) -> Result<(), SessionError> {
    let mut open = 0i64;
    visit_outside_quotes(header, |_, b| match b {
        b'(' | b'[' => open += 1,
        b')' | b']' => open -= 1,
        _ => {}
    });
    if open == 0 {
        return Ok(());
    }
    Err(SessionError::runtime(100, "unbalanced parentheses"))
}

/// Run the block behind an `else`, `version #:` or `frame name:`, where `text` holds its prefixes
/// and any header of its own.
fn exec_inner_block(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    text: &str,
    body: &Body<'_>,
    again: &Cell<bool>,
) -> Result<Flow, SessionError> {
    let (prefixes, inner) = peel_prefixes(text);
    let (next, tail) = leading_word(inner);
    with_block_prefixes(session, ctx, &prefixes, body, |session| {
        exec_expanded_block(session, ctx, next, tail.trim(), body, again)
    })
}

/// Run the block `word tail { body }`, whose header was expanded once as a whole.
fn exec_expanded_block(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    word: &str,
    tail: &str,
    body: &Body<'_>,
    again: &Cell<bool>,
) -> Result<Flow, SessionError> {
    if matches!(word, "" | "break") && tail.is_empty() {
        body.enter();
        // Whatever the body tested, a second `else` runs as the one before this block did.
        return keep_else_state(session, |session| body.run(session, ctx));
    }
    if word.eq_ignore_ascii_case("if") {
        return exec_if_block(session, ctx, tail, body, again);
    }
    if is_while(word) {
        // The brace may come from a macro.
        let end = find_top_level_open_brace(tail).unwrap_or(tail.len());
        return exec_while_pass(session, ctx, &tail[..end], body, again);
    }
    if word.eq_ignore_ascii_case("else") {
        if session.else_skip() {
            return body.skip(tail, in_stored_code(session, ctx));
        }
        return exec_inner_block(session, ctx, tail, body, again);
    }
    if word == "foreach" {
        return exec_foreach(session, ctx, tail, body);
    }
    if FORVALUES_WORDS.contains(&word) {
        return exec_forvalues(session, ctx, tail, body);
    }
    if is_scope_word(word) {
        let (scope, inner) = tail.split_once(':').unwrap_or((tail, ""));
        let run = |session: &mut StataSession| exec_inner_block(session, ctx, inner, body, again);
        if word != "frame" {
            return super::with_version(session, ctx, scope.trim(), run);
        }
        if scope.trim().is_empty() {
            return Err(SessionError::syntax("frame name required"));
        }
        let prev = session.current_frame_name().to_string();
        session.frame_change(scope.trim())?;
        let res = run(session);
        if session.frame_exists(&prev) {
            let _ = session.frame_change(&prev);
        }
        return res;
    }
    Err(SessionError::syntax(format!(
        "`{}` cannot open a block",
        word.to_ascii_lowercase()
    )))
}

/// Zero-alloc fast path for common loop `if` / `while` conditions (plain numeric literals,
/// `_rc == 0` / `_rc != 0`, plain numeric comparisons `a == b`, and simple quoted string
/// equalities `"a" == "b"`), falling back to `eval_scalar_expr` for everything else (`OPT-23`).
fn try_eval_simple_condition(session: &StataSession, cond: &str) -> Option<bool> {
    let mut s = cond.trim();
    // Strip matched outer parentheses only if no inner parens exist.
    while s.starts_with('(') && s.ends_with(')') && !s[1..s.len() - 1].contains(['(', ')']) {
        s = s[1..s.len() - 1].trim();
    }
    if s.is_empty() {
        return None;
    }
    if s == "_rc" {
        return Some(session.last_rc() != 0);
    }
    if let Some(num) = validate_num_atom(s) {
        return Some(num.is_truthy());
    }
    // Reject compound boolean/arithmetic/indexing operators for the simple 2-operand check.
    if s.contains('&') || s.contains('|') || s.contains('(') || s.contains('[') {
        return None;
    }
    // Simple quoted string equality/inequality (`"a" == "b"`, `"a" != "b"`).
    if s.starts_with('"') {
        let (lhs, neg, rhs) = if let Some((l, r)) = s.split_once("==") {
            (l.trim(), false, r.trim())
        } else if let Some((l, r)) = s.split_once("!=") {
            (l.trim(), true, r.trim())
        } else if let Some((l, r)) = s.split_once("~=") {
            (l.trim(), true, r.trim())
        } else {
            return None;
        };
        if let (Some(l_inner), Some(r_inner)) = (
            lhs.strip_prefix('"').and_then(|x| x.strip_suffix('"')),
            rhs.strip_prefix('"').and_then(|x| x.strip_suffix('"')),
        ) && !l_inner.contains('"')
            && !r_inner.contains('"')
            && !l_inner.contains('`')
            && !r_inner.contains('`')
        {
            let eq = l_inner == r_inner;
            return Some(if neg { !eq } else { eq });
        }
        return None;
    }
    // Simple two-operand numeric/rc comparison (`1 == 1`, `2 <= 10`, `_rc == 0`, `_rc != 0`).
    let resolve_atom = |tok: &str| -> Option<StataNum> {
        if tok == "_rc" {
            return Some(StataNum::Finite(f64::from(session.last_rc())));
        }
        validate_num_atom(tok)
    };
    for (op_str, op_kind) in [
        ("==", 0u8),
        ("!=", 1u8),
        ("~=", 1u8),
        ("<=", 2u8),
        (">=", 3u8),
        ("<", 4u8),
        (">", 5u8),
    ] {
        if let Some((l, r)) = s.split_once(op_str) {
            if r.contains(['=', '!', '~', '<', '>']) {
                return None;
            }
            let a = resolve_atom(l.trim())?;
            let b = resolve_atom(r.trim())?;
            let ord = a.cmp_stata(b);
            return Some(match op_kind {
                0 => ord.is_eq(),
                1 => ord.is_ne(),
                2 => ord.is_le(),
                3 => ord.is_ge(),
                4 => ord.is_lt(),
                _ => ord.is_gt(),
            });
        }
    }
    None
}

/// Evaluate an `if` / `while` condition: nonzero (or missing) is true; strings are r(109).
fn eval_condition(session: &StataSession, cond: &str) -> Result<bool, SessionError> {
    let trimmed = cond.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("condition expected"));
    }
    // Black-box Stata 19.5: `if "`a'" != "" | {` (a dangling `|` or `&` immediately after a
    // closing quote before `{`, e.g. in SSC `ciplot.ado`) evaluates the preceding comparison.
    let cond = if let Some(prefix) = trimmed
        .strip_suffix('|')
        .or_else(|| trimmed.strip_suffix('&'))
        && prefix.trim_end().ends_with('"')
    {
        prefix.trim_end()
    } else {
        trimmed
    };
    if let Some(fast) = try_eval_simple_condition(session, cond) {
        return Ok(fast);
    }
    holds_as_condition(&eval_scalar_expr(session, cond)?)
}

/// Whether a condition with this `value` holds.
pub(super) fn holds_as_condition(value: &StataScalar) -> Result<bool, SessionError> {
    match value {
        StataScalar::Float(v) => Ok(*v != 0.0),
        StataScalar::Missing(_) => Ok(true),
        StataScalar::String(_) => Err(SessionError::type_mismatch("type mismatch")),
    }
}

/// `cond` with its `A[i,j]` / `el()` / `rowsof()` / `_b[]` references replaced by their values
/// (the statement-level rewrite of [`crate::estimation::postest::rewrite_statement_refs`]).
fn rewrite_condition_refs<'a>(
    session: &StataSession,
    cond: &'a str,
) -> Result<Cow<'a, str>, SessionError> {
    if !crate::estimation::postest::has_matrix_ref_candidate(session, cond) {
        return Ok(Cow::Borrowed(cond));
    }
    // A neutral command word keeps the rewrite from treating the condition's first word as a
    // command it must leave alone.
    const HEAD: &str = "display ";
    let statement = format!("{HEAD}{cond}");
    match crate::estimation::postest::rewrite_statement_refs(session, &statement)? {
        Some(rewritten) => Ok(Cow::Owned(
            rewritten
                .strip_prefix(HEAD)
                .unwrap_or(&rewritten)
                .to_string(),
        )),
        None => Ok(Cow::Borrowed(cond)),
    }
}

/// `if exp {`, `if exp quietly {` and `if exp forvalues ... {`: `header` is the expanded text
/// between `if` and `{`.
fn exec_if_block(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    header: &str,
    body: &Body<'_>,
    again: &Cell<bool>,
) -> Result<Flow, SessionError> {
    // One or more prefix words and another block header may follow the condition, but below version
    // 8 they are an error, whether or not it holds.
    let legacy = is_legacy_brace_version(session);
    let (cond_raw, guarded) = match split_condition(header) {
        Some((cond, trailing))
            if legacy && starts_word(trailing) || is_valid_header_prefix(trailing, true) =>
        {
            (cond, trailing)
        }
        _ => (header, ""),
    };
    let (prefixes, inner) = peel_prefixes(guarded);
    let inner = inner.trim();
    let (word, tail) = leading_word(inner);
    let stored = in_stored_code(session, ctx);
    // A macro can put an `else` here: r(198) right behind the condition, and before a loop
    // straight from a do-file ([`classify_line`]); else an `else` that does not apply (black-box
    // Stata 19.5).
    let is_else = word.eq_ignore_ascii_case("else");
    if is_else && (prefixes.is_empty() || (!stored && starts_loop(tail))) {
        return Err(SessionError::syntax(
            "`else` cannot follow an `if` condition",
        ));
    }
    if !stored && is_block_only_command(word) {
        check_loop_parentheses(tail)?;
    }
    let cond = rewrite_condition_refs(session, cond_raw)?;
    let holds = eval_condition(session, &cond)?;
    if !guarded.is_empty() && legacy {
        return Err(SessionError::syntax("text between `if exp` and `{`"));
    }
    if holds {
        if !stored
            && let Body::Lines { stream, .. } = body
            && is_block_only_command(word)
        {
            return run_branch(session, |session| {
                exec_do_file_loop(session, ctx, stream, guarded, None, false)
            });
        }
        let run = |session: &mut StataSession, again: &Cell<bool>| {
            if inner.is_empty() {
                body.enter();
                return body.run(session, ctx);
            }
            if is_else {
                return body.skip(tail, stored);
            }
            exec_expanded_block(session, ctx, word, tail.trim(), body, again)
        };
        // Black-box Stata 19.5, `if exp while cond {`: each pass goes back to the start of the
        // line in stored code (the `if` is expanded and tested again), but only to the `while`,
        // with its condition as first expanded, straight from a do-file.
        run_branch(session, |session| {
            if stored {
                with_block_prefixes(session, ctx, &prefixes, body, |session| run(session, again))
            } else {
                repeat_block(session, ctx, &prefixes, body, run)
            }
        })
    } else {
        session.set_else_skip(false);
        body.skip(guarded, stored)
    }
}

/// `rcof "[noisily] cmd" == #` (also supports `!=`, `~=`, `<`, `<=`, `>`, `>=`): execute `cmd`
/// under `capture`, verify its return code satisfies the comparison, and fail with `r(9)` when
/// false.
pub(crate) fn exec_rcof(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    rest: &str,
) -> Result<Flow, SessionError> {
    let trimmed = rest.trim();
    let end = find_outside_quotes(trimmed, |_, _| true).unwrap_or(trimmed.len());
    let (literal, after_cmd) = (&trimmed[..end], trimmed[end..].trim());
    let cmd_text = super::macros::unquote_stata_literal(literal);
    if cmd_text.len() == literal.len() {
        return Err(SessionError::syntax("rcof: quoted command string required"));
    }
    type Holds = fn(&i32, &i32) -> bool;
    let relations: [(&str, Holds); 7] = [
        ("==", i32::eq),
        ("!=", i32::ne),
        ("~=", i32::ne),
        ("<=", i32::le),
        (">=", i32::ge),
        ("<", i32::lt),
        (">", i32::gt),
    ];
    let relation = relations
        .iter()
        .find_map(|(op, holds)| Some((op, holds, after_cmd.strip_prefix(op)?)));
    let Some((op, holds, rhs_raw)) = relation else {
        return Err(SessionError::syntax(format!(
            "rcof: relational operator expected, found `{after_cmd}`"
        )));
    };
    let expected = match eval_scalar_expr(session, rhs_raw.trim())? {
        StataScalar::Float(v) if v.is_finite() => v.trunc() as i32,
        _ => return Err(SessionError::syntax("rcof: integer return code expected")),
    };

    let (first_word, tail_cmd) = leading_word(cmd_text);
    let first_lower = first_word.to_ascii_lowercase();
    let is_noisily = first_lower.len() >= 3 && "noisily".starts_with(&first_lower);
    let inner_cmd = if is_noisily {
        tail_cmd.trim_start().trim_start_matches(':').trim_start()
    } else {
        cmd_text.trim()
    };

    let prev_output = session.output_enabled();
    if !is_noisily {
        session.set_output_enabled(false);
    }
    let res = keep_else_state(session, |session| {
        execute_expanded(session, ctx, line_number, inner_cmd)
    });
    session.set_output_enabled(prev_output);

    let actual_rc: i32 = match res {
        Ok(Flow::Exit(code)) => code,
        Ok(_) => 0,
        Err(err) if err.is_interrupted() => return Err(err),
        Err(err) => err.rc(),
    };
    if holds(&actual_rc, &expected) {
        // Black-box Stata 19.5: `_rc` holds what the command returned.
        session.set_last_rc(actual_rc);
        Ok(Flow::Normal)
    } else {
        session.set_last_rc(9);
        Err(SessionError::runtime(
            9,
            format!("rcof: command `{inner_cmd}` returned {actual_rc}, expected {op} {expected}"),
        ))
    }
}

/// Single-line `if exp command`.
pub(crate) fn exec_if_line(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    rest: &str,
) -> Result<Flow, SessionError> {
    let Some((cond, command)) = split_condition(rest.trim()) else {
        return Err(unsplittable_if_error(rest.trim()));
    };
    // Only the condition sees the matrix-reference rewrite (`if missing(A[1,j]) ...`); the
    // command is rewritten (or, for `matrix A[i,j] = exp`, deliberately not) when it runs.
    let cond = rewrite_condition_refs(session, cond)?;
    if eval_condition(session, &cond)? {
        run_branch(session, |session| {
            execute_expanded(session, ctx, line_number, command)
        })
    } else {
        session.set_else_skip(false);
        Ok(Flow::Normal)
    }
}

/// Single-line `else command` / `else if exp command`.
pub(crate) fn exec_else_line(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    rest: &str,
) -> Result<Flow, SessionError> {
    let rest = rest.trim();
    if rest.is_empty() || session.else_skip() {
        return Ok(Flow::Normal);
    }
    let (word, tail) = leading_word(rest);
    if word.eq_ignore_ascii_case("if") {
        return exec_if_line(session, ctx, line_number, tail);
    }
    execute_expanded(session, ctx, line_number, rest)
}

/// The error of a single-line `if` whose text cannot be split into `exp command` (black-box
/// verified against Stata 19.5, for `if`, `if(`, `else if` and `else if(`):
///
/// - the whole text is one expression with no command (`if 1`, `if (1)`, `if(1)`): r(100);
/// - its leading expression ([`expression_extent`]: every operand chained by a binary or
///   logical operator, blanks or not, e.g. `(1) & (1)scalar`, `(0) | (1)scalar`,
///   `(1) + 1 > (1)scalar`) JUXTAPOSES an operand after a closing parenthesis or a number,
///   with no blank and no operator between them (`if(1)scalar x = 7`, `if (1)x ...`,
///   `if(1)(1) ...`, `if(1)1 ...`, `if(1)"a" ...`, `if 2(1) ...`, `if(1) & (1)scalar x = 1`,
///   `if 1 & (1)scalar x = 1`): r(133), whether the condition would be true or false;
/// - anything else: r(198).
fn unsplittable_if_error(text: &str) -> SessionError {
    if !text.is_empty() && parse_expr(text).is_ok() {
        return SessionError::runtime(100, format!("if {text}: command expected"));
    }
    if juxtaposes_operands(expression_extent(text)) {
        return SessionError::runtime(133, format!("if {text}: unknown function ()"));
    }
    SessionError::syntax(format!("invalid if statement `if {text}`"))
}

/// Whether `c` is (the last character of) a binary or logical operator.
fn is_operator_char(c: char) -> bool {
    matches!(
        c,
        '&' | '|' | '<' | '>' | '=' | '!' | '~' | '+' | '-' | '*' | '/' | '^'
    )
}

/// Whether `rest` starts with a binary or logical operator (`&`, `|`, `==`, `!=`, `~=`, `<`,
/// `<=`, `>`, `>=`, `+`, `-`, `*`, `/`, `^`, including spaced `! =` / `~ =`; a lone unary `!` /
/// `~` is an operand start).
fn starts_with_binary_operator(rest: &str) -> bool {
    let spaced_not_eq = rest
        .strip_prefix('!')
        .or_else(|| rest.strip_prefix('~'))
        .is_some_and(|after| after.trim_start_matches([' ', '\t']).starts_with('='));
    spaced_not_eq
        || rest
            .chars()
            .next()
            .is_some_and(|c| is_operator_char(c) && c != '!' && c != '~')
}

/// The leading expression of `text` as Stata 19.5 delimits it (black-box verified): blanks
/// inside quotes, parentheses and brackets never end it, and a top-level blank ends it only
/// when NEITHER the text before the blank ends with an operator NOR the text after it starts
/// with a binary operator, so the whole chain `(1) & (1)scalar` / `(1) + 1 > (1)scalar` /
/// `(1) & !(1)scalar` is one expression, while `(1) (1)scalar` ends after the first `(1)`.
pub(super) fn expression_extent(text: &str) -> &str {
    extent(text, |before, after, nested| {
        !nested && !before.ends_with(is_operator_char) && !starts_with_binary_operator(after)
    })
}

/// `text` up to the first blank, outside quotes and macros, where it `ends`, given what stands
/// before and behind the blank and whether that is in parentheses.
fn extent(text: &str, ends: impl Fn(&str, &str, bool) -> bool) -> &str {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    let mut macro_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quotes && bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if !in_quotes && bytes[i] == b'`' {
            macro_depth += 1;
            i += 1;
            continue;
        }
        if !in_quotes && macro_depth > 0 && bytes[i] == b'\'' {
            macro_depth -= 1;
            i += 1;
            continue;
        }
        let ch = text[i..].chars().next().expect("valid utf8");
        match ch {
            '"' if macro_depth == 0 => in_quotes = !in_quotes,
            '(' | '[' if !in_quotes && macro_depth == 0 => depth += 1,
            ')' | ']' if !in_quotes && macro_depth == 0 => depth = depth.saturating_sub(1),
            c if c.is_whitespace() && !in_quotes && macro_depth == 0 => {
                let before = text[..i].trim_end();
                if ends(before, text[i..].trim_start(), depth > 0) {
                    return before;
                }
            }
            _ => {}
        }
        i += ch.len_utf8();
    }
    text
}

/// `true` when, outside a string literal, a `)` is IMMEDIATELY followed by an operand start
/// (`(`, `[`, `"`, `.`, `_`, a letter or a digit), or a number literal by `(`. Stata reads such
/// a juxtaposition as a call of an unknown function (r(133)).
fn juxtaposes_operands(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    let juxtaposed = |at: usize, byte: u8| {
        let next = bytes.get(at + 1).copied().unwrap_or(b' ');
        // A number literal (not the tail of a name such as `x2`) directly before `(`.
        if byte.is_ascii_digit() && next == b'(' {
            let start = bytes[..=at]
                .iter()
                .rposition(|c| !(c.is_ascii_alphanumeric() || *c == b'_' || *c == b'.'))
                .map_or(0, |p| p + 1);
            return bytes[start].is_ascii_digit() || bytes[start] == b'.';
        }
        byte == b')' && (b"([\"._".contains(&next) || next.is_ascii_alphanumeric())
    };
    find_outside_quotes(expr, juxtaposed).is_some()
}

/// Split `exp command` at the first top-level whitespace boundary where the left side is a
/// complete expression and the right side starts a command word.
pub(crate) fn split_condition(text: &str) -> Option<(&str, &str)> {
    let mut boundaries = Vec::new();
    let mut paren = 0usize;
    visit_outside_quotes(text, |at, byte| match byte {
        b'(' | b'[' => paren += 1,
        b')' | b']' => paren = paren.saturating_sub(1),
        _ if byte.is_ascii_whitespace() && paren == 0 => boundaries.push(at),
        _ => {}
    });
    for at in boundaries {
        let (cond, command) = (text[..at].trim(), text[at..].trim());
        if cond.is_empty() || command.is_empty() || ends_with_operator(cond) {
            continue;
        }
        // A command word, or a class-system statement on an object (`.t.sep, top`), or a
        // string literal: an empty command macro leaves `if 0 "file.pdf", replace` (the
        // command half is never parsed when the condition is false).
        let mut first = command.chars();
        let starts_command = match first.next() {
            Some(c) if c.is_ascii_alphabetic() || c == '_' || c == '"' => true,
            Some('`') => first.next() == Some('"'),
            Some('.') => first
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_'),
            _ => false,
        };
        if !starts_command {
            continue;
        }
        if parse_expr(cond).is_ok() || parse_expr(&mask_matrix_elements(cond)).is_ok() {
            return Some((cond, command));
        }
    }
    None
}

/// `text` with every matrix-element reference `name[i,j]` (a bracket holding a top-level comma)
/// replaced by `0`, so a condition such as `missing(A[1,j])` parses as an expression before
/// [`rewrite_condition_refs`] substitutes the element's value.
fn mask_matrix_elements(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'['
            && i > 0
            && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
        {
            let mut depth = 0usize;
            let mut comma = false;
            let mut end = None;
            for (j, &b) in bytes.iter().enumerate().skip(i) {
                match b {
                    b'[' | b'(' => depth += 1,
                    b']' | b')' => {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(j);
                            break;
                        }
                    }
                    b',' if depth == 1 => comma = true,
                    _ => {}
                }
            }
            if let (Some(end), true) = (end, comma) {
                let name_start = out
                    .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .map_or(0, |p| p + 1);
                out.truncate(name_start);
                out.push('0');
                i = end + 1;
                continue;
            }
        }
        let ch = text[i..].chars().next().expect("char boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// The loop depth of the lines behind a loop that were read with it ([`exec_do_file_loop`]).
const BEHIND_LOOP: usize = usize::MAX / 2;

/// `continue` / `continue, break`.
pub(crate) fn exec_continue(ctx: ExecCtx<'_>, rest: &str) -> Result<Flow, SessionError> {
    if matches!(ctx.loop_depth, 0 | BEHIND_LOOP) {
        return Err(SessionError::runtime(
            119,
            "continue may only be used within a loop",
        ));
    }
    let rest = rest.trim();
    if rest.is_empty() {
        return Ok(Flow::LoopContinue);
    }
    let options = rest.strip_prefix(',').map(str::trim);
    match options {
        Some(opt) if opt.eq_ignore_ascii_case("break") => Ok(Flow::LoopBreak),
        Some("") => Ok(Flow::LoopContinue),
        _ => Err(SessionError::syntax(format!("invalid continue `{rest}`"))),
    }
}

/// The passes of a `foreach` or `forvalues`. Black-box Stata 19.5: if the loop starts below version
/// 17, a clean `exit` goes on with the next pass like `continue`, and leaves only from the last one.
struct Passes {
    exit_goes_on: bool,
    /// The last pass ended with such an `exit`.
    exited: bool,
}

impl Passes {
    fn new(session: &StataSession) -> Self {
        Self {
            exit_goes_on: session.version_num() < 17.0,
            exited: false,
        }
    }

    /// Run one pass of `body`: `Some(flow)` when the loop must stop and return `flow`.
    fn run(
        &mut self,
        session: &mut StataSession,
        ctx: ExecCtx<'_>,
        body: &Body<'_>,
    ) -> Option<Result<Flow, SessionError>> {
        // Cancellation is honoured on every loop iteration, even of an empty body.
        let flow = session.check_cancelled();
        if std::mem::take(&mut self.exited) {
            body.go_back();
        }
        match flow.and_then(|()| keep_else_state(session, |session| body.run(session, ctx))) {
            Ok(Flow::Normal | Flow::LoopContinue) => None,
            Ok(Flow::LoopBreak) => Some(Ok(Flow::Normal)),
            Ok(Flow::Exit(0)) if self.exit_goes_on => {
                self.exited = true;
                None
            }
            end => Some(end),
        }
    }

    /// What the loop returns when no pass is left.
    fn end(&self) -> Flow {
        if self.exited {
            Flow::Exit(0)
        } else {
            Flow::Normal
        }
    }
}

fn loop_ctx(ctx: ExecCtx<'_>) -> ExecCtx<'_> {
    ExecCtx {
        loop_depth: ctx.loop_depth + 1,
        ..ctx
    }
}

/// One pass of `while cond { body }`. Black-box Stata 19.5: a `while` is an `if` whose closing
/// brace goes back to the header, so it sets what a later `else` sees (`else while exp {` runs its
/// body once, and an `else` after a loop that ran out of passes runs). `again` asks the level that
/// holds the header for that next pass.
fn exec_while_pass(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    cond: &str,
    body: &Body<'_>,
    again: &Cell<bool>,
) -> Result<Flow, SessionError> {
    let holds = eval_condition(session, cond)?;
    run_while_pass(session, ctx, holds, body, again)
}

/// [`exec_while_pass`] behind its condition.
fn run_while_pass(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    holds: bool,
    body: &Body<'_>,
    again: &Cell<bool>,
) -> Result<Flow, SessionError> {
    if !holds {
        session.set_else_skip(false);
        return body.skip("", true);
    }
    body.count_pass();
    body.enter();
    again.set(true);
    let flow = run_branch(session, |session| body.run(session, loop_ctx(ctx)))?;
    if matches!(flow, Flow::LoopBreak | Flow::Exit(0)) {
        again.set(false);
    }
    Ok(match flow {
        Flow::Normal | Flow::LoopContinue | Flow::LoopBreak => Flow::Normal,
        exit => exit,
    })
}

/// Elements of a `foreach` list: either fixed up front or lazily re-read from a macro.
enum ForeachList {
    Fixed(Vec<String>),
    Macro(MacroList),
}

/// The list of `foreach ... of local` / `of global`. Stata re-reads the macro each iteration, so a
/// body that changes it changes the passes to come (here by element number; Stata goes on at the
/// byte where it stopped). The words are split again only when the text is another one.
struct MacroList {
    name: String,
    global: bool,
    text: String,
    words: Vec<String>,
    /// [`StataSession::long_macro_writes`] when the macro last had this `text`.
    writes: u64,
}

impl MacroList {
    fn new(name: &str, global: bool) -> Self {
        Self {
            name: name.to_string(),
            global,
            text: String::new(),
            words: Vec::new(),
            writes: 0,
        }
    }

    /// The element `index` of the list as the macro stands now.
    fn element(
        &mut self,
        session: &StataSession,
        index: usize,
    ) -> Result<Option<String>, SessionError> {
        let text = if self.global {
            session.global_macro(&self.name)
        } else {
            session.local_macro(&self.name)
        }
        .unwrap_or_default();
        let writes = session.long_macro_writes();
        let watched = text.len() >= StataSession::LONG_MACRO && self.name != "*";
        let untouched = watched && writes == self.writes;
        if text.len() != self.text.len() || !(untouched || text == self.text) {
            self.words = unquoted_elements(text)?;
            self.text = text.to_string();
        }
        self.writes = writes;
        Ok(self.words.get(index).cloned())
    }
}

fn exec_foreach(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    tail: &str,
    body: &Body<'_>,
) -> Result<Flow, SessionError> {
    check_loop_parentheses(tail)?;
    let (lname, rest) = leading_word(tail);
    if !crate::runtime::macros::is_local_macro_name(lname)
        || crate::runtime::macros::starts_with_wide_blank(rest)
    {
        return Err(SessionError::syntax(format!(
            "invalid foreach name `{lname}`"
        )));
    }
    let lname = lname.to_string();
    let (kw, rest) = leading_word(rest);
    let mut list = match kw.to_ascii_lowercase().as_str() {
        "in" => ForeachList::Fixed(unquoted_elements(rest)?),
        "of" => {
            let (kind, spec) = leading_word(rest);
            let spec = spec.trim();
            match kind.to_ascii_lowercase().as_str() {
                "loc" | "loca" | "local" | "glo" | "glob" | "globa" | "global" => {
                    let global = kind.to_ascii_lowercase().starts_with('g');
                    if spec.is_empty() || spec.split_whitespace().count() != 1 {
                        return Err(SessionError::syntax(
                            "foreach ... of local requires one name",
                        ));
                    }
                    if !global && spec == lname {
                        // The loop variable overwrites the list macro: iterate a snapshot.
                        let text = session.local_macro(spec).unwrap_or_default().to_string();
                        ForeachList::Fixed(unquoted_elements(&text)?)
                    } else {
                        ForeachList::Macro(MacroList::new(spec, global))
                    }
                }
                "var" | "varl" | "varli" | "varlis" | "varlist" => {
                    ForeachList::Fixed(resolve_foreach_varlist(session, spec)?)
                }
                "new" | "newl" | "newli" | "newlis" | "newlist" => {
                    ForeachList::Fixed(check_newlist(session, spec)?)
                }
                // The WHOLE list is expanded (and its 1600-element cap checked) before the first
                // iteration runs: `1/1601` is r(123) with no iteration at all.
                "num" | "numl" | "numli" | "numlis" | "numlist" => ForeachList::Fixed(
                    expand_numlist_capped(spec, FOREACH_NUMLIST_MAX_ELEMENTS)?
                        .into_iter()
                        .map(format_numlist_value)
                        .collect(),
                ),
                // Black-box Stata 19.5: `foreach x of any` is `foreach x in`.
                "any" if kind == "any" => ForeachList::Fixed(unquoted_elements(spec)?),
                other => {
                    return Err(SessionError::syntax(format!(
                        "foreach ... of {other}: invalid list type"
                    )));
                }
            }
        }
        other => {
            return Err(SessionError::syntax(format!(
                "foreach requires `in` or `of`, found `{other}`"
            )));
        }
    };

    // Skipped unless a pass runs.
    body.skip("foreach", true)?;
    let inner = loop_ctx(ctx);
    let mut index = 0usize;
    let mut passes = Passes::new(session);
    let result = loop {
        let element = match &mut list {
            ForeachList::Fixed(items) => items.get(index).cloned(),
            ForeachList::Macro(list) => list.element(session, index)?,
        };
        let Some(element) = element else {
            break Ok(passes.end());
        };
        index += 1;
        session.set_local_macro(lname.clone(), element);
        if let Some(end) = passes.run(session, inner, body) {
            break end;
        }
    };
    session.remove_local_macro(&lname);
    result
}

/// `text` with blanks around each of `marks`, so that splitting it at blanks yields them as words.
fn space_out(text: &str, marks: &[char]) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if marks.contains(&c) {
            out.extend([' ', c, ' ']);
        } else {
            out.push(c);
        }
    }
    out
}

/// The error of a word that cannot stand in a list: r(100) for the first word, where the list is
/// still wanted.
fn check_list_word(word: &str, first: bool) -> Result<(), SessionError> {
    match word {
        "if" | "in" | "using" | "with" | "," | "=" | "[" if first => {
            Err(SessionError::runtime(100, "varlist required"))
        }
        "if" | "in" | "using" | "," | "=" | "[" => {
            Err(SessionError::runtime(101, format!("{word} not allowed")))
        }
        "with" => Err(invalid_name(word)),
        _ => Ok(()),
    }
}

fn invalid_name(name: &str) -> SessionError {
    SessionError::syntax(format!("{name} invalid name"))
}

fn is_storage_type(word: &str) -> bool {
    let width = word.strip_prefix("str").and_then(|w| w.parse().ok());
    matches!(word, "byte" | "int" | "long" | "float" | "double" | "strL")
        || width.is_some_and(|w: u32| (1..=2045).contains(&w))
}

/// Stands for a term with time-series operators in the text of a list.
const TIME_SERIES_TERM: &str = "\u{1}";

/// The term with time-series operators at the start of `text`, as in `L(1/2).x`, `L.D.x`,
/// `D.(x y)` or `D(x y)`, and its length. The last one gets its dot.
fn time_series_term(text: &str) -> Option<(usize, String)> {
    let is_operator = |c: char| "LlFfDdSs".contains(c);
    if !text.starts_with(is_operator) {
        return None;
    }
    let mut at = 0;
    loop {
        let rest = &text[at..];
        let is_other = |c: char| !(c.is_ascii_digit() || is_operator(c));
        let word = rest.find(is_other).unwrap_or(rest.len());
        let behind = &rest[word..];
        if let Some(inside) = behind.strip_prefix('(') {
            let names = at + word;
            at = names + matching_close(behind.as_bytes(), 0, b'(', b')')? + 1;
            let is_number = |c: char| c.is_ascii_digit() || c == '-';
            let is_list = inside.trim_start().starts_with(is_number);
            if is_list && text[at..].starts_with(is_operator) {
                continue;
            }
            if is_list && text[at..].starts_with('(') {
                // `L(1/2)(x y)` is `L(1/2).(x y)`.
                at += matching_close(&text.as_bytes()[at..], 0, b'(', b')')? + 1;
                return Some((at, text[..at].to_string()));
            }
            if !is_list || !text[at..].starts_with('.') {
                let dot = if word > 0 && !is_list { "." } else { "" };
                return Some((at, format!("{}{dot}{}", &text[..names], &text[names..at])));
            }
            at += 1;
        } else if word > 0 && behind.starts_with('.') {
            at += word + 1;
        } else {
            let is_end = |c: char| c.is_whitespace() || matches!(c, '(' | ')' | ',' | '=' | '[');
            let name = rest.find(is_end).unwrap_or(rest.len());
            return (at > 0 && name > 0).then(|| (at + name, text[..at + name].to_string()));
        }
    }
}

/// Takes the terms with time-series operators out of a list.
fn take_time_series_terms(list: &str) -> Result<(String, Vec<String>), SessionError> {
    let (mut text, mut terms) = (String::new(), Vec::new());
    let mut rest = list;
    while let Some(c) = rest.chars().next() {
        let starts_word = text.is_empty() || text.ends_with([' ', '\t', '(', ')']);
        if let Some((end, term)) = time_series_term(rest).filter(|_| starts_word) {
            if rest[end..].starts_with(|c: char| !(c.is_whitespace() || "),=[".contains(c))) {
                return Err(invalid_name(rest));
            }
            terms.push(term);
            text.push_str(TIME_SERIES_TERM);
            rest = &rest[end..];
        } else {
            text.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    Ok((text, terms))
}

/// Refuses parentheses that only look like a list. Black-box Stata 19.5: one glued to a name is
/// r(198) (`x(y)`, but not `a - b(y)`), and one inside another is r(101).
fn check_list_parentheses(list: &str) -> Result<(), SessionError> {
    let mut depth = 0_usize;
    for (at, c) in list.char_indices() {
        if c == '(' {
            let ends_word = |c: char| c.is_whitespace() || "()".contains(c);
            let word = list[..at].rsplit(ends_word).next().unwrap_or("");
            let ends_range =
                word.contains('-') || list[..at - word.len()].trim_end().ends_with('-');
            if !word.is_empty() && !ends_range && !is_storage_type(word) {
                return Err(invalid_name(list));
            }
            if depth > 0 {
                return Err(SessionError::runtime(101, "( not allowed"));
            }
        }
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    Ok(())
}

/// The elements of `foreach ... of varlist`, repeated names included (`a b a` runs three times).
///
/// Black-box Stata 19.5: blanks around the dash of a range do not matter (`a1 - a3`, `a1 -a3`);
/// both ends must be names (`a* - b`, `a - b - c` and `a -` are r(198)), and a range against the
/// order of the dataset is r(111). `~` stands for any characters in the abbreviation of one
/// variable. Parentheses are skipped.
fn resolve_foreach_varlist(
    session: &StataSession,
    spec: &str,
) -> Result<Vec<String>, SessionError> {
    let dataset = session.dataset();
    let not_found = |name: &str| SessionError::runtime(111, format!("variable {name} not found"));
    let position = |name: &str| {
        if is_valid_stata_name_syntax(name) {
            return abbreviated_variable_index(dataset, name);
        }
        // Factor-variable and time-series operators have their own codes, but the variable is
        // looked up first.
        let (operator, rest) = name.rsplit_once('.').unwrap_or(("", name));
        let variable = rest.split('#').next().unwrap_or("");
        if is_valid_stata_name_syntax(variable) {
            abbreviated_variable_index(dataset, variable)?;
        } else if !variable.is_empty() {
            return Err(invalid_name(name));
        }
        let operator = operator.as_bytes().first().map(u8::to_ascii_lowercase);
        Err(match operator {
            _ if name.contains('#') => SessionError::runtime(101, "factor variables not allowed"),
            Some(b'i' | b'o' | b'b') => SessionError::runtime(101, "factor variables not allowed"),
            _ => invalid_name(name),
        })
    };
    check_raw_blanks(spec)?;
    let (spec, terms) = take_time_series_terms(spec)?;
    check_list_parentheses(&spec)?;
    let mut terms = terms.into_iter();
    let spaced = space_out(&spec, &['-', '(', ')', ',', '=', '[']);
    let mut words = spaced.split_whitespace().peekable();
    if words.peek().is_none() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let mut out: Vec<String> = Vec::new();
    let mut first = true;
    while let Some(word) = words.next() {
        check_list_word(word, first)?;
        first = false;
        if is_storage_type(word) {
            return Err(SessionError::runtime(101, format!("{word} not allowed")));
        }
        if word == TIME_SERIES_TERM {
            let term = terms.next().unwrap_or_default();
            if words.peek() == Some(&"-") || term.contains('#') {
                return Err(invalid_name(&term));
            }
            let names = unabbreviated_terms(session, &term, false)?;
            let is_string = |name: &String| {
                let variable = name.rsplit_once('.').map_or(name.as_str(), |(_, v)| v);
                let variable = dataset.variable(variable);
                variable.is_some_and(|v| v.storage_type().is_string())
            };
            if names.iter().any(is_string) {
                return Err(SessionError::runtime(109, "string variables not allowed"));
            }
            out.extend(names);
        } else if word == "_all" || word.contains(['*', '?', '~']) {
            let abbreviation = word.contains('~');
            if abbreviation && word.contains(['*', '?']) {
                return Err(invalid_name(word));
            }
            let names = crate::commands::resolve_varlist(dataset, &word.replace('~', "*"), false)?;
            if (names.is_empty() && word != "_all") || (abbreviation && names.len() != 1) {
                return Err(not_found(word));
            }
            if words.next_if_eq(&"-").is_some() {
                return Err(invalid_name(word));
            }
            out.extend(names);
        } else if !matches!(word, "(" | ")") {
            let from = position(word)?;
            let mut to = from;
            if words.next_if_eq(&"-").is_some() {
                let last = words.next().unwrap_or("");
                if !is_valid_stata_name_syntax(last) {
                    return Err(invalid_name(last));
                }
                to = abbreviated_variable_index(dataset, last)?;
            }
            if from > to {
                return Err(not_found(word));
            }
            out.extend(
                dataset.variables()[from..=to]
                    .iter()
                    .map(|v| v.name.clone()),
            );
        }
    }
    Ok(out)
}

/// Skip the `:label` a name of a newlist may carry; only `text` variables cannot have one.
fn skip_label<'a>(
    words: &mut std::iter::Peekable<impl Iterator<Item = &'a str>>,
    text: bool,
) -> Result<(), SessionError> {
    if words.next_if_eq(&":").is_some() {
        if text {
            return Err(SessionError::runtime(181, "may not label strings"));
        }
        if words.next() == Some(")") {
            return Err(SessionError::syntax("value label name expected"));
        }
    }
    Ok(())
}

/// The elements of `foreach ... of newlist`: new, distinct names. Black-box Stata 19.5: `x1-x3` is
/// `x1 x2 x3` (only the first name keeps leading zeros); a storage type (`byte x`, `byte(x y)`) and
/// the `:label` of a name or range are skipped. The names are checked one by one from the left:
/// r(198) if invalid, r(110) if taken, r(900) if there is no room for it under `c(maxvar)`.
fn check_newlist(session: &StataSession, spec: &str) -> Result<Vec<String>, SessionError> {
    let spaced = space_out(spec, &['-', '(', ')', ',', '=', '[', ':']);
    let mut words = spaced.split_whitespace().peekable();
    if words.peek().is_none() {
        return Err(SessionError::runtime(100, "newvarlist required"));
    }
    let max_vars = session.data_glue_state().settings.get("maxvar");
    let max_vars: usize = max_vars.and_then(|v| v.parse().ok()).unwrap_or(5000);
    let mut names: Vec<String> = Vec::new();
    let mut taken = std::collections::HashSet::new();
    let mut add = |name: String| {
        if !crate::commands::is_valid_stata_varname(&name) {
            return Err(invalid_name(&name));
        }
        if session.dataset().variable_index(&name).is_some() || !taken.insert(name.clone()) {
            let message = format!("variable {name} already defined");
            return Err(SessionError::runtime(110, message));
        }
        if session.dataset().variables().len() + names.len() >= max_vars {
            return Err(SessionError::runtime(900, "no room to add more variables"));
        }
        names.push(name);
        Ok(())
    };
    let (mut first, mut in_group, mut text) = (true, false, false);
    while let Some(word) = words.next() {
        check_list_word(word, first).map_err(
            |err| {
                if in_group { invalid_name(word) } else { err }
            },
        )?;
        first = false;
        if matches!(word, "_all" | "_skip") || (in_group && is_storage_type(word)) {
            return Err(SessionError::runtime(101, format!("{word} not allowed")));
        }
        if is_storage_type(word) {
            in_group = words.next_if_eq(&"(").is_some();
            text = word.starts_with("str");
            continue;
        }
        if in_group && word == ")" {
            (in_group, text) = (false, false);
            continue;
        }
        add(word.to_string())?;
        skip_label(&mut words, text)?;
        if words.next_if_eq(&"-").is_some() {
            let last = words.next().unwrap_or("");
            let stub = word.trim_end_matches(|c: char| c.is_ascii_digit());
            let number = |name: &str| {
                let digits = name.strip_prefix(stub)?;
                let plain = digits.bytes().all(|b| b.is_ascii_digit());
                plain.then(|| digits.parse::<i32>().ok()).flatten()
            };
            let (Some(from), Some(to)) = (number(word), number(last)) else {
                return Err(invalid_name(last));
            };
            if from >= to {
                return Err(invalid_name(last));
            }
            for number in from + 1..=to {
                add(format!("{stub}{number}"))?;
            }
            skip_label(&mut words, false)?;
        }
        text &= in_group;
    }
    Ok(names)
}

/// One token of a numlist (see [`NumlistLexer`]).
#[derive(Debug, Clone, Copy, PartialEq)]
enum NumTok {
    Num(f64),
    /// A missing value: `0` is `.`, `1..=26` are `.a` ..= `.z` (an overflowing literal such as
    /// `1e400` is `.`, as in Stata).
    Missing(u8),
    Slash,
    LParen,
    RParen,
    LBracket,
    RBracket,
    To,
    Colon,
}

/// One element of an expanded numlist: a number or a (system / extended) missing value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum NumlistItem {
    Num(f64),
    /// `0` is `.`, `1..=26` are `.a` ..= `.z`.
    Missing(u8),
}

impl NumlistItem {
    /// Stata's sort order: every number is below every missing value, and `.` < `.a` < ... <
    /// `.z`.
    pub(crate) fn stata_cmp(self, other: Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
            (Self::Num(_), Self::Missing(_)) => Ordering::Less,
            (Self::Missing(_), Self::Num(_)) => Ordering::Greater,
            (Self::Missing(a), Self::Missing(b)) => a.cmp(&b),
        }
    }

    /// The element as it appears in `r(numlist)` (numbers with `%15.0g`, `-0` as `0`).
    pub(crate) fn render(self) -> String {
        match self {
            Self::Num(v) => format_numlist_value(if v == 0.0 { 0.0 } else { v }),
            Self::Missing(0) => ".".to_string(),
            Self::Missing(k) => format!(".{}", char::from(b'a' + k - 1)),
        }
    }
}

fn numlist_error(spec: &str) -> SessionError {
    SessionError::runtime(121, format!("invalid numlist `{spec}`"))
}

/// Maximum number of elements of one expanded numlist (the whole list, every range and single
/// number combined) for `syntax ..., v(numlist)` and the standalone `numlist` command.
/// Black-box verified against Stata 19.5: `1/2500`, `2500(-1)1` and `1(1)2500` expand, while
/// `1/2501`, `2501/1`, `20001(2)1`, `1/1e12` and `1/1000 1/1000 1/1000` stop with r(123).
pub(crate) const NUMLIST_MAX_ELEMENTS: usize = 2500;

/// Maximum number of elements of the numlist of `foreach ... of numlist` (Stata 19.5
/// black-box: `1/1600`, `1/1000 1001/1600` and `1000001/1001600` run 1600 iterations, while
/// `1/1601`, `1/800 1/801` and `1/2500` stop with r(123) BEFORE the first iteration, whatever
/// the width of the elements).
pub(crate) const FOREACH_NUMLIST_MAX_ELEMENTS: usize = 1600;

/// r(123): the expanded numlist would exceed `max_len` elements.
pub(crate) fn numlist_too_many(spec: &str, max_len: usize) -> SessionError {
    SessionError::runtime(
        123,
        format!("numlist `{spec}` has more than {max_len} elements"),
    )
}

/// Relative tolerance used by Stata's numlist range stepper both for snapping stepped values
/// (`k >= 1`) onto nearby integers and for including a final `end` reached within rounding.
const NUMLIST_RANGE_TOLERANCE: f64 = 1e-14;

/// Number of elements `start, start+step, ...` through `end` of a numlist range, computed by
/// [`visit_numlist_range`] (the single shared stepper for `foreach`, standalone `numlist`, and
/// `syntax ..., opt(numlist)`). Returns `None` for invalid ranges and `Some(f64::INFINITY)`
/// when the range exceeds [`NUMLIST_MAX_ELEMENTS`].
#[cfg(test)]
pub(crate) fn numlist_range_len(start: f64, step: f64, end: f64) -> Option<f64> {
    let mut produced = 0usize;
    match visit_numlist_range(
        "range",
        &mut produced,
        NUMLIST_MAX_ELEMENTS,
        (start, step, end),
        &mut |_| Ok(()),
    ) {
        Ok(_) => Some(produced as f64),
        Err(err) if err.rc() == 123 => Some(f64::INFINITY),
        Err(_) => None,
    }
}

/// Incremental numlist tokenizer (Stata 19.5 black-box). Blanks and commas separate elements;
/// `/`, `(`, `)` and `:` are tokens of their own; every other maximal run of characters is ONE
/// word: a number (`1`, `-2`, `+.5`, `1e-2`), a missing value (`.`, `.a` .. `.z`), the
/// lowercase keyword `to`, or else malformed (r(121)). So `1-2`, `1+2`, `1.5-2`, `1e5-2`,
/// `3to9` and `1x` are single malformed words, while `1 -2` is the numbers 1 and -2. Tokens are
/// read on demand, so each element is produced (and checked) before anything after it is lexed.
struct NumlistLexer<'a> {
    spec: &'a str,
    pos: usize,
    after_element: bool,
}

impl<'a> NumlistLexer<'a> {
    fn new(spec: &'a str) -> Self {
        Self {
            spec,
            pos: 0,
            after_element: false,
        }
    }

    fn is_operator(b: u8) -> bool {
        matches!(b, b'/' | b'(' | b')' | b'[' | b']' | b':')
    }

    fn is_word_end(b: u8) -> bool {
        b.is_ascii_whitespace() || b == b',' || Self::is_operator(b)
    }

    fn bytes(&self) -> &'a [u8] {
        self.spec.as_bytes()
    }

    fn skip_blanks(&mut self) {
        while self
            .bytes()
            .get(self.pos)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.pos += 1;
        }
    }

    /// The token starting at `pos` (which holds no blank or comma) and the offset after it.
    fn token_at(&self, pos: usize) -> Result<(NumTok, usize), SessionError> {
        let bytes = self.bytes();
        let op = match bytes[pos] {
            b'/' => Some(NumTok::Slash),
            b'(' => Some(NumTok::LParen),
            b')' => Some(NumTok::RParen),
            b'[' => Some(NumTok::LBracket),
            b']' => Some(NumTok::RBracket),
            b':' => Some(NumTok::Colon),
            _ => None,
        };
        if let Some(op) = op {
            return Ok((op, pos + 1));
        }
        let end = bytes[pos..]
            .iter()
            .position(|b| Self::is_word_end(*b))
            .map_or(bytes.len(), |n| pos + n);
        let word = &bytes[pos..end];
        let token = match word {
            b"to" => NumTok::To,
            b"." => NumTok::Missing(0),
            [b'.', c @ b'a'..=b'z'] => NumTok::Missing(c - b'a' + 1),
            _ if (word[0].is_ascii_digit() || matches!(word[0], b'+' | b'-' | b'.'))
                && word.iter().all(|b| {
                    b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-')
                }) =>
            {
                let value: f64 = self.spec[pos..end]
                    .parse()
                    .map_err(|_| numlist_error(self.spec))?;
                // A literal beyond the double range is Stata's system missing value.
                if value.is_finite() {
                    NumTok::Num(value)
                } else {
                    NumTok::Missing(0)
                }
            }
            _ => return Err(numlist_error(self.spec)),
        };
        Ok((token, end))
    }

    /// The next token after blanks and at most one comma following a prior element
    /// (`None` at the end of the list; leading or consecutive commas are r(121)).
    fn next_element_token(&mut self) -> Result<Option<NumTok>, SessionError> {
        self.skip_blanks();
        if self.bytes().get(self.pos) == Some(&b',') {
            if !self.after_element {
                return Err(numlist_error(self.spec));
            }
            self.pos += 1;
            self.skip_blanks();
            if self.bytes().get(self.pos) == Some(&b',') {
                return Err(numlist_error(self.spec));
            }
        }
        if self.pos >= self.bytes().len() {
            return Ok(None);
        }
        let (token, end) = self.token_at(self.pos)?;
        self.pos = end;
        self.after_element = true;
        Ok(Some(token))
    }

    /// The range operator (`/`, `(`, `:` or `to`) that follows a number after blanks, consumed;
    /// `None` (nothing consumed) when anything else follows. Only that one token is looked at,
    /// and a comma ends the element (`1 3,to 9` is r(121)).
    fn take_range_operator(&mut self) -> Option<NumTok> {
        let mut pos = self.pos;
        while self.bytes().get(pos).is_some_and(u8::is_ascii_whitespace) {
            pos += 1;
        }
        let bytes = self.bytes();
        let (token, end) = match bytes.get(pos) {
            Some(b'/') => (NumTok::Slash, pos + 1),
            Some(b'(') => (NumTok::LParen, pos + 1),
            Some(b'[') => (NumTok::LBracket, pos + 1),
            Some(b':') => (NumTok::Colon, pos + 1),
            Some(b't')
                if bytes[pos..].starts_with(b"to")
                    && bytes.get(pos + 2).is_none_or(|b| Self::is_word_end(*b)) =>
            {
                (NumTok::To, pos + 2)
            }
            _ => return None,
        };
        self.pos = end;
        Some(token)
    }

    /// The token after blanks, which must be `expected` (r(121) otherwise; a comma or the end
    /// of the list ends the range too early).
    fn expect_after_blanks(&mut self, expected: NumTok) -> Result<(), SessionError> {
        self.skip_blanks();
        match self.bytes().get(self.pos) {
            Some(b) if *b != b',' => {
                let (token, end) = self.token_at(self.pos)?;
                if token != expected {
                    return Err(numlist_error(self.spec));
                }
                self.pos = end;
                Ok(())
            }
            _ => Err(numlist_error(self.spec)),
        }
    }

    /// The number after blanks (a missing value, an operator, a comma or the end of the list
    /// is r(121)).
    fn number_after_blanks(&mut self) -> Result<f64, SessionError> {
        self.skip_blanks();
        match self.bytes().get(self.pos) {
            Some(b) if *b != b',' => match self.token_at(self.pos)? {
                (NumTok::Num(value), end) => {
                    self.pos = end;
                    Ok(value)
                }
                _ => Err(numlist_error(self.spec)),
            },
            _ => Err(numlist_error(self.spec)),
        }
    }
}

/// Visit the elements of the numlist range `start, start+step, ...` through `end`, stopping
/// with r(123) once `max_len` elements have been produced (`1/1e12`, `1(1e-17)2`, and
/// `9007199254740991/9007199254740992` produce at most `max_len`). Returns the last element.
///
/// Black-box verified against Stata 19.5 across >200 boundary assertions:
/// - `start` (`step_num == 0`) is never snapped (`1(1000000000)2` -> `1`, `1e-16(1)2` ->
///   `1e-16 1 2`);
/// - each step `next_x = x + step` snaps to `next_x.round()` (normalizing `-0.0` to `0.0`)
///   when `|next_x - next_x.round()| <= step_tol`, where
///   `step_tol = 1e-14 * (|next_x - start| + |step|)` depends ONLY on distance traveled so far
///   (not on `end`), so `0(1.00000000000003)3` does NOT snap step 1 (`3e-14 > 2e-14`, 3
///   elements and `integer` -> r(126)), while `0(1.00000000000002)3` snaps (`2e-14 <= 2e-14`),
///   `0(0.1)1` ends at exact `1.0`, and `0(0.1)249.99999999999997` snaps step 2500 to `250.0`
///   and stops at 2500 elements;
/// - when `end` is reached at `step_num` within `end_tol = 1e-14 * (|end - start| + |step|)`
///   (`|((end - start) / step) - step_num| * |step| <= end_tol`) without crossing an integer
///   boundary on overshoot, the final element snaps to `end` and then applies integer snapping
///   (so `0(0.3)15.9` -> 54 elements ending at `15.9`, `1000(0.1)1001` -> 11 ending at `1001`,
///   `0(0.1)1.0000000000000002` keeps `1.0` so `1.0000000000000002/2, ascending` succeeds, and
///   `0(0.3)0.900000000000012` snaps to `end` while `0(0.3)0.900000000000013` does not).
fn visit_numlist_range(
    spec: &str,
    produced: &mut usize,
    max_len: usize,
    (start, step, end): (f64, f64, f64),
    visit: &mut dyn FnMut(NumlistItem) -> Result<(), SessionError>,
) -> Result<f64, SessionError> {
    if !step.is_finite() || !start.is_finite() || !end.is_finite() {
        return Err(numlist_error(spec));
    }
    if start == end {
        if *produced >= max_len {
            return Err(numlist_too_many(spec, max_len));
        }
        *produced += 1;
        visit(NumlistItem::Num(start))?;
        return Ok(start);
    }
    if step == 0.0 || (step > 0.0 && start > end) || (step < 0.0 && start < end) {
        return Err(numlist_error(spec));
    }
    let end_tol = NUMLIST_RANGE_TOLERANCE * ((end - start).abs() + step.abs());
    let snap_int = |v: f64, tol: f64| -> f64 {
        let rounded = v.round();
        if (v - rounded).abs() <= tol {
            if rounded == 0.0 { 0.0 } else { rounded }
        } else {
            v
        }
    };
    let hits_end_at = |k: usize| -> bool {
        let ratio = (end - start) / step;
        ratio.is_finite() && (ratio - k as f64).abs() * step.abs() <= end_tol
    };
    let mut x = start;
    let mut last = start;
    let mut step_num = 0usize;
    while x.is_finite() && if step > 0.0 { x <= end } else { x >= end } {
        if *produced >= max_len {
            return Err(numlist_too_many(spec, max_len));
        }
        let mut next_x = x + step;
        if next_x.is_finite() {
            let step_tol = NUMLIST_RANGE_TOLERANCE * ((next_x - start).abs() + step.abs());
            next_x = snap_int(next_x, step_tol);
        }
        let exits_next = !next_x.is_finite()
            || if step > 0.0 {
                next_x > end
            } else {
                next_x < end
            };
        let emitted = if exits_next && step_num > 0 && x.fract() != 0.0 && hits_end_at(step_num) {
            end
        } else {
            x
        };
        last = emitted;
        *produced += 1;
        visit(NumlistItem::Num(last))?;
        step_num += 1;
        x = next_x;
    }
    if step_num > 0 && x.is_finite() && hits_end_at(step_num) {
        let same_int = if step > 0.0 {
            x.floor() == end.floor()
        } else {
            x.ceil() == end.ceil()
        };
        if same_int {
            if *produced >= max_len {
                return Err(numlist_too_many(spec, max_len));
            }
            last = end;
            *produced += 1;
            visit(NumlistItem::Num(last))?;
        }
    }
    Ok(last)
}

/// Push the iteratively stepped elements of `(start, step, end)` into `out`, enforcing
/// `max_len` (r(123)), so `syntax ..., opt(numlist)` uses the exact same stepper as `foreach`
/// and the standalone `numlist` command.
pub(crate) fn push_numlist_range(
    spec: &str,
    out: &mut Vec<f64>,
    max_len: usize,
    start: f64,
    step: f64,
    end: f64,
) -> Result<(), SessionError> {
    let mut produced = out.len();
    visit_numlist_range(
        spec,
        &mut produced,
        max_len,
        (start, step, end),
        &mut |item| {
            if let NumlistItem::Num(v) = item {
                out.push(v);
            }
            Ok(())
        },
    )?;
    Ok(())
}

/// Expand a Stata numlist (`1 2 3`, `1/5`, `5/1`, `0(2)10`, `1 3 to 9`, `1 3 : 9`, `.`, `.a`),
/// handing every element to `visit` IN ORDER as it is produced. Black-box verified against
/// Stata 19.5:
///
/// - the list is read left to right, one element (or one range) at a time, and each element
///   is handed to `visit` BEFORE the rest of the list is lexed, so `numlist "1.2 bad",
///   integer` is r(126) on `1.2`, never r(121) on `bad`;
/// - a number followed (after blanks) by `/b` or `(d)b` is a range (`1 / 3`, `1 (1) 3`); a
///   number `b` followed by `to c` or `: c` continues from the PREVIOUS element `a` with step
///   `b - a` (`1/3 5 to 9` is `1 2 3 5 7 9`; `5 to 9`, `1 3 to 3` and `1 3 To 9` are r(121));
/// - a range end never starts another range (`1/3/5`, `1/3 to 9` are r(121)), a missing value
///   is never a range bound, and `1-2` is one malformed word (r(121)) while `1 -2` is 1, -2.
///
/// At most `max_len` elements are ever produced: the next one is r(123). Returns the number of
/// elements.
/// Event emitted by [`visit_numlist_events`]:
/// - `CheckStart(a)` runs before parsing the tail of a range (checks order vs previous element
///   first -> r(124), then `range()` -> r(125));
/// - `CheckEndpoint { value, start }` runs as soon as the range endpoint is read, even before
///   checking `previous.is_none()` / `c == a` / `span <= 0` on `to` / `:` (checks `range()`
///   FIRST -> r(125), then when `value != start`, order vs `start` -> r(124));
/// - `EmitRangeItem(item)` delivers each element of a range whose bounds were already validated;
/// - `Emit(item)` delivers a standalone number or missing value.
#[derive(Debug, Clone, Copy)]
pub(crate) enum NumlistEvent {
    CheckStart(f64),
    CheckEndpoint { value: f64, start: f64 },
    EmitRangeItem(NumlistItem),
    Emit(NumlistItem),
}

pub(crate) fn visit_numlist(
    spec: &str,
    max_len: usize,
    visit: &mut dyn FnMut(NumlistItem) -> Result<(), SessionError>,
) -> Result<usize, SessionError> {
    visit_numlist_events(spec, max_len, &mut |event| match event {
        NumlistEvent::CheckStart(_) | NumlistEvent::CheckEndpoint { .. } => Ok(()),
        NumlistEvent::Emit(item) | NumlistEvent::EmitRangeItem(item) => visit(item),
    })
}

pub(crate) fn visit_numlist_events(
    spec: &str,
    max_len: usize,
    on_event: &mut dyn FnMut(NumlistEvent) -> Result<(), SessionError>,
) -> Result<usize, SessionError> {
    let mut lexer = NumlistLexer::new(spec);
    let mut produced = 0usize;
    // The last element produced, when it is a number (the start of a `to` / `:` step).
    let mut previous: Option<f64> = None;
    while let Some(token) = lexer.next_element_token()? {
        let a = match token {
            NumTok::Num(a) => a,
            NumTok::Missing(code) => {
                if produced >= max_len {
                    return Err(numlist_too_many(spec, max_len));
                }
                produced += 1;
                on_event(NumlistEvent::Emit(NumlistItem::Missing(code)))?;
                previous = None;
                continue;
            }
            _ => return Err(numlist_error(spec)),
        };
        let range_op = lexer.take_range_operator();
        if range_op.is_some() {
            on_event(NumlistEvent::CheckStart(a))?;
        }
        previous = Some(match range_op {
            Some(NumTok::Slash) => {
                let b = lexer.number_after_blanks()?;
                on_event(NumlistEvent::CheckEndpoint { value: b, start: a })?;
                let step = if b >= a { 1.0 } else { -1.0 };
                visit_numlist_range(spec, &mut produced, max_len, (a, step, b), &mut |item| {
                    on_event(NumlistEvent::EmitRangeItem(item))
                })?
            }
            Some(open @ (NumTok::LParen | NumTok::LBracket)) => {
                let d = lexer.number_after_blanks()?;
                let close = if open == NumTok::LParen {
                    NumTok::RParen
                } else {
                    NumTok::RBracket
                };
                lexer.expect_after_blanks(close)?;
                let b = lexer.number_after_blanks()?;
                on_event(NumlistEvent::CheckEndpoint { value: b, start: a })?;
                // `a(d)b` / `a[d]b` steps by |d| TOWARD `b` (`5(2)1` is 5 3 1, like `5(-2)1`).
                let step = if (b - a) * d < 0.0 { -d } else { d };
                visit_numlist_range(spec, &mut produced, max_len, (a, step, b), &mut |item| {
                    on_event(NumlistEvent::EmitRangeItem(item))
                })?
            }
            Some(_) => {
                let c = lexer.number_after_blanks()?;
                on_event(NumlistEvent::CheckEndpoint { value: c, start: a })?;
                let start = previous.ok_or_else(|| numlist_error(spec))?;
                if c == a {
                    return Err(numlist_error(spec));
                }
                let step = a - start;
                // The end must lie strictly beyond `b` in the direction of the step.
                let span = (c - a) / step;
                if span.is_nan() || span <= 0.0 {
                    return Err(numlist_error(spec));
                }
                visit_numlist_range(spec, &mut produced, max_len, (a, step, c), &mut |item| {
                    on_event(NumlistEvent::EmitRangeItem(item))
                })?
            }
            None => {
                if produced >= max_len {
                    return Err(numlist_too_many(spec, max_len));
                }
                produced += 1;
                on_event(NumlistEvent::Emit(NumlistItem::Num(a)))?;
                a
            }
        });
    }
    Ok(produced)
}

/// Numlist elements render with `%15.0g` (`.1234567890123`, `1.23456789e+16`).
fn format_numlist_value(value: f64) -> String {
    super::expr_ext::format_display(crate::dataset::StataNum::from_f64(value), "%15.0g")
        .map_or_else(
            || format_macro_number(value),
            |text| text.trim().to_string(),
        )
}

/// Expand a Stata numlist of at most `max_len` elements (`1 2 3`, `1/5`, `5/1`, `0(2)10`,
/// `1 3 to 9`, `1 3 : 9`); a missing value is r(121) here. The cardinality is checked as the
/// list is produced, so `20001(2)1` or `1/1e12` stops with r(123) after at most `max_len`
/// elements instead of allocating.
pub(crate) fn expand_numlist_capped(spec: &str, max_len: usize) -> Result<Vec<f64>, SessionError> {
    let mut out = Vec::new();
    visit_numlist(spec, max_len, &mut |item| match item {
        NumlistItem::Num(v) => {
            out.push(v);
            Ok(())
        }
        NumlistItem::Missing(_) => Err(numlist_error(spec)),
    })?;
    Ok(out)
}

/// [`expand_numlist_capped`] at [`NUMLIST_MAX_ELEMENTS`] (2500) elements.
pub(crate) fn expand_numlist(spec: &str) -> Result<Vec<f64>, SessionError> {
    expand_numlist_capped(spec, NUMLIST_MAX_ELEMENTS)
}

fn parse_forvalues_number(text: &str) -> Result<f64, SessionError> {
    let text = text.trim();
    if let Some(v) = text.parse::<f64>().ok().filter(|v| v.is_finite()) {
        return Ok(v);
    }
    // Stata 19.5 `forvalues` also accepts IEEE-754 hex floats (`+1.0000000000000X+000`) and
    // Fortran `d`/`D` scientific exponents (`1d0`, `1.5D-1`).
    if let Some(crate::dataset::StataNum::Finite(v)) =
        super::expr_ext::parse_stata_hex_float(text, true)
        && v.is_finite()
    {
        return Ok(v);
    }
    if text.bytes().any(|b| matches!(b, b'd' | b'D'))
        && !text.bytes().any(|b| matches!(b, b'e' | b'E'))
    {
        let normalized = text.replace(['d', 'D'], "e");
        if let Some(v) = normalized.parse::<f64>().ok().filter(|v| v.is_finite()) {
            return Ok(v);
        }
    }
    Err(SessionError::syntax(format!(
        "invalid forvalues range element `{text}`"
    )))
}

fn exec_forvalues(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    tail: &str,
    body: &Body<'_>,
) -> Result<Flow, SessionError> {
    let Some((lhs, raw_range)) = tail.split_once('=') else {
        return Err(SessionError::syntax("forvalues requires `lname = range`"));
    };
    let lname = lhs.trim();
    if !crate::runtime::macros::is_local_macro_name(lname) || lname != lhs.trim_ascii() {
        return Err(SessionError::syntax(format!(
            "invalid forvalues name `{lname}`"
        )));
    }
    // Black-box Stata 19.5 accepts both `forvalues k = 1/3` and `forvalues k == 1/3` (without
    // whitespace between the two `=`), while rejecting `= =` and `===` with r(198).
    let range = raw_range.strip_prefix('=').unwrap_or(raw_range).trim();
    let (start, step, end) = if let Some((a, b)) = range.split_once('/') {
        let start = parse_forvalues_number(a)?;
        (start, 1.0, parse_forvalues_number(b)?)
    } else if let Some(open) = range.find('(') {
        let close = range[open..]
            .find(')')
            .map(|idx| idx + open)
            .ok_or_else(|| SessionError::syntax("forvalues: unmatched `(`"))?;
        (
            parse_forvalues_number(&range[..open])?,
            parse_forvalues_number(&range[open + 1..close])?,
            parse_forvalues_number(&range[close + 1..])?,
        )
    } else if let Some((head, end)) = range.split_once(':') {
        let parts: Vec<&str> = head.split_whitespace().collect();
        let [a, b] = parts.as_slice() else {
            return Err(SessionError::syntax(format!(
                "invalid forvalues range `{range}`"
            )));
        };
        let start = parse_forvalues_number(a)?;
        (
            start,
            parse_forvalues_number(b)? - start,
            parse_forvalues_number(end)?,
        )
    } else {
        // Black-box Stata 19.5: `to` must be a standalone lowercase whitespace-delimited keyword
        // (`1 2 to 4` is valid; `1 2 TO 4`, `1 2to4`, `1 2to 4`, `1 2 to4` are r(198)).
        let parts: Vec<&str> = range.split_whitespace().collect();
        let [a, b, "to", end] = parts.as_slice() else {
            return Err(SessionError::syntax(format!(
                "invalid forvalues range `{range}`"
            )));
        };
        let start = parse_forvalues_number(a)?;
        (
            start,
            parse_forvalues_number(b)? - start,
            parse_forvalues_number(end)?,
        )
    };
    if step == 0.0 {
        return Err(SessionError::syntax("forvalues step may not be zero"));
    }

    body.skip("forvalues", true)?;
    let lname = lname.to_string();
    let inner = loop_ctx(ctx);
    let mut passes = Passes::new(session);
    // Stata accumulates the loop value in binary floating point (`v += step`) and compares it
    // with `end` exactly: `1(0.1)1.3` stops at 1.2 because 1.1 + 0.1 + 0.1 > 1.3.
    let mut value = start;
    let result = loop {
        if (step > 0.0 && value > end) || (step < 0.0 && value < end) {
            break Ok(passes.end());
        }
        session.set_local_macro(lname.clone(), format_macro_number(value));
        if let Some(end) = passes.run(session, inner, body) {
            break end;
        }
        value += step;
    };
    session.remove_local_macro(&lname);
    result
}

// ---------------------------------------------------------------------------------------------
// do / run / include, args, error
// ---------------------------------------------------------------------------------------------

/// Split `filename [arguments]`, honouring `"..."` / `` `"..."' `` quoting of the filename. As in
/// Stata 19.5, a quote that is never closed takes the rest of the line (`do "file.do`).
pub(crate) fn split_filename(rest: &str) -> (String, &str) {
    let rest = rest.trim();
    let (name, args) = if let Some(inner) = rest.strip_prefix("`\"") {
        inner.split_once("\"'").unwrap_or((inner, ""))
    } else if let Some(inner) = rest.strip_prefix('"') {
        inner.split_once('"').unwrap_or((inner, ""))
    } else {
        rest.split_at(rest.find(char::is_whitespace).unwrap_or(rest.len()))
    };
    (name.to_string(), args)
}

/// The file that `do` and `doedit` mean by `filename`, if the session may read it: with `.do`
/// when it has no extension. r(601) if there is none.
pub(crate) fn find_do_file(
    session: &StataSession,
    filename: &str,
) -> Result<std::path::PathBuf, SessionError> {
    let mut path = session.lexical_path(filename);
    if path.extension().is_none() {
        path.set_extension("do");
    }
    let path = session.authorize_path(&path, crate::session::PathAccess::Read)?;
    let missing = if session.is_virtual_fs() {
        !session.fs_is_file(&path)
    } else {
        std::fs::symlink_metadata(&path).is_err()
    };
    if missing {
        return Err(SessionError::runtime(
            601,
            format!("file {} not found", path.display()),
        ));
    }
    Ok(path)
}

/// `do`/`run` (new local frame, `` `0' `` and positional arguments; `run` is silent) and
/// `include` (runs in the caller's frame, no arguments).
pub(crate) fn exec_nested_script(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    command: &str,
    rest: &str,
) -> Result<Flow, SessionError> {
    let (filename, args) = split_filename(rest);
    if filename.is_empty() {
        return Err(SessionError::syntax(format!(
            "{command} requires a filename"
        )));
    }
    let path = find_do_file(session, &filename)?;
    let source = crate::runtime::ado_loader::read_executable_source(session, &path)
        .map(|bytes| crate::byte_text::bytes_to_text(&bytes).into_owned())
        .map_err(|err| {
            SessionError::runtime(
                603,
                format!("file {} could not be opened: {err}", path.display()),
            )
        })?;
    let source_name = path.display().to_string();
    let args = args.trim();

    if command == "include" {
        if !args.is_empty() {
            return Err(SessionError::syntax("include does not accept arguments"));
        }
        keep_else_state(session, |session| {
            execute_source_at_depth(session, &source_name, &source, None, ctx.depth + 1, false)
        })?;
        return Ok(Flow::Normal);
    }

    let quiet = command != "do";
    session.push_local_frame();
    session.set_arguments(args);
    let prev_output = session.output_enabled();
    if quiet {
        session.set_output_enabled(false);
    }
    // A do-file is not code of the `.ado` file whose program runs it: it sees no private
    // subprograms of that file, and Mata functions it defines are global (tagged with the
    // do-file's own SHA-256 when it is a `.mata` file).
    session.push_ado_context(None::<Arc<str>>);
    // Black-box Stata 19.5: a `version` statement in a do-file holds only until the do-file
    // ends (`include` shares its caller's version instead).
    let caller_versions = session.versions();
    let caller_rng = session.rng_setting();
    let outer_caller = session.replace_caller_version(session.version_num());
    let result = keep_else_state(session, |session| {
        execute_source_at_depth(session, &source_name, &source, None, ctx.depth + 1, false)
    });
    session.replace_caller_version(outer_caller);
    session.set_versions(caller_versions);
    session.select_rng(caller_rng);
    session.pop_ado_context();
    session.set_output_enabled(prev_output);
    session.drop_local_frame();
    result?;
    if !quiet {
        session.write_output_line("end of do-file");
    }
    Ok(Flow::Normal)
}

/// `args name1 [name2 ...]`: copy positional arguments `` `1' ``, `` `2' ``, ... into names.
/// Black-box Stata 19.5: numeric macro names such as `args 0` are valid local macro names, and
/// without a name nothing happens.
pub(crate) fn exec_args(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.name_arguments(&argument_names(rest)?);
    Ok(())
}

/// The names behind `args`.
pub(super) fn argument_names(rest: &str) -> Result<Vec<&str>, SessionError> {
    let names: Vec<&str> = rest.split_whitespace().collect();
    for name in &names {
        let is_digit_macro = !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit());
        if !is_digit_macro && !is_valid_stata_name(name) {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
    }
    Ok(names)
}

/// `error exp`: raise return code `exp` (`error 0` does nothing).
pub(crate) fn exec_error(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // Black-box Stata 19.5: the number is rounded, one below 0, above 100000 or missing is r(100000),
    // and what cannot be read is r(197).
    let rc = match eval_scalar_expr(session, rest.trim()) {
        Ok(StataScalar::Float(code)) => match (code + 0.5).floor() {
            code if (0.0..=100_000.0).contains(&code) => code as i32,
            _ => 100_000,
        },
        Ok(StataScalar::Missing(_)) => 100_000,
        _ => return Err(SessionError::runtime(197, "invalid syntax")),
    };
    if rc == 0 {
        return Ok(());
    }
    Err(SessionError::runtime(rc, format!("error {rc}")))
}

// ---------------------------------------------------------------------------------------------
// preserve / restore
// ---------------------------------------------------------------------------------------------

/// `preserve [, changed]`.
pub(crate) fn exec_preserve(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let options = rest
        .trim()
        .trim_start_matches(',')
        .trim()
        .to_ascii_lowercase();
    match options.as_str() {
        "" => session.preserve_dataset(),
        "changed" | "change" | "chang" => session.preserve_changed_flag(),
        other => Err(SessionError::option_not_allowed(other)),
    }
}

/// `restore [, preserve | not]`.
pub(crate) fn exec_restore(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let options = rest
        .trim()
        .trim_start_matches(',')
        .trim()
        .to_ascii_lowercase();
    let mode = match options.as_str() {
        "" => RestoreMode::Restore,
        "preserve" => RestoreMode::KeepSnapshot,
        "not" => RestoreMode::Discard,
        other => return Err(SessionError::option_not_allowed(other)),
    };
    session.restore_dataset(mode)
}

/// Legacy Stata `for [X in] <listtype> <list> [\ <listtype> <list> ...] [, opts]: <cmd> [\ <cmd>...]`.
pub(crate) fn exec_legacy_for(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    rest: &str,
) -> Result<Flow, SessionError> {
    // Split on top-level `:` separating list spec from command template.
    let Some(colon) = find_outside_quotes(rest, |_, byte| byte == b':') else {
        return Err(SessionError::syntax("for: `:` required before command"));
    };
    let (lhs_raw, cmd_tpl) = (&rest[..colon], rest[colon + 1..].trim());
    if cmd_tpl.is_empty() {
        return Err(SessionError::syntax("for: command required after `:`"));
    }
    // Parse optional trailing `, options` from `lhs_raw` (`noheader`, `stop`, `nostop`, `pause`,
    // `dryrun`). Reject unknown options instead of silently discarding them.
    let (lists_raw, opts_raw) = crate::commands::split_options(lhs_raw);
    let mut dryrun = false;
    let mut nostop = false;
    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        match l.as_str() {
            "noh" | "nohe" | "nohea" | "nohead" | "noheade" | "noheader" => {}
            "stop" => nostop = false,
            "nostop" => nostop = true,
            "pause" => {}
            "dryrun" | "dry" => dryrun = true,
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed on for",
                    opt.name
                )));
            }
        }
    }
    let default_placeholders = ["X", "Y", "Z", "A", "B", "C", "D", "E", "F", "G"];
    let mut placeholders: Vec<String> = Vec::new();
    let mut lists: Vec<Vec<String>> = Vec::new();

    for (li, chunk) in lists_raw.split('\\').enumerate() {
        let mut s = chunk.trim();
        if s.is_empty() {
            continue;
        }
        // Check legacy `<PLACEHOLDER> in <listtype> <spec>` form.
        let (w1, after1) = leading_word(s);
        let (w2, after2) = leading_word(after1);
        let placeholder = if w2.eq_ignore_ascii_case("in") {
            s = after2.trim();
            w1.to_string()
        } else {
            default_placeholders
                .get(li)
                .copied()
                .unwrap_or("X")
                .to_string()
        };
        let (kind_raw, spec_raw) = leading_word(s);
        let kind = kind_raw.to_ascii_lowercase();
        let spec = spec_raw.trim();
        let items: Vec<String> = if kind == "any" || kind == "new" {
            unquoted_elements(spec)?
        } else if kind.len() >= 3 && "numlist".starts_with(&kind) {
            expand_numlist(spec)?
                .into_iter()
                .map(format_numlist_value)
                .collect()
        } else if kind.len() >= 3 && "varlist".starts_with(&kind) {
            crate::commands::resolve_varlist(session.dataset(), spec, false)?
        } else {
            return Err(SessionError::syntax(format!(
                "for: invalid list type `{kind_raw}`"
            )));
        };
        placeholders.push(placeholder);
        lists.push(items);
    }

    if lists.is_empty() {
        return Err(SessionError::syntax("for: at least one list required"));
    }
    let n_iters = lists[0].len();
    if lists.iter().any(|l| l.len() != n_iters) {
        return Err(SessionError::runtime(
            198,
            "for: lists do not have the same number of elements",
        ));
    }
    // Split command template on unquoted `\`.
    let sub_cmds: Vec<&str> = cmd_tpl
        .split('\\')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let inner_ctx = loop_ctx(ctx);
    for iter in 0..n_iters {
        for sub in &sub_cmds {
            let mut cmd = (*sub).to_string();
            for (ph, list) in placeholders.iter().zip(&lists) {
                let val = list.get(iter).map(String::as_str).unwrap_or("");
                cmd = cmd.replace(ph.as_str(), val);
            }
            if dryrun {
                session.write_output_line(&format!("-> {cmd}"));
                continue;
            }
            match execute_expanded(session, inner_ctx, line_number, &cmd) {
                Ok(Flow::Normal) => {}
                Ok(Flow::LoopContinue) => break,
                Ok(Flow::LoopBreak) => return Ok(Flow::Normal),
                Ok(other) => return Ok(other),
                Err(_) if nostop => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(Flow::Normal)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lines that no plan fits must not be tried again on every call, and a program that has no other
    /// lines must not take anything along.
    #[test]
    fn a_program_with_nothing_to_remember_goes_on_without() {
        for (lines, is_nothing) in [
            ("", true),
            ("* text\ndescribe", true),
            ("describe\nforvalues j = 1/`1' {\nlocal y = `j'\n}", true),
            ("args n", false),
            ("describe\ndisplay `1'", false),
            ("describe\nlocal y = `1'", false),
            ("describe\nif `1' > 1 {\ndescribe\n}", false),
        ] {
            let folder = tempfile::tempdir().unwrap();
            let mut session = StataSession::new(folder.path());
            let script = format!(
                "program p\n{lines}\nend\nforvalues i = 1/{} {{\np 2\n}}\n",
                CALLS_TO_LEARN + 4
            );
            session.run_script(&script).unwrap();
            let program = session.stored_program("p").unwrap();
            let calls = program.calls.load(Ordering::Relaxed);
            assert_eq!(calls == NOTHING_KNOWN, is_nothing, "{lines}: {calls}");
            assert_eq!(program.own.lock().unwrap().is_none(), is_nothing, "{lines}");
        }
    }
}
