//! Per-[`BlockItem`](super::control_flow::BlockItem) cached command & expression plans (`OPT-23`).
//!
//! Loops in Stata (`forvalues`, `foreach`, `while`) compile their body into `BlockItem`s once per
//! loop entry. Every `BlockItem::Statement` carries a [`CachedStmtSlot`] keyed strictly by
//! `(dataset.epochs().schema(), session.varabbrev())` (noting that `DatasetEpochs::schema()`
//! invalidates on every variable add/drop/rename/reorder/retype/clear/restore while staying
//! constant across row-only `sort`!).
//!
//! Three fail-closed caching tiers preserve 100% StataNow/SE 19.5 semantics:
//! 1. **Macro-free plans** (zero `` ` `` and zero `$`): zero macro expansion, pre-peeled
//!    prefixes, pre-bound `sort` / `replace` (schema-pure `BoundNumExpr` or live `r(scalar)`) /
//!    single-var `summarize` / `regress` (`ParsedRegressPlan`).
//! 2. **Simple value-macro templates** (e.g. `` qui sum `v' [aw=`w'] if `id' == `i' ``,
//!    `` qui replace `y' = r(mean) if `id' == `i' ``, `` qui replace `u' = uniform() ``,
//!    `` qui sort `u' ``): zero `expand_line` allocation, guarded by strict plain-atom validation
//!    that rejects any whitespace, wildcards, quotes, commas, or operators and falls back cleanly
//!    to full `expand_line_mut` + `execute_expanded` on any dynamic syntax injection.
//! 3. **Loop-invariant expanded-text plans** (e.g. `` qui reg `dep' `rhs', `opts' `` inside a
//!    60,000-rep permutation loop): always runs full `expand_line_mut_cow` once per iteration,
//!    then reuses the compiled plan whenever the expanded text and `(schema_epoch, varabbrev)`
//!    match (giving up permanently after `MAX_RECOMPILE_MISSES` consecutive text changes).
//!
//! `local`, `scalar` and the one-line `if` and `else` have plans of their own ([`line_plan`]), and so
//! have small commands like `display` and `post` ([`command_plan`]) and calls of programs
//! ([`call_plan`]).

mod call_plan;
mod command_plan;
pub(crate) mod line_plan;

use std::borrow::Cow;

use crate::commands::narrowing::Narrowing;
use crate::commands::stats::resolve_varlist_as_listed;
use crate::commands::{
    RowSelection, abbreviated_variable_index, eval_bound_slice_into_mask, extract_if_in,
    parse_options, resolve_varlist, split_options,
};
use crate::dataset::{ColumnData, StataDataset, StataNum, StataStorageType};
use crate::estimation::ols_direct::{
    ParsedRegressPlan, exec_regress_plan, try_compile_regress_plan,
};
use crate::estimation::postest::contains_matrix_scalar_func;
use crate::estimation::sample::{WeightKind, extract_weight_clause};
use crate::session::{SessionError, StataMissing, StataScalar, StataSession};

use self::call_plan::CallPlan;
use self::command_plan::CommandPlan;
use self::line_plan::{BranchPlan, LinePlan, Taken};
use super::control_flow::{LineStream, exec_expanded_line, run_branch};
use super::expr::{BinaryOp, BoundEvalCtx, BoundNumExpr, Expr, parse_expr};
use super::{
    ExecCtx, Flow, SmallPrefixes, exec_program_body, execute_expanded, execute_statement,
    failed_command, is_single_line_else, peel_prefixes, repetitions, split_command_word,
    visible_program, with_prefixes,
};

/// Stop attempting `ExpandedCache` recompiles after this many consecutive expanded-text misses.
const MAX_RECOMPILE_MISSES: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlanKey {
    schema_epoch: u64,
    varabbrev: bool,
}

impl PlanKey {
    #[inline]
    fn current(session: &StataSession) -> Self {
        Self {
            schema_epoch: session.dataset().epochs().schema(),
            varabbrev: session.varabbrev(),
        }
    }
}

/// Opaque per-`BlockItem::Statement` cache state.
#[derive(Debug, Default)]
pub(crate) struct CachedStmtSlot(CachedStmtState);

impl CachedStmtSlot {
    pub(crate) const fn uncompiled() -> Self {
        Self(CachedStmtState::Uncompiled)
    }

    /// With a plan for `line` that outlasts a run, if there is one.
    pub(crate) fn lasting(line: &str) -> Option<Self> {
        CachedStmtState::lasting(line).map(Self)
    }

    /// Whether it still has the plan of [`Self::lasting`].
    pub(crate) fn is_lasting(&self) -> bool {
        use CachedStmtState::{Branch, Call, Command, Line};
        matches!(self.0, Line(_) | Branch(_) | Command(_) | Call(_))
    }

    /// Drop what depends on the data and the settings of a run, and its long texts.
    pub(crate) fn forget(&mut self) {
        match &mut self.0 {
            CachedStmtState::Line(plan) => plan.forget(),
            CachedStmtState::Branch(plan) => plan.forget(),
            CachedStmtState::Command(plan) => plan.forget(),
            CachedStmtState::Call(plan) => plan.forget(),
            _ => *self = Self::uncompiled(),
        }
    }
}

#[derive(Debug, Default)]
enum CachedStmtState {
    #[default]
    Uncompiled,
    /// Statement is not eligible for caching; dispatch directly via `execute_statement`.
    PermanentFallback,
    /// A `local` or `scalar`.
    Line(Box<LinePlan>),
    /// A one-line `if` or `else`.
    Branch(Box<BranchPlan>),
    /// One of the small commands.
    Command(Box<CommandPlan>),
    /// The call of a program.
    Call(Box<CallPlan>),
    /// Macro-free statement (contains neither `` ` `` nor `$`) with pre-peeled prefixes.
    MacroFree {
        prefixes: SmallPrefixes,
        body_start: usize,
        body_end: usize,
        plan: Option<(PlanKey, CompiledPlan)>,
        compile_misses: u8,
    },
    /// Simple value-macro template guarded at runtime by strict plain-atom validation.
    MacroTemplate {
        prefixes: SmallPrefixes,
        template: SimpleMacroTemplate,
    },
    /// Statement with macros whose *expanded* text may repeat across loop iterations.
    ExpandedCache {
        last_expanded: String,
        prefixes: SmallPrefixes,
        key: PlanKey,
        plan: CompiledPlan,
        miss_streak: u8,
    },
}

#[derive(Debug)]
enum CompiledPlan {
    Sort {
        key_indices: Vec<usize>,
        key_names: Vec<String>,
    },
    ReplaceBound {
        target_idx: usize,
        rhs: BoundNumExpr,
        rhs_has_rng: bool,
        if_pred: CachedIfPred,
    },
    ReplaceFromR {
        target_idx: usize,
        r_scalar_name: String,
        if_pred: CachedIfPred,
    },
    SummarizeSingle {
        var_idx: usize,
        weight: Option<(usize, WeightKind)>,
        if_pred: CachedIfPred,
        detail: bool,
        meanonly: bool,
    },
    Regress {
        /// The command as typed. A program of that name runs in its place.
        word: String,
        /// The whole command.
        text: String,
        plan: Box<ParsedRegressPlan>,
    },
}

#[derive(Debug, Clone)]
enum CachedIfPred {
    All,
    NumEq {
        col_idx: usize,
        target: StataNum,
    },
    NumNe {
        col_idx: usize,
        target: StataNum,
    },
    StrEq {
        col_idx: usize,
        literal: Vec<u8>,
    },
    Bound {
        bound: BoundNumExpr,
        /// Rows outside of which it does not hold, like those with `id == 7`.
        narrowing: Option<Narrowing>,
    },
}

impl CachedIfPred {
    fn references_col(&self, col: usize) -> bool {
        match self {
            Self::All => false,
            Self::NumEq { col_idx, .. }
            | Self::NumNe { col_idx, .. }
            | Self::StrEq { col_idx, .. } => *col_idx == col,
            Self::Bound { bound, .. } => bound.references_col(col),
        }
    }

    fn eval(&self, session: &StataSession) -> RowSelection {
        let ds = session.dataset();
        let n_obs = ds.n_obs();
        match self {
            Self::All => RowSelection::All(n_obs),
            Self::NumEq { col_idx, target } => select_num_eq(ds, *col_idx, *target),
            Self::NumNe { col_idx, target } => select_num_ne(ds, *col_idx, *target),
            Self::StrEq { col_idx, literal } => select_str_eq(ds, *col_idx, literal),
            Self::Bound { bound, narrowing } => {
                if let BoundNumExpr::Const(v) = bound {
                    return if v.is_truthy() {
                        RowSelection::All(n_obs)
                    } else {
                        RowSelection::Range(0, 0)
                    };
                }
                if let Some(narrowing) = narrowing
                    && let Some(rows) = narrowing.selected(bound, session, 0..n_obs, None)
                {
                    return rows;
                }
                let ctx = BoundEvalCtx::from_session(session);
                let prep = bound.prepare_cols(&ctx);
                let mut mask = vec![false; n_obs];
                eval_bound_slice_into_mask(bound, &prep, &ctx, 0, &mut mask, None);
                RowSelection::Mask(mask)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum AtomSlot {
    Literal(String),
    LocalMacro(String),
}

impl AtomSlot {
    #[inline]
    fn resolve<'a>(&'a self, session: &'a StataSession) -> Option<&'a str> {
        match self {
            Self::Literal(s) => Some(s.as_str()),
            Self::LocalMacro(name) => {
                let val = session.local_macro(name)?;
                validate_ident_atom(val).then_some(val)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum NumSlot {
    Literal(StataNum),
    LocalMacro(String),
}

impl NumSlot {
    #[inline]
    fn resolve(&self, session: &StataSession) -> Option<StataNum> {
        match self {
            Self::Literal(n) => Some(*n),
            Self::LocalMacro(name) => validate_num_atom(session.local_macro(name)?),
        }
    }
}

#[derive(Debug, Clone)]
enum SimpleReplaceRhs {
    RScalar(String),
    Num(NumSlot),
}

#[derive(Debug, Clone)]
enum SimpleMacroTemplate {
    /// `sort <slot1> [<slot2> ...]`
    Sort(Vec<AtomSlot>),
    /// `replace <target> = uniform()` or `runiform()`
    ReplaceUniform { target: AtomSlot },
    /// `replace <target> = r(<name>)|<num> if <key> ==|!= <val>`
    ReplaceSimpleIfEq {
        target: AtomSlot,
        rhs: SimpleReplaceRhs,
        key: AtomSlot,
        negated: bool,
        key_val: NumSlot,
    },
    /// `sum <var> [[aw|fw]=<wvar>] [if <key> ==|!= <val>] [, detail|meanonly]`
    Summarize {
        var: AtomSlot,
        weight: Option<(AtomSlot, WeightKind)>,
        if_clause: Option<(AtomSlot, bool, NumSlot)>,
        detail: bool,
        meanonly: bool,
    },
}

/// Attempt to execute `raw_statement` through its per-`BlockItem` cache slot.
///
/// In a repetition that is watched (`repetitions`), only statements of its list have a plan.
/// Templates know no others.
///
/// Returns `Some(result)` when the statement was executed (either via a cached fast path or, for
/// `ExpandedCache`, via a single macro expansion + `execute_expanded` so macro side effects never
/// run twice). Returns `None` when the caller should run normal `execute_statement`.
///
/// The statement may be a line of a `stream` that runs line by line, where one of its macros may
/// hold the brace that opens a block.
pub(crate) fn try_exec_cached(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    raw_statement: &str,
    slot: &mut CachedStmtSlot,
    stream: Option<&LineStream>,
) -> Option<Result<Flow, SessionError>> {
    let state = &mut slot.0;
    if matches!(state, CachedStmtState::PermanentFallback) {
        return None;
    }
    // Any active `by`-group context or row restriction bypasses the cache cleanly.
    if session.row_restriction().is_some() || session.by_group_context().is_some() {
        return None;
    }
    // Another session may have run on this thread.
    crate::commands::set_thread_varabbrev(session.varabbrev());
    crate::estimation::factor::set_thread_user_version(session.user_version_num());

    let run_expanded = |session: &mut StataSession, expanded: &str| match stream {
        Some(stream) => {
            exec_expanded_line(session, ctx, stream, line_number, raw_statement, expanded)
        }
        None => execute_expanded(session, ctx, line_number, expanded),
    };
    match state {
        CachedStmtState::PermanentFallback => None,
        CachedStmtState::Line(_)
        | CachedStmtState::Branch(_)
        | CachedStmtState::Command(_)
        | CachedStmtState::Call(_) => {
            let is_line = stream.is_some();
            exec_lasting_plan(session, ctx, line_number, raw_statement, state, is_line)
        }
        CachedStmtState::MacroFree {
            prefixes,
            body_start,
            body_end,
            plan,
            compile_misses,
        } => {
            let key = PlanKey::current(session);
            let needs_compile = plan.as_ref().is_none_or(|(k, _)| *k != key);
            if needs_compile {
                let body = &raw_statement[*body_start..*body_end];
                if let Some(compiled) = compile_expanded_plan(session, body) {
                    *plan = Some((key, compiled));
                    *compile_misses = 0;
                } else {
                    *plan = None;
                    *compile_misses = compile_misses.saturating_add(1);
                    if *compile_misses >= MAX_RECOMPILE_MISSES {
                        *state = CachedStmtState::PermanentFallback;
                    }
                    return None;
                }
            }
            let (_, compiled) = plan.as_ref().expect("compiled above");
            exec_compiled_plan(session, raw_statement, prefixes, compiled)
        }
        CachedStmtState::MacroTemplate { prefixes, template } => {
            exec_macro_template(session, raw_statement, prefixes, template)
        }
        CachedStmtState::ExpandedCache {
            last_expanded,
            prefixes,
            key,
            plan,
            miss_streak,
        } => {
            let expanded = match expand_once(session, raw_statement) {
                ExpandOutcome::Expanded(s) => s,
                ExpandOutcome::Finished(res) => return Some(res),
            };
            let cur_key = PlanKey::current(session);
            if expanded.as_ref() == last_expanded.as_str() {
                if *key != cur_key {
                    let trimmed = expanded.trim();
                    let (new_prefixes, body) = peel_prefixes(trimmed);
                    let body = body.trim();
                    if let Some(new_plan) = compile_expanded_plan(session, body) {
                        *prefixes = new_prefixes;
                        *key = cur_key;
                        *plan = new_plan;
                        *miss_streak = 0;
                    } else {
                        return Some(run_expanded(session, &expanded));
                    }
                }
                if let Some(res) = exec_compiled_plan(session, &expanded, prefixes, plan) {
                    return Some(res);
                }
                return Some(run_expanded(session, &expanded));
            }
            // Expanded text changed since the previous iteration.
            *miss_streak = miss_streak.saturating_add(1);
            if *miss_streak >= MAX_RECOMPILE_MISSES {
                *state = CachedStmtState::PermanentFallback;
                return Some(run_expanded(session, &expanded));
            }
            let trimmed = expanded.trim();
            let (new_prefixes, body) = peel_prefixes(trimmed);
            let body = body.trim();
            if let Some(new_plan) = compile_expanded_plan(session, body) {
                last_expanded.clear();
                last_expanded.push_str(&expanded);
                *prefixes = new_prefixes;
                *key = cur_key;
                *plan = new_plan;
                *miss_streak = 0;
                if let Some(res) = exec_compiled_plan(session, &expanded, prefixes, plan) {
                    return Some(res);
                }
            }
            Some(run_expanded(session, &expanded))
        }
        CachedStmtState::Uncompiled => {
            init_and_exec(session, ctx, line_number, raw_statement, state, stream)
        }
    }
}

impl CachedStmtState {
    fn lasting(line: &str) -> Option<Self> {
        if let Some(plan) = LinePlan::new(line) {
            return Some(Self::Line(Box::new(plan)));
        }
        if let Some(plan) = BranchPlan::new(line) {
            return Some(Self::Branch(Box::new(plan)));
        }
        if let Some(plan) = CommandPlan::new(line) {
            return Some(Self::Command(Box::new(plan)));
        }
        CallPlan::new(line).map(|plan| Self::Call(Box::new(plan)))
    }
}

/// [`try_exec_cached`] with a plan of [`CachedStmtState::lasting`].
fn exec_lasting_plan(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    raw_statement: &str,
    state: &mut CachedStmtState,
    is_line: bool,
) -> Option<Result<Flow, SessionError>> {
    match state {
        CachedStmtState::Line(_) => exec_line_plan(session, raw_statement, state),
        CachedStmtState::Branch(_) => {
            exec_branch_plan(session, ctx, line_number, raw_statement, state, is_line)
        }
        CachedStmtState::Command(_) => exec_command_plan(session, raw_statement, state, is_line),
        CachedStmtState::Call(_) => exec_call_plan(session, ctx, raw_statement, state, is_line),
        _ => None,
    }
}

fn exec_line_plan(
    session: &mut StataSession,
    raw_statement: &str,
    state: &mut CachedStmtState,
) -> Option<Result<Flow, SessionError>> {
    let CachedStmtState::Line(plan) = state else {
        return None;
    };
    if let Some(done) = plan.run(session, raw_statement) {
        let done = done.map(|()| Flow::Normal);
        let result = with_prefixes(session, &plan.prefixes, |_| done);
        failed_command::note_statement(session, raw_statement, &result);
        return Some(result);
    }
    if plan.is_spent() {
        // Its function may still need no more than the text.
        *state = match CommandPlan::of_known_word(raw_statement.trim()) {
            Some(plan) => CachedStmtState::Command(Box::new(plan)),
            None => CachedStmtState::PermanentFallback,
        };
    }
    None
}

fn exec_command_plan(
    session: &mut StataSession,
    raw_statement: &str,
    state: &mut CachedStmtState,
    is_line: bool,
) -> Option<Result<Flow, SessionError>> {
    let CachedStmtState::Command(plan) = state else {
        return None;
    };
    if plan.fill(session, raw_statement, is_line).is_some() {
        let result = with_prefixes(session, &plan.prefixes, |session| {
            plan.run(session).map(|()| Flow::Normal)
        });
        failed_command::note_statement(session, raw_statement, &result);
        return Some(result);
    }
    if plan.is_spent() {
        *state = CachedStmtState::PermanentFallback;
    }
    None
}

fn exec_call_plan(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    raw_statement: &str,
    state: &mut CachedStmtState,
    is_line: bool,
) -> Option<Result<Flow, SessionError>> {
    let CachedStmtState::Call(plan) = state else {
        return None;
    };
    let Some((program, file)) = plan.fill(session, raw_statement, is_line) else {
        if plan.is_spent() {
            *state = CachedStmtState::PermanentFallback;
        }
        return None;
    };
    let text = plan.text();
    let flow = with_prefixes(session, &plan.prefixes, |session| {
        crate::runtime::expr_ext::reset_running_sums();
        let run = |session: &mut StataSession| {
            let args = split_command_word(text).1;
            exec_program_body(session, &program, args, ctx.depth, file)?;
            Ok(Flow::Normal)
        };
        if session.is_watched() {
            repetitions::watched_command(session, text, run)
        } else {
            run(session)
        }
    });
    failed_command::note(session, text, &flow);
    if flow.is_ok() && session.lacks_xtreg_re_rmse() {
        crate::estimation::postest::cache_xtreg_re_rmse_if_missing(session);
    }
    Some(flow)
}

fn exec_branch_plan(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    raw_statement: &str,
    state: &mut CachedStmtState,
    is_line: bool,
) -> Option<Result<Flow, SessionError>> {
    let CachedStmtState::Branch(plan) = state else {
        return None;
    };
    let taken = plan.test(session, raw_statement, is_line);
    if let (Some(taken), Some(branch)) = (taken, &mut plan.branch) {
        let mut run = |session: &mut StataSession| {
            let (command, cache) = (&branch.command, &mut branch.cache);
            try_exec_cached(session, ctx, line_number, command, cache, None)
                .unwrap_or_else(|| execute_statement(session, ctx, line_number, command))
        };
        let result = with_prefixes(session, &plan.prefixes, |session| match taken? {
            Taken::Passed => Ok(Flow::Normal),
            Taken::If(true) => run_branch(session, run),
            Taken::If(false) => {
                session.set_else_skip(false);
                Ok(Flow::Normal)
            }
            Taken::Else => run(session),
        });
        failed_command::note_statement(session, raw_statement, &result);
        return Some(result);
    }
    if plan.is_spent() {
        *state = CachedStmtState::PermanentFallback;
    }
    None
}

enum ExpandOutcome<'a> {
    Expanded(Cow<'a, str>),
    Finished(Result<Flow, SessionError>),
}

fn expand_once<'a>(session: &mut StataSession, raw_statement: &'a str) -> ExpandOutcome<'a> {
    match super::macros::expand_line_mut_cow(session, raw_statement) {
        Ok(expanded) => ExpandOutcome::Expanded(expanded),
        Err(SessionError::MacroError { .. })
            if session.else_skip() && is_single_line_else(raw_statement) =>
        {
            ExpandOutcome::Finished(Ok(Flow::Normal))
        }
        Err(err) => ExpandOutcome::Finished(Err(err)),
    }
}

fn init_and_exec(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    raw_statement: &str,
    slot: &mut CachedStmtState,
    stream: Option<&LineStream>,
) -> Option<Result<Flow, SessionError>> {
    let trimmed = raw_statement.trim();
    if trimmed.is_empty() || trimmed.starts_with('*') || trimmed.starts_with("//") {
        *slot = CachedStmtState::PermanentFallback;
        return None;
    }
    if let Some(plan) = CachedStmtState::lasting(trimmed) {
        *slot = plan;
        let is_line = stream.is_some();
        return exec_lasting_plan(session, ctx, line_number, raw_statement, slot, is_line);
    }

    let has_macros = raw_statement
        .as_bytes()
        .iter()
        .any(|&b| b == b'`' || b == b'$');

    // Tier 1: Macro-free statement.
    if !has_macros {
        let (prefixes, body) = peel_prefixes(trimmed);
        let body = body.trim();
        if body.is_empty() || !is_cacheable_command_head(body) {
            *slot = CachedStmtState::PermanentFallback;
            return None;
        }
        let body_start = body.as_ptr() as usize - raw_statement.as_ptr() as usize;
        let body_end = body_start + body.len();
        let key = PlanKey::current(session);
        if let Some(compiled) = compile_expanded_plan(session, body) {
            let res = exec_compiled_plan(session, raw_statement, &prefixes, &compiled);
            *slot = CachedStmtState::MacroFree {
                prefixes,
                body_start,
                body_end,
                plan: Some((key, compiled)),
                compile_misses: 0,
            };
            return res;
        }
        // Not cacheable under current schema (e.g. string column or TS operator); try normal path.
        *slot = CachedStmtState::PermanentFallback;
        return None;
    }

    // Tier 2: Simple value-macro template (no `$`, no compound quotes, no `\` before `` ` ``,
    // no inline expressions `` `= ``/`` `: ``, no `++`/`--`).
    if is_simple_macro_candidate(trimmed) {
        let (prefixes, body) = peel_prefixes(trimmed);
        let body = body.trim();
        if !body.is_empty()
            && let Some(template) = parse_simple_macro_template(body)
        {
            let res = exec_macro_template(session, raw_statement, &prefixes, &template);
            *slot = CachedStmtState::MacroTemplate { prefixes, template };
            return res;
        }
    }

    // Tier 3: Check whether this macro-bearing statement could plausibly expand to a cacheable
    // loop-invariant command (`regress`, `sort`, `replace`, `summarize`, or a macro command word
    // like `` qui `cmd' ``). Skip non-cacheable statements (`local`, `matrix`, `if`, `else`,
    // `display`, `test`, ...) immediately so they pay zero overhead.
    let (_, raw_body) = peel_prefixes(trimmed);
    let raw_body = raw_body.trim();
    let first_byte = raw_body.as_bytes().first().copied().unwrap_or(0);
    let maybe_cacheable = matches!(first_byte, b'`' | b'$') || is_cacheable_command_head(raw_body);
    if !maybe_cacheable {
        *slot = CachedStmtState::PermanentFallback;
        return None;
    }

    // Expand once and attempt to build an `ExpandedCache` plan.
    let expanded = match expand_once(session, raw_statement) {
        ExpandOutcome::Expanded(s) => s,
        ExpandOutcome::Finished(res) => return Some(res),
    };
    let exp_trimmed = expanded.trim();
    if exp_trimmed.is_empty() || exp_trimmed.starts_with('*') || exp_trimmed.starts_with("//") {
        *slot = CachedStmtState::PermanentFallback;
        return Some(Ok(Flow::Normal));
    }
    // A block, unless the brace is in quotes. It may be there on this pass only.
    if let Some(stream) = stream
        && expanded.contains('{')
    {
        *slot = CachedStmtState::PermanentFallback;
        let done = exec_expanded_line(session, ctx, stream, line_number, raw_statement, &expanded);
        return Some(done);
    }
    let (prefixes, body) = peel_prefixes(exp_trimmed);
    let body = body.trim();
    if !body.is_empty()
        && let Some(plan) = compile_expanded_plan(session, body)
    {
        let key = PlanKey::current(session);
        let res = exec_compiled_plan(session, &expanded, &prefixes, &plan);
        *slot = CachedStmtState::ExpandedCache {
            last_expanded: expanded.into_owned(),
            prefixes,
            key,
            plan,
            miss_streak: 0,
        };
        if let Some(r) = res {
            return Some(r);
        }
        // Fallback using the stored `last_expanded` without cloning.
        let CachedStmtState::ExpandedCache { last_expanded, .. } = slot else {
            unreachable!();
        };
        return Some(execute_expanded(session, ctx, line_number, last_expanded));
    }
    *slot = CachedStmtState::PermanentFallback;
    Some(execute_expanded(session, ctx, line_number, &expanded))
}

#[inline]
fn is_simple_macro_candidate(s: &str) -> bool {
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'$' | b'\\' => return false,
            b'`' => {
                if let Some(&next) = bytes.get(i + 1)
                    && matches!(next, b'"' | b'=' | b':' | b'`')
                {
                    return false;
                }
            }
            b'+' if bytes.get(i + 1) == Some(&b'+') => return false,
            b'-' if bytes.get(i + 1) == Some(&b'-') => return false,
            _ => {}
        }
    }
    true
}

#[inline]
fn is_cacheable_command_head(body: &str) -> bool {
    let (cmd, _) = split_command_word(body);
    // Reject uppercase (could match a user program), `by:`/`bysort:`, `if`/`else`, `mata`, etc.
    if cmd.bytes().any(|b| b.is_ascii_uppercase()) {
        return false;
    }
    matches!(
        cmd,
        "so" | "sor"
            | "sort"
            | "replace"
            | "su"
            | "sum"
            | "summ"
            | "summa"
            | "summar"
            | "summari"
            | "summariz"
            | "summarize"
            | "reg"
            | "regr"
            | "regre"
            | "regres"
            | "regress"
            | "_regress"
    )
}

/// Compile an already macro-free command body (after prefix peeling) into a reusable
/// [`CompiledPlan`], or return `None` to fall back to the general executor.
fn compile_expanded_plan(session: &StataSession, body: &str) -> Option<CompiledPlan> {
    if !is_cacheable_command_head(body)
        || visible_program(session, split_command_word(body).0).is_some()
        || !super::repetitions::may_run_directly(session, body)
    {
        return None;
    }
    // Bail out on any matrix scalar function call (`el(`, `rowsof(`, ...) or coef ref (`_b[`).
    if contains_matrix_scalar_func(body)
        || body.contains("_b[")
        || body.contains("_se[")
        || body.contains("_coef[")
        || body.contains(")[")
    {
        return None;
    }
    let (cmd, rest) = split_command_word(body);
    match cmd {
        "so" | "sor" | "sort" => compile_sort_plan(session, rest),
        "replace" => compile_replace_plan(session, rest),
        "su" | "sum" | "summ" | "summa" | "summar" | "summari" | "summariz" | "summarize" => {
            compile_summarize_plan(session, rest)
        }
        "reg" | "regr" | "regre" | "regres" | "regress" | "_regress" => {
            compile_regress_plan(session, body, rest)
        }
        _ => None,
    }
}

fn compile_sort_plan(session: &StataSession, rest: &str) -> Option<CompiledPlan> {
    if rest.contains('[') || rest.contains(',') {
        return None;
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(rest).ok()?;
    if if_expr.is_some() || in_range.is_some() {
        return None;
    }
    let key_names = resolve_varlist(session.dataset(), &varlist_raw, false).ok()?;
    if key_names.is_empty() {
        return None;
    }
    let key_indices: Vec<usize> = key_names
        .iter()
        .map(|name| session.dataset().variable_index(name))
        .collect::<Option<Vec<_>>>()?;
    Some(CompiledPlan::Sort {
        key_indices,
        key_names,
    })
}

fn compile_replace_plan(session: &StataSession, rest: &str) -> Option<CompiledPlan> {
    if rest.contains('[') {
        return None;
    }
    let (main, opts_raw) = split_options(rest);
    if !opts_raw.trim().is_empty() {
        return None;
    }
    let (lhs_raw, rhs_raw) = split_top_level_assign(main)?;
    let var_name = lhs_raw.trim();
    if var_name.is_empty() || var_name.contains(char::is_whitespace) {
        return None;
    }
    let target_idx = session.dataset().variable_index(var_name)?;
    if session.dataset().variables()[target_idx]
        .storage_type()
        .is_string()
    {
        return None;
    }
    let (exp_raw, if_expr, in_range) = extract_if_in(rhs_raw).ok()?;
    if exp_raw.is_empty() || in_range.is_some() {
        return None;
    }
    let if_pred = match if_expr.as_deref() {
        None => CachedIfPred::All,
        Some(cond) => {
            let pred = compile_cached_if_pred(session, cond, Some(target_idx))?;
            if pred.references_col(target_idx) {
                return None;
            }
            pred
        }
    };

    // Special case: `replace x = r(scalar_name) [if ...]` reads `r()` fresh on every iteration.
    if let Some(r_name) = parse_r_scalar_call(exp_raw.trim()) {
        return Some(CompiledPlan::ReplaceFromR {
            target_idx,
            r_scalar_name: r_name.to_string(),
            if_pred,
        });
    }

    let ast = parse_expr(&exp_raw).ok()?;
    if !expr_is_schema_pure(&ast, session.dataset()) {
        return None;
    }
    let bound_rhs = BoundNumExpr::compile(&ast, session, Some(target_idx), true)?;
    let rhs_has_rng = bound_rhs.has_rng();
    Some(CompiledPlan::ReplaceBound {
        target_idx,
        rhs: bound_rhs,
        rhs_has_rng,
        if_pred,
    })
}

fn compile_summarize_plan(session: &StataSession, rest: &str) -> Option<CompiledPlan> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw).ok()?;
    let mut detail = false;
    let mut meanonly = false;
    for opt in &opts {
        if opt.arg.is_some() {
            return None;
        }
        let n = opt.name.as_str();
        if !n.is_empty() && "detail".starts_with(n) {
            detail = true;
        } else if n.len() >= 4 && "meanonly".starts_with(n) {
            meanonly = true;
        } else if !n.is_empty() && "format".starts_with(n) {
            // Display option only.
        } else {
            return None;
        }
    }
    if detail && meanonly {
        return None;
    }

    let (body, weight_spec) = extract_weight_clause(main).ok()?;
    // Reject any remaining `[` (matrix refs, empty weight clauses, etc.).
    if body.contains('[') {
        return None;
    }
    let weight = match weight_spec {
        None => None,
        Some(w) => {
            if !matches!(w.kind, WeightKind::Analytic | WeightKind::Frequency) {
                return None;
            }
            let w_tok = w.expr.trim();
            if !validate_ident_atom(w_tok) {
                return None;
            }
            let w_idx = abbreviated_variable_index(session.dataset(), w_tok).ok()?;
            if session.dataset().variables()[w_idx]
                .storage_type()
                .is_string()
            {
                return None;
            }
            Some((w_idx, w.kind))
        }
    };

    let (varlist_raw, if_expr, in_range) = extract_if_in(&body).ok()?;
    if in_range.is_some() || varlist_raw.contains('.') {
        return None;
    }
    let var_names = resolve_varlist_as_listed(session.dataset(), &varlist_raw, true).ok()?;
    let [single_var] = var_names.as_slice() else {
        return None;
    };
    let var_idx = session.dataset().variable_index(single_var)?;
    let if_pred = match if_expr.as_deref() {
        None => CachedIfPred::All,
        Some(cond) => compile_cached_if_pred(session, cond, None)?,
    };
    Some(CompiledPlan::SummarizeSingle {
        var_idx,
        weight,
        if_pred,
        detail,
        meanonly,
    })
}

fn compile_regress_plan(session: &StataSession, body: &str, rest: &str) -> Option<CompiledPlan> {
    // Black-box Stata 19.5: direct `regress` (outside `by:`/`bysort:`) rejects standalone
    // parenthesized groups like `regress y (x z) w` with `r(198)` / `r(101)`; decline caching so
    // the loop/block body runs through `runtime/mod.rs`'s guard rather than bypassing it.
    if session.row_restriction().is_none()
        && super::reject_regress_standalone_paren_groups(rest).is_err()
    {
        return None;
    }
    // Reject empty weight clauses (`[]`) or any matrix/subscript `[` outside a simple weight clause.
    if body.contains('[') {
        let (main, _) = split_options(rest);
        let (no_wt, wt) = extract_weight_clause(main).ok()?;
        let wt = wt?;
        if no_wt.contains('[') || !validate_ident_atom(wt.expr.trim()) {
            return None;
        }
        // Also ensure no `[` inside options (e.g. `level(...)`) or after options.
        if rest.matches('[').count() != 1 {
            return None;
        }
    }
    // If `if` qualifier exists, reject if it could reference scalars/returns/matrix refs
    // that `ParsedRegressPlan` still evaluates dynamically — actually `exec_regress_plan`
    // evaluates `sample_spec.if_expr` freshly via `build_estimation_sample`, so `if` with
    // scalars/r() IS evaluated fresh on every call! Only `rewrite_statement_refs` must be
    // guaranteed a no-op (which our `contains_matrix_scalar_func` + `[` check above guarantees!).
    let plan = try_compile_regress_plan(session, rest).ok()??;
    Some(CompiledPlan::Regress {
        word: split_command_word(body).0.to_string(),
        text: body.to_string(),
        plan: Box::new(plan),
    })
}

/// Runs the plan of `statement`, whose macros are expanded.
fn exec_compiled_plan(
    session: &mut StataSession,
    statement: &str,
    prefixes: &SmallPrefixes,
    plan: &CompiledPlan,
) -> Option<Result<Flow, SessionError>> {
    // Guard RNG support before executing any cached RNG expression (`set rng mt64s` safety).
    if matches!(
        plan,
        CompiledPlan::ReplaceBound {
            rhs_has_rng: true,
            ..
        }
    ) && !session.rng_is_supported()
    {
        return None;
    }
    if let CompiledPlan::Regress { word, .. } = plan
        && visible_program(session, word).is_some()
    {
        return None;
    }
    let res = with_prefixes(session, prefixes, |session| {
        match plan {
            CompiledPlan::Sort {
                key_indices,
                key_names,
            } => {
                crate::commands::data::exec_sort_resolved(session, key_indices, key_names);
            }
            CompiledPlan::ReplaceBound {
                target_idx,
                rhs,
                if_pred,
                ..
            } => {
                let selection = if_pred.eval(session);
                crate::commands::data::exec_replace_bound_selection(
                    session,
                    *target_idx,
                    rhs,
                    &selection,
                );
            }
            CompiledPlan::ReplaceFromR {
                target_idx,
                r_scalar_name,
                if_pred,
            } => {
                let Some(val) = lookup_r_numeric(session, r_scalar_name) else {
                    return Err(SessionError::type_mismatch("type mismatch"));
                };
                let selection = if_pred.eval(session);
                crate::commands::data::exec_replace_bound_selection(
                    session,
                    *target_idx,
                    &BoundNumExpr::Const(val),
                    &selection,
                );
            }
            CompiledPlan::SummarizeSingle {
                var_idx,
                weight,
                if_pred,
                detail,
                meanonly,
            } => {
                let selection = if_pred.eval(session);
                if weight.is_none() && !*detail {
                    crate::commands::inspect::exec_summarize_single_unweighted(
                        session, *var_idx, &selection, *meanonly,
                    );
                } else {
                    crate::commands::vars_egen::exec_summarize_single_bound(
                        session, *var_idx, *weight, &selection, *detail, *meanonly,
                    )?;
                }
            }
            CompiledPlan::Regress { word, text, plan } => {
                let run = |session: &mut StataSession| {
                    exec_regress_plan(session, plan)?;
                    crate::estimation::sorts::count_sorts_of_regress(session);
                    Ok(Flow::Normal)
                };
                let rest = split_command_word(text).1;
                if let Some(kind) = super::kept_fits::may_be_kept(session, word, rest) {
                    return super::kept_fits::run(session, text, kind, run);
                }
                return run(session);
            }
        }
        Ok(Flow::Normal)
    });
    failed_command::note_statement(session, statement, &res);
    session.note_memory();
    Some(res)
}

// =============================================================================================
// Simple value-macro template parsing & execution
// =============================================================================================

fn parse_simple_macro_template(body: &str) -> Option<SimpleMacroTemplate> {
    if contains_matrix_scalar_func(body) {
        return None;
    }
    let (cmd, rest) = split_command_word(body);
    if cmd.bytes().any(|b| b.is_ascii_uppercase()) {
        return None;
    }
    match cmd {
        "so" | "sor" | "sort" => parse_sort_template(rest),
        "replace" => parse_replace_template(rest),
        "su" | "sum" | "summ" | "summa" | "summar" | "summari" | "summariz" | "summarize" => {
            parse_summarize_template(rest)
        }
        _ => None,
    }
}

fn parse_sort_template(rest: &str) -> Option<SimpleMacroTemplate> {
    if rest.contains(',') || rest.contains('[') {
        return None;
    }
    let mut slots = Vec::new();
    for tok in rest.split_whitespace() {
        if tok == "if" || tok == "in" {
            return None;
        }
        slots.push(parse_ident_slot(tok)?);
    }
    if slots.is_empty() || slots.len() > 8 {
        return None;
    }
    Some(SimpleMacroTemplate::Sort(slots))
}

fn parse_replace_template(rest: &str) -> Option<SimpleMacroTemplate> {
    if rest.contains(',') || rest.contains('[') {
        return None;
    }
    let (lhs_raw, rhs_raw) = split_top_level_assign(rest)?;
    let target = parse_ident_slot(lhs_raw.trim())?;
    let rhs_trimmed = rhs_raw.trim();

    // Form 1: `replace `u' = uniform()` / `runiform()` (no `if`/`in`).
    if matches!(rhs_trimmed, "uniform()" | "runiform()") {
        return Some(SimpleMacroTemplate::ReplaceUniform { target });
    }

    // Form 2: `replace <target> = r(<scalar>)|<num> if <key> ==|!= <val>`
    let (exp_raw, if_expr, in_range) = extract_if_in(rhs_trimmed).ok()?;
    if in_range.is_some() {
        return None;
    }
    let cond = if_expr?;
    let rhs = if let Some(r_name) = parse_r_scalar_call(exp_raw.trim()) {
        SimpleReplaceRhs::RScalar(r_name.to_string())
    } else if let Some(num_slot) = parse_num_slot(exp_raw.trim()) {
        SimpleReplaceRhs::Num(num_slot)
    } else {
        return None;
    };
    let (key, negated, key_val) = parse_simple_eq_if(&cond)?;
    Some(SimpleMacroTemplate::ReplaceSimpleIfEq {
        target,
        rhs,
        key,
        negated,
        key_val,
    })
}

fn parse_summarize_template(rest: &str) -> Option<SimpleMacroTemplate> {
    let (main, opts_raw) = split_options(rest);
    if opts_raw.contains('`') || opts_raw.contains('$') {
        return None;
    }
    let opts = parse_options(opts_raw).ok()?;
    let mut detail = false;
    let mut meanonly = false;
    for opt in &opts {
        if opt.arg.is_some() {
            return None;
        }
        let n = opt.name.as_str();
        if !n.is_empty() && "detail".starts_with(n) {
            detail = true;
        } else if n.len() >= 4 && "meanonly".starts_with(n) {
            meanonly = true;
        } else {
            return None;
        }
    }
    if detail && meanonly {
        return None;
    }

    let (body, weight_spec) = extract_weight_clause(main).ok()?;
    if body.contains('[') {
        return None;
    }
    let weight = match weight_spec {
        None => None,
        Some(w) => {
            if !matches!(w.kind, WeightKind::Analytic | WeightKind::Frequency) {
                return None;
            }
            let w_slot = parse_ident_slot(w.expr.trim())?;
            Some((w_slot, w.kind))
        }
    };

    let (varlist_raw, if_expr, in_range) = extract_if_in(&body).ok()?;
    if in_range.is_some() {
        return None;
    }
    let var = parse_ident_slot(varlist_raw.trim())?;
    let if_clause = match if_expr {
        None => None,
        Some(cond) => Some(parse_simple_eq_if(&cond)?),
    };
    Some(SimpleMacroTemplate::Summarize {
        var,
        weight,
        if_clause,
        detail,
        meanonly,
    })
}

fn parse_simple_eq_if(cond: &str) -> Option<(AtomSlot, bool, NumSlot)> {
    let cond = cond.trim();
    // Strip one pair of enclosing parens if balanced at the ends.
    let cond = strip_outer_parens(cond);
    // Reject compound boolean/arithmetic operators anywhere outside a macro name.
    if cond.contains('&') || cond.contains('|') || cond.contains('"') || cond.contains('(') {
        return None;
    }
    let (lhs, negated, rhs) = if let Some((l, r)) = cond.split_once("==") {
        if r.contains('=') || r.contains('!') || r.contains('~') {
            return None;
        }
        (l.trim(), false, r.trim())
    } else if let Some((l, r)) = cond.split_once("!=") {
        if r.contains('=') || r.contains('!') || r.contains('~') {
            return None;
        }
        (l.trim(), true, r.trim())
    } else if let Some((l, r)) = cond.split_once("~=") {
        if r.contains('=') || r.contains('!') || r.contains('~') {
            return None;
        }
        (l.trim(), true, r.trim())
    } else {
        return None;
    };
    if let (Some(key), Some(val)) = (parse_ident_slot(lhs), parse_num_slot(rhs)) {
        return Some((key, negated, val));
    }
    if let (Some(val), Some(key)) = (parse_num_slot(lhs), parse_ident_slot(rhs)) {
        return Some((key, negated, val));
    }
    None
}

fn exec_macro_template(
    session: &mut StataSession,
    raw_statement: &str,
    prefixes: &SmallPrefixes,
    template: &SimpleMacroTemplate,
) -> Option<Result<Flow, SessionError>> {
    let result = exec_resolved_template(session, prefixes, template);
    if let Some(result) = &result {
        failed_command::note_statement(session, raw_statement, result);
    }
    session.note_memory();
    result
}

fn exec_resolved_template(
    session: &mut StataSession,
    prefixes: &SmallPrefixes,
    template: &SimpleMacroTemplate,
) -> Option<Result<Flow, SessionError>> {
    match template {
        SimpleMacroTemplate::Sort(slots) => {
            let ds = session.dataset();
            let mut key_indices = Vec::with_capacity(slots.len());
            let mut key_names = Vec::with_capacity(slots.len());
            for slot in slots {
                let raw_name = slot.resolve(session)?;
                let idx = abbreviated_variable_index(ds, raw_name).ok()?;
                if !key_indices.contains(&idx) {
                    key_indices.push(idx);
                    key_names.push(ds.variables()[idx].name.clone());
                }
            }
            if key_indices.is_empty() {
                return None;
            }
            Some(with_prefixes(session, prefixes, |session| {
                crate::commands::data::exec_sort_resolved(session, &key_indices, &key_names);
                Ok(Flow::Normal)
            }))
        }
        SimpleMacroTemplate::ReplaceUniform { target } => {
            if !session.rng_is_supported() {
                return None;
            }
            let target_name = target.resolve(session)?;
            let target_idx = session.dataset().variable_index(target_name)?;
            if session.dataset().variables()[target_idx]
                .storage_type()
                .is_string()
            {
                return None;
            }
            let n_obs = session.dataset().n_obs();
            Some(with_prefixes(session, prefixes, |session| {
                crate::commands::data::exec_replace_bound_selection(
                    session,
                    target_idx,
                    &BoundNumExpr::Runiform0,
                    &RowSelection::All(n_obs),
                );
                Ok(Flow::Normal)
            }))
        }
        SimpleMacroTemplate::ReplaceSimpleIfEq {
            target,
            rhs,
            key,
            negated,
            key_val,
        } => {
            let target_name = target.resolve(session)?;
            let key_name = key.resolve(session)?;
            let val_num = key_val.resolve(session)?;
            let rhs_num = match rhs {
                SimpleReplaceRhs::RScalar(name) => lookup_r_numeric(session, name)?,
                SimpleReplaceRhs::Num(slot) => slot.resolve(session)?,
            };
            let ds = session.dataset();
            let target_idx = ds.variable_index(target_name)?;
            if ds.variables()[target_idx].storage_type().is_string() {
                return None;
            }
            let key_idx = abbreviated_variable_index(ds, key_name).ok()?;
            if key_idx == target_idx || ds.variables()[key_idx].storage_type().is_string() {
                return None;
            }
            let selection = if *negated {
                select_num_ne(ds, key_idx, val_num)
            } else {
                select_num_eq(ds, key_idx, val_num)
            };
            Some(with_prefixes(session, prefixes, |session| {
                crate::commands::data::exec_replace_bound_selection(
                    session,
                    target_idx,
                    &BoundNumExpr::Const(rhs_num),
                    &selection,
                );
                Ok(Flow::Normal)
            }))
        }
        SimpleMacroTemplate::Summarize {
            var,
            weight,
            if_clause,
            detail,
            meanonly,
        } => {
            let var_name = var.resolve(session)?;
            let w_resolved = match weight {
                None => None,
                Some((w_slot, w_kind)) => {
                    let w_name = w_slot.resolve(session)?;
                    let w_idx = abbreviated_variable_index(session.dataset(), w_name).ok()?;
                    if session.dataset().variables()[w_idx]
                        .storage_type()
                        .is_string()
                    {
                        return None;
                    }
                    Some((w_idx, *w_kind))
                }
            };
            let selection = match if_clause {
                None => RowSelection::All(session.dataset().n_obs()),
                Some((key_slot, negated, key_val)) => {
                    let key_name = key_slot.resolve(session)?;
                    let val_num = key_val.resolve(session)?;
                    let ds = session.dataset();
                    let key_idx = abbreviated_variable_index(ds, key_name).ok()?;
                    if ds.variables()[key_idx].storage_type().is_string() {
                        return None;
                    }
                    if *negated {
                        select_num_ne(ds, key_idx, val_num)
                    } else {
                        select_num_eq(ds, key_idx, val_num)
                    }
                }
            };
            let var_idx = abbreviated_variable_index(session.dataset(), var_name).ok()?;
            Some(with_prefixes(session, prefixes, |session| {
                if w_resolved.is_none() && !*detail {
                    crate::commands::inspect::exec_summarize_single_unweighted(
                        session, var_idx, &selection, *meanonly,
                    );
                } else {
                    crate::commands::vars_egen::exec_summarize_single_bound(
                        session, var_idx, w_resolved, &selection, *detail, *meanonly,
                    )?;
                }
                Ok(Flow::Normal)
            }))
        }
    }
}

// =============================================================================================
// Helpers: schema-purity, plain-atom validators, and fast typed selections
// =============================================================================================

/// Compile a macro-free `if` predicate into a [`CachedIfPred`] that is strictly schema-pure
/// (depends only on dataset column indices, numeric/string literals, `_n`, `_N`, `_pi`, and
/// `e(sample)` — NEVER `_rc`, Stata scalars, or `r()`/`e(<other>)`/`c()`/`s()`).
fn compile_cached_if_pred(
    session: &StataSession,
    cond: &str,
    forbid_subscript_col: Option<usize>,
) -> Option<CachedIfPred> {
    let ast = parse_expr(cond).ok()?;
    let ds = session.dataset();
    if !expr_is_schema_pure(&ast, ds) {
        return None;
    }
    // `col == const` and `col != const` alone need no compiled expression.
    if let Expr::Binary { op, left, right } = &ast
        && matches!(op, BinaryOp::Eq | BinaryOp::Ne)
    {
        if let Some((col_idx, target)) =
            extract_num_eq_sides(ds, left, right).or_else(|| extract_num_eq_sides(ds, right, left))
        {
            return Some(if *op == BinaryOp::Eq {
                CachedIfPred::NumEq { col_idx, target }
            } else {
                CachedIfPred::NumNe { col_idx, target }
            });
        }
        if *op == BinaryOp::Eq
            && let Some((col_idx, literal)) = extract_str_eq_sides(ds, left, right)
                .or_else(|| extract_str_eq_sides(ds, right, left))
        {
            return Some(CachedIfPred::StrEq { col_idx, literal });
        }
    }
    let bound = BoundNumExpr::compile(&ast, session, forbid_subscript_col, false)?;
    Some(CachedIfPred::Bound {
        bound,
        narrowing: Narrowing::of(&ast, session),
    })
}

fn extract_num_eq_sides(
    ds: &StataDataset,
    col_expr: &Expr,
    lit_expr: &Expr,
) -> Option<(usize, StataNum)> {
    let Expr::Ident(name) = col_expr else {
        return None;
    };
    if matches!(name.as_str(), "_rc" | "_pi" | "_N" | "_n") {
        return None;
    }
    let col_idx = abbreviated_variable_index(ds, name).ok()?;
    if !ds.variables()[col_idx].storage_type().is_numeric() {
        return None;
    }
    let target = match lit_expr {
        Expr::Num(n) => *n,
        Expr::Unary {
            op: super::expr::UnaryOp::Neg,
            expr,
        } => match expr.as_ref() {
            Expr::Num(StataNum::Finite(v)) => StataNum::from_f64(-*v),
            Expr::Num(StataNum::Missing(_)) => StataNum::Missing(StataMissing::Dot),
            _ => return None,
        },
        Expr::Unary {
            op: super::expr::UnaryOp::Plus,
            expr,
        } => match expr.as_ref() {
            Expr::Num(n) => *n,
            _ => return None,
        },
        _ => return None,
    };
    Some((col_idx, target))
}

fn extract_str_eq_sides(
    ds: &StataDataset,
    col_expr: &Expr,
    lit_expr: &Expr,
) -> Option<(usize, Vec<u8>)> {
    let Expr::Ident(name) = col_expr else {
        return None;
    };
    if matches!(name.as_str(), "_rc" | "_pi" | "_N" | "_n") {
        return None;
    }
    let col_idx = abbreviated_variable_index(ds, name).ok()?;
    if !ds.variables()[col_idx].storage_type().is_string() {
        return None;
    }
    let Expr::Str(s) = lit_expr else {
        return None;
    };
    let bytes = crate::byte_text::text_to_value(s.clone())
        .as_bytes_if_string()?
        .to_vec();
    Some((col_idx, bytes))
}

/// Returns `true` iff every identifier/call in `expr` binds ONLY to dataset schema (variable
/// columns), numeric/string literals, `_n`, `_N`, `_pi`, `e(sample)`, or pure/RNG functions —
/// NEVER `_rc`, Stata scalars, or `r()`/`e(<other>)`/`c()`/`s()` (which `BoundNumExpr::compile`
/// would snapshot into a stale `Const`), nor a function that `version` changes.
fn expr_is_schema_pure(expr: &Expr, ds: &StataDataset) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) => true,
        Expr::TsVar { .. } | Expr::Coef(_) => false,
        Expr::Ident(name) => match name.as_str() {
            "_pi" | "_n" | "_N" => true,
            "_rc" => false,
            _ => abbreviated_variable_index(ds, name).is_ok(),
        },
        Expr::Subscript { name, index } => {
            !matches!(name.as_str(), "_rc" | "_pi" | "_n" | "_N")
                && abbreviated_variable_index(ds, name).is_ok()
                && expr_is_schema_pure(index, ds)
        }
        Expr::Unary { expr, .. } => expr_is_schema_pure(expr, ds),
        Expr::Binary { left, right, .. } => {
            expr_is_schema_pure(left, ds) && expr_is_schema_pure(right, ds)
        }
        Expr::Call { name, args } => {
            if name.eq_ignore_ascii_case("e")
                && args.len() == 1
                && matches!(&args[0], Expr::Ident(s) if s == "sample")
            {
                return true;
            }
            if name.eq_ignore_ascii_case("r")
                || name.eq_ignore_ascii_case("e")
                || name.eq_ignore_ascii_case("s")
                || name.eq_ignore_ascii_case("c")
                || name.eq_ignore_ascii_case("scalar")
                || super::expr_ext::depends_on_version(name, args.len())
            {
                return false;
            }
            args.iter().all(|a| expr_is_schema_pure(a, ds))
        }
    }
}

#[inline]
fn select_num_eq(ds: &StataDataset, col_idx: usize, target: StataNum) -> RowSelection {
    if let Some(search) = ds.search_column(col_idx) {
        return search.number(target).into();
    }
    let col = ds.variables()[col_idx].data();
    let mut rows = Vec::new();
    match col {
        ColumnData::Byte(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) == target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Int(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) == target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Long(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) == target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Float(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) == target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Double(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) == target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Str(_) | ColumnData::StrL(_) => {}
    }
    if rows.is_empty() {
        RowSelection::Range(0, 0)
    } else {
        RowSelection::Vec(rows)
    }
}

#[inline]
fn select_num_ne(ds: &StataDataset, col_idx: usize, target: StataNum) -> RowSelection {
    let col = ds.variables()[col_idx].data();
    let mut rows = Vec::new();
    match col {
        ColumnData::Byte(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) != target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Int(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) != target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Long(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) != target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Float(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) != target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Double(v) => {
            for (r, &cell) in v.iter().enumerate() {
                if StataNum::from(cell) != target {
                    rows.push(r);
                }
            }
        }
        ColumnData::Str(_) | ColumnData::StrL(_) => {}
    }
    if rows.is_empty() {
        RowSelection::Range(0, 0)
    } else {
        RowSelection::Vec(rows)
    }
}

#[inline]
fn select_str_eq(ds: &StataDataset, col_idx: usize, literal: &[u8]) -> RowSelection {
    if let Some(search) = ds.search_column(col_idx) {
        return search.text(literal).into();
    }
    let col = ds.variables()[col_idx].data();
    let mut rows = Vec::new();
    match col {
        ColumnData::Str(col) => {
            for (r, bytes) in col.iter().enumerate() {
                if bytes == literal {
                    rows.push(r);
                }
            }
        }
        ColumnData::StrL(values) => {
            for (r, cell) in values.iter().enumerate() {
                if cell.as_bytes() == literal {
                    rows.push(r);
                }
            }
        }
        _ => {}
    }
    if rows.is_empty() {
        RowSelection::Range(0, 0)
    } else {
        RowSelection::Vec(rows)
    }
}

#[inline]
fn lookup_r_numeric(session: &StataSession, name: &str) -> Option<StataNum> {
    if let Some(sc) = session.r_returns().get_scalar(name) {
        return match sc {
            StataScalar::Float(v) => Some(StataNum::from_f64(*v)),
            StataScalar::Missing(m) => Some(StataNum::Missing(*m)),
            StataScalar::String(_) => None,
        };
    }
    if session.r_returns().get_macro(name).is_some() {
        return None;
    }
    Some(StataNum::Missing(StataMissing::Dot))
}

fn parse_r_scalar_call(s: &str) -> Option<&str> {
    let rest = s.strip_prefix("r(")?.strip_suffix(')')?;
    let name = rest.trim();
    if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        Some(name)
    } else {
        None
    }
}

fn parse_simple_local_macro(tok: &str) -> Option<&str> {
    let inner = tok.strip_prefix('`')?.strip_suffix('\'')?;
    if inner.is_empty()
        || !inner
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return None;
    }
    Some(inner)
}

fn parse_ident_slot(tok: &str) -> Option<AtomSlot> {
    if let Some(name) = parse_simple_local_macro(tok) {
        return Some(AtomSlot::LocalMacro(name.to_string()));
    }
    if validate_ident_atom(tok) {
        return Some(AtomSlot::Literal(tok.to_string()));
    }
    None
}

fn parse_num_slot(tok: &str) -> Option<NumSlot> {
    if let Some(name) = parse_simple_local_macro(tok) {
        return Some(NumSlot::LocalMacro(name.to_string()));
    }
    validate_num_atom(tok).map(NumSlot::Literal)
}

/// Strict plain-identifier atom check: rejects whitespace, wildcards, quotes, commas,
/// operators, dotted operators, and reserved keywords (`if`, `in`, `using`, `_all`, ...).
#[inline]
pub(crate) fn validate_ident_atom(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    if !bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return false;
    }
    !matches!(
        raw,
        "if" | "in" | "using" | "_all" | "_n" | "_N" | "_rc" | "_pi" | "_skip"
    ) && StataStorageType::parse(raw).is_none()
}

/// Strict plain-numeric atom check: accepts Stata missing literals (`.` and `.a`..`.z`) or
/// plain finite numeric literals (`[+-]?digits(.digits)?([eE][+-]?digits)?`), rejecting any
/// whitespace-separated tokens, operators, quotes, commas, or dynamic syntax injection.
#[inline]
pub(crate) fn validate_num_atom(raw: &str) -> Option<StataNum> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(m) = StataMissing::parse_tag(t) {
        return Some(StataNum::Missing(m));
    }
    let bytes = t.as_bytes();
    let mut i = 0usize;
    if matches!(bytes[i], b'+' | b'-') {
        i += 1;
        if i >= bytes.len() {
            return None;
        }
    }
    let mut has_digit = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        has_digit = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digit = true;
            i += 1;
        }
    }
    if !has_digit {
        return None;
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return None;
        }
    }
    if i != bytes.len() {
        return None;
    }
    let v = t.parse::<f64>().ok()?;
    if !v.is_finite() {
        return None;
    }
    Some(StataNum::from_f64(v))
}

fn strip_outer_parens(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim();
        if !(trimmed.starts_with('(') && trimmed.ends_with(')')) {
            return trimmed;
        }
        let bytes = trimmed.as_bytes();
        let mut depth = 0usize;
        let mut wraps_whole = true;
        for (idx, &b) in bytes.iter().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 && idx + 1 < bytes.len() {
                        wraps_whole = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_whole && depth == 0 {
            s = &trimmed[1..trimmed.len() - 1];
        } else {
            return trimmed;
        }
    }
}

fn split_top_level_assign(input: &str) -> Option<(&str, &str)> {
    let bytes = input.as_bytes();
    let mut in_quotes = false;
    let mut paren_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes {
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b'=' if paren_depth == 0 => {
                    let prev_op = i > 0 && matches!(bytes[i - 1], b'=' | b'!' | b'~' | b'<' | b'>');
                    let next_eq = i + 1 < bytes.len() && bytes[i + 1] == b'=';
                    if !prev_op && !next_eq {
                        return Some((&input[..i], &input[i + 1..]));
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_num(session: &StataSession, var: &str, row: usize) -> f64 {
        match session
            .dataset()
            .variable(var)
            .expect(var)
            .data()
            .get_num(row)
            .expect("numeric")
        {
            StataNum::Finite(v) => v,
            StataNum::Missing(m) => panic!("expected finite at {var}[{row}], got {m:?}"),
        }
    }

    #[test]
    fn sort_preserves_schema_epoch_while_schema_edits_invalidate() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script("clear\nset obs 5\ngen double x = 6 - _n\ngen double y = _n\n")
            .unwrap();
        let e0 = s.dataset().epochs().schema();
        let s0 = s.dataset().epochs().structure();
        s.run_script("sort x\n").unwrap();
        assert_eq!(
            s.dataset().epochs().schema(),
            e0,
            "row-only sort must preserve schema epoch"
        );
        assert_ne!(
            s.dataset().epochs().structure(),
            s0,
            "sort must still bump structure epoch"
        );

        s.run_script("rename y z\n").unwrap();
        let e1 = s.dataset().epochs().schema();
        assert_ne!(e1, e0, "rename must bump schema epoch");

        s.run_script("drop z\n").unwrap();
        let e2 = s.dataset().epochs().schema();
        assert_ne!(e2, e1, "drop must bump schema epoch");

        s.run_script("gen double w = 1\n").unwrap();
        let e3 = s.dataset().epochs().schema();
        assert_ne!(e3, e2, "gen must bump schema epoch");

        s.run_script("recast byte w\n").unwrap();
        let e4 = s.dataset().epochs().schema();
        assert_ne!(e4, e3, "recast must bump schema epoch");
    }

    #[test]
    fn macro_free_and_template_loop_caches_match_stata_semantics() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            r#"
clear
set seed 12345
set obs 20
gen int id = ceil(_n / 4)
gen double x = _n * 2.5
gen double w = 1 + mod(_n, 3)
gen double m = .
gen double u = .
local uvar u
forvalues r = 1/3 {
    qui replace u = runiform()
    qui sort u
    qui regress x id
    qui replace `uvar' = uniform()
    qui sort `uvar'
}
local idvar id
local xvar x
local wvar w
local mvar m
forvalues g = 1/5 {
    qui sum `xvar' [aw=`wvar'] if `idvar' == `g'
    qui replace `mvar' = r(mean) if `idvar' == `g'
}
sort id x
"#,
        )
        .unwrap();
        // Group 1 has rows _n=1..4 -> x = 2.5, 5.0, 7.5, 10.0; w = 2, 3, 1, 2 -> weighted mean:
        // (2.5*2 + 5.0*3 + 7.5*1 + 10.0*2) / 8 = (5 + 15 + 7.5 + 20) / 8 = 47.5 / 8 = 5.9375.
        assert!((eval_num(&s, "m", 0) - 5.9375).abs() < 1e-12);
        assert!((eval_num(&s, "m", 3) - 5.9375).abs() < 1e-12);
    }

    #[test]
    fn dynamic_macro_syntax_injection_falls_back_cleanly() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            r#"
clear
set obs 6
gen int id = _n
gen double y = 0
local vals `" "1" "2 | id == 5" "6" "'
foreach cond of local vals {
    qui sum id if id == `cond'
    qui replace y = r(mean) if id == `cond'
}
"#,
        )
        .unwrap();
        assert_eq!(eval_num(&s, "y", 0), 1.0);
        // `id == 2 | id == 5` selects rows 2 and 5 -> mean is 3.5!
        assert_eq!(eval_num(&s, "y", 1), 3.5);
        assert_eq!(eval_num(&s, "y", 4), 3.5);
        assert_eq!(eval_num(&s, "y", 5), 6.0);
        assert_eq!(eval_num(&s, "y", 2), 0.0);
    }

    /// `quietly` and `noisily` hold for what a line computes, on every pass.
    #[test]
    fn a_prefix_holds_for_the_values_of_its_line() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            r#"
scalar loud = 0
scalar silent = 0
quietly forvalues i = 1/9 {
    noisily local a = c(noisily)
    scalar loud = loud + `a'
    noisily scalar b = c(noisily)
    scalar loud = loud + b
    noisily if c(noisily) scalar loud = loud + 1
    noisily if c(noisily) {
        scalar loud = loud + 1
    }
}
forvalues i = 1/9 {
    quietly local a = c(noisily)
    scalar silent = silent + `a'
    quietly if c(noisily) scalar silent = silent + 1
}
"#,
        )
        .unwrap();
        assert_eq!(s.scalar("loud"), Some(&StataScalar::Float(36.0)));
        assert_eq!(s.scalar("silent"), Some(&StataScalar::Float(0.0)));
    }

    #[test]
    fn schema_and_varabbrev_changes_invalidate_cached_plans() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            r#"
clear
set obs 4
gen double longvar = _n
gen double out = 0
forvalues i = 1/2 {
    if `i' == 2 {
        set varabbrev off
    }
    cap qui sum longv
    local rc`i' = _rc
}
set varabbrev on
"#,
        )
        .unwrap();
        assert_eq!(s.local_macro("rc1"), Some("0"));
        assert_eq!(s.local_macro("rc2"), Some("111"));

        // Dropping & recreating a column with a different type mid-loop must invalidate cache.
        s.run_script(
            r#"
clear
set obs 3
gen double a = _n
gen double b = 0
forvalues i = 1/2 {
    if `i' == 2 {
        drop b
        gen str4 b = "hi"
    }
    cap qui replace b = a + 1
    local rcb`i' = _rc
}
"#,
        )
        .unwrap();
        assert_eq!(s.local_macro("rcb1"), Some("0"));
        assert_eq!(s.local_macro("rcb2"), Some("109"));
    }

    #[test]
    fn scalar_rhs_is_not_frozen_across_iterations() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            r#"
clear
set obs 3
gen double y = 0
scalar k = 10
forvalues i = 1/3 {
    scalar k = `i' * 10
    qui replace y = k
}
"#,
        )
        .unwrap();
        assert_eq!(eval_num(&s, "y", 0), 30.0);
    }

    #[test]
    fn replace_from_r_handles_empty_group_missing_mean() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            r#"
clear
set obs 4
gen int id = cond(_n <= 2, 1, 2)
gen double x = cond(id == 1, 10, .)
gen double m = 99
forvalues g = 1/2 {
    qui sum x if id == `g'
    qui replace m = r(mean) if id == `g'
}
"#,
        )
        .unwrap();
        assert_eq!(eval_num(&s, "m", 0), 10.0);
        assert!(
            s.dataset()
                .variable("m")
                .unwrap()
                .data()
                .get_num(2)
                .unwrap()
                .is_missing(),
            "empty group r(mean) must assign missing `.`"
        );
    }

    #[test]
    fn expanded_cache_handles_loop_invariant_and_changing_regress() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            r#"
clear
set obs 20
gen double x1 = _n
gen double x2 = mod(_n, 5)
gen double y = 2 * x1 + 3 * x2 + 1
local rhs "x1 x2"
forvalues i = 1/4 {
    if `i' == 4 {
        local rhs "x1"
    }
    qui reg y `rhs'
}
"#,
        )
        .unwrap();
        // On iteration 4, `rhs` changed to `x1` only, so `e(df_m)` must be 1!
        assert_eq!(
            s.e_returns().get_scalar("df_m"),
            Some(&StataScalar::Float(1.0))
        );
    }

    /// Below version 15 the terms of a fit share their levels, in a loop as well.
    #[test]
    fn fits_in_a_loop_follow_the_version_of_the_user() {
        const FIT: &str = "regress y 2.g i.g#c.x\n";
        let mut s = StataSession::new(std::env::temp_dir());
        let data = "clear\nset obs 40\ngenerate g = 1 + mod(_n, 3)\ngenerate x = _n\n\
            generate y = x * g + mod(_n, 7)\n";
        s.run_script(&format!("{data}{FIT}")).unwrap();
        let rank = |s: &StataSession| s.e_returns().get_scalar("df_m").cloned();
        let latest = rank(&s);
        s.run_script(&format!("version 14\nforvalues i = 1/5 {{\n{FIT}}}\n"))
            .unwrap();
        let in_loop = rank(&s);
        s.run_script(FIT).unwrap();
        assert_eq!(in_loop, rank(&s));
        assert_ne!(in_loop, latest);
        // Another session on this thread has a version of its own.
        let mut fresh = StataSession::new(std::env::temp_dir());
        fresh.run_script(data).unwrap();
        s.run_script("version 14").unwrap();
        fresh
            .run_script(&format!("forvalues i = 1/5 {{\n{FIT}}}\n"))
            .unwrap();
        assert_eq!(rank(&fresh), latest);
    }

    #[test]
    fn replace_interleaved_rng_matches_stata_19_5() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            r#"
clear
set obs 5
set seed 123
gen double x = 0
replace x = runiform() if runiform() < 0.5
"#,
        )
        .unwrap();
        // Verified black-box against StataNow/SE 19.5 (seed 123, N=5): rows 1 and 4 update.
        assert!((eval_num(&s, "x", 0) - 0.555_979_116_610_407_8).abs() < 1e-7);
        assert_eq!(eval_num(&s, "x", 1), 0.0);
        assert_eq!(eval_num(&s, "x", 2), 0.0);
        assert!((eval_num(&s, "x", 3) - 0.195_140_057_709_068_1).abs() < 1e-7);
        assert_eq!(eval_num(&s, "x", 4), 0.0);
    }

    #[test]
    fn compound_if_in_a_loop_is_evaluated_in_blocks() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            "clear\nset obs 5000\ngen id = mod(_n, 10)\ngen double x = mod(_n, 13) / 13\n\
             gen double z = 0\nquietly summarize x\n",
        )
        .unwrap();
        for command in [
            "replace z = x if id == 7 & x > .5",
            "replace z = r(mean) if id == 7 & x > .5",
            "summarize z if id == 7 & x > .5",
        ] {
            crate::runtime::expr::EVAL_PURE_ROWS.with(|rows| rows.set(0));
            s.run_script(&format!(
                "forvalues i = 1/3 {{\n    quietly {command}\n}}\n"
            ))
            .unwrap();
            let rows = crate::runtime::expr::EVAL_PURE_ROWS.with(std::cell::Cell::get);
            assert_eq!(rows, 0, "rows evaluated one by one by {command}");
        }
    }

    /// The same statement with `in 1/l` is never cached, so it is the reference.
    #[test]
    fn compound_if_in_a_loop_follows_changes_of_the_data() {
        let conditions = [
            "a == 1 & x > .5",
            "a == 1 & x > .5 & s == \"u\"",
            "s != \"u\" & missing(x)",
            "x > .5 & a < .",
            "a == .b & _n > 3",
            "x[_n-1] < x & a == 1",
            "a == 1 | _n == _N",
            "a >= .",
            "lon == 1 & x < .",
        ];
        let changes = [
            "",
            "replace a = mod(a + 1, 3)",
            "replace s = \"u\" in 1/9",
            "drop a \\ gen double a = mod(_n + `i', 3)",
            "rename a old \\ gen byte a = mod(_n, 2) \\ drop old",
            "gsort -x uid",
            "drop in 1/3",
            "set obs `=_N + 5'",
            "order y s, first",
            "drop s \\ gen s = cond(mod(_n, 4) == 0, \"u\", \"v\")",
        ];
        for n in [0, 1, 63, 64, 200] {
            for change in changes {
                for condition in conditions {
                    let run = |range: &str| {
                        let mut s = StataSession::new(std::env::temp_dir());
                        s.run_script(&format!(
                            "clear\nset seed 3\nset obs {n}\ngen a = mod(_n, 4)\n\
                             quietly replace a = .b if mod(_n, 9) == 0\n\
                             gen double x = runiform()\nquietly replace x = . if mod(_n, 7) == 0\n\
                             gen str2 s = cond(mod(_n, 3) == 0, \"u\", \"w\")\ngen longer = mod(_n, 2)\n\
                             gen double y = 0\ngen long uid = _n\n\
                             forvalues i = 1/8 {{\n    capture noisily {}\n\
                             capture noisily replace y = y + x + `i' if {condition}{range}\n\
                             capture noisily replace y = y * 2 + _n if {condition}{range}\n\
                             capture noisily summarize y if {condition}{range}\n\
                             display _rc %21x r(sum) %21x r(Var)\n}}\n",
                            change.replace(" \\ ", "\ncapture noisily ")
                        ))
                        .unwrap();
                        s.take_output()
                    };
                    if n > 5 {
                        assert_eq!(run(""), run(" in 1/l"), "{condition} after {change}, n {n}");
                    } else {
                        run("");
                    }
                }
            }
        }
    }

    #[test]
    fn empty_generate_and_replace_match_stata_19_5() {
        let mut s = StataSession::new(std::env::temp_dir());
        // Black-box StataNow/SE 19.5: `gen double u = runiform() if 0` consumes 0 RNG draws
        // (both fast path `runiform()` and fallback `rbeta()`), so the next `runiform()` is the
        // exact 1st draw for seed 123 (.3132001786784707).
        s.run_script(
            r#"
clear
set obs 3
set seed 123
gen double u1 = runiform() if 0
scalar a1 = runiform()
set seed 123
gen double u2 = rchi2(2) if 0
scalar a2 = runiform()
"#,
        )
        .unwrap();
        let Some(&StataScalar::Float(a1)) = s.scalar("a1") else {
            panic!("expected float a1");
        };
        let Some(&StataScalar::Float(a2)) = s.scalar("a2") else {
            panic!("expected float a2");
        };
        assert!((a1 - 0.313_200_178_678_470_7).abs() < 1e-12);
        assert!((a2 - 0.313_200_178_678_470_7).abs() < 1e-12);

        // Black-box StataNow/SE 19.5: `replace y = r(levels) if id == 2` returns `_rc = 109`
        // (type mismatch) even when 0 observations match, consistently across uncached,
        // macro-free cached, and macro-templated loop paths.
        s.run_script(
            r#"
clear
set obs 6
gen id = 1
gen y = 0
quietly levelsof id
capture replace y = r(levels) if id == 2
local rc_direct = _rc
forvalues i = 1/2 {
    quietly levelsof id
    capture replace y = r(levels) if id == 2
    local rc_cached`i' = _rc
    local target 2
    capture replace y = r(levels) if id == `target'
    local rc_tpl`i' = _rc
}
"#,
        )
        .unwrap();
        assert_eq!(s.local_macro("rc_direct"), Some("109"));
        assert_eq!(s.local_macro("rc_cached1"), Some("109"));
        assert_eq!(s.local_macro("rc_cached2"), Some("109"));
        assert_eq!(s.local_macro("rc_tpl1"), Some("109"));
        assert_eq!(s.local_macro("rc_tpl2"), Some("109"));

        // Deferred / function-predicate empty selections (`round(id) == 2`, `runiform() < 0`)
        // must agree between direct and loop execution, and empty-selection probes must preserve
        // `regexs(1)` capture state.
        s.run_script(
            r#"
quietly levelsof id
capture replace y = r(levels) if round(id) == 2
local rc_round_direct = _rc
capture replace y = r(levels) if runiform() < 0
local rc_rng_direct = _rc
forvalues i = 1/2 {
    quietly levelsof id
    capture replace y = r(levels) if round(id) == 2
    local rc_round_loop = _rc
}
local _ = regexm("abc", "(a)")
replace y = regexm("xyz", "(x)") if 0
local cap1 = regexs(1)
"#,
        )
        .unwrap();
        assert_eq!(s.local_macro("rc_round_direct"), Some("109"));
        assert_eq!(s.local_macro("rc_rng_direct"), Some("109"));
        assert_eq!(s.local_macro("rc_round_loop"), Some("109"));
        assert_eq!(s.local_macro("cap1"), Some("a"));
    }
}
