//! Estimation sample construction, Stata weight validation, and bijective row-index maps.

use std::collections::HashSet;

use crate::commands::{
    InRange, RowSelection, eval_row_mask, eval_row_selection, extract_if_in, resolve_varlist,
    split_options,
};
use crate::dataset::{ColumnData, StataDataset, StataNum, StataVariable};
use crate::estimation::factor::{
    FactorAtom, InteractionTerm, expand_plain_wildcards, parse_factor_varlist,
};
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::runtime::expr::{BoundEvalCtx, BoundNumExpr, Expr, eval_expr, parse_expr};
use crate::runtime::rng::StataRng;
use crate::session::{SessionError, StataMissing, StataSession};

/// Stata weight kinds supported by the command parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightKind {
    /// `[fw=...]` / `[fweight=...]` frequency weights (positive integers).
    Frequency,
    /// `[aw=...]` / `[aweight=...]` analytic weights.
    Analytic,
    /// `[pw=...]` / `[pweight=...]` sampling/probability weights.
    Probability,
    /// `[iw=...]` / `[iweight=...]` importance weights (not supported by every command -> `_rc = 199`).
    Importance,
}

impl WeightKind {
    /// Canonical Stata `e(wtype)` label.
    #[must_use]
    pub const fn stata_name(self) -> &'static str {
        match self {
            Self::Frequency => "fweight",
            Self::Analytic => "aweight",
            Self::Probability => "pweight",
            Self::Importance => "iweight",
        }
    }

    /// Parse a Stata weight-type keyword (`fw`, `fweight`, `aw`, `aweight`, `pw`, `pweight`,
    /// `iw`, `iweight`, or bare `w`/`weight` which resolves to `default_kind`).
    #[must_use]
    pub fn parse_with_default(raw: &str, default_kind: Self) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        if "fweight".starts_with(&lower) && lower.len() >= 2 {
            Some(Self::Frequency)
        } else if "aweight".starts_with(&lower) && lower.len() >= 2 {
            Some(Self::Analytic)
        } else if "pweight".starts_with(&lower) && lower.len() >= 2 {
            Some(Self::Probability)
        } else if "iweight".starts_with(&lower) && lower.len() >= 2 {
            Some(Self::Importance)
        } else if "weight".starts_with(&lower) && !lower.is_empty() {
            Some(default_kind)
        } else {
            None
        }
    }

    /// Parse a Stata weight-type keyword, defaulting bare `[w=exp]` / `[weight=exp]` to
    /// `aweight` (the Stata default for regression, summarize, collapse, and correlate).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        Self::parse_with_default(raw, Self::Analytic)
    }
}

/// Parsed `[wtype = exp]` clause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightSpec {
    pub kind: WeightKind,
    /// Weight expression (typically a variable name, e.g. `w`, or a numeric expression).
    pub expr: String,
}

impl WeightSpec {
    /// Canonical Stata `e(wexp)` string (`"= <expr>"`).
    #[must_use]
    pub fn stata_wexp(&self) -> String {
        format!("= {}", self.expr.trim())
    }
}

/// Remove every empty weight clause (`[]`, `[ ]`) from a command body: one standing alone
/// (preceded by start-of-text, whitespace or `)`, followed by end-of-text, whitespace or `,`),
/// outside quotes and parentheses. Black-box Stata 19.5 treats it as "no weight" (so
/// `regress y x [`weight'`exp']` runs unweighted when no weight was given), while a malformed
/// nonempty clause (`[fw]`, `[=w]`, `[foo=w]`) stays an error. `None` when nothing changed.
#[must_use]
pub fn strip_empty_weight_clauses(body: &str) -> Option<String> {
    let bytes = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut changed = false;
    let mut in_quotes = false;
    let mut compound = 0usize;
    let mut paren = 0usize;
    let mut i = 0usize;
    let mut copied = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        match bytes[i] {
            b'"' => in_quotes = !in_quotes,
            b'(' if !in_quotes => paren += 1,
            b')' if !in_quotes => paren = paren.saturating_sub(1),
            b'[' if !in_quotes && paren == 0 => {
                let before_ok =
                    i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b')';
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let closes = j < bytes.len() && bytes[j] == b']';
                let after_ok = closes
                    && (j + 1 == bytes.len()
                        || bytes[j + 1].is_ascii_whitespace()
                        || bytes[j + 1] == b',');
                if before_ok && after_ok {
                    out.push_str(&body[copied..i]);
                    copied = j + 1;
                    changed = true;
                    i = j + 1;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if !changed {
        return None;
    }
    out.push_str(&body[copied..]);
    Some(out)
}

/// Extract a top-level `[wtype = exp]` bracketed weight clause from a command body
/// (before `, options`), returning `(remaining_body, Option<WeightSpec>)`.
///
/// Subscripts attached to an identifier (e.g. `x[_n-1]` inside an `if` clause) are NOT
/// treated as weight clauses; a bracketed clause is parsed as a weight only when it is
/// preceded by start-of-string or whitespace (or `)`). Bare `[w=exp]` / `[weight=exp]`
/// defaults to `WeightKind::Analytic`.
pub fn extract_weight_clause(body: &str) -> Result<(String, Option<WeightSpec>), SessionError> {
    extract_weight_clause_with_default(body, WeightKind::Analytic)
}

/// Extract a top-level `[wtype = exp]` clause, resolving bare `[w=exp]` / `[weight=exp]`
/// to `default_kind` (e.g. `WeightKind::Frequency` for `tabulate`, `logit`, `probit`, `glm`).
///
/// A weight with random numbers is refused: Stata reads the weight of most commands several times,
/// each time with new numbers, and uses a later reading. See [`run_with_drawn_weight`].
pub fn extract_weight_clause_with_default(
    body: &str,
    default_kind: WeightKind,
) -> Result<(String, Option<WeightSpec>), SessionError> {
    let (body, weight) = split_weight_clause(body, default_kind)?;
    refuse_random_weight(weight.as_ref().map_or("", |weight| &weight.expr))?;
    Ok((body, weight))
}

/// [`extract_weight_clause_with_default`] for code that only asks whether there is a weight.
pub(crate) fn split_weight_clause(
    body: &str,
    default_kind: WeightKind,
) -> Result<(String, Option<WeightSpec>), SessionError> {
    let stripped = strip_empty_weight_clauses(body);
    let body = stripped.as_deref().unwrap_or(body);
    let bytes = body.as_bytes();
    let mut paren_depth = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if let Some(len) = quoted_len_at(body, i) {
            i += len;
            continue;
        }
        if b == b'(' {
            paren_depth += 1;
            i += 1;
            continue;
        }
        if b == b')' {
            paren_depth = paren_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if b == b'[' && paren_depth == 0 {
            // Find matching `]`.
            let start = i;
            let mut depth = 1usize;
            let mut j = i + 1;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    _ => {}
                }
                j += quoted_len_at(body, j).unwrap_or(1);
            }
            let preceded_by_sep =
                i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b')';
            if depth != 0 {
                if preceded_by_sep {
                    return Err(SessionError::syntax("unterminated '[' in weight clause"));
                }
                i += 1;
                continue;
            }
            let inner = &body[start + 1..j - 1];
            // Accept both space-separated `[fw=w]` and tightly attached `x[fw=w]` (matching Stata),
            // while leaving variable subscripts like `x[_n-1]` untouched.
            let is_attached_weight = !preceded_by_sep && looks_like_weight_spec(inner);
            if preceded_by_sep || is_attached_weight {
                let spec = parse_weight_spec_with_default(inner, default_kind)?;
                let mut remaining = String::with_capacity(body.len());
                remaining.push_str(body[..start].trim_end());
                let tail = body[j..].trim_start();
                if !remaining.is_empty() && !tail.is_empty() {
                    remaining.push(' ');
                }
                // Without the weight, `x if~b` would no longer read as a qualifier.
                match tail.strip_prefix("if~") {
                    Some(condition) => remaining.extend(["if ~", condition]),
                    None => remaining.push_str(tail),
                }
                return Ok((remaining, Some(spec)));
            }
        }
        i += 1;
    }

    Ok((body.trim().to_string(), None))
}

/// The length of the quoted text that starts at byte `at`, up to the end when it is never closed.
fn quoted_len_at(body: &str, at: usize) -> Option<usize> {
    let rest = &body.as_bytes()[at..];
    (rest.starts_with(b"\"") || rest.starts_with(b"`\""))
        .then(|| crate::commands::quoted_len(&body[at..]).unwrap_or(rest.len()))
}

/// Extract a top-level raw `[wtype = exp]` substring from `body` without resolving bare `[w=exp]`
/// defaults. Used by prefix commands (e.g. `statsby`) that need to strip `[weight]` before
/// parsing `if`/`in` and then forward the original weight clause verbatim to the subcommand.
pub fn extract_raw_weight_clause(body: &str) -> (String, Option<String>) {
    let bytes = body.as_bytes();
    let mut paren_depth = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if let Some(len) = quoted_len_at(body, i) {
            i += len;
            continue;
        }
        if b == b'(' {
            paren_depth += 1;
            i += 1;
            continue;
        }
        if b == b')' {
            paren_depth = paren_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if b == b'[' && paren_depth == 0 {
            let start = i;
            let mut depth = 1usize;
            let mut j = i + 1;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    _ => {}
                }
                j += quoted_len_at(body, j).unwrap_or(1);
            }
            if depth != 0 {
                i += 1;
                continue;
            }
            let preceded_by_sep =
                i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b')';
            let inner = &body[start + 1..j - 1];
            if looks_like_weight_spec(inner) && (preceded_by_sep || !inner.trim().is_empty()) {
                let raw_wt = body[start..j].to_string();
                let mut remaining = String::with_capacity(body.len());
                remaining.push_str(body[..start].trim_end());
                let tail = body[j..].trim_start();
                if !remaining.is_empty() && !tail.is_empty() {
                    remaining.push(' ');
                }
                remaining.push_str(tail);
                return (remaining, Some(raw_wt));
            }
        }
        i += 1;
    }

    (body.to_string(), None)
}

fn looks_like_weight_spec(inner: &str) -> bool {
    let Some(eq_pos) = inner.find('=') else {
        return false;
    };
    let wtype_raw = inner[..eq_pos].trim();
    WeightKind::parse(wtype_raw).is_some()
}

/// Parse the inner text of `[wtype = exp]` (without surrounding `[` and `]`), defaulting bare
/// `[w=exp]` / `[weight=exp]` to `aweight`.
pub fn parse_weight_spec(inner: &str) -> Result<WeightSpec, SessionError> {
    parse_weight_spec_with_default(inner, WeightKind::Analytic)
}

/// Parse the inner text of `[wtype = exp]`, resolving bare `[w=exp]` / `[weight=exp]` to
/// `default_kind`.
pub fn parse_weight_spec_with_default(
    inner: &str,
    default_kind: WeightKind,
) -> Result<WeightSpec, SessionError> {
    let trimmed = inner.trim();
    let eq_pos = trimmed.find('=').ok_or_else(|| {
        SessionError::syntax(format!("invalid weight specification `[{trimmed}]`"))
    })?;
    let wtype_raw = trimmed[..eq_pos].trim();
    let expr_raw = trimmed[eq_pos + 1..].trim();
    if expr_raw.is_empty() {
        return Err(SessionError::syntax("weight expression must not be empty"));
    }
    let kind = WeightKind::parse_with_default(wtype_raw, default_kind)
        .ok_or_else(|| SessionError::syntax(format!("unknown weight type `{wtype_raw}`")))?;
    Ok(WeightSpec {
        kind,
        expr: expr_raw.to_string(),
    })
}

/// Specification of all roles that determine the active estimation sample.
#[derive(Debug, Clone, Default)]
pub struct SampleRoleSpec {
    /// Optional `if` qualifier expression.
    pub if_expr: Option<String>,
    /// Optional `in` range qualifier.
    pub in_range: Option<InRange>,
    /// Model variables that must exist, be numeric, and be non-missing (depvar, indepvars,
    /// endog, instruments, continuous interactions, panel/time vars, etc.).
    pub required_numeric_vars: Vec<String>,
    /// Model variables that must exist and be non-missing of any type (numeric or string),
    /// e.g. absorbed fixed effects or cluster identifiers.
    pub required_any_type_vars: Vec<String>,
    /// Optional weight specification.
    pub weight: Option<WeightSpec>,
}

/// `n`-long mask that is `true` at every index of `rows`.
fn rows_mask(n: usize, rows: &[usize]) -> Vec<bool> {
    let mut mask = vec![false; n];
    for &r in rows {
        mask[r] = true;
    }
    mask
}

/// Bijective row-index map between original dataset rows (`0..original_n_obs`) and
/// the kept estimation rows (`0..n_kept`) after `if`/`in`, listwise missing exclusion,
/// and zero-weight exclusion.
#[derive(Debug, Clone)]
pub struct SampleIndexMap {
    original_n_obs: usize,
    kept_to_original: Vec<usize>,
    weights: Option<Vec<f64>>,
    weight_kind: Option<WeightKind>,
}

impl SampleIndexMap {
    /// Construct an unweighted [`SampleIndexMap`] directly from sorted original row indices.
    pub(crate) fn from_kept_rows(original_n_obs: usize, kept_to_original: Vec<usize>) -> Self {
        Self {
            original_n_obs,
            kept_to_original,
            weights: None,
            weight_kind: None,
        }
    }

    #[must_use]
    pub fn original_n_obs(&self) -> usize {
        self.original_n_obs
    }

    #[must_use]
    pub fn n_kept(&self) -> usize {
        self.kept_to_original.len()
    }

    /// Original dataset row index for each kept row (`kept_idx -> original_row`).
    #[must_use]
    pub fn kept_rows(&self) -> &[usize] {
        &self.kept_to_original
    }

    /// Weights aligned to kept rows (`len() == n_kept()`), all strictly positive.
    #[must_use]
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    #[must_use]
    pub fn weight_kind(&self) -> Option<WeightKind> {
        self.weight_kind
    }

    /// Sum of weights across kept rows (or `n_kept() as f64` if unweighted).
    #[must_use]
    pub fn weight_sum(&self) -> f64 {
        match &self.weights {
            Some(ws) => ws.iter().sum(),
            None => self.kept_to_original.len() as f64,
        }
    }

    /// Original-length boolean `e(sample)` mask prior to any solver-level drops.
    #[must_use]
    pub fn kept_mask(&self) -> Vec<bool> {
        rows_mask(self.original_n_obs, &self.kept_to_original)
    }

    /// Construct a [`SolverSampleMap`] by removing `dropped_kept_indices` (e.g., singleton
    /// or GLM-separation rows reported by `fixreg-core`), preserving exact bijective
    /// `solver <-> kept <-> original` mappings and producing the exact original-row
    /// `e(sample)` mask.
    pub fn project_solver_drops(
        &self,
        dropped_kept_indices: &[usize],
    ) -> Result<SolverSampleMap, SessionError> {
        let n_kept = self.kept_to_original.len();
        if dropped_kept_indices.is_empty() {
            return Ok(SolverSampleMap {
                original_n_obs: self.original_n_obs,
                n_kept,
                solver_to_kept: (0..n_kept).collect(),
                kept_to_solver: None,
                solver_to_original: self.kept_to_original.clone(),
                solver_weights: self.weights.clone(),
                weight_kind: self.weight_kind,
            });
        }
        let mut dropped = vec![false; n_kept];
        for &idx in dropped_kept_indices {
            if idx >= n_kept {
                return Err(SessionError::runtime(
                    198,
                    format!(
                        "solver dropped index {idx} out of bounds for kept sample of size {n_kept}"
                    ),
                ));
            }
            dropped[idx] = true;
        }

        let mut solver_to_kept = Vec::with_capacity(n_kept);
        let mut kept_to_solver = vec![usize::MAX; n_kept];
        let mut solver_to_original = Vec::with_capacity(n_kept);
        let mut solver_weights = self.weights.as_ref().map(|_| Vec::with_capacity(n_kept));

        for (kept_idx, &is_dropped) in dropped.iter().enumerate() {
            if is_dropped {
                continue;
            }
            let solver_idx = solver_to_kept.len();
            let orig_idx = self.kept_to_original[kept_idx];
            solver_to_kept.push(kept_idx);
            kept_to_solver[kept_idx] = solver_idx;
            solver_to_original.push(orig_idx);
            if let (Some(dst), Some(src)) = (&mut solver_weights, &self.weights) {
                dst.push(src[kept_idx]);
            }
        }

        Ok(SolverSampleMap {
            original_n_obs: self.original_n_obs,
            n_kept,
            solver_to_kept,
            kept_to_solver: Some(kept_to_solver),
            solver_to_original,
            solver_weights,
            weight_kind: self.weight_kind,
        })
    }
}

/// Bijective row-index map after solver-level drops (e.g., `fixreg-core` iterative
/// singletons or Poisson/logit separation drops).
#[derive(Debug, Clone)]
pub struct SolverSampleMap {
    original_n_obs: usize,
    n_kept: usize,
    solver_to_kept: Vec<usize>,
    /// `None` when no kept rows were dropped (`kept_idx -> Some(kept_idx)`); else `usize::MAX` sentinel.
    kept_to_solver: Option<Vec<usize>>,
    solver_to_original: Vec<usize>,
    solver_weights: Option<Vec<f64>>,
    weight_kind: Option<WeightKind>,
}

impl SolverSampleMap {
    #[must_use]
    pub fn original_n_obs(&self) -> usize {
        self.original_n_obs
    }

    #[must_use]
    pub fn n_kept(&self) -> usize {
        self.n_kept
    }

    #[must_use]
    pub fn n_solver(&self) -> usize {
        self.solver_to_original.len()
    }

    #[must_use]
    pub fn solver_to_kept(&self) -> &[usize] {
        &self.solver_to_kept
    }

    #[must_use]
    pub fn kept_to_solver(&self, kept_idx: usize) -> Option<usize> {
        if kept_idx >= self.n_kept {
            return None;
        }
        match &self.kept_to_solver {
            None => Some(kept_idx),
            Some(map) => {
                let v = map[kept_idx];
                (v != usize::MAX).then_some(v)
            }
        }
    }

    #[must_use]
    pub fn solver_to_original(&self) -> &[usize] {
        &self.solver_to_original
    }

    #[must_use]
    pub fn solver_weights(&self) -> Option<&[f64]> {
        self.solver_weights.as_deref()
    }

    #[must_use]
    pub fn weight_kind(&self) -> Option<WeightKind> {
        self.weight_kind
    }

    /// Exact original-row `e(sample)` boolean mask (`len() == original_n_obs()`).
    #[must_use]
    pub fn esample_mask(&self) -> Vec<bool> {
        rows_mask(self.original_n_obs, &self.solver_to_original)
    }

    /// Project a solver-aligned vector (`len() == n_solver()`) back into an original-row
    /// vector (`len() == original_n_obs()`), placing `None` on excluded/dropped rows.
    pub fn project_vector_to_original(
        &self,
        solver_values: &[f64],
    ) -> Result<Vec<Option<f64>>, SessionError> {
        if solver_values.len() != self.solver_to_original.len() {
            return Err(SessionError::runtime(
                198,
                format!(
                    "solver vector length {} does not match solver sample size {}",
                    solver_values.len(),
                    self.solver_to_original.len()
                ),
            ));
        }
        let mut out = vec![None; self.original_n_obs];
        for (&orig_idx, &val) in self.solver_to_original.iter().zip(solver_values.iter()) {
            out[orig_idx] = Some(val);
        }
        Ok(out)
    }
}

/// Refuses `command` when it has drawn random numbers since `before`. Stata reads the `if` or the
/// weight of such a command several times, each time with new numbers, and takes other rows.
pub(crate) fn refuse_random_sample(
    session: &StataSession,
    before: &StataRng,
    command: &str,
) -> Result<(), SessionError> {
    if session.rng_state() == *before {
        return Ok(());
    }
    let what = format!("{command} with random numbers in `if`");
    Err(SessionError::not_implemented(what))
}

/// Refuses a weight expression (or `e(wexp)`) that calls a function of random numbers.
pub(crate) fn refuse_random_weight(expression: &str) -> Result<(), SessionError> {
    if draws_random_numbers(expression) {
        let what = "random numbers in the weight (`generate` a variable for the weight first)";
        return Err(SessionError::not_implemented(what));
    }
    Ok(())
}

fn draws_random_numbers(expression: &str) -> bool {
    let expression = expression.trim().trim_start_matches('=');
    expression.contains('(') && parse_expr(expression).is_ok_and(|e| calls_random_function(&e))
}

/// Runs `command rest` with a weight of random numbers when Stata reads the weight of that command
/// once, for every row of `if` and `in` (black-box), and returns whether it did. The numbers are
/// drawn into a temporary variable, because our commands may read the weight again, or only for
/// the rows without missing values.
pub(crate) fn run_with_drawn_weight(
    session: &mut StataSession,
    command: &str,
    rest: &str,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<bool, SessionError> {
    let (main, options) = split_options(rest);
    let options = split_option_tokens(options);
    let word = main.split_whitespace().next().unwrap_or("");
    let is = |full: &str, min| command.len() >= min && full.starts_with(command);
    let tabulate = is("tabulate", 2);
    let vecaccum = is("matrix", 3) && word.len() > 3 && "vecaccum".starts_with(word);
    // The options with which Stata reads the weight again.
    let again: fn(&OptionToken) -> bool = match () {
        () if is("regress", 3) || command == "_regress" => |o| vce_kind(o).starts_with('j'),
        () if is("summarize", 2) => |o| o.name.starts_with('d'),
        () if tabulate => |o| {
            let summarize = o.name.starts_with('s') && !o.name.starts_with("sub");
            o.arg.is_some() && (summarize || o.name.starts_with('g'))
        },
        () if is("correlate", 3) => |_| false,
        () if is("matrix", 3) && (word.starts_with("ac") || vecaccum) => |_| false,
        () => return Ok(false),
    };
    if session.row_restriction().is_some() {
        return Ok(false);
    }
    let (body, weight) = match split_weight_clause(main, WeightKind::Analytic) {
        Ok((body, Some(weight))) if draws_random_numbers(&weight.expr) => (body, weight),
        _ => return Ok(false),
    };
    let bootstraps = |o: &OptionToken| {
        let word = vce_kind(o).split([' ', ',']).next().unwrap_or("");
        (word.len() > 3 && "bootstrap".starts_with(word))
            || (word.len() > 1 && "bstrap".starts_with(word))
    };
    if is("regress", 3) && options.iter().any(bootstraps) {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let refused = || refuse_random_weight(&weight.expr).map(|()| false);
    if options.iter().any(again) {
        return refused();
    }
    let (varlist, if_expr, in_range) = extract_if_in(&body)?;
    if if_expr.as_deref().is_some_and(draws_random_numbers) {
        return refused();
    }
    // Black-box Stata 19.5: the next `tempvar` of a program has the same name as without the weight.
    let mut names = (0..).map(|number| format!("__weight{number}"));
    let Some(name) = names.find(|name| session.dataset().variable(name).is_none()) else {
        return refused();
    };
    let all = varlist.trim().is_empty() && (is("summarize", 2) || is("correlate", 3));
    let text = if all { "_all" } else { &varlist };
    // The temporary variable must not be found by a pattern or an abbreviation. One that is a word
    // of its own is resolved here, before that variable is there. Any other one is refused, as in
    // `c.*#i.g`, `c.(x _all)` and `_-x`.
    let finds = |part: &str| {
        let start = part.split(['*', '?', '~']).next().unwrap_or("");
        part == "_all" || (!part.is_empty() && name.starts_with(start))
    };
    let operator = |c: char| !(c.is_alphanumeric() || "_*?~".contains(c));
    // Stata reads the weight again for some terms: `summarize` for all but `c.x` and `L.x`, `matrix
    // vecaccum` for those of levels. Our `summarize` leaves out a variable or a single level that is
    // named twice, and `summarize x y x` leaves the results of `y` then.
    let matrix = is("matrix", 3);
    let vars = text.split_once('=').filter(|_| matrix);
    let terms = list_terms(session.dataset(), vars.map_or(text, |(_, vars)| vars));
    let known = terms.is_ok();
    // The first name behind `matrix vecaccum A =` is that of the outcome.
    let terms = terms.unwrap_or_default().into_iter();
    let terms: Vec<_> = terms.skip(usize::from(vecaccum)).collect();
    let first = |&at: &usize| !terms[..at].contains(&terms[at]);
    let plain = |term: &InteractionTerm| {
        matches!(
            term.atoms[..],
            [FactorAtom::Continuous { omitted: false, .. }]
        )
    };
    let last = (0..terms.len()).rev().find(first).map(|at| &terms[at]);
    let of_levels = terms
        .iter()
        .flat_map(|term| &term.atoms)
        .any(FactorAtom::is_factor);
    let read_again = if matrix {
        vecaccum && of_levels
    } else if is("summarize", 2) && text.contains(['.', '#', '(']) {
        let odd = text.contains('-') || text.split(operator).any(finds);
        !known || odd || last != terms.last() || !terms.iter().all(plain)
    } else {
        is("summarize", 2) && last != terms.last()
    };
    if read_again {
        return refused();
    }
    // Our commands would find it by the abbreviation in `vce(cluster _)`.
    let of_cluster = |o: &&OptionToken| o.name == "vce" || o.name.starts_with("cl");
    let mut clusters = (options.iter().filter(of_cluster)).filter_map(|o| o.arg.as_deref());
    if clusters.any(|arg| arg.split(operator).any(finds)) {
        return refused();
    }
    let list: Vec<&str> = text.split_whitespace().collect();
    let group = (list.iter()).any(|word| word.ends_with('(') || word.starts_with(')'));
    let mut words = Vec::new();
    for (at, &word) in list.iter().enumerate() {
        // `x1 - *`
        let joined = group
            || (at > 0 && list[at - 1].ends_with(['#', '-', '.']))
            || (list.get(at + 1)).is_some_and(|word| word.starts_with(['#', '-']));
        // `_` in `matrix accum _ = y` is the name of a matrix.
        let matrix = matrix && words.len() == 1;
        let vars = word.split_once('=').map_or("", |(_, vars)| vars);
        let vars = if matrix { vars } else { word };
        if !vars.split(operator).any(finds) {
            words.push(word.to_string());
            continue;
        }
        if matrix || joined || word.contains(operator) {
            return refused();
        }
        let vars = resolve_varlist(session.dataset(), word, false)?;
        // A variable may be named `_all`, by `rename` alone.
        if vars.is_empty() || vars.iter().any(|name| name == "_all") {
            return refused();
        }
        words.extend(vars);
    }
    if words.is_empty() {
        return refused();
    }
    let words = words.join(" ");
    // `tabulate` draws no numbers for the rows that it leaves out, and none at all for two
    // variables without anything to show.
    let mut tabulated = Vec::new();
    let has = |full: &str| (options.iter()).any(|o| !o.raw.is_empty() && full.starts_with(&o.raw));
    if tabulate {
        let vars = resolve_varlist(session.dataset(), &words, false)?;
        let shown = "row column cell chi2 lrchi2 gamma V taub all exact expected cchi2 clrchi2";
        if has("nofreq") && vars.len() > 1 && !shown.split(' ').any(has) {
            return refused();
        }
        let vars = vars.iter().filter(|_| !has("missing"));
        let vars = vars.filter_map(|name| session.dataset().variable(name));
        tabulated.extend(vars.map(|var| var.data().clone()));
    }
    let shown = |row| (tabulated.iter()).all(|data| data.get(row).is_some_and(|v| !v.is_missing()));
    let drawn_line = |(at, text): (usize, &str)| {
        let line = format!("{}{name}{}", &rest[..at], &rest[at + text.len()..]);
        let clause = split_weight_clause(split_options(&line).0, WeightKind::Analytic);
        let found = matches!(clause, Ok((_, Some(weight))) if weight.expr == name);
        let tail = line.trim_start().strip_prefix(varlist.trim())?;
        found.then(|| format!("{words} {tail}"))
    };
    let mut places = rest.match_indices(&weight.expr);
    let Some(line) = places.find_map(drawn_line) else {
        return refused();
    };
    let before = session.rng_state();
    let n_obs = session.dataset().n_obs();
    let no_variables = session.dataset().variables().is_empty();
    let empty = no_variables.then(|| session.dataset().clone());
    let mut stop = None;
    let draw = || {
        let drawn = parse_expr(&weight.expr)?;
        let mut values = vec![StataNum::Missing(StataMissing::Dot); n_obs];
        let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
        let rows = values.iter_mut().enumerate();
        for (row, value) in rows.filter(|(row, _)| mask[*row] && shown(*row)) {
            *value = eval_expr(&drawn, session, Some(row))?.as_num()?;
            // Stata reads no further than to the first weight that is an error.
            let fraction = |w: f64| weight.kind == WeightKind::Frequency && w.fract() != 0.0;
            if stop.is_none() && value.finite().is_some_and(|w| w < 0.0 || fraction(w)) {
                stop = Some(session.rng_state());
            }
        }
        let values = values.into_iter().map(StataNum::to_packed_double).collect();
        let column = StataVariable::new(name.as_str(), ColumnData::Double(values));
        let data = session.dataset_mut();
        data.with_hidden_names(|data| data.add_variable(column))?;
        let result = run(session, &line);
        session.dataset_mut().remove_variable(&name)?;
        // Without another variable the rows and the label went with it.
        if let Some(empty) = empty {
            *session.dataset_mut() = empty;
        }
        result
    };
    let result = draw();
    // Stata has read the weight when it finds too few observations, but not at an error of the
    // syntax.
    let state = match result.as_ref().map_err(SessionError::rc) {
        Ok(()) | Err(2000 | 2001) => None,
        Err(401 | 402) => stop,
        Err(_) => Some(before),
    };
    if let Some(state) = state {
        session.set_rng_state(state);
    }
    result?;
    // The results name the weight as it was typed.
    if session
        .e_returns()
        .get_macro("wexp")
        .is_some_and(|wexp| wexp.ends_with(&name))
    {
        let mut model = None;
        session.swap_active_estimation(&mut model);
        let typed = [
            ("wexp", weight.stata_wexp()),
            ("cmdline", format!("regress {}", rest.trim())),
        ];
        for macros in model.iter_mut().map(|model| &mut model.macros) {
            macros.extend(typed.clone().map(|(name, text)| (name.into(), text)));
        }
        session.swap_active_estimation(&mut model);
        for (name, text) in typed {
            session.e_returns_mut().set_macro(name, text);
        }
    }
    Ok(true)
}

/// The terms of a variable list, patterns and ranges resolved. Blanks may stand beside `-` and `#`.
fn list_terms(dataset: &StataDataset, list: &str) -> Result<Vec<InteractionTerm>, SessionError> {
    let mut text = String::new();
    for word in list.split_whitespace() {
        if !text.ends_with(['-', '#']) && !word.starts_with(['-', '#']) {
            text.push(' ');
        }
        text.push_str(if word == "_all" { "*" } else { word });
    }
    let mut terms = parse_factor_varlist(&expand_plain_wildcards(dataset, &text)?)?.terms;
    for atom in terms.iter_mut().flat_map(|term| &mut term.atoms) {
        if let FactorAtom::Continuous {
            var, explicit_c, ..
        } = atom
        {
            *explicit_c = false;
            if let Ok([full]) = resolve_varlist(dataset, var, false).as_deref() {
                var.clone_from(full);
            }
        }
    }
    Ok(terms)
}

/// What `vce(...)` asks for, empty for another option.
fn vce_kind(option: &OptionToken) -> &str {
    let arg = option.arg.as_deref().filter(|_| option.name == "vce");
    arg.unwrap_or("").trim_start()
}

fn calls_random_function(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Ident(_) | Expr::TsVar { .. } | Expr::Coef(_) => false,
        Expr::Subscript { index: inner, .. } | Expr::Unary { expr: inner, .. } => {
            calls_random_function(inner)
        }
        Expr::Binary { left, right, .. } => {
            calls_random_function(left) || calls_random_function(right)
        }
        Expr::Call { name, args } => {
            // Black-box: `rnormal(m, 0)` and `runiformint(a, a)` use no random numbers.
            let fixed = match (name.as_str(), &args[..]) {
                ("rnormal", [_, Expr::Num(sd)]) => sd.finite() == Some(0.0),
                ("runiform" | "runiformint", [Expr::Num(a), Expr::Num(b)]) => a == b,
                _ => false,
            };
            (!fixed && crate::expr::is_random_function(name))
                || args.iter().any(calls_random_function)
        }
    }
}

/// [`build_estimation_sample`] for `mean`, `total` and `proportion`, which mark their sample
/// twice (black-box): random numbers in `if` are drawn again, and the second sample counts. A
/// first sample without rows is an error already. Stata takes the levels of the variables
/// `categories` from the first sample: it is refused when the second has others.
pub(crate) fn build_sample_twice(
    session: &StataSession,
    spec: &SampleRoleSpec,
    categories: &[&String],
) -> Result<SampleIndexMap, SessionError> {
    let before = session.rng_state();
    let sample = build_estimation_sample(session, spec)?;
    if session.rng_state() == before || sample.kept_rows().is_empty() {
        return Ok(sample);
    }
    let second = build_estimation_sample(session, spec)?;
    if second.kept_rows().is_empty() {
        return Ok(second);
    }
    let vars = categories.iter();
    for var in vars.filter_map(|name| session.dataset().variable(name)) {
        let level = |&row: &usize| match var.data().get_num(row) {
            Some(StataNum::Finite(value)) => value.to_bits(),
            _ => u64::MAX,
        };
        let levels = |rows: &[usize]| rows.iter().map(level).collect::<HashSet<_>>();
        if levels(sample.kept_rows()) != levels(second.kept_rows()) {
            refuse_random_sample(session, &before, "proportion of a rare level")?;
        }
    }
    Ok(second)
}

/// Build the estimation sample and bijective row-index map for a command.
///
/// Enforces:
/// 1. All referenced variables exist (`_rc = 111`) and numeric-role variables are numeric (`_rc = 109`).
/// 2. Active `if`/`in` mask evaluation using canonical Stata missing semantics.
/// 3. Weight validation across the active `if`/`in` sample:
///    - Missing weight -> exclude row.
///    - Negative weight (`w < 0`) -> **reject with `_rc = 402` (`negative weights encountered`)**.
///    - Zero weight (`w == 0`) -> exclude row cleanly from kept sample and `e(sample)`.
///    - Non-integer `[fw]` -> **reject with `_rc = 401` (`may not use noninteger frequency weights`)**.
/// 4. Listwise missing exclusion across all `required_numeric_vars` and `required_any_type_vars`.
pub fn build_estimation_sample(
    session: &StataSession,
    spec: &SampleRoleSpec,
) -> Result<SampleIndexMap, SessionError> {
    let ds = session.dataset();
    let n_obs = ds.n_obs();

    // Validate variable existence and types up front (deduplicated).
    let mut num_indices = Vec::new();
    let mut seen_num = HashSet::new();
    for name in &spec.required_numeric_vars {
        if !seen_num.insert(name.as_str()) {
            continue;
        }
        let idx = ds
            .variable_index(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if !ds.variables()[idx].storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {name} is string; numeric variable required"
            )));
        }
        num_indices.push(idx);
    }

    let mut any_indices = Vec::new();
    let mut seen_any = HashSet::new();
    for name in &spec.required_any_type_vars {
        if !seen_any.insert(name.as_str()) {
            continue;
        }
        let idx = ds
            .variable_index(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        any_indices.push(idx);
    }

    let weight_ast = match &spec.weight {
        Some(w) => {
            let ast = parse_expr(&w.expr)?;
            let bound = BoundNumExpr::compile(&ast, session, None, false);
            Some((w.kind, ast, bound))
        }
        None => None,
    };

    let sel = eval_row_selection(session, spec.if_expr.as_deref(), spec.in_range.as_ref())?;
    let vars = ds.variables();
    // Fast path: unweighted full-sample estimation with no `if`/`in`/`by` restriction and
    // zero missing values in any required column — avoids `keep: Vec<bool>` and `original_to_kept`.
    if matches!(sel, RowSelection::All(_)) && weight_ast.is_none() {
        let mut all_present = true;
        for &col_idx in num_indices.iter().chain(any_indices.iter()) {
            let col = vars[col_idx].data();
            let has_miss = match col {
                ColumnData::Byte(v) => v.has_missing(),
                ColumnData::Int(v) => v.has_missing(),
                ColumnData::Long(v) => v.has_missing(),
                ColumnData::Float(v) => v.has_missing(),
                ColumnData::Double(v) => v.has_missing(),
                ColumnData::Str(c) => (0..n_obs).any(|r| c.is_row_empty(r)),
                ColumnData::StrL(vals) => vals.iter().any(crate::dataset::StrLValue::is_empty),
            };
            if has_miss {
                all_present = false;
                break;
            }
        }
        if all_present {
            return Ok(SampleIndexMap {
                original_n_obs: n_obs,
                kept_to_original: (0..n_obs).collect(),
                weights: None,
                weight_kind: None,
            });
        }
    }

    // Sparse candidate fast path: when selection is a contiguous range (such as a
    // `by:` group or `in`) or explicit row list, check listwise missingness and weights ONLY over
    // the candidate rows (`O(|cand|)` instead of `O(N)`) and avoid allocating `Vec<bool>` or
    // `vec![usize::MAX; n_obs]`.
    if !matches!(sel, RowSelection::All(_) | RowSelection::Mask(_)) {
        enum CandSource<'a> {
            Range(usize, usize),
            Slice(&'a [usize]),
        }
        let cand_owned: Vec<usize>;
        let cand_arc: crate::dataset::RowList;
        let cand = match sel {
            RowSelection::Range(lo, hi) => CandSource::Range(lo, hi),
            RowSelection::Vec(v) => {
                cand_owned = v;
                CandSource::Slice(&cand_owned)
            }
            RowSelection::Indexed(a) => {
                cand_arc = a;
                CandSource::Slice(cand_arc.as_slice())
            }
            RowSelection::All(_) | RowSelection::Mask(_) => unreachable!(),
        };
        let cand_len = match cand {
            CandSource::Range(lo, hi) => hi.saturating_sub(lo),
            CandSource::Slice(s) => s.len(),
        };
        if cand_len == 0 {
            return Ok(SampleIndexMap {
                original_n_obs: n_obs,
                kept_to_original: Vec::new(),
                weights: weight_ast.as_ref().map(|_| Vec::new()),
                weight_kind: spec.weight.as_ref().map(|w| w.kind),
            });
        }
        let mut keep_local = vec![true; cand_len];
        for &col_idx in num_indices.iter().chain(any_indices.iter()) {
            let col = vars[col_idx].data();
            if col.known_num_has_missing() == Some(false) {
                continue;
            }
            macro_rules! filter_num_col {
                ($v:expr) => {{
                    if !$v.has_missing() {
                        continue;
                    }
                    match cand {
                        CandSource::Range(lo, hi) => {
                            for (k, cell) in keep_local.iter_mut().zip(&$v.as_slice()[lo..hi]) {
                                if *k && cell.is_missing() {
                                    *k = false;
                                }
                            }
                        }
                        CandSource::Slice(rows) => {
                            let s = $v.as_slice();
                            for (k, &row) in keep_local.iter_mut().zip(rows.iter()) {
                                if *k && s[row].is_missing() {
                                    *k = false;
                                }
                            }
                        }
                    }
                }};
            }
            match col {
                ColumnData::Byte(v) => filter_num_col!(v),
                ColumnData::Int(v) => filter_num_col!(v),
                ColumnData::Long(v) => filter_num_col!(v),
                ColumnData::Float(v) => filter_num_col!(v),
                ColumnData::Double(v) => filter_num_col!(v),
                ColumnData::Str(c) => match cand {
                    CandSource::Range(lo, hi) => {
                        for (k, row) in keep_local.iter_mut().zip(lo..hi) {
                            if *k && c.is_row_empty(row) {
                                *k = false;
                            }
                        }
                    }
                    CandSource::Slice(rows) => {
                        for (k, &row) in keep_local.iter_mut().zip(rows.iter()) {
                            if *k && c.is_row_empty(row) {
                                *k = false;
                            }
                        }
                    }
                },
                ColumnData::StrL(values) => match cand {
                    CandSource::Range(lo, hi) => {
                        for (k, s) in keep_local.iter_mut().zip(&values[lo..hi]) {
                            if *k && s.is_empty() {
                                *k = false;
                            }
                        }
                    }
                    CandSource::Slice(rows) => {
                        for (k, &row) in keep_local.iter_mut().zip(rows.iter()) {
                            if *k && values[row].is_empty() {
                                *k = false;
                            }
                        }
                    }
                },
            }
        }

        let mut kept_to_original = Vec::with_capacity(cand_len);
        let mut weights = weight_ast.as_ref().map(|_| Vec::with_capacity(cand_len));
        if let Some((kind, ast, bound)) = &weight_ast {
            let bound_ctx = bound.as_ref().map(|_| BoundEvalCtx::from_session(session));
            for (pos, &is_kept) in keep_local.iter().enumerate() {
                if !is_kept {
                    continue;
                }
                let row = match cand {
                    CandSource::Range(lo, _) => lo + pos,
                    CandSource::Slice(rows) => rows[pos],
                };
                let w_num = if let (Some(b), Some(ctx)) = (bound, &bound_ctx) {
                    b.eval_pure(ctx, row)
                } else {
                    eval_expr(ast, session, Some(row))?.as_num()?
                };
                match w_num {
                    StataNum::Missing(_) => continue,
                    StataNum::Finite(w) => {
                        if !w.is_finite() {
                            continue;
                        }
                        if w < 0.0 && *kind == WeightKind::Importance {
                            return Err(SessionError::not_implemented("negative iweights"));
                        }
                        if w < 0.0 {
                            return Err(SessionError::runtime(402, "negative weights encountered"));
                        }
                        if w == 0.0 {
                            continue;
                        }
                        if *kind == WeightKind::Frequency && w.fract() != 0.0 {
                            return Err(SessionError::runtime(
                                401,
                                "may not use noninteger frequency weights",
                            ));
                        }
                        kept_to_original.push(row);
                        if let Some(ws) = &mut weights {
                            ws.push(w);
                        }
                    }
                }
            }
        } else {
            for (pos, &is_kept) in keep_local.iter().enumerate() {
                if is_kept {
                    let row = match cand {
                        CandSource::Range(lo, _) => lo + pos,
                        CandSource::Slice(rows) => rows[pos],
                    };
                    kept_to_original.push(row);
                }
            }
        }

        return Ok(SampleIndexMap {
            original_n_obs: n_obs,
            kept_to_original,
            weights,
            weight_kind: spec.weight.as_ref().map(|w| w.kind),
        });
    }

    let mut keep = match sel {
        RowSelection::Mask(mask) => mask,
        other => other.to_mask(n_obs),
    };

    // Column-major listwise missingness pass: match `ColumnData` ONCE per variable so hot
    // sequential loops avoid per-cell enum dispatch and string cloning.
    for &col_idx in num_indices.iter().chain(any_indices.iter()) {
        let col = vars[col_idx].data();
        if col.known_num_has_missing() == Some(false) {
            continue;
        }
        match col {
            ColumnData::Byte(v) => {
                if !v.has_missing() {
                    continue;
                }
                for (k, cell) in keep.iter_mut().zip(v.iter()) {
                    if *k && cell.is_missing() {
                        *k = false;
                    }
                }
            }
            ColumnData::Int(v) => {
                if !v.has_missing() {
                    continue;
                }
                for (k, cell) in keep.iter_mut().zip(v.iter()) {
                    if *k && cell.is_missing() {
                        *k = false;
                    }
                }
            }
            ColumnData::Long(v) => {
                if !v.has_missing() {
                    continue;
                }
                for (k, cell) in keep.iter_mut().zip(v.iter()) {
                    if *k && cell.is_missing() {
                        *k = false;
                    }
                }
            }
            ColumnData::Float(v) => {
                if !v.has_missing() {
                    continue;
                }
                for (k, cell) in keep.iter_mut().zip(v.iter()) {
                    if *k && cell.is_missing() {
                        *k = false;
                    }
                }
            }
            ColumnData::Double(v) => {
                if !v.has_missing() {
                    continue;
                }
                for (k, cell) in keep.iter_mut().zip(v.iter()) {
                    if *k && cell.is_missing() {
                        *k = false;
                    }
                }
            }
            ColumnData::Str(col) => {
                for (row, k) in keep.iter_mut().enumerate() {
                    if *k && col.is_row_empty(row) {
                        *k = false;
                    }
                }
            }
            ColumnData::StrL(values) => {
                for (k, s) in keep.iter_mut().zip(values.iter()) {
                    if *k && s.is_empty() {
                        *k = false;
                    }
                }
            }
        }
    }

    let mut kept_to_original = Vec::with_capacity(n_obs);
    let mut weights = weight_ast.as_ref().map(|_| Vec::with_capacity(n_obs));

    if let Some((kind, ast, bound)) = &weight_ast {
        let bound_ctx = bound.as_ref().map(|_| BoundEvalCtx::from_session(session));
        for (row, &is_kept) in keep.iter().enumerate() {
            if !is_kept {
                continue;
            }
            let w_num = if let (Some(b), Some(ctx)) = (bound, &bound_ctx) {
                b.eval_pure(ctx, row)
            } else {
                eval_expr(ast, session, Some(row))?.as_num()?
            };
            match w_num {
                StataNum::Missing(_) => continue,
                StataNum::Finite(w) => {
                    if !w.is_finite() {
                        continue;
                    }
                    if w < 0.0 && *kind == WeightKind::Importance {
                        // Stata accepts negative iweights; Rustata's estimators do not yet.
                        return Err(SessionError::not_implemented("negative iweights"));
                    }
                    if w < 0.0 {
                        return Err(SessionError::runtime(402, "negative weights encountered"));
                    }
                    if w == 0.0 {
                        continue;
                    }
                    if *kind == WeightKind::Frequency && w.fract() != 0.0 {
                        return Err(SessionError::runtime(
                            401,
                            "may not use noninteger frequency weights",
                        ));
                    }
                    kept_to_original.push(row);
                    if let Some(ws) = &mut weights {
                        ws.push(w);
                    }
                }
            }
        }
    } else {
        for (row, &is_kept) in keep.iter().enumerate() {
            if is_kept {
                kept_to_original.push(row);
            }
        }
    }

    Ok(SampleIndexMap {
        original_n_obs: n_obs,
        kept_to_original,
        weights,
        weight_kind: spec.weight.as_ref().map(|w| w.kind),
    })
}
