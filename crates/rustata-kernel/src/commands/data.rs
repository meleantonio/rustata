use std::borrow::Cow;
use std::collections::HashSet;

use crate::commands::replace_blocks::{Beside, Replacement};
use crate::commands::{
    InRange, RowSelection, eval_row_mask, eval_row_selection, eval_row_selection_from_ast,
    extract_if_in, extract_if_in_after_exp, is_valid_stata_varname, join_range_spacing,
    parse_options, resolve_varlist, split_options,
};
use crate::dataset::{
    ColumnData, FixedStrColumn, MAX_FIXED_STR_WIDTH, MAX_STATA_BYTE, MAX_STATA_FLOAT,
    MAX_STATA_INT, MAX_STATA_LONG, MIN_STATA_BYTE, MIN_STATA_FLOAT, MIN_STATA_INT, MIN_STATA_LONG,
    PackedCol, PackedDouble, PackedNum, StataDataset, StataNum, StataStorageType, StataValue,
    StataVariable, StrLValue,
};
use crate::runtime::expr::{
    BoundEvalCtx, BoundNumExpr, ColumnView, DrawnExpr, Expr, FLAT_BLOCK_LEN, FlatChunk, RowBlock,
    count_on, eval_expr, eval_scalar_expr, expr_has_ts_term, parse_expr, push_rows,
};
use crate::runtime::str_expr::matches::{Regexes, searches, uses_matches};
use crate::runtime::str_expr::{generate_text, replace_text};
use crate::session::{SessionError, StataScalar, StataSession};
use rustata_mata::wide::wide;

/// Execute `clear` / `clear all` / `clear results` / `clear programs` / `clear scalars`.
pub fn exec_clear(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let arg = rest.trim().to_ascii_lowercase();
    match arg.as_str() {
        "" => {
            session.set_dataset(StataDataset::new());
            Ok(())
        }
        "all" | "*" => {
            session.frame_reset();
            session.clear_scalars();
            session.clear_matrices();
            session.r_returns_mut().clear();
            session.e_returns_mut().clear();
            session.s_returns_mut().clear();
            session.set_active_estimation(None);
            session.clear_stored_estimates();
            // `clear all` keeps global (and local) macros.
            let _ = session.drop_program("_all");
            session.clear_mata();
            session.forget_kept_files();
            Ok(())
        }
        "frames" => {
            session.frame_reset();
            Ok(())
        }
        "results" => {
            session.r_returns_mut().clear();
            session.clear_estimation();
            session.s_returns_mut().clear();
            Ok(())
        }
        "programs" => {
            let _ = session.drop_program("_all");
            Ok(())
        }
        "scalars" => {
            session.clear_scalars();
            Ok(())
        }
        "matrix" => {
            session.clear_matrices();
            Ok(())
        }
        "mata" => {
            session.clear_mata();
            Ok(())
        }
        // No cached ado-files to drop.
        "ado" => Ok(()),
        other => Err(SessionError::syntax(format!("clear {other} not allowed"))),
    }
}

/// Execute built-in `set` subcommands (`set obs N`, `set more off|on`, `set linesize N`, `set type float|double`).
pub fn exec_set(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    let mut parts = trimmed.split_whitespace();
    let Some(sub) = parts.next() else {
        return Err(SessionError::syntax("set requires a setting name"));
    };
    let tail = trimmed[sub.len()..].trim();
    match sub.to_ascii_lowercase().as_str() {
        "obs" => {
            if tail.is_empty() {
                return Err(SessionError::syntax("set obs requires a count"));
            }
            let val = eval_scalar_expr(session, tail)?;
            let n = match val {
                StataScalar::Float(v) if v >= 0.0 && v.fract() == 0.0 => v as usize,
                _ => {
                    return Err(SessionError::syntax(
                        "set obs requires a non-negative integer",
                    ));
                }
            };
            let prev = session.dataset().n_obs();
            session.dataset_mut().set_obs(n)?;
            session.write_output_line(&format!("Number of observations (_N) was {prev}, now {n}."));
            Ok(())
        }
        "seed" => {
            let seed = match eval_scalar_expr(session, tail)? {
                StataScalar::Float(v) if v >= 0.0 && v.fract() == 0.0 && v < 2f64.powi(31) => {
                    v as u64
                }
                _ => {
                    return Err(SessionError::runtime(
                        198,
                        "set seed: seed must be an integer between 0 and 2,147,483,647",
                    ));
                }
            };
            session.reseed_rng(seed);
            Ok(())
        }
        "varabbrev" => {
            // `set varabbrev on|off [, permanently]`.
            let value = tail
                .split(',')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            match value.as_str() {
                "on" => session.set_varabbrev(true),
                "off" => session.set_varabbrev(false),
                _ => return Err(SessionError::syntax("set varabbrev: on or off required")),
            }
            Ok(())
        }
        "more" | "dp" => Ok(()),
        word if word.len() >= 2 && "linesize".starts_with(word) => {
            // Black-box: a whole number from 20 to 255, without options.
            match tail.parse() {
                Ok(size @ 20..=255) => {
                    session.set_linesize(size);
                    Ok(())
                }
                _ if tail.contains([' ', ',']) => {
                    Err(SessionError::runtime(101, "varlist not allowed"))
                }
                _ => Err(SessionError::syntax(
                    "set linesize: a whole number from 20 to 255 required",
                )),
            }
        }
        "type" => {
            let (ty_raw, opts_raw) = split_options(tail);
            for opt in parse_options(opts_raw)? {
                let l = opt.name.to_ascii_lowercase();
                if !(l.len() >= 4 && "permanently".starts_with(&l)) {
                    return Err(SessionError::option_not_allowed(&opt.name));
                }
            }
            let ty = ty_raw.trim().to_ascii_lowercase();
            if ty != "float" && ty != "double" {
                return Err(SessionError::syntax("set type expects float or double"));
            }
            session.set_default_numeric_type(if ty == "double" {
                StataStorageType::Double
            } else {
                StataStorageType::Float
            });
            Ok(())
        }
        other => Err(SessionError::not_implemented(format!("set {other}"))),
    }
}

/// Execute `generate [type] newvar[:label] = exp [if] [in] [, before(var) | after(var)]`. A refused
/// command leaves the stream of random numbers and the last `regexm()` match alone.
pub fn exec_generate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let saved_rng = session.rng_state();
    let saved_regex = session.last_regex_captures();
    let done = generate_variable(session, rest);
    if done.is_err() {
        session.set_rng_state(saved_rng);
        session.set_last_regex_captures(saved_regex);
    }
    done
}

fn generate_variable(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (lhs_raw, rhs_raw) =
        split_top_level_assign(main).ok_or_else(|| SessionError::runtime(100, "=exp required"))?;
    // `generate q if b = 5` is `generate q = 5 if b`, as with `replace`.
    let (lhs, lhs_if, lhs_in) = extract_if_in_after_exp(lhs_raw)?;
    let (exp_raw, rhs_if, rhs_in) = extract_if_in_after_exp(rhs_raw)?;
    if lhs_if.is_some() && rhs_if.is_some() || lhs_in.is_some() && rhs_in.is_some() {
        return Err(SessionError::syntax("duplicate qualifier on generate"));
    }
    let (if_expr, in_range) = (lhs_if.or(rhs_if), lhs_in.or(rhs_in));
    // `by` looks for `in` in front of the options only; it may also stand behind them.
    if in_range.is_some() && session.by_group_context().is_some() {
        return Err(SessionError::runtime(190, "in may not be combined with by"));
    }
    if exp_raw.is_empty() {
        return Err(SessionError::syntax("generate requires an expression"));
    }

    let (target, value_label) = match lhs.split_once(':') {
        Some((target, label)) => (target, Some(label.trim())),
        None => (lhs.as_str(), None),
    };
    let lhs_tokens: Vec<&str> = target.split_whitespace().collect();
    let (explicit_type, var_name) = match lhs_tokens.as_slice() {
        [] => return Err(SessionError::runtime(102, "too few variables specified")),
        [name] => (None, *name),
        [type_tok, name] => {
            if *type_tok == "str" {
                (Some(GenTypeSpec::AutoStr), *name)
            } else if let Some(st) = StataStorageType::parse(type_tok) {
                (Some(GenTypeSpec::Exact(st)), *name)
            } else {
                let message = format!("{type_tok} is not a storage type: too many variables");
                return Err(SessionError::runtime(103, message));
            }
        }
        _ => return Err(SessionError::runtime(103, "too many variables specified")),
    };

    // Black-box Stata 19.5: a lone storage type (`gen double = 1`, also `str01`) is `r(102)`,
    // `_all`/`_skip`/`using` are `r(101)`, `with` is `r(100)`, and `_se` (an ordinary name
    // elsewhere) and every reserved word are `r(198)`.
    if StataStorageType::parse(var_name).is_some() {
        // `gen double double = 1` is also `r(102)`.
        return Err(SessionError::runtime(
            102,
            format!("{var_name} invalid name"),
        ));
    }
    if explicit_type.is_none() {
        let code = match var_name {
            "_all" | "_skip" | "using" => Some(101),
            "with" => Some(100),
            "_se" => Some(198),
            _ => None,
        };
        if let Some(code) = code {
            return Err(SessionError::runtime(
                code,
                format!("{var_name} invalid name"),
            ));
        }
    }
    if !is_valid_stata_varname(var_name) {
        return Err(SessionError::syntax(format!(
            "invalid variable name {var_name:?}"
        )));
    }
    if session.dataset().variable_index(var_name).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("variable {var_name} already defined"),
        ));
    }

    if let Some(label) = value_label {
        if label.is_empty() {
            return Err(SessionError::syntax("value label name required after :"));
        }
        if label.split_whitespace().count() > 1 {
            return Err(SessionError::runtime(103, "too many variables specified"));
        }
        if matches!(explicit_type, Some(GenTypeSpec::Exact(st)) if st.is_string()) {
            return Err(SessionError::runtime(181, "may not label strings"));
        }
        if !is_valid_stata_varname(label) {
            let message = format!("generate with the value label name {label}");
            return Err(SessionError::not_implemented(message));
        }
    }

    let ast = parse_expr(&exp_raw)?;
    let if_ast = if_expr.as_deref().map(parse_expr).transpose()?;
    // Black-box Stata 19.5 tests `if` and computes the value row by row. When both draw random
    // numbers they take turns, so `if` cannot be evaluated for all rows first. (Without rows it is
    // only checked.)
    let n_obs = session.dataset().n_obs();
    let row_cond = if_ast.as_ref().filter(|cond| {
        n_obs > 0 && expr_may_have_side_effects(cond) && expr_may_have_side_effects(&ast)
    });
    let first_cond = if_ast.as_ref().filter(|_| row_cond.is_none());
    let selection = eval_row_selection_from_ast(session, first_cond, in_range.as_ref())?;
    let bound_cond = row_cond.and_then(|cond| BoundNumExpr::compile(cond, session, None, true));
    // When `if` is evaluated in turns with the value, so are its regular expressions.
    let regexes = match row_cond {
        None => Regexes::new(&ast, &selection, None),
        Some(_) => Regexes::one_by_one(),
    };

    // Fast path (`OPT-09`): pre-bound numeric expression (including sequential
    // running `sum()`) writing directly into the target `ColumnData` without intermediate
    // `Vec<Option<StataValue>>` boxing or per-row name lookups.
    if row_cond.is_some() == bound_cond.is_some()
        && let Some((bound, sum_slots)) = regexes.bind(session, || {
            BoundNumExpr::compile_with_running_sum(&ast, session, None, true)
        })
    {
        let target_type = match explicit_type {
            Some(GenTypeSpec::Exact(st)) => {
                if st.is_string() {
                    return Err(SessionError::type_mismatch("type mismatch"));
                }
                st
            }
            Some(GenTypeSpec::AutoStr) => {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            None => session.default_numeric_type(),
        };
        let cond = bound_cond.as_ref();
        let (col, missing_count) =
            generate_numeric_column(session, target_type, &bound, sum_slots, &selection, cond);
        let new_var = StataVariable::new(var_name, col);
        return add_generated_variable(session, new_var, value_label, opts_raw, missing_count);
    }

    // The same for strings.
    let storage = match explicit_type {
        Some(GenTypeSpec::Exact(storage)) => Some(storage),
        Some(GenTypeSpec::AutoStr) | None => None,
    };
    if row_cond.is_none()
        && let Some((col, missing_count)) = regexes.bind(session, || {
            generate_text(session, &ast, storage, &selection)
        })
    {
        let new_var = StataVariable::new(var_name, col);
        return add_generated_variable(session, new_var, value_label, opts_raw, missing_count);
    }

    let mask = selection.to_mask(n_obs);
    // Evaluate all selected rows first so errors (e.g. _rc = 109) leave dataset untouched.
    let mut evaluated: Vec<Option<StataValue>> = Vec::with_capacity(n_obs);
    let mut inferred_is_string: Option<bool> = None;
    let mut max_str_bytes: usize = 0;
    let mut has_binary_strl = false;

    for (row, &in_window) in mask.iter().enumerate() {
        let active = in_window
            && match row_cond {
                Some(cond) => eval_expr(cond, session, Some(row))?.as_num()?.is_truthy(),
                None => true,
            };
        if !active {
            evaluated.push(None);
            continue;
        }
        let val = eval_expr(&ast, session, Some(row))?;
        let is_str = val.is_string();
        if let Some(prev_is_str) = inferred_is_string {
            if prev_is_str != is_str {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
        } else {
            inferred_is_string = Some(is_str);
        }
        if let Some(bytes) = val.as_bytes_if_string() {
            max_str_bytes = max_str_bytes.max(bytes.len());
            if bytes.contains(&0) {
                has_binary_strl = true;
            }
        }
        evaluated.push(Some(val));
    }

    // If `if`/`in` matched 0 rows, still validate the expression (so `gen p = nonexistent if 0`
    // raises `_rc = 111`, matching Stata) and determine inferred type when not explicitly given,
    // without mutating RNG or regex capture state.
    if inferred_is_string.is_none() {
        let probed =
            probe_expr_side_effect_free(session, &ast, if n_obs > 0 { Some(0) } else { None })?;
        inferred_is_string = Some(probed.is_string());
    }

    let target_type = match explicit_type {
        Some(GenTypeSpec::Exact(st)) => {
            if let Some(is_str) = inferred_is_string
                && is_str != st.is_string()
            {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            st
        }
        Some(GenTypeSpec::AutoStr) => {
            if inferred_is_string == Some(false) {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            if has_binary_strl || max_str_bytes > usize::from(MAX_FIXED_STR_WIDTH) {
                StataStorageType::StrL
            } else {
                StataStorageType::Str((max_str_bytes as u16).max(1))
            }
        }
        None => {
            let is_str = inferred_is_string.unwrap_or(false);
            if is_str {
                if has_binary_strl || max_str_bytes > usize::from(MAX_FIXED_STR_WIDTH) {
                    StataStorageType::StrL
                } else {
                    StataStorageType::Str((max_str_bytes as u16).max(1))
                }
            } else {
                session.default_numeric_type()
            }
        }
    };

    let mut col = ColumnData::empty_of_type(target_type, n_obs);
    let mut missing_count = 0usize;
    for (row, opt_val) in evaluated.into_iter().enumerate() {
        match opt_val {
            Some(val) => {
                col.set_value(row, val)?;
                if col.get(row).is_some_and(|v| v.is_missing()) {
                    missing_count += 1;
                }
            }
            None => {
                missing_count += 1;
            }
        }
    }

    col.validate()?;
    let new_var = StataVariable::new(var_name, col);
    add_generated_variable(session, new_var, value_label, opts_raw, missing_count)
}

/// Put the new variable of `generate` into the dataset, where its options want it.
fn add_generated_variable(
    session: &mut StataSession,
    mut new_var: StataVariable,
    value_label: Option<&str>,
    opts_raw: &str,
    missing_count: usize,
) -> Result<(), SessionError> {
    let position = generate_position(session, opts_raw)?;
    if !new_var.storage_type().is_string() {
        new_var.value_label_name = value_label.map(str::to_string);
    }
    let dataset = session.dataset_mut();
    dataset.add_variable_unchecked_valid(new_var)?;
    if let Some(position) = position {
        dataset.move_variable(dataset.n_vars() - 1, position);
    }
    if missing_count > 0 && session.output_enabled() {
        session.write_output_line(&format!(
            "({missing_count} missing value{} generated)",
            if missing_count == 1 { "" } else { "s" }
        ));
    }
    Ok(())
}

/// The position that `before(var)` or `after(var)` gives a new variable; `None` is the end.
///
/// Black-box Stata 19.5: `b()` and `a()` are the shortest forms, and an empty name asks for nothing.
/// Two names, or one option twice, are r(198). An unknown name is r(111), also next to an unknown
/// option, and `before("x y")` is one unknown name.
fn generate_position(
    session: &StataSession,
    opts_raw: &str,
) -> Result<Option<usize>, SessionError> {
    let mut names: [Option<String>; 2] = [None, None];
    let mut unknown = None;
    for opt in parse_options(opts_raw)? {
        let word = opt.raw_name.as_str();
        let side = ["before", "after"]
            .iter()
            .position(|full| !word.is_empty() && full.starts_with(word));
        match (side, opt.arg) {
            (Some(side), Some(arg)) => {
                if names[side].replace(arg).is_some() {
                    let message = format!("option {word}() specified more than once");
                    return Err(SessionError::syntax(message));
                }
            }
            _ => unknown = unknown.or(Some(opt.raw_name)),
        }
    }
    let mut position = None;
    for (side, raw) in names.iter().enumerate() {
        let raw = raw.as_deref().unwrap_or_default();
        let name = crate::commands::unquote_stata_string(raw)?;
        if name.is_empty() {
            continue;
        }
        if position.is_some() || raw == name && name.split_whitespace().count() > 1 {
            let message = "before() and after() take one variable, and only one of them is allowed";
            return Err(SessionError::syntax(message));
        }
        position = Some((side, name));
    }
    let position = match position {
        Some((side, name)) => {
            let name = crate::runtime::ado_loader::resolve_var_abbrev(session, &name)?;
            session.dataset().variable_index(&name).map(|at| at + side)
        }
        None => None,
    };
    match unknown {
        Some(name) => Err(SessionError::syntax(format!("option {name} not allowed"))),
        None => Ok(position),
    }
}

#[inline]
pub(super) fn for_each_selection_chunk(
    selection: &RowSelection,
    whole_from: usize,
    mut f: impl FnMut(RowBlock<'_>),
) {
    match selection {
        RowSelection::All(n) => {
            let mut start = 0usize;
            while start < *n {
                let len = (*n - start).min(FLAT_BLOCK_LEN);
                f(RowBlock::Contig(start, len));
                start += len;
            }
        }
        RowSelection::Range(lo, hi) => {
            let mut start = *lo;
            while start < *hi {
                let len = (*hi - start).min(FLAT_BLOCK_LEN);
                f(RowBlock::Contig(start, len));
                start += len;
            }
        }
        RowSelection::Indexed(rows) => {
            for chunk in rows.as_slice().chunks(FLAT_BLOCK_LEN) {
                f(RowBlock::Rows(chunk));
            }
        }
        RowSelection::Vec(rows) => {
            for chunk in rows.chunks(FLAT_BLOCK_LEN) {
                f(RowBlock::Rows(chunk));
            }
        }
        RowSelection::Mask(mask) => {
            // The rows of blocks that have few of them are put together.
            let mut places = [0; 2 * FLAT_BLOCK_LEN];
            let mut waiting = 0;
            for (block, flags) in mask.chunks(FLAT_BLOCK_LEN).enumerate() {
                let first = block * FLAT_BLOCK_LEN;
                let taken = count_on(flags);
                if taken == 0 {
                    continue;
                }
                if taken == flags.len() || taken >= whole_from {
                    if waiting > 0 {
                        f(RowBlock::Rows(&places[..waiting]));
                        waiting = 0;
                    }
                    f(if taken == flags.len() {
                        RowBlock::Contig(first, taken)
                    } else {
                        RowBlock::Flagged(first, flags)
                    });
                    continue;
                }
                waiting = push_rows(first, flags, &mut places, waiting);
                if waiting >= FLAT_BLOCK_LEN {
                    f(RowBlock::Rows(&places[..FLAT_BLOCK_LEN]));
                    places.copy_within(FLAT_BLOCK_LEN..waiting, 0);
                    waiting -= FLAT_BLOCK_LEN;
                }
            }
            if waiting > 0 {
                f(RowBlock::Rows(&places[..waiting]));
            }
        }
    }
}

fn generate_numeric_column(
    session: &StataSession,
    target_type: StataStorageType,
    bound: &BoundNumExpr,
    sum_slots: usize,
    selection: &RowSelection,
    row_cond: Option<&BoundNumExpr>,
) -> (ColumnData, usize) {
    let n_obs = session.dataset().n_obs();
    let has_rng = bound.has_rng();
    #[cfg(not(target_arch = "wasm32"))]
    let threads = session.processors();
    session.with_dataset_ref_and_rng_mut(|ds, rng, by_ctx| {
        let ctx = BoundEvalCtx {
            cols: ColumnView::All(ds.variables()),
            n_obs,
            by_ctx,
            e_sample: ds.live_sample(),
        };
        macro_rules! fill_typed {
            ($variant:ident, $packed:ty, $conv:ident, $from_raw:expr) => {{
                if let Some(cond) = row_cond {
                    let mut vec = vec![<$packed>::MISSING_DOT; n_obs];
                    let mut sums =
                        vec![crate::runtime::expr::RunningSumState::default(); sum_slots];
                    selection.for_each_row(|row| {
                        if cond.eval_with_rng(&ctx, rng, row).is_truthy() {
                            let sums = Some(sums.as_mut_slice());
                            vec[row] = bound.eval_with_state(&ctx, Some(rng), sums, row).$conv();
                        }
                    });
                    let missing_count = vec.iter().filter(|cell| cell.is_missing()).count();
                    let hint = Some(missing_count > 0);
                    let col = PackedCol::from_vec_with_hint(vec, hint);
                    return (ColumnData::$variant(col), missing_count);
                }
                let prep = if !has_rng && sum_slots == 0 {
                    Some(bound.prepare_cols(&ctx))
                } else {
                    None
                };
                let from_raw = $from_raw;
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(rows) = selection.dense(bound.whole_from())
                    && let Some(prep) = &prep
                    && !matches!(bound, BoundNumExpr::Const(_))
                    && let Some((vec, non_missing)) = bound.collect_in_parallel(
                        threads,
                        prep,
                        &ctx,
                        n_obs,
                        rows,
                        <$packed>::MISSING_DOT,
                        &from_raw,
                        |cell| !cell.is_missing(),
                    )
                {
                    let missing_count = n_obs - non_missing;
                    let hint = Some(missing_count > 0);
                    let col = PackedCol::from_vec_with_hint(vec, hint);
                    return (ColumnData::$variant(col), missing_count);
                }

                if let (BoundNumExpr::Const(c), RowSelection::All(_)) = (bound, selection) {
                    let cell = c.$conv();
                    let missing_count = if cell.is_missing() { n_obs } else { 0 };
                    return (
                        ColumnData::$variant(PackedCol::from_vec_with_hint(
                            vec![cell; n_obs],
                            Some(missing_count > 0),
                        )),
                        missing_count,
                    );
                }

                // Zero-upfront-memset pure `All` fast path via 64-row block evaluation.
                if !has_rng
                    && sum_slots == 0
                    && !matches!(bound, BoundNumExpr::Const(_))
                    && matches!(selection, RowSelection::All(n) if *n == n_obs)
                {
                    let prep_ref = prep.as_ref().expect("pure expr prepares cols");
                    let mut vec = Vec::with_capacity(n_obs);
                    let mut non_missing = 0usize;
                    let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                    let mut start = 0usize;
                    while start < n_obs {
                        let len = (n_obs - start).min(FLAT_BLOCK_LEN);
                        bound.eval_block_packed_prepared(prep_ref, &ctx, start, &mut buf[..len]);
                        non_missing += wide(
                            #[inline(always)]
                            || {
                                let cells = buf[..len].iter().map(|&raw| from_raw(raw));
                                let first = vec.len();
                                vec.extend(cells);
                                let known = vec[first..].iter().map(|cell| !cell.is_missing());
                                known.map(usize::from).sum::<usize>()
                            },
                        );
                        start += len;
                    }
                    let missing_count = n_obs - non_missing;
                    return (
                        ColumnData::$variant(PackedCol::from_vec_with_hint(
                            vec,
                            Some(missing_count > 0),
                        )),
                        missing_count,
                    );
                }

                let mut vec = vec![<$packed>::MISSING_DOT; n_obs];
                let mut non_missing = 0usize;
                match bound {
                    BoundNumExpr::Const(c) => {
                        let cell = c.$conv();
                        let values = [0.0; FLAT_BLOCK_LEN];
                        for_each_selection_chunk(selection, bound.whole_from(), |rows| {
                            rows.zip_cells(&mut vec, 0, &values[..rows.len()], |slot, _, on| {
                                *slot = if on { cell } else { *slot };
                                non_missing += usize::from(on);
                            });
                        });
                        if cell.is_missing() {
                            non_missing = 0;
                        }
                    }
                    BoundNumExpr::Runiform0 => {
                        selection.for_each_row(|row| {
                            let cell = StataNum::from_f64(rng.uniform()).$conv();
                            if !cell.is_missing() {
                                non_missing += 1;
                            }
                            vec[row] = cell;
                        });
                    }
                    BoundNumExpr::RunningSum { inner, .. } if !has_rng && sum_slots == 1 => {
                        let inner_prep = inner.prepare_cols(&ctx);
                        let mut sum = crate::runtime::expr::RunningSumState::default();
                        let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                        for_each_selection_chunk(selection, usize::MAX, |chunk| {
                            let buf = &mut buf[..chunk.len()];
                            match chunk.places() {
                                FlatChunk::Contig(start) => {
                                    inner.eval_block_packed_prepared(&inner_prep, &ctx, start, buf);
                                    ctx.running_sums(start, &mut sum, buf);
                                }
                                FlatChunk::Rows(rows) => {
                                    inner.eval_rows_packed_prepared(&inner_prep, &ctx, rows, buf);
                                    for (&row, total) in rows.iter().zip(&mut *buf) {
                                        ctx.running_sums(row, &mut sum, std::slice::from_mut(total));
                                    }
                                }
                            }
                            chunk.zip_cells(&mut vec, 0, buf, |slot, total, _| {
                                *slot = StataNum::from_f64(total).$conv();
                                non_missing += usize::from(!slot.is_missing());
                            });
                        });
                    }
                    _ if sum_slots > 0 && !has_rng => {
                        let mut sum_states =
                            vec![crate::runtime::expr::RunningSumState::default(); sum_slots];
                        let sum_prep = bound.prepare_cols(&ctx);
                        let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                        for_each_selection_chunk(selection, usize::MAX, |chunk| {
                            let sums = Some(sum_states.as_mut_slice());
                            let values =
                                bound.eval_row_block(&sum_prep, &ctx, sums, &chunk, &mut buf);
                            chunk.zip_cells(&mut vec, 0, values, |slot, value, _| {
                                *slot = from_raw(value);
                                non_missing += usize::from(!slot.is_missing());
                            });
                        });
                    }
                    _ if sum_slots > 0 => {
                        let mut sum_states =
                            vec![crate::runtime::expr::RunningSumState::default(); sum_slots];
                        selection.for_each_row(|row| {
                            let cell = bound
                                .eval_with_state(
                                    &ctx,
                                    if has_rng { Some(rng) } else { None },
                                    Some(&mut sum_states),
                                    row,
                                )
                                .$conv();
                            if !cell.is_missing() {
                                non_missing += 1;
                            }
                            vec[row] = cell;
                        });
                    }
                    _ if has_rng => {
                        let drawn = DrawnExpr::new(bound);
                        let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                        for_each_selection_chunk(selection, usize::MAX, |chunk| {
                            let values = &mut buf[..chunk.len()];
                            drawn.fill(&ctx, rng, chunk.places(), values);
                            chunk.zip_cells(&mut vec, 0, values, |slot, value, _| {
                                *slot = from_raw(value);
                                non_missing += usize::from(!slot.is_missing());
                            });
                        });
                    }
                    _ => {
                        let prep = prep.as_ref().expect("pure expr prepares cols");
                        let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                        for_each_selection_chunk(selection, bound.whole_from(), |chunk| {
                            let values = bound.eval_row_block(prep, &ctx, None, &chunk, &mut buf);
                            chunk.zip_cells(&mut vec, 0, values, |slot, value, on| {
                                let cell = from_raw(value);
                                non_missing += usize::from(on & !cell.is_missing());
                                *slot = if on { cell } else { *slot };
                            });
                        });
                    }
                }
                let missing_count = n_obs - non_missing;
                (
                    ColumnData::$variant(PackedCol::from_vec_with_hint(
                        vec,
                        Some(missing_count > 0),
                    )),
                    missing_count,
                )
            }};
        }
        match target_type {
            StataStorageType::Byte => fill_typed!(
                Byte,
                crate::dataset::PackedByte,
                to_packed_byte,
                |r: f64| crate::dataset::PackedDouble::from_raw(r).to_packed_byte()),
            StataStorageType::Int => {
                fill_typed!(Int, crate::dataset::PackedInt, to_packed_int, |r: f64| crate::dataset::PackedDouble::from_raw(r).to_packed_int())
            }
            StataStorageType::Long => fill_typed!(
                Long,
                crate::dataset::PackedLong,
                to_packed_long,
                |r: f64| crate::dataset::PackedDouble::from_raw(r).to_packed_long()),
            StataStorageType::Float => fill_typed!(
                Float,
                crate::dataset::PackedFloat,
                to_packed_float,
                |r: f64| crate::dataset::PackedDouble::from_raw(r).to_packed_float()),
            StataStorageType::Double => fill_typed!(
                Double,
                crate::dataset::PackedDouble,
                to_packed_double,
                crate::dataset::PackedDouble::from_raw
            ),
            _ => unreachable!("numeric target type checked by caller"),
        }
    })
}

#[derive(Debug, Clone, Copy)]
enum GenTypeSpec {
    Exact(StataStorageType),
    AutoStr,
}

/// Conservative check whether `expr` might read column `target_idx` (including via abbreviations).
fn expr_may_reference_col(expr: &Expr, ds: &StataDataset, target_idx: usize) -> bool {
    let target_name = &ds.variables()[target_idx].name;
    let matches_ident = |ident: &str| {
        if ident == target_name {
            return true;
        }
        if ds.variable_index(ident).is_some() {
            return false;
        }
        !ident.is_empty() && target_name.starts_with(ident)
    };
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) => false,
        Expr::Ident(ident) => matches_ident(ident),
        Expr::TsVar { var, .. } => matches_ident(var),
        Expr::Subscript { name, index } => {
            matches_ident(name) || expr_may_reference_col(index, ds, target_idx)
        }
        Expr::Call { args, .. } => args
            .iter()
            .any(|arg| expr_may_reference_col(arg, ds, target_idx)),
        Expr::Unary { expr, .. } => expr_may_reference_col(expr, ds, target_idx),
        Expr::Binary { left, right, .. } => {
            expr_may_reference_col(left, ds, target_idx)
                || expr_may_reference_col(right, ds, target_idx)
        }
    }
}

/// Apply one coerced numeric value into `col[row]`, auto-promoting `Byte`/`Int`/`Long` in exact
/// Stata sequential order, and updating `(changes, to_missing)`.
#[inline]
pub(super) fn replace_numeric_cell_in_place(
    col: &mut ColumnData,
    row: usize,
    val: StataNum,
    changes: &mut usize,
    to_missing: &mut usize,
) {
    if let StataNum::Finite(x) = val {
        let promoted = match col {
            ColumnData::Byte(v) => {
                required_numeric_type_for_int_promotion(StataStorageType::Byte, x).map(|needed| {
                    cast_numeric_column(v.iter().copied().map(StataNum::from), needed)
                })
            }
            ColumnData::Int(v) => required_numeric_type_for_int_promotion(StataStorageType::Int, x)
                .map(|needed| cast_numeric_column(v.iter().copied().map(StataNum::from), needed)),
            ColumnData::Long(v) => {
                required_numeric_type_for_int_promotion(StataStorageType::Long, x).map(|needed| {
                    cast_numeric_column(v.iter().copied().map(StataNum::from), needed)
                })
            }
            _ => None,
        };
        if let Some(new_col) = promoted {
            *col = new_col;
        }
    }
    let (old_num, new_num) = match col {
        ColumnData::Byte(v) => {
            let old = v[row].to_stata_num();
            let cell = val.to_packed_byte();
            v.set(row, cell);
            (old, cell.to_stata_num())
        }
        ColumnData::Int(v) => {
            let old = v[row].to_stata_num();
            let cell = val.to_packed_int();
            v.set(row, cell);
            (old, cell.to_stata_num())
        }
        ColumnData::Long(v) => {
            let old = v[row].to_stata_num();
            let cell = val.to_packed_long();
            v.set(row, cell);
            (old, cell.to_stata_num())
        }
        ColumnData::Float(v) => {
            let old = v[row].to_stata_num();
            let cell = val.to_packed_float();
            v.set(row, cell);
            (old, cell.to_stata_num())
        }
        ColumnData::Double(v) => {
            let old = v[row].to_stata_num();
            let cell = val.to_packed_double();
            v.set(row, cell);
            (old, cell.to_stata_num())
        }
        ColumnData::Str(_) | ColumnData::StrL(_) => {
            unreachable!("numeric target column checked by caller")
        }
    };
    if new_num != old_num {
        *changes += 1;
        if new_num.is_missing() {
            *to_missing += 1;
        }
    }
}

/// Reject what cannot stand before the `=` of `replace`: nothing or `with` (r(100)), a storage type,
/// a subscript, or `using` (r(101)), and words that are no names (r(198)).
fn check_replace_target(target: &str) -> Result<(), SessionError> {
    let target = join_range_spacing(target);
    let mut words = target.split_whitespace().peekable();
    if matches!(words.peek(), None | Some(&"using")) || words.clone().any(|w| w == "with") {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    for word in words {
        let reserved = crate::commands::is_reserved_stata_name(word) && !word.starts_with('_');
        if reserved || word == "_skip" || word.contains(['[', '.']) {
            return Err(SessionError::runtime(101, format!("{word} not allowed")));
        }
        let allowed = |c: char| c.is_alphanumeric() || "_*?~-()".contains(c);
        let digit_first = word.starts_with(|c: char| c.is_ascii_digit());
        if digit_first || word.starts_with('-') || word.ends_with('-') || !word.chars().all(allowed)
        {
            return Err(SessionError::syntax(format!("{word} invalid name")));
        }
    }
    Ok(())
}

/// Execute `replace oldvar = exp [if] [in] [, nopromote]`.
pub fn exec_replace(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut nopromote = false;
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if opt.arg.is_none() && lower.len() >= 3 && "nopromote".starts_with(&lower) {
            if nopromote {
                return Err(SessionError::syntax(
                    "option nopromote specified more than once",
                ));
            }
            nopromote = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on replace",
                opt.name
            )));
        }
    }

    let (lhs_raw, rhs_raw) = match split_top_level_assign(main) {
        Some((lhs, rhs)) => (lhs, Some(rhs)),
        None => (main, None),
    };
    // Black-box Stata 19.5: `replace oldvar [in range] [if exp] = exp [if] [in]` allows
    // `in` / `if` qualifiers before `=` (e.g. `replace x in 2 = 99`).
    let (lhs_var, lhs_if, lhs_in) = extract_if_in(lhs_raw)?;
    // Black-box Stata 19.5: a varlist that must name one variable (`replace xy* = 1` is fine when
    // one name matches); `replace double x = 1` and `replace x[1] = 1` are r(101).
    let var_name = lhs_var.trim();
    check_replace_target(var_name)?;
    let rhs_raw = rhs_raw.ok_or_else(|| SessionError::runtime(100, "=exp required"))?;
    let resolved = crate::commands::resolve_varlist_repeats(session.dataset(), var_name)?;
    if resolved.len() != 1 {
        let (rc, message) = match resolved.len() {
            0 => (111, format!("variable {var_name} not found")),
            _ => (103, "too many variables specified".to_string()),
        };
        return Err(SessionError::runtime(rc, message));
    }
    let target_idx = session
        .dataset()
        .variable_index(&resolved[0])
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;

    let (exp_raw, rhs_if, rhs_in) = extract_if_in_after_exp(rhs_raw)?;
    if lhs_if.is_some() && rhs_if.is_some() {
        return Err(SessionError::syntax("duplicate if qualifier on replace"));
    }
    if lhs_in.is_some() && rhs_in.is_some() {
        return Err(SessionError::syntax("duplicate in qualifier on replace"));
    }
    let if_expr = lhs_if.or(rhs_if);
    let in_range = lhs_in.or(rhs_in);
    if exp_raw.is_empty() {
        return Err(SessionError::syntax("replace requires an expression"));
    }

    let ast = parse_expr(&exp_raw)?;
    let if_ast = match if_expr.as_deref() {
        Some(cond) => Some(parse_expr(cond)?),
        None => None,
    };
    let rows = (if_ast.as_ref(), in_range.as_ref());
    replace_values(session, target_idx, &ast, rows, nopromote)
}

/// Give the variable at `target_idx` the values of `ast` in the rows that the condition and the range
/// `rows` select.
pub(crate) fn replace_values(
    session: &mut StataSession,
    target_idx: usize,
    ast: &Expr,
    rows: (Option<&Expr>, Option<&crate::commands::InRange>),
    nopromote: bool,
) -> Result<(), SessionError> {
    let (if_ast, in_range) = rows;
    let target_is_string = session.dataset().variables()[target_idx]
        .storage_type()
        .is_string();

    // A time-series term reads the panel and time variables too. Changing one of them undoes the
    // sort order it needs: that error comes from the second changed row, in the fallback below.
    let target_orders_ts_terms = {
        let ds = session.dataset();
        let target = Some(ds.variables()[target_idx].name.as_str());
        (ds.ts_var() == target || ds.ts_panel() == target)
            && (expr_has_ts_term(ast) || if_ast.is_some_and(expr_has_ts_term))
    };

    // Only an integer type changes for a number that does not fit.
    let integer_stays = nopromote
        && matches!(
            session.dataset().variables()[target_idx].storage_type(),
            StataStorageType::Byte | StataStorageType::Int | StataStorageType::Long
        );

    if !target_orders_ts_terms && (uses_matches(ast) || if_ast.is_some_and(uses_matches)) {
        let target = (target_idx, target_is_string);
        if replace_matches(session, target, ast, if_ast, in_range, !nopromote)? {
            return Ok(());
        }
    }

    // Fast path (`OPT-10`): bulk in-place numeric `replace` via `BoundNumExpr` +
    // `RowSelection` (including O(1) lazy equality index on `if key == const`, zero-alloc
    // `replace u = uniform()`, sequential running `sum()`, and self-subscripting sequential
    // `replace x = x[_n-1]` while keeping parallel replace strictly guarded by `has_subscript_on`).
    if !target_is_string
        && !target_orders_ts_terms
        && let Some((bound_rhs, rhs_sum_slots)) =
            BoundNumExpr::compile_with_running_sum(ast, session, None, true)
        && (!integer_stays
            || (!bound_rhs.has_rng()
                && rhs_sum_slots == 0
                && !bound_rhs.has_subscript_on(target_idx)))
    {
        let rhs_has_rng = bound_rhs.has_rng();
        let compiled_if = match if_ast {
            None => Some(None),
            Some(cond) => BoundNumExpr::compile(cond, session, None, true).map(Some),
        };
        let if_reads_changed_rows = compiled_if.as_ref().is_some_and(|cond| {
            (cond.as_ref()).is_some_and(|cond| cond.has_subscript_on(target_idx))
        });
        if let Some(opt_bound_if) = compiled_if
            && !(integer_stays && if_reads_changed_rows)
        {
            let if_refs_target = opt_bound_if
                .as_ref()
                .is_some_and(|b| b.references_col(target_idx));
            let if_draws = opt_bound_if.as_ref().is_some_and(BoundNumExpr::has_rng);
            // Several threads find the rows first. That is possible because the condition reads
            // the old value of its own row.
            #[cfg(not(target_arch = "wasm32"))]
            let one_pass = session.processors() <= 1
                || !crate::parallel::is_worth_threads(
                    session.dataset().n_obs(),
                    crate::parallel::PARALLEL_EXPR_THRESHOLD,
                );
            #[cfg(target_arch = "wasm32")]
            let one_pass = true;
            // A pass of its own for the condition would cost more than all the rest.
            let one_pass = one_pass
                || (bound_rhs.references_col(target_idx)
                    && bound_rhs.is_light()
                    && opt_bound_if.as_ref().is_some_and(BoundNumExpr::is_light)
                    && matches!(
                        session.dataset().variables()[target_idx].storage_type(),
                        StataStorageType::Float | StataStorageType::Double
                    ));
            // When both draw random numbers, they take turns in every row.
            let row_by_row = if_reads_changed_rows
                || (if_refs_target && one_pass && !integer_stays)
                || (if_draws && rhs_has_rng);
            if !row_by_row {
                let selection = eval_row_selection_from_ast(session, if_ast, in_range)?;
                exec_replace_bound_selection_with_sums(
                    session,
                    target_idx,
                    &bound_rhs,
                    rhs_sum_slots,
                    &selection,
                    !integer_stays,
                );
                return Ok(());
            }
            // `if` references target column on current row only (no subscript): fuse `if`
            // and RHS over `in_selection` in one pass with zero clones.
            let bound_if = opt_bound_if.expect("there is a condition");
            let if_has_rng = if_draws;
            let in_selection = eval_row_selection(session, None, in_range)?;
            let (changes, to_missing) = if in_selection.is_empty() {
                (0, 0)
            } else {
                let n_obs = session.dataset().n_obs();
                session.with_dataset_and_rng_mut(|ds, rng, by_ctx| {
                    let before = ds.variables()[target_idx].cells_state();
                    let (changes, to_missing, any_selected) = ds.with_column_mut_and_refs(
                        target_idx,
                        |left, target_col, right, active_sample| {
                            let beside = Beside {
                                left,
                                target_idx,
                                right,
                                n_obs,
                                by_ctx,
                                e_sample: active_sample.into(),
                            };
                            let replacement = Replacement {
                                beside,
                                expr: &bound_rhs,
                                promote: true,
                                threads: 1,
                            };
                            // Each row needs only its own old value.
                            if !if_has_rng
                                && !rhs_has_rng
                                && rhs_sum_slots == 0
                                && !if_reads_changed_rows
                                && !bound_rhs.has_subscript_on(target_idx)
                                && bound_rhs.packed_is_exact()
                            {
                                return replacement.run_where(target_col, &in_selection, &bound_if);
                            }

                            let mut changes = 0usize;
                            let mut to_missing = 0usize;
                            let mut any_selected = false;
                            // Same-row `replace x = rhs if cond(x)` (no cross-row subscripts on
                            // `target_idx`, no RNG): evaluate `if` and active `rhs` (including
                            // running `sum(...)`) in 64-row blocks before writing back with zero clones.
                            if !if_has_rng
                                && !rhs_has_rng
                                && !bound_if.has_subscript_on(target_idx)
                                && !bound_rhs.has_subscript_on(target_idx)
                            {
                                let mut rhs_sums = vec![
                                    crate::runtime::expr::RunningSumState::default();
                                    rhs_sum_slots
                                ];
                                let mut if_buf = [0.0f64; FLAT_BLOCK_LEN];
                                let mut rhs_buf = [0.0f64; FLAT_BLOCK_LEN];
                                let mut active_rows = [0usize; FLAT_BLOCK_LEN];
                                for_each_selection_chunk(&in_selection, usize::MAX, |chunk| {
                                    let n_act = {
                                        let ctx = BoundEvalCtx {
                                            cols: ColumnView::Split {
                                                left,
                                                target_idx,
                                                target: target_col,
                                                right,
                                            },
                                            n_obs,
                                            by_ctx,
                                            e_sample: active_sample.into(),
                                        };
                                        let if_prep = bound_if.prepare_cols(&ctx);
                                        let conditions = bound_if.eval_row_block(
                                            &if_prep,
                                            &ctx,
                                            None,
                                            &chunk,
                                            &mut if_buf,
                                        );
                                        let places = chunk.places();
                                        let mut n_act = 0usize;
                                        for (i, &value) in conditions.iter().enumerate() {
                                            active_rows[n_act] = places.row_at(i);
                                            n_act += usize::from(value != 0.0);
                                        }
                                        if n_act > 0 {
                                            let rhs_prep = bound_rhs.prepare_cols(&ctx);
                                            if rhs_sum_slots == 0 {
                                                bound_rhs.eval_rows_packed_prepared(
                                                    &rhs_prep,
                                                    &ctx,
                                                    &active_rows[..n_act],
                                                    &mut rhs_buf[..n_act],
                                                );
                                            } else {
                                                bound_rhs.eval_rows_packed_with_sums(
                                                    &rhs_prep,
                                                    &ctx,
                                                    Some(&mut rhs_sums),
                                                    &active_rows[..n_act],
                                                    &mut rhs_buf[..n_act],
                                                );
                                            }
                                        }
                                        n_act
                                    };
                                    if n_act == 0 {
                                        return;
                                    }
                                    any_selected = true;
                                    match target_col {
                                        ColumnData::Double(v) => {
                                            let slice = v.as_mut_slice();
                                            for (&row, &raw) in
                                                active_rows[..n_act].iter().zip(&rhs_buf[..n_act])
                                            {
                                                let packed =
                                                    crate::dataset::PackedDouble::from_raw(raw);
                                                let old = slice[row];
                                                slice[row] = packed;
                                                if packed != old {
                                                    changes += 1;
                                                    if packed.is_missing() {
                                                        to_missing += 1;
                                                    }
                                                }
                                            }
                                        }
                                        ColumnData::Float(v) => {
                                            let slice = v.as_mut_slice();
                                            for (&row, &raw) in
                                                active_rows[..n_act].iter().zip(&rhs_buf[..n_act])
                                            {
                                                let cell =
                                                    crate::dataset::PackedDouble::from_raw(raw)
                                                        .to_stata_num()
                                                        .to_packed_float();
                                                let old = slice[row];
                                                slice[row] = cell;
                                                if cell != old {
                                                    changes += 1;
                                                    if cell.is_missing() {
                                                        to_missing += 1;
                                                    }
                                                }
                                            }
                                        }
                                        _ => {
                                            for (&row, &raw) in
                                                active_rows[..n_act].iter().zip(&rhs_buf[..n_act])
                                            {
                                                let val =
                                                    crate::dataset::PackedDouble::from_raw(raw)
                                                        .to_stata_num();
                                                replace_numeric_cell_in_place(
                                                    target_col,
                                                    row,
                                                    val,
                                                    &mut changes,
                                                    &mut to_missing,
                                                );
                                            }
                                        }
                                    }
                                });
                                return (changes, to_missing, any_selected);
                            }
                            let mut rhs_sums = vec![
                                crate::runtime::expr::RunningSumState::default();
                                rhs_sum_slots
                            ];
                            in_selection.for_each_row(|row| {
                                let active = {
                                    let ctx = BoundEvalCtx {
                                        cols: ColumnView::Split {
                                            left,
                                            target_idx,
                                            target: target_col,
                                            right,
                                        },
                                        n_obs,
                                        by_ctx,
                                        e_sample: active_sample.into(),
                                    };
                                    if if_has_rng {
                                        bound_if.eval_with_rng(&ctx, rng, row).is_truthy()
                                    } else {
                                        bound_if.eval_pure_packed(&ctx, row).raw() != 0.0
                                    }
                                };
                                if !active {
                                    return;
                                }
                                any_selected = true;
                                if rhs_sum_slots == 0 && !rhs_has_rng {
                                    let packed = {
                                        let ctx = BoundEvalCtx {
                                            cols: ColumnView::Split {
                                                left,
                                                target_idx,
                                                target: target_col,
                                                right,
                                            },
                                            n_obs,
                                            by_ctx,
                                            e_sample: active_sample.into(),
                                        };
                                        bound_rhs.eval_pure_packed(&ctx, row)
                                    };
                                    match target_col {
                                        ColumnData::Double(v) => {
                                            let old = v[row];
                                            v.set(row, packed);
                                            if packed != old {
                                                changes += 1;
                                                if packed.is_missing() {
                                                    to_missing += 1;
                                                }
                                            }
                                            return;
                                        }
                                        ColumnData::Float(v) => {
                                            let old = v[row];
                                            let cell = packed.to_stata_num().to_packed_float();
                                            v.set(row, cell);
                                            if cell != old {
                                                changes += 1;
                                                if cell.is_missing() {
                                                    to_missing += 1;
                                                }
                                            }
                                            return;
                                        }
                                        _ => {
                                            replace_numeric_cell_in_place(
                                                target_col,
                                                row,
                                                packed.to_stata_num(),
                                                &mut changes,
                                                &mut to_missing,
                                            );
                                            return;
                                        }
                                    }
                                }
                                let val = {
                                    let ctx = BoundEvalCtx {
                                        cols: ColumnView::Split {
                                            left,
                                            target_idx,
                                            target: target_col,
                                            right,
                                        },
                                        n_obs,
                                        by_ctx,
                                        e_sample: active_sample.into(),
                                    };
                                    if rhs_sum_slots > 0 {
                                        bound_rhs.eval_with_state(
                                            &ctx,
                                            if rhs_has_rng { Some(rng) } else { None },
                                            Some(&mut rhs_sums),
                                            row,
                                        )
                                    } else {
                                        bound_rhs.eval_with_rng(&ctx, rng, row)
                                    }
                                };
                                replace_numeric_cell_in_place(
                                    target_col,
                                    row,
                                    val,
                                    &mut changes,
                                    &mut to_missing,
                                );
                            });
                            (changes, to_missing, any_selected)
                        },
                    );
                    if any_selected {
                        ds.finish_replace(target_idx, false, changes);
                    } else {
                        ds.cells_left_alone(target_idx, before);
                    }
                    (changes, to_missing)
                })
            };
            emit_replace_summary(session, changes, to_missing);
            return Ok(());
        }
    }

    // Fallback sequential path (strings, subscripted self-references, unsupported functions,
    // or interleaved RNG): still uses `RowSelection` (including O(1) equality index) when `if`
    // cannot observe the target variable and is side-effect-free (no RNG calls), and binds
    // `target_idx` once instead of name lookups.
    let no_rows = session.dataset().n_obs() == 0;
    let if_can_precompute = if_ast.is_none_or(|cond| {
        no_rows
            || !expr_may_reference_col(cond, session.dataset(), target_idx)
                && !expr_may_have_side_effects(cond)
    });
    let selection = if if_can_precompute {
        eval_row_selection_from_ast(session, if_ast, in_range)?
    } else {
        eval_row_selection(session, None, in_range)?
    };

    if selection.is_empty() {
        return replace_nothing(session, ast, target_is_string);
    }

    // Strings computed as a whole column.
    let row_cond = if_ast.filter(|_| !if_can_precompute);
    if let Some(new) = replace_text(session, target_idx, ast, &selection, row_cond, !nopromote) {
        let (changes, to_missing) = new.store(session.dataset_mut(), target_idx)?;
        emit_replace_summary(session, changes, to_missing);
        return Ok(());
    }

    let existing = &session.dataset().variables()[target_idx];
    let mut undo = ReplaceUndo::new(existing.data(), &selection);
    let original_format = existing.display_format.clone();
    let resolved_name = &existing.name.clone();
    let original_sort = session.dataset().sort_keys().to_vec();
    let original_dirty = session.dataset().is_dirty();

    // Evaluate sequentially row-by-row, rolling back atomically with `undo` on error.
    let mut changes = 0usize;
    let mut to_missing = 0usize;
    let mut any_matched = false;

    let result: Result<(), SessionError> = selection.try_for_each_row(|row| {
        if !if_can_precompute && let Some(cond_ast) = if_ast {
            let cond_val = eval_expr(cond_ast, session, Some(row))?;
            if !cond_val.as_num()?.is_truthy() {
                return Ok(());
            }
        }
        any_matched = true;
        let val = eval_expr(ast, session, Some(row))?;
        if val.is_string() != target_is_string {
            return Err(SessionError::type_mismatch("type mismatch"));
        }

        let cur_col = session.dataset().variables()[target_idx].data();
        let old_val = cur_col.get(row).expect("valid row");

        if !nopromote && let Some(promoted) = promote_column_for_value(cur_col, &val) {
            undo.keep_column(cur_col)?;
            session
                .dataset_mut()
                .replace_variable_data(resolved_name, promoted)?;
        }

        session
            .dataset_mut()
            .set_cell_by_index(target_idx, row, val)?;
        let new_val = session.dataset().variables()[target_idx]
            .data()
            .get(row)
            .expect("valid row");
        if new_val != old_val {
            changes += 1;
            if new_val.is_missing() {
                to_missing += 1;
            }
        }
        if let ReplaceUndo::Cells(cells) = &mut undo {
            cells.push((row, old_val));
        }
        Ok(())
    });

    if let Err(err) = result {
        // Roll back any partial mutations atomically on error.
        match undo {
            ReplaceUndo::Column(data) => {
                let _ = session
                    .dataset_mut()
                    .replace_variable_data(resolved_name, data);
            }
            ReplaceUndo::Cells(cells) => {
                for (row, value) in cells {
                    let _ = session
                        .dataset_mut()
                        .set_cell_by_index(target_idx, row, value);
                }
            }
        }
        let _ = session
            .dataset_mut()
            .set_variable_format(resolved_name, original_format);
        session.dataset_mut().set_sort_keys(original_sort);
        if !original_dirty {
            session.dataset_mut().mark_clean();
        }
        return Err(err);
    }

    // When a deferred `if` predicate matched 0 rows, still validate/type-check the RHS expression
    // without mutating RNG or regex capture state (matching Stata 19.5 and cached `replace`).
    if !any_matched {
        let n_obs = session.dataset().n_obs();
        let probed =
            probe_expr_side_effect_free(session, ast, if n_obs > 0 { Some(0) } else { None })?;
        if probed.is_string() != target_is_string {
            return Err(SessionError::type_mismatch("type mismatch"));
        }
    }

    if changes == 0 {
        session.dataset_mut().set_sort_keys(original_sort);
        if !original_dirty {
            session.dataset_mut().mark_clean();
        }
    }
    if session.output_enabled() {
        if to_missing > 0 {
            session.write_output_line(&format!(
                "({changes} real change{} made, {to_missing} to missing)",
                if changes == 1 { "" } else { "s" }
            ));
        } else {
            session.write_output_line(&format!(
                "({changes} real change{} made)",
                if changes == 1 { "" } else { "s" }
            ));
        }
    }
    Ok(())
}

/// `replace` without a row. Black-box Stata 19.5: it still validates/type-checks the RHS expression
/// when `if`/`in` selects 0 rows (`replace y = r(levels) if id == 2` -> `_rc = 109`,
/// `replace y = nosuch if 0` -> `_rc = 111`), without advancing RNG or regex state.
fn replace_nothing(
    session: &mut StataSession,
    ast: &Expr,
    target_is_string: bool,
) -> Result<(), SessionError> {
    let first_row = (session.dataset().n_obs() > 0).then_some(0);
    let probed = probe_expr_side_effect_free(session, ast, first_row)?;
    if probed.is_string() != target_is_string {
        return Err(SessionError::type_mismatch("type mismatch"));
    }
    if session.output_enabled() {
        session.write_output_line("(0 real changes made)");
    }
    Ok(())
}

/// `replace` with regular expressions in `ast` or in the condition, which are searched for in all
/// rows before the first one changes. False if the row evaluator has to do it: nothing has changed
/// then, and it notes anew what the rows have matched.
fn replace_matches(
    session: &mut StataSession,
    (target, target_is_string): (usize, bool),
    ast: &Expr,
    cond: Option<&Expr>,
    in_range: Option<&InRange>,
    promote: bool,
) -> Result<bool, SessionError> {
    let selection = match cond {
        None => eval_row_selection(session, None, in_range)?,
        // In each row, first the condition and then the value would search.
        Some(cond) if searches(cond) && searches(ast) => return Ok(false),
        Some(cond) if uses_matches(cond) => {
            match crate::commands::matching_rows(session, cond, in_range, target)? {
                Some(rows) => rows,
                None => return Ok(false),
            }
        }
        // A condition that draws, or that reads a row of the target which may have changed.
        Some(cond) if BoundNumExpr::compile(cond, session, Some(target), false).is_none() => {
            return Ok(false);
        }
        Some(cond) => eval_row_selection_from_ast(session, Some(cond), in_range)?,
    };
    if selection.is_empty() {
        replace_nothing(session, ast, target_is_string)?;
        return Ok(true);
    }
    let regexes = Regexes::new(ast, &selection, Some(target));
    if target_is_string {
        let new = regexes.bind(session, || {
            replace_text(session, target, ast, &selection, None, promote)
        });
        let Some(new) = new else {
            return Ok(false);
        };
        let (changes, to_missing) = new.store(session.dataset_mut(), target)?;
        emit_replace_summary(session, changes, to_missing);
        return Ok(true);
    }
    let value = regexes.bind(session, || {
        BoundNumExpr::compile_with_running_sum(ast, session, None, true).filter(|_| promote)
    });
    let Some((value, sums)) = value else {
        return Ok(false);
    };
    exec_replace_bound_selection_with_sums(session, target, &value, sums, &selection, true);
    Ok(true)
}

/// The expression of `replace var = exp in row`, where `rest` is ` = exp` and has nothing else.
pub(crate) fn simple_replacement(rest: &str) -> Option<Expr> {
    let line = format!("x{rest} in 5");
    let (main, _) = split_options(&line);
    let (target, values) = split_top_level_assign(main)?;
    if main.len() < line.len() || target.trim() != "x" {
        return None;
    }
    match extract_if_in_after_exp(values).ok()? {
        (exp, None, Some(rows)) if rows == in_row(5) => parse_expr(&exp).ok(),
        _ => None,
    }
}

/// `in row`
pub(crate) const fn in_row(row: isize) -> crate::commands::InRange {
    let bound = crate::commands::InBound::Index(row);
    crate::commands::InRange {
        start: bound,
        end: bound,
    }
}

/// What `replace` puts back after an error. A copy of the whole column for every changed row would
/// make a loop over the rows of a long text variable quadratic, so that a few rows keep only their
/// old values.
enum ReplaceUndo {
    Column(ColumnData),
    /// Each row at most once.
    Cells(Vec<(usize, StataValue)>),
}

impl ReplaceUndo {
    fn new(column: &ColumnData, selection: &RowSelection) -> Self {
        let long_texts = matches!(column, ColumnData::StrL(_));
        if long_texts || selection.count().saturating_mul(8) < column.len() {
            Self::Cells(Vec::new())
        } else {
            Self::Column(column.clone())
        }
    }

    /// Before the column changes its type: `current` has the rows changed so far.
    fn keep_column(&mut self, current: &ColumnData) -> Result<(), SessionError> {
        if let Self::Cells(cells) = self {
            let mut original = current.clone();
            for (row, value) in cells.drain(..) {
                original.set_value(row, value)?;
            }
            *self = Self::Column(original);
        }
        Ok(())
    }
}

/// Auto-promote integer or fixed-string columns on `replace` matching Stata's promotion ladder:
/// - `byte -> int -> long -> double` (for out-of-range integers) or `-> float` (for fractions).
/// - `float` stays `float` (rounds to `f32`, never auto-promotes to `double`).
/// - `str#` widens up to `str2045` or promotes to `strL`.
fn promote_column_for_value(col: &ColumnData, val: &StataValue) -> Option<ColumnData> {
    match (col, val) {
        (ColumnData::Byte(v), StataValue::Numeric(StataNum::Finite(x))) => {
            let needed = required_numeric_type_for_int_promotion(StataStorageType::Byte, *x)?;
            Some(cast_numeric_column(
                v.iter().copied().map(StataNum::from),
                needed,
            ))
        }
        (ColumnData::Int(v), StataValue::Numeric(StataNum::Finite(x))) => {
            let needed = required_numeric_type_for_int_promotion(StataStorageType::Int, *x)?;
            Some(cast_numeric_column(
                v.iter().copied().map(StataNum::from),
                needed,
            ))
        }
        (ColumnData::Long(v), StataValue::Numeric(StataNum::Finite(x))) => {
            let needed = required_numeric_type_for_int_promotion(StataStorageType::Long, *x)?;
            Some(cast_numeric_column(
                v.iter().copied().map(StataNum::from),
                needed,
            ))
        }
        (ColumnData::Str(str_col), val) => {
            let bytes = val.as_bytes_if_string()?;
            if bytes.contains(&0) || bytes.len() > usize::from(MAX_FIXED_STR_WIDTH) {
                return Some(promote_str_to_strl(str_col));
            }
            if bytes.len() > usize::from(str_col.width()) {
                return Some(ColumnData::Str(str_col.recast_width(bytes.len() as u16)));
            }
            None
        }
        _ => None,
    }
}

pub(crate) fn required_numeric_type_for_int_promotion(
    current: StataStorageType,
    x: f64,
) -> Option<StataStorageType> {
    let is_int = x.fract() == 0.0;
    match current {
        StataStorageType::Byte => {
            if is_int && x >= f64::from(MIN_STATA_BYTE) && x <= f64::from(MAX_STATA_BYTE) {
                None
            } else if is_int && x >= f64::from(MIN_STATA_INT) && x <= f64::from(MAX_STATA_INT) {
                Some(StataStorageType::Int)
            } else if is_int && x >= f64::from(MIN_STATA_LONG) && x <= f64::from(MAX_STATA_LONG) {
                Some(StataStorageType::Long)
            } else if !is_int
                && x.abs() <= f64::from(MAX_STATA_FLOAT)
                && (MIN_STATA_FLOAT..=MAX_STATA_FLOAT).contains(&(x as f32))
            {
                Some(StataStorageType::Float)
            } else {
                Some(StataStorageType::Double)
            }
        }
        StataStorageType::Int => {
            if is_int && x >= f64::from(MIN_STATA_INT) && x <= f64::from(MAX_STATA_INT) {
                None
            } else if is_int && x >= f64::from(MIN_STATA_LONG) && x <= f64::from(MAX_STATA_LONG) {
                Some(StataStorageType::Long)
            } else if !is_int
                && x.abs() <= f64::from(MAX_STATA_FLOAT)
                && (MIN_STATA_FLOAT..=MAX_STATA_FLOAT).contains(&(x as f32))
            {
                Some(StataStorageType::Float)
            } else {
                Some(StataStorageType::Double)
            }
        }
        StataStorageType::Long => {
            if is_int && x >= f64::from(MIN_STATA_LONG) && x <= f64::from(MAX_STATA_LONG) {
                None
            } else {
                // Promoting `long` on fractional/large values uses `double` so existing 32-bit ints
                // don't lose precision in `f32`.
                Some(StataStorageType::Double)
            }
        }
        _ => None,
    }
}

fn cast_numeric_column(
    iter: impl Iterator<Item = StataNum>,
    target: StataStorageType,
) -> ColumnData {
    match target {
        StataStorageType::Int => ColumnData::Int(iter.map(StataNum::to_packed_int).collect()),
        StataStorageType::Long => ColumnData::Long(iter.map(StataNum::to_packed_long).collect()),
        StataStorageType::Float => ColumnData::Float(iter.map(StataNum::to_packed_float).collect()),
        StataStorageType::Double => {
            ColumnData::Double(iter.map(StataNum::to_packed_double).collect())
        }
        _ => ColumnData::Double(iter.map(StataNum::to_packed_double).collect()),
    }
}

fn promote_str_to_strl(col: &FixedStrColumn) -> ColumnData {
    ColumnData::StrL(
        col.iter()
            .map(|bytes| match std::str::from_utf8(bytes) {
                Ok(s) => StrLValue::Text(s.to_string()),
                Err(_) => StrLValue::Binary(bytes.to_vec()),
            })
            .collect(),
    )
}

/// Execute `drop varlist` OR `drop if exp` / `drop in range`.
pub fn exec_drop(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::syntax("options not allowed on drop"));
    }
    let (prefix, if_expr, in_range) = extract_if_in(main)?;

    if if_expr.is_some() || in_range.is_some() {
        if !prefix.is_empty() {
            return Err(SessionError::syntax(
                "drop cannot combine a varlist with if/in",
            ));
        }
        let drop_mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
        let dropped = drop_mask.iter().filter(|&&b| b).count();
        let keep_mask: Vec<bool> = drop_mask.into_iter().map(|b| !b).collect();
        session.dataset_mut().retain_rows(&keep_mask)?;
        session.write_output_line(&format!(
            "({dropped} observation{} deleted)",
            if dropped == 1 { "" } else { "s" }
        ));
        return Ok(());
    }

    let vars = resolve_varlist(session.dataset(), &prefix, false)?;
    let has_variables = session.dataset().n_vars() > 0;
    if !has_variables && prefix.contains('*') {
        return Err(SessionError::runtime(111, "variable * not found"));
    }
    if vars.len() == session.dataset().n_vars() {
        session.keep_saved_columns();
        session.known_design.forget();
    }
    let data = session.dataset_mut();
    data.remove_variables(&vars)?;
    if !has_variables {
        data.reset_without_variables();
    }
    Ok(())
}

/// Execute `keep varlist` OR `keep if exp` / `keep in range`.
pub fn exec_keep(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::syntax("options not allowed on keep"));
    }
    let (prefix, if_expr, in_range) = extract_if_in(main)?;

    if if_expr.is_some() || in_range.is_some() {
        if !prefix.is_empty() {
            return Err(SessionError::syntax(
                "keep cannot combine a varlist with if/in",
            ));
        }
        let kept = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
        let n_obs = session.dataset().n_obs();
        let deleted = n_obs - kept.count();
        match kept.few_rows(n_obs) {
            Some(rows) if !rows.is_empty() => session.dataset_mut().retain_few_rows(&rows)?,
            _ => session.dataset_mut().retain_rows(&kept.into_mask(n_obs))?,
        }
        session.write_output_line(&format!(
            "({deleted} observation{} deleted)",
            if deleted == 1 { "" } else { "s" }
        ));
        return Ok(());
    }

    let keep_vars: HashSet<String> = resolve_varlist(session.dataset(), &prefix, false)?
        .into_iter()
        .collect();
    let to_remove: Vec<String> = session
        .dataset()
        .variables()
        .iter()
        .filter(|v| !keep_vars.contains(&v.name))
        .map(|v| v.name.clone())
        .collect();
    session.dataset_mut().remove_variables(&to_remove)?;
    Ok(())
}

/// Execute `rename` in all of its forms (black-box Stata 19.5 group rename):
/// `rename old new`, `rename (old ...) (new ...)`, wildcard patterns (old `* ? # (##)`, new
/// `* ? # (##) . =`), `, upper|lower|proper`, `addnumber[(#)]`, `renumber[(#)]`, `sort`,
/// `dryrun` and `r`. Every new name is computed and validated before anything is renamed, so
/// a failing rename leaves the dataset untouched, and the renames are simultaneous (swaps and
/// chains work).
pub fn exec_rename(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    // Black-box Stata 19.5: every `rename` moves the random numbers of `sort`, except for the
    // plain `rename old new` without a comma. How far depends on the lists; this is the start.
    let words: Vec<&str> = main.split_whitespace().collect();
    let is_name = super::is_valid_stata_name_syntax;
    let plain = !rest.contains(',')
        && matches!(words[..], [old, new]
            if old != new && is_name(old) && is_name(new));
    if !plain {
        session.skip_sort(13);
    }
    let opts = RenameOptions::parse(opts_raw)?;
    // Black-box Stata 19.5: `r` makes rename r-class, so `r()` is cleared even when the
    // rename then fails (or renames nothing).
    if opts.store_r {
        session.r_returns_mut().clear();
    }
    let groups = split_rename_groups(main, opts.case.is_some())?;
    let pairs = plan_rename(session, &groups, &opts, plain)?;
    let changed: Vec<&(String, String)> = pairs.iter().filter(|(o, n)| o != n).collect();
    if opts.dryrun {
        for (o, n) in &changed {
            session.write_output_line(&format!("  {o:<32} -> {n}"));
        }
    } else if !changed.is_empty() {
        apply_simultaneous_rename(session, &changed)?;
    }
    if opts.store_r && !opts.test && !changed.is_empty() {
        let olds: Vec<&str> = changed.iter().map(|(o, _)| o.as_str()).collect();
        let news: Vec<&str> = changed.iter().map(|(_, n)| n.as_str()).collect();
        let r = session.r_returns_mut();
        r.set_scalar("n", StataScalar::from_f64(changed.len() as f64));
        r.set_macro("oldnames", olds.join(" "));
        r.set_macro("newnames", news.join(" "));
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RenameCase {
    Upper,
    Lower,
    Proper,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RenameNumbering {
    /// `addnumber`: the new pattern's `#` is a sequence number that matches no old wildcard.
    Add,
    /// `renumber`: the new pattern's `#` takes the place of its old wildcard's value.
    Re,
}

#[derive(Default)]
struct RenameOptions {
    case: Option<RenameCase>,
    numbering: Option<(RenameNumbering, u64)>,
    sort: bool,
    dryrun: bool,
    test: bool,
    store_r: bool,
}

impl RenameOptions {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let mut opts = Self::default();
        for opt in parse_options(raw)? {
            let is = |word: &str, least: usize| {
                opt.raw_name.len() >= least && word.starts_with(&opt.raw_name)
            };
            let case = if is("upper", 1) {
                Some(RenameCase::Upper)
            } else if is("lower", 1) {
                Some(RenameCase::Lower)
            } else {
                is("proper", 1).then_some(RenameCase::Proper)
            };
            let mode = if is("addnumber", 6) {
                Some(RenameNumbering::Add)
            } else {
                is("renumber", 5).then_some(RenameNumbering::Re)
            };
            if case.is_some() {
                if opts.case.is_some_and(|other| Some(other) != case) {
                    return Err(SessionError::syntax(
                        "only one of upper, lower and proper may be specified",
                    ));
                }
                opts.case = case;
            } else if let Some(mode) = mode {
                if opts.numbering.is_some() {
                    return Err(SessionError::syntax(
                        "options addnumber and renumber may not be combined",
                    ));
                }
                // Black-box Stata 19.5: the start is a whole number from 0 to 999999, also
                // written `1e2` or `3.0`.
                let start = opt.arg.as_deref().map_or(Ok(1.0), str::parse::<f64>);
                let start = start
                    .ok()
                    .filter(|v| (0.0..1e6).contains(v) && v.fract() == 0.0)
                    .ok_or_else(|| {
                        SessionError::syntax(format!("{}() invalid -- invalid number", opt.name))
                    })?;
                opts.numbering = Some((mode, start as u64));
            } else if opts.numbering.is_some() && opt.arg.is_some() {
                return Err(SessionError::option_not_allowed(&opt.name));
            } else if is("sort", 1) {
                opts.sort = true;
            } else if is("dryrun", 1) || is("test", 4) {
                opts.dryrun = true;
                // Black-box Stata 19.5: `test r` clears `r()` and fills nothing in.
                opts.test |= is("test", 4);
            } else if is("r", 1) {
                opts.store_r = true;
            } else if opts.numbering.is_some() {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
            // Stata says nothing about any other word (`rename (a b) (c d), replace` runs).
        }
        if opts.case.is_some() && opts.numbering.is_some() {
            return Err(SessionError::syntax(
                "options upper, lower and proper may not be combined with addnumber or renumber",
            ));
        }
        Ok(opts)
    }
}

/// Split the rename specification into its top-level groups: a parenthesized list (nested
/// parentheses such as `(v(##))` stay inside it) or a single bare token.
fn split_rename_groups(main: &str, only_old: bool) -> Result<Vec<Vec<String>>, SessionError> {
    // Black-box Stata 19.5: `x1 - x3` is the range `x1-x3` in parentheses, and without them where
    // no new names follow.
    let chars: Vec<char> = if only_old {
        join_range_spacing(main).chars().collect()
    } else {
        main.chars().collect()
    };
    let mut groups = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        if chars[i] == '(' {
            let mut depth = 0usize;
            let mut j = i;
            loop {
                let Some(&c) = chars.get(j) else {
                    return Err(SessionError::syntax("unmatched parenthesis in rename"));
                };
                if c == '(' {
                    depth += 1;
                } else if c == ')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                j += 1;
            }
            let alone = groups.is_empty() && chars[j + 1..].iter().all(|c| c.is_whitespace());
            if only_old && !alone {
                return Err(SessionError::syntax("rename: too many names specified"));
            }
            let inner: String = chars[i + 1..j].iter().collect();
            let inner = join_range_spacing(&inner);
            groups.push(inner.split_whitespace().map(str::to_string).collect());
            i = j + 1;
        } else {
            let start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            groups.push(vec![chars[start..i].iter().collect()]);
        }
    }
    Ok(groups)
}

/// One element of an old-name pattern.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OldPiece {
    Lit(char),
    /// `*`: zero or more characters.
    Star,
    /// `?`: exactly one character.
    Quest,
    /// `#`: one or more digits.
    Hash,
    /// `(##)`: exactly that many digits.
    Digits(usize),
}

/// One element of a new-name pattern.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NewPiece {
    Lit(char),
    Star,
    Quest,
    Hash,
    /// `(##)`: the value zero-padded to that many digits.
    Digits(usize),
    /// `.`: skip the corresponding old wildcard.
    Skip,
    /// `=`: the whole old name.
    Whole,
}

impl OldPiece {
    fn is_number(self) -> bool {
        matches!(self, Self::Hash | Self::Digits(_))
    }
}

impl NewPiece {
    fn is_number(self) -> bool {
        matches!(self, Self::Hash | Self::Digits(_))
    }
}

/// Parse a run of `#` characters closed by `)` (the part after `(` in `(##)`).
fn parse_digit_group(chars: &[char], open: usize) -> Option<(usize, usize)> {
    let mut j = open + 1;
    while chars.get(j) == Some(&'#') {
        j += 1;
    }
    (j > open + 1 && chars.get(j) == Some(&')')).then_some((j - open - 1, j + 1))
}

fn parse_old_pattern(token: &str) -> Result<Vec<OldPiece>, SessionError> {
    let chars: Vec<char> = token.chars().collect();
    let mut pieces = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '*' => pieces.push(OldPiece::Star),
            '?' => pieces.push(OldPiece::Quest),
            '#' => pieces.push(OldPiece::Hash),
            '(' => {
                let (width, next) = parse_digit_group(&chars, i).ok_or_else(|| {
                    SessionError::syntax(format!("{token} invalid old variable-name pattern"))
                })?;
                pieces.push(OldPiece::Digits(width));
                i = next;
                continue;
            }
            c if c.is_alphabetic() || c.is_ascii_digit() || c == '_' => {
                pieces.push(OldPiece::Lit(c))
            }
            _ => {
                return Err(SessionError::syntax(format!(
                    "{token} invalid old variable-name pattern"
                )));
            }
        }
        i += 1;
    }
    let twice = [[OldPiece::Hash; 2], [OldPiece::Star; 2]];
    let is_plain = pieces.iter().all(|p| matches!(p, OldPiece::Lit(_)));
    if pieces.windows(2).any(|p| twice.iter().any(|t| p == t))
        || is_plain && !super::is_valid_stata_name_syntax(token)
    {
        return Err(SessionError::syntax(format!(
            "{token} invalid old variable-name pattern"
        )));
    }
    Ok(pieces)
}

/// The pieces of a new name; `*[2]` takes the value of the second wildcard.
fn parse_new_pattern(token: &str) -> Result<Vec<(NewPiece, Option<usize>)>, SessionError> {
    let invalid = || SessionError::syntax(format!("{token} invalid new variable-name pattern"));
    let chars: Vec<char> = token.chars().collect();
    let mut pieces = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let mut next = i + 1;
        let piece = match chars[i] {
            '*' => NewPiece::Star,
            '?' => NewPiece::Quest,
            '#' => NewPiece::Hash,
            '.' => NewPiece::Skip,
            '=' => NewPiece::Whole,
            '(' => {
                let (width, after) = parse_digit_group(&chars, i).ok_or_else(invalid)?;
                next = after;
                NewPiece::Digits(width)
            }
            c if c.is_alphabetic() || c.is_ascii_digit() || c == '_' => NewPiece::Lit(c),
            _ => return Err(invalid()),
        };
        let mut at = None;
        if chars.get(next) == Some(&'[') {
            let text: String = chars[next + 1..]
                .iter()
                .take_while(|c| **c != ']')
                .collect();
            let wildcard = !matches!(piece, NewPiece::Lit(_) | NewPiece::Whole | NewPiece::Skip);
            at = text.parse().ok().filter(|n| wildcard && *n > 0);
            next += text.chars().count() + 2;
            if at.is_none() || next > chars.len() {
                return Err(invalid());
            }
        }
        pieces.push((piece, at));
        i = next;
    }
    Ok(pieces)
}

/// Anchored match of a name against an old pattern. Wildcards are greedy with backtracking
/// (black-box Stata 19.5: `rename *_* *.` turns `q_r_s` into `q_r`), but a `*` leaves the digits
/// before a `#` to it. With `whole`, a `#` takes only whole numbers.
struct OldMatch<'a> {
    pieces: &'a [OldPiece],
    name: &'a [char],
    whole: bool,
    /// What each wildcard takes, in the order of the pattern.
    taken: Vec<std::ops::Range<usize>>,
    /// The places that failed, by piece and character. Whether the rest of the pattern fits the
    /// rest of the name depends on nothing else, so each pair is tried once. Without this,
    /// `*#*#*#z` needs exponential time on long names.
    failed: Vec<bool>,
}

impl<'a> OldMatch<'a> {
    /// What the wildcards of `pieces` take of `name`, if it fits.
    fn find(
        pieces: &'a [OldPiece],
        name: &'a [char],
        whole: bool,
    ) -> Option<Vec<std::ops::Range<usize>>> {
        let mut search = Self {
            pieces,
            name,
            whole,
            taken: Vec::new(),
            failed: vec![false; pieces.len() * (name.len() + 1)],
        };
        search.fits(0, 0).then_some(search.taken)
    }

    /// Whether the pieces from `piece` on fit the characters from `at` on.
    fn fits(&mut self, piece: usize, at: usize) -> bool {
        if piece == self.pieces.len() {
            return at == self.name.len();
        }
        let place = piece * (self.name.len() + 1) + at;
        if self.failed[place] {
            return false;
        }
        let fits = if let OldPiece::Lit(c) = self.pieces[piece] {
            self.name.get(at) == Some(&c) && self.fits(piece + 1, at + 1)
        } else {
            self.lengths(piece, at).into_iter().any(|length| {
                self.taken.push(at..at + length);
                let fits = self.fits(piece + 1, at + length);
                if !fits {
                    self.taken.pop();
                }
                fits
            })
        };
        self.failed[place] = !fits;
        fits
    }

    /// The numbers of characters that the wildcard `piece` may take from `at` on, best one first.
    fn lengths(&self, piece: usize, at: usize) -> Vec<usize> {
        let (first, rest) = (self.pieces[piece], &self.pieces[piece + 1..]);
        let name = self.name;
        let is_digit = |i: usize| name.get(i).is_some_and(char::is_ascii_digit);
        let in_number = |i: usize| i > 0 && is_digit(i - 1) && is_digit(i);
        let digits = (at..name.len()).take_while(|&i| is_digit(i)).count();
        let mut lengths: Vec<usize> = match first {
            OldPiece::Lit(_) => vec![1],
            OldPiece::Star => (0..=name.len() - at).rev().collect(),
            OldPiece::Quest => (1..=(name.len() - at).min(1)).collect(),
            OldPiece::Hash if self.whole && !rest.contains(&OldPiece::Star) => {
                let from = if in_number(at) {
                    digits + 1
                } else {
                    digits.max(1)
                };
                (from..=digits).collect()
            }
            OldPiece::Hash => (1..=digits).rev().collect(),
            OldPiece::Digits(width) => (width..=width.min(digits)).collect(),
        };
        if first == OldPiece::Star && rest.first() == Some(&OldPiece::Hash) {
            let cuts = at > 0 && rest.contains(&OldPiece::Star);
            lengths.sort_by_key(|length| {
                let i = at + length;
                let start = (0..=i).rev().take_while(|&i| is_digit(i)).last();
                let end = (i..name.len()).take_while(|&i| is_digit(i)).last();
                match (start, end) {
                    (Some(start), Some(end)) if cuts => i != (start + at).min(end),
                    _ => cuts || in_number(i),
                }
            });
        }
        lengths
    }
}

/// What the wildcards of an old pattern take of `name`.
///
/// Black-box Stata 19.5: a `#` takes a whole number if the pattern allows it (`*#` splits `x10`
/// into `x` and `10`). If not, a last `#` behind a `*` starts as far left as it can when it follows
/// the `*`, else an even number of digits into the number: `*_20#` splits `w_2001` into `w` and
/// `01`, and `*_200#` does not rename it. If another `*` follows, a `*` in front of `#` takes as many
/// digits as there are characters in front of it: `ab*#_*` splits `ab1234_c` into `12`, `34` and `c`.
fn old_captures(pattern: &[OldPiece], name: &[char]) -> Option<Vec<std::ops::Range<usize>>> {
    OldMatch::find(pattern, name, true).or_else(|| match pattern {
        [head @ .., OldPiece::Hash] if head.contains(&OldPiece::Star) => {
            let digits = name.iter().rev().take_while(|c| c.is_ascii_digit());
            let first = name.len() - digits.count();
            let step = if head.ends_with(&[OldPiece::Star]) {
                1
            } else {
                2
            };
            (first..name.len()).step_by(step).find_map(|at| {
                let mut taken = OldMatch::find(head, &name[..at], false)?;
                taken.push(at..name.len());
                Some(taken)
            })
        }
        _ => OldMatch::find(pattern, name, false),
    })
}

/// Whether Stata is known to split `name` like `old_captures`. No rule was found for some patterns
/// with `*` whose `#` takes a part of a number, such as `*3*#` and `x*#*#`.
///
/// Black-box Stata 19.5, where a pattern finds nothing though it fits the name:
///
/// - `(##)` behind the last `*` or `#`, unless the name ends in a number of at least as many digits:
///   `*(####)_usd`, and `*_(####)_#` on `inc_2010_12`.
/// - Nothing but `(##)` between the last `*` and a `#`: `*(####)#`, unlike `*_(####)#`.
/// - `#` with an odd number of digits behind it, if a `*` follows, or a `#` and no `*` stands in
///   front: `inc_#0_*` and `p#_s#0_q#`, unlike `inc_#10_*`, `*_#0_#` and `p#_s#0_usd`.
/// - `#` behind text with an odd number of digits, if a `*` stands in front and none follows:
///   `*_201#_usd`.
fn is_known_split(pattern: &[OldPiece], name: &[char], taken: &[std::ops::Range<usize>]) -> bool {
    use OldPiece::{Digits, Hash, Lit, Star};
    let is_digit = |i: usize| name.get(i).is_some_and(char::is_ascii_digit);
    let in_number = |i: usize| i > 0 && is_digit(i - 1) && is_digit(i);
    let numbers = (0..name.len()).filter(|&i| is_digit(i) && !in_number(i));
    let several = numbers.count() > 1;
    let last_number = name.iter().rev().take_while(|c| c.is_ascii_digit()).count();
    let pieces = pattern.iter().enumerate();
    let wildcards: Vec<_> = pieces
        .filter(|(_, piece)| !matches!(piece, Lit(_)))
        .zip(taken)
        .collect();
    let is_known =
        |(n, ((at, piece), place)): (usize, &((usize, &OldPiece), &std::ops::Range<usize>))| {
            let (before, after) = (&pattern[..*at], &pattern[at + 1..]);
            let (from, to) = (in_number(place.start), in_number(place.end));
            let stars_before = before.iter().filter(|p| **p == Star).count();
            let star_follows = after.contains(&Star);
            // A `*` or `#` follows that keeps Stata from looking at the end of the name.
            let is_inner = star_follows || stars_before == 0 && after.contains(&Hash);
            match piece {
                // `sales*#*` on `sales_2010_12`.
                Star if after.starts_with(&[Hash, Star]) && place.start > 0 && to => {
                    let digits_first = (0..place.start).any(is_digit);
                    !digits_first && (!several || place.start == 1 && !is_digit(1))
                }
                Digits(width) => {
                    let is_free = !before.iter().any(|p| matches!(p, Star | Hash));
                    let mut in_front = before.iter().rev().skip_while(|p| matches!(p, Digits(_)));
                    let is_lost = after.first() == Some(&Hash) && in_front.next() == Some(&Star);
                    is_free || is_inner || *width <= last_number && !is_lost
                }
                Hash if from || to => {
                    let digits_behind = (place.end..).take_while(|&i| is_digit(i)).count();
                    let end = place.end + digits_behind;
                    // Only text, `?` and `(##)` take the rest of the number.
                    let is_fixed = wildcards[n + 1..].iter().all(|((_, piece), place)| {
                        !matches!(piece, Star | Hash) || place.start >= end
                    });
                    let is_end_known = is_fixed && (!is_inner || digits_behind % 2 == 0);

                    let digits = (0..place.start).rev().take_while(|&i| is_digit(i)).count();
                    let fixed_before: usize = before
                        .iter()
                        .rev()
                        .map_while(|p| match p {
                            Lit(c) if c.is_ascii_digit() => Some(1),
                            Digits(width) => Some(*width),
                            _ => None,
                        })
                        .sum();
                    // The `*` in front takes the first digits of the number: `_*#_*` on `_02_`.
                    let is_after_text = matches!(before, [.., Lit(c), Star] if !c.is_ascii_digit())
                        && *wildcards[n - 1].1 == (place.start - digits..place.start);
                    let is_start_known = is_after_text
                        || stars_before == 0 && !star_follows
                        || if fixed_before > 0 {
                            (star_follows || digits % 2 == 0)
                                && (stars_before < 2 || fixed_before == digits)
                        } else {
                            stars_before < 2 && pattern.iter().filter(|p| **p == Hash).count() == 1
                        };
                    (!to || is_end_known) && (!from || is_start_known)
                }
                _ => true,
            }
        };
    wildcards.iter().enumerate().all(is_known)
}

/// The variables that an old pattern finds, each with what its wildcards take.
///
/// Black-box Stata 19.5: `rename` finds variables as if `#` were one or more characters of any
/// kind. Those that do not fit `#` keep their names without a message, as do names that start
/// with `_` when a `*` or `?` in front would take the `_` (unless the pattern has a `#`).
fn find_old_pattern(
    dataset: &crate::dataset::StataDataset,
    token: &str,
    pattern: &[OldPiece],
) -> Result<Vec<RenameSource>, SessionError> {
    let loose: Vec<OldPiece> = pattern
        .iter()
        .flat_map(|piece| match *piece {
            OldPiece::Hash => vec![OldPiece::Quest, OldPiece::Star],
            OldPiece::Digits(width) => vec![OldPiece::Quest; width],
            piece => vec![piece],
        })
        .collect();
    let numbers = pattern.iter().any(|piece| piece.is_number());
    let keeps_underscore = !numbers && !matches!(pattern[0], OldPiece::Lit(_));
    let mut found = false;
    let mut sources = Vec::new();
    for var in dataset.variables() {
        let name: Vec<char> = var.name.chars().collect();
        if OldMatch::find(&loose, &name, false).is_none() {
            continue;
        }
        found = true;
        if keeps_underscore && name[0] == '_' {
            continue;
        }
        if let Some(taken) = old_captures(pattern, &name) {
            if !is_known_split(pattern, &name, &taken) {
                return Err(SessionError::syntax(format!(
                    "rename: splitting the numbers of {} by {token} is not supported",
                    var.name
                )));
            }
            sources.push(RenameSource {
                name: var.name.clone(),
                captures: taken
                    .into_iter()
                    .map(|place| name[place].iter().collect())
                    .collect(),
                new: None,
            });
        }
    }
    if !found {
        return Err(SessionError::runtime(
            111,
            format!("variable {token} not found"),
        ));
    }
    Ok(sources)
}

/// `value` zero-padded to `width` digits (wider values are kept whole: `v10` stays `v10`
/// under `rename v# v(#)`).
fn pad_digits(value: &str, width: usize) -> String {
    let trimmed = value.trim_start_matches('0');
    let trimmed = if trimmed.is_empty() { "0" } else { trimmed };
    format!("{trimmed:0>width$}")
}

/// Black-box Stata 19.5: reading a name of a list sorts, for each kind of wildcard in it, the
/// wildcards up to the last one of that kind. `(##)` is of two kinds. Returns the sorted rows.
fn wildcard_sorts(token: &str) -> usize {
    let mut last = [0; 6];
    let mut place = 0;
    let mut chars = token.chars();
    while let Some(c) = chars.next() {
        let Some(kind) = "#*?=.(".find(c) else {
            continue;
        };
        place += 1;
        last[kind] = place;
        if c == '(' {
            last[0] = place;
            chars.by_ref().find(|c| *c == ')');
        }
    }
    last.iter().sum()
}

/// An old variable selected for renaming, with what its pattern captured.
#[derive(Clone)]
struct RenameSource {
    name: String,
    captures: Vec<String>,
    /// Its new name among `new_tokens`; none with `upper`, `lower` and `proper`.
    new: Option<usize>,
}

/// Black-box Stata 19.5: `rename` pairs units, not names. A name with one of the characters
/// `wild` is a unit of its own; plain names next to each other, ranges and `_all` are one unit.
fn rename_units(tokens: &[String], wild: &[char]) -> Vec<std::ops::Range<usize>> {
    let mut start = 0;
    let units = tokens.chunk_by(|a, b| !a.contains(wild) && !b.contains(wild));
    units
        .map(|unit| {
            start += unit.len();
            start - unit.len()..start
        })
        .collect()
}

/// Puts the variables of one unit in the order of `sort`: by their names, or by what the wildcard
/// `at` of the old pattern took, as a number if `numeric`. Black-box Stata 19.5: equal ones come as
/// Mata's `order()` leaves them.
fn sort_rename_unit(
    session: &StataSession,
    unit: &mut [RenameSource],
    at: Option<usize>,
    numeric: bool,
) -> Result<(), SessionError> {
    let number = |text: &str| text.parse::<f64>().unwrap_or(f64::INFINITY);
    let compare = |a: &RenameSource, b: &RenameSource| match at {
        Some(at) if numeric => number(&a.captures[at]).total_cmp(&number(&b.captures[at])),
        Some(at) => a.captures[at].cmp(&b.captures[at]),
        None => a.name.cmp(&b.name),
    };
    let mut order: Vec<usize> = (0..unit.len()).collect();
    order.sort_by(|&a, &b| compare(&unit[a], &unit[b]));
    let mut group = vec![0; order.len()];
    for i in 1..order.len() {
        let equal = compare(&unit[order[i - 1]], &unit[order[i]]).is_eq();
        group[i] = group[i - 1] + usize::from(!equal);
    }
    let order = rustata_mata::sort_order::place_groups(&order, &group, session.sort_stream())?;
    let sorted: Vec<RenameSource> = order.iter().map(|&i| unit[i].clone()).collect();
    unit.clone_from_slice(&sorted);
    Ok(())
}

/// Gives each piece of a new name the place of the old wildcard it takes its value from; none for
/// text, `=` and the number of `addnumber`.
fn place_wildcards(pattern: &mut [(NewPiece, Option<usize>)], added: bool) {
    let mut next = 0;
    for (piece, at) in pattern {
        let own = matches!(piece, NewPiece::Lit(_) | NewPiece::Whole);
        *at = if own || added && piece.is_number() {
            None
        } else if let Some(at) = at {
            Some(*at - 1)
        } else {
            next += 1;
            Some(next - 1)
        };
    }
}

/// Compute the `(old, new)` pairs of a rename without changing anything.
fn plan_rename(
    session: &StataSession,
    groups: &[Vec<String>],
    opts: &RenameOptions,
    plain: bool,
) -> Result<Vec<(String, String)>, SessionError> {
    // The random numbers of `sort`, see `exec_rename`.
    let count_sort = |rows: usize| {
        if !plain {
            session.skip_sort(rows);
        }
    };
    let all_old;
    let (old_tokens, new_tokens): (&[String], &[String]) = match (groups, opts.case) {
        (_, Some(_)) => {
            all_old = groups.concat();
            (&all_old, &[])
        }
        ([_], None) => {
            return Err(SessionError::syntax("rename: new variable names required"));
        }
        ([old, new], None) => (old.as_slice(), new.as_slice()),
        _ => return Err(SessionError::syntax("rename: too many names specified")),
    };
    if old_tokens.is_empty() || (opts.case.is_none() && new_tokens.is_empty()) {
        return Err(SessionError::syntax("rename: variable names required"));
    }
    // Ranges, `_all` and `a~b` have no pattern of their own.
    let is_range = |token: &str| token.contains(['~', '-']) || token == "_all";
    let old_patterns: Vec<Vec<OldPiece>> = old_tokens
        .iter()
        .map(|token| {
            if is_range(token) {
                Ok(Vec::new())
            } else {
                parse_old_pattern(token)
            }
        })
        .collect::<Result<_, _>>()?;
    let tokens = old_tokens.iter().chain(new_tokens);
    let wildcards: usize = tokens.map(|token| wildcard_sorts(token)).sum();
    count_sort(if opts.case.is_some() { 3 } else { 6 } + wildcards);
    let differ = || SessionError::syntax("rename: the old and new name lists differ in length");
    let old_units = rename_units(old_tokens, &['*', '?', '#', '~']);
    let new_units = rename_units(new_tokens, &['*', '?', '#', '=', '.']);
    if new_units.len() > old_units.len() {
        return Err(differ());
    }
    let mut new_patterns: Vec<Vec<(NewPiece, Option<usize>)>> = new_tokens
        .iter()
        .map(|t| parse_new_pattern(t))
        .collect::<Result<_, _>>()?;
    let added = matches!(opts.numbering, Some((RenameNumbering::Add, _)));
    if opts.numbering.is_some() {
        for (token, pattern) in new_tokens.iter().zip(&new_patterns) {
            let mut numbers = pattern.iter().filter(|(p, _)| p.is_number());
            // A number that is added belongs to no old wildcard: `a#[1]` is an error.
            let one = numbers.next().is_some_and(|(_, at)| !added || at.is_none());
            if !one || numbers.next().is_some() {
                return Err(SessionError::syntax(format!(
                    "{token}: addnumber and renumber need exactly one # in the new name"
                )));
            }
        }
    }

    for pattern in &mut new_patterns {
        place_wildcards(pattern, added);
    }

    // The last new unit also serves the old units that are left over. A single new name is for
    // every variable of its unit; several ones need one variable each.
    let new_unit = |i: usize| new_units.get(i).or(new_units.last()).cloned();
    let wildcards_of = |unit: &std::ops::Range<usize>| -> Vec<OldPiece> {
        let pieces = old_patterns[unit.start].iter().copied();
        pieces.filter(|p| !matches!(p, OldPiece::Lit(_))).collect()
    };
    for (i, unit) in old_units.iter().enumerate() {
        let old = wildcards_of(unit);
        for new in new_unit(i).unwrap_or_default() {
            let fits = |(piece, at): &(NewPiece, Option<usize>)| {
                at.is_none_or(|at| match (piece, old.get(at)) {
                    (_, None) => false,
                    (NewPiece::Quest, Some(old)) => *old == OldPiece::Quest,
                    (piece, Some(old)) => {
                        !piece.is_number() || opts.numbering.is_some() || old.is_number()
                    }
                })
            };
            if !new_patterns[new].iter().all(fits) {
                return Err(SessionError::syntax(format!(
                    "{}: new variable-name pattern does not match the old pattern",
                    new_tokens[new]
                )));
            }
        }
    }

    if plain && old_tokens[0] == "_all" {
        return Err(SessionError::runtime(111, "variable _all not found"));
    }
    // Black-box Stata 19.5: all units are looked up, then sorted, before the lengths count.
    let dataset = session.dataset();
    let mut units: Vec<Vec<RenameSource>> = Vec::with_capacity(old_units.len());
    for unit in &old_units {
        let mut sources = Vec::new();
        let is_pattern = !wildcards_of(unit).is_empty();
        for at in unit.clone() {
            let token = &old_tokens[at];
            if is_pattern {
                sources = find_old_pattern(dataset, token, &old_patterns[at])?;
                continue;
            }
            let names = if is_range(token) {
                resolve_varlist(dataset, token, false)?
            } else {
                vec![crate::runtime::ado_loader::resolve_var_abbrev(
                    session, token,
                )?]
            };
            sources.extend(names.into_iter().map(|name| RenameSource {
                name,
                captures: Vec::new(),
                new: None,
            }));
        }
        units.push(sources);
    }
    for (i, sources) in units.iter_mut().enumerate().filter(|_| opts.sort) {
        let Some(new) = new_unit(i) else {
            break;
        };
        // `renumber` sorts by the wildcard that the number replaces.
        let old = wildcards_of(&old_units[i]);
        let numbered = new_patterns[new.start].iter().find(|(p, _)| p.is_number());
        let replaced = numbered.filter(|_| opts.numbering.is_some());
        let at = replaced.and_then(|(_, at)| *at);
        let at = at.or((old.len() == 1 && old[0].is_number()).then_some(0));
        let numeric = at.is_some_and(|at| old[at].is_number());
        sort_rename_unit(session, sources, at, numeric)?;
        count_sort(sources.len());
    }
    for (i, sources) in units.iter_mut().enumerate() {
        let Some(new) = new_unit(i) else {
            break;
        };
        if new.len() > 1 && new.len() != sources.len() {
            return Err(differ());
        }
        for (k, source) in sources.iter_mut().enumerate() {
            source.new = Some(new.start + k.min(new.len() - 1));
        }
    }

    let mut pairs = Vec::new();
    for (index, source) in units.iter().flatten().enumerate() {
        let new_name = if let Some(case) = opts.case {
            let mut after_letter = false;
            source
                .name
                .chars()
                .map(|c| {
                    let out = match case {
                        RenameCase::Upper => c.to_ascii_uppercase(),
                        RenameCase::Lower => c.to_ascii_lowercase(),
                        RenameCase::Proper if after_letter => c.to_ascii_lowercase(),
                        RenameCase::Proper => c.to_ascii_uppercase(),
                    };
                    after_letter = c.is_ascii_alphabetic();
                    out
                })
                .collect()
        } else {
            let new = source.new.unwrap_or(0);
            let number = opts
                .numbering
                .map(|(_, start)| (start + index as u64).to_string());
            let mut out = String::new();
            for &(piece, at) in &new_patterns[new] {
                let number = number.as_deref().filter(|_| piece.is_number());
                let value = number.or(at.map(|at| source.captures[at].as_str()));
                match piece {
                    NewPiece::Lit(c) => out.push(c),
                    NewPiece::Whole => out.push_str(&source.name),
                    NewPiece::Skip => {}
                    NewPiece::Star | NewPiece::Quest | NewPiece::Hash => {
                        out.push_str(value.unwrap_or_default());
                    }
                    NewPiece::Digits(width) => {
                        out.push_str(&pad_digits(value.unwrap_or_default(), width));
                    }
                }
            }
            out
        };
        pairs.push((source.name.clone(), new_name));
    }

    // Black-box Stata 19.5: `rename al alpha` finds `alpha`, but its new name is taken by itself.
    if plain && pairs[0].0 == pairs[0].1 {
        return Err(SessionError::runtime(
            110,
            format!("variable {} already defined", pairs[0].1),
        ));
    }
    // A variable may come twice only next to itself and with the same new name.
    pairs.dedup();
    if let Some((_, new)) = pairs
        .iter()
        .find(|(old, new)| new != old && !is_valid_stata_varname(new))
    {
        return Err(SessionError::syntax(format!("{new} invalid name")));
    }
    let (olds, news): (Vec<&String>, Vec<&String>) = pairs.iter().map(|(o, n)| (o, n)).unzip();
    for names in [olds, news] {
        let count = |rows: usize| {
            if rows > 1 {
                count_sort(rows);
            }
        };
        count(pairs.len());
        let mut seen = HashSet::new();
        let twice: Vec<&String> = names.into_iter().filter(|n| !seen.insert(*n)).collect();
        if let Some(name) = twice.first() {
            count(twice.len());
            return Err(SessionError::syntax(format!(
                "{name} mentioned more than once"
            )));
        }
    }
    for (_, new) in &pairs {
        if dataset.variable(new).is_some() && !pairs.iter().any(|(o, _)| o == new) {
            return Err(SessionError::runtime(
                110,
                format!("variable {new} already defined"),
            ));
        }
    }
    count_sort(2 * pairs.iter().filter(|(old, new)| old != new).count());
    Ok(pairs)
}

/// Rename every `(old, new)` pair at once: through temporary names that collide with no
/// variable and no destination, so swaps and chains are simultaneous and cannot fail halfway.
fn apply_simultaneous_rename(
    session: &mut StataSession,
    pairs: &[&(String, String)],
) -> Result<(), SessionError> {
    if let [(old, new)] = pairs {
        return session.dataset_mut().rename_variable(old, new);
    }
    let mut temps: Vec<String> = Vec::with_capacity(pairs.len());
    let mut counter = 0usize;
    while temps.len() < pairs.len() {
        let candidate = format!("__rename_tmp_{counter}");
        counter += 1;
        if session.dataset().variable(&candidate).is_none()
            && !pairs.iter().any(|(_, n)| *n == candidate)
        {
            temps.push(candidate);
        }
    }
    session.dataset_mut().with_hidden_names(|data| {
        let mut moves = pairs.iter().zip(&temps);
        moves.try_for_each(|((old, _), temp)| data.rename_variable(old, temp))
    })?;
    for ((_, new), temp) in pairs.iter().map(|p| (&p.0, &p.1)).zip(&temps) {
        session.dataset_mut().rename_variable(temp, new)?;
    }
    Ok(())
}

/// Execute `sort varlist [in range] [, stable]`.
pub fn exec_sort(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;
    let stable = !opts.is_empty();
    for opt in opts {
        if !(opt.name == "stable" && opt.arg.is_none()) {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on sort",
                opt.name
            )));
        }
    }

    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    if if_expr.is_some() {
        return Err(SessionError::syntax("if not allowed on sort"));
    }
    let key_names = resolve_varlist(session.dataset(), &varlist_raw, false)?;
    let key_indices: Vec<usize> = key_names
        .iter()
        .map(|name| {
            session
                .dataset()
                .variable_index(name)
                .expect("resolved varlist variable exists")
        })
        .collect();

    let n_obs = session.dataset().n_obs();
    let (sort_start, sort_end_excl) = match in_range {
        Some(ref range) => {
            let resolved = range.resolve(n_obs)?;
            (*resolved.start(), *resolved.end() + 1)
        }
        None => (0, n_obs),
    };

    let threads = session.processors();
    if let Some(perm) = session.sort_order(&key_indices, sort_start, sort_end_excl, stable) {
        session
            .dataset_mut()
            .permute_rows_unchecked_with_threads(&perm, threads);
    } else {
        let data = session.dataset_mut();
        data.keeping_sort_keys(crate::dataset::StataDataset::mark_identity_sort);
    }
    if sort_start == 0 && sort_end_excl == n_obs {
        session.dataset_mut().set_sort_keys(key_names);
    }
    Ok(())
}

/// Shared fast helper used by cached loop `sort varlist` plans (`OPT-23`).
pub(crate) fn exec_sort_resolved(
    session: &mut StataSession,
    key_indices: &[usize],
    key_names: &[String],
) {
    let n_obs = session.dataset().n_obs();
    let threads = session.processors();
    if let Some(perm) = session.sort_order(key_indices, 0, n_obs, false) {
        session
            .dataset_mut()
            .permute_rows_unchecked_with_threads(&perm, threads);
    } else {
        session.dataset_mut().mark_identity_sort();
    }
    session.dataset_mut().set_sort_keys(key_names.to_vec());
}

fn emit_replace_summary(session: &mut StataSession, changes: usize, to_missing: usize) {
    if session.output_enabled() {
        if to_missing > 0 {
            session.write_output_line(&format!(
                "({changes} real change{} made, {to_missing} to missing)",
                if changes == 1 { "" } else { "s" }
            ));
        } else {
            session.write_output_line(&format!(
                "({changes} real change{} made)",
                if changes == 1 { "" } else { "s" }
            ));
        }
    }
}

/// Shared fast helper used by both `exec_replace` and cached loop `replace` plans (`OPT-23`).
///
/// Pure (`!has_rng() && !has_subscript_on(target_idx)`) replacements parallelize across fixed
/// chunks via [`crate::parallel::try_run_in_pool`]:
/// - `Float`/`Double` never auto-promote: mutates in place with zero allocation when `bound_rhs`
///   does not reference `target_idx`, or computes a parallel replacement buffer when it does.
/// - `Byte`/`Int`/`Long` tentatively evaluate in parallel at the current width and fall back to
///   the exact sequential promotion loop if any selected row triggers Stata's order-sensitive
///   integer promotion ladder.
pub(crate) fn exec_replace_bound_selection(
    session: &mut StataSession,
    target_idx: usize,
    bound_rhs: &BoundNumExpr,
    selection: &crate::commands::RowSelection,
) {
    exec_replace_bound_selection_with_sums(session, target_idx, bound_rhs, 0, selection, true);
}

/// Writes the values of a block and counts how many cells changed, and how many of these to
/// missing.
#[inline]
fn apply_chunk<P: PackedNum>(
    cells: &mut [P],
    chunk: &RowBlock<'_>,
    values: &[f64],
    from_packed: impl Fn(PackedDouble) -> P,
    changes: &mut usize,
    to_missing: &mut usize,
) {
    chunk.zip_cells(cells, 0, values, |cell, value, on| {
        let new = from_packed(PackedDouble::from_raw(value));
        let new = if on { new } else { *cell };
        let changed = new != *cell;
        *changes += usize::from(changed);
        *to_missing += usize::from(changed & new.is_missing());
        *cell = new;
    });
}

fn exec_replace_bound_selection_with_sums(
    session: &mut StataSession,
    target_idx: usize,
    bound_rhs: &BoundNumExpr,
    rhs_sum_slots: usize,
    selection: &crate::commands::RowSelection,
    promote: bool,
) {
    let rhs_has_rng = bound_rhs.has_rng();
    // Each new value depends on the old values of its own row only.
    let rows_are_independent =
        !rhs_has_rng && rhs_sum_slots == 0 && !bound_rhs.has_subscript_on(target_idx);
    debug_assert!(promote || rows_are_independent);
    let threads = session.processors();
    let (changes, to_missing) = if selection.is_empty() {
        (0, 0)
    } else {
        let n_obs = session.dataset().n_obs();
        session.with_dataset_and_rng_mut(|ds, rng, by_ctx| {
            let (changes, to_missing) = ds.with_column_mut_and_refs(
                target_idx,
                |left, target_col, right, active_sample| {
                    if rows_are_independent {
                        let beside = Beside {
                            left,
                            target_idx,
                            right,
                            n_obs,
                            by_ctx,
                            e_sample: active_sample.into(),
                        };
                        let replacement = Replacement {
                            beside,
                            expr: bound_rhs,
                            promote,
                            threads,
                        };
                        return replacement.run(target_col, selection);
                    }

                    let mut changes = 0usize;
                    let mut to_missing = 0usize;
                    match (bound_rhs, &mut *target_col) {
                        (BoundNumExpr::Runiform0, ColumnData::Float(v)) => {
                            let slice = v.as_mut_slice();
                            selection.for_each_row(|row| {
                                let old = slice[row];
                                let cell = StataNum::from_f64(rng.uniform()).to_packed_float();
                                slice[row] = cell;
                                if cell != old {
                                    changes += 1;
                                    if cell.is_missing() {
                                        to_missing += 1;
                                    }
                                }
                            });
                        }
                        (BoundNumExpr::Runiform0, ColumnData::Double(v)) => {
                            let slice = v.as_mut_slice();
                            selection.for_each_row(|row| {
                                let old = slice[row];
                                let cell = StataNum::from_f64(rng.uniform()).to_packed_double();
                                slice[row] = cell;
                                if cell != old {
                                    changes += 1;
                                    if cell.is_missing() {
                                        to_missing += 1;
                                    }
                                }
                            });
                        }
                        (_, ColumnData::Double(v))
                            if !rhs_has_rng && !bound_rhs.references_col(target_idx) =>
                        {
                            let ctx = BoundEvalCtx {
                                cols: ColumnView::SplitOmitted {
                                    left,
                                    target_idx,
                                    right,
                                },
                                n_obs,
                                by_ctx,
                                e_sample: active_sample.into(),
                            };
                            let prep = bound_rhs.prepare_cols(&ctx);
                            let slice = v.as_mut_slice();
                            let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                            let mut rhs_sums = vec![
                                crate::runtime::expr::RunningSumState::default();
                                rhs_sum_slots
                            ];
                            for_each_selection_chunk(selection, usize::MAX, |chunk| {
                                let sums = Some(rhs_sums.as_mut_slice());
                                let values =
                                    bound_rhs.eval_row_block(&prep, &ctx, sums, &chunk, &mut buf);
                                apply_chunk(
                                    slice,
                                    &chunk,
                                    values,
                                    |value| value,
                                    &mut changes,
                                    &mut to_missing,
                                );
                            });
                        }
                        (_, ColumnData::Float(v))
                            if !rhs_has_rng && !bound_rhs.references_col(target_idx) =>
                        {
                            let ctx = BoundEvalCtx {
                                cols: ColumnView::SplitOmitted {
                                    left,
                                    target_idx,
                                    right,
                                },
                                n_obs,
                                by_ctx,
                                e_sample: active_sample.into(),
                            };
                            let prep = bound_rhs.prepare_cols(&ctx);
                            let slice = v.as_mut_slice();
                            let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                            let mut rhs_sums = vec![
                                crate::runtime::expr::RunningSumState::default();
                                rhs_sum_slots
                            ];
                            for_each_selection_chunk(selection, usize::MAX, |chunk| {
                                let sums = Some(rhs_sums.as_mut_slice());
                                let values =
                                    bound_rhs.eval_row_block(&prep, &ctx, sums, &chunk, &mut buf);
                                apply_chunk(
                                    slice,
                                    &chunk,
                                    values,
                                    PackedDouble::to_packed_float,
                                    &mut changes,
                                    &mut to_missing,
                                );
                            });
                        }
                        (_, ColumnData::Double(_))
                            if !rhs_has_rng && !bound_rhs.has_subscript_on(target_idx) =>
                        {
                            let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                            let mut rhs_sums = vec![
                                crate::runtime::expr::RunningSumState::default();
                                rhs_sum_slots
                            ];
                            for_each_selection_chunk(selection, usize::MAX, |chunk| {
                                let values = {
                                    let ctx = BoundEvalCtx {
                                        cols: ColumnView::Split {
                                            left,
                                            target_idx,
                                            target: target_col,
                                            right,
                                        },
                                        n_obs,
                                        by_ctx,
                                        e_sample: active_sample.into(),
                                    };
                                    let prep = bound_rhs.prepare_cols(&ctx);
                                    let sums = Some(rhs_sums.as_mut_slice());
                                    bound_rhs.eval_row_block(&prep, &ctx, sums, &chunk, &mut buf)
                                };
                                let ColumnData::Double(v) = &mut *target_col else {
                                    unreachable!();
                                };
                                apply_chunk(
                                    v.as_mut_slice(),
                                    &chunk,
                                    values,
                                    |value| value,
                                    &mut changes,
                                    &mut to_missing,
                                );
                            });
                        }
                        (_, ColumnData::Float(_))
                            if !rhs_has_rng && !bound_rhs.has_subscript_on(target_idx) =>
                        {
                            let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                            let mut rhs_sums = vec![
                                crate::runtime::expr::RunningSumState::default();
                                rhs_sum_slots
                            ];
                            for_each_selection_chunk(selection, usize::MAX, |chunk| {
                                let values = {
                                    let ctx = BoundEvalCtx {
                                        cols: ColumnView::Split {
                                            left,
                                            target_idx,
                                            target: target_col,
                                            right,
                                        },
                                        n_obs,
                                        by_ctx,
                                        e_sample: active_sample.into(),
                                    };
                                    let prep = bound_rhs.prepare_cols(&ctx);
                                    let sums = Some(rhs_sums.as_mut_slice());
                                    bound_rhs.eval_row_block(&prep, &ctx, sums, &chunk, &mut buf)
                                };
                                let ColumnData::Float(v) = &mut *target_col else {
                                    unreachable!();
                                };
                                apply_chunk(
                                    v.as_mut_slice(),
                                    &chunk,
                                    values,
                                    PackedDouble::to_packed_float,
                                    &mut changes,
                                    &mut to_missing,
                                );
                            });
                        }
                        (_, ColumnData::Double(_)) if rhs_sum_slots == 0 && !rhs_has_rng => {
                            selection.for_each_row(|row| {
                                let cell = {
                                    let ctx = BoundEvalCtx {
                                        cols: ColumnView::Split {
                                            left,
                                            target_idx,
                                            target: target_col,
                                            right,
                                        },
                                        n_obs,
                                        by_ctx,
                                        e_sample: active_sample.into(),
                                    };
                                    bound_rhs.eval_pure_packed(&ctx, row)
                                };
                                let ColumnData::Double(v) = &mut *target_col else {
                                    unreachable!();
                                };
                                let old = v[row];
                                v.set(row, cell);
                                if cell != old {
                                    changes += 1;
                                    if cell.is_missing() {
                                        to_missing += 1;
                                    }
                                }
                            });
                        }
                        (_, ColumnData::Float(_)) if rhs_sum_slots == 0 && !rhs_has_rng => {
                            selection.for_each_row(|row| {
                                let cell = {
                                    let ctx = BoundEvalCtx {
                                        cols: ColumnView::Split {
                                            left,
                                            target_idx,
                                            target: target_col,
                                            right,
                                        },
                                        n_obs,
                                        by_ctx,
                                        e_sample: active_sample.into(),
                                    };
                                    bound_rhs
                                        .eval_pure_packed(&ctx, row)
                                        .to_stata_num()
                                        .to_packed_float()
                                };
                                let ColumnData::Float(v) = &mut *target_col else {
                                    unreachable!();
                                };
                                let old = v[row];
                                v.set(row, cell);
                                if cell != old {
                                    changes += 1;
                                    if cell.is_missing() {
                                        to_missing += 1;
                                    }
                                }
                            });
                        }
                        (_, ColumnData::Double(_) | ColumnData::Float(_))
                            if rhs_has_rng
                                && rhs_sum_slots == 0
                                && !bound_rhs.has_subscript_on(target_idx) =>
                        {
                            let drawn = DrawnExpr::new(bound_rhs);
                            let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                            for_each_selection_chunk(selection, usize::MAX, |chunk| {
                                let buf = &mut buf[..chunk.len()];
                                let ctx = BoundEvalCtx {
                                    cols: ColumnView::Split {
                                        left,
                                        target_idx,
                                        target: target_col,
                                        right,
                                    },
                                    n_obs,
                                    by_ctx,
                                    e_sample: active_sample.into(),
                                };
                                drawn.fill(&ctx, rng, chunk.places(), buf);
                                let counts = (&mut changes, &mut to_missing);
                                match &mut *target_col {
                                    ColumnData::Double(v) => apply_chunk(
                                        v.as_mut_slice(),
                                        &chunk,
                                        buf,
                                        |value| value,
                                        counts.0,
                                        counts.1,
                                    ),
                                    ColumnData::Float(v) => apply_chunk(
                                        v.as_mut_slice(),
                                        &chunk,
                                        buf,
                                        PackedDouble::to_packed_float,
                                        counts.0,
                                        counts.1,
                                    ),
                                    _ => unreachable!(),
                                }
                            });
                        }
                        _ => {
                            let mut rhs_sums = vec![
                                crate::runtime::expr::RunningSumState::default();
                                rhs_sum_slots
                            ];
                            selection.for_each_row(|row| {
                                let val = {
                                    let ctx = BoundEvalCtx {
                                        cols: ColumnView::Split {
                                            left,
                                            target_idx,
                                            target: target_col,
                                            right,
                                        },
                                        n_obs,
                                        by_ctx,
                                        e_sample: active_sample.into(),
                                    };
                                    if rhs_sum_slots > 0 {
                                        bound_rhs.eval_with_state(
                                            &ctx,
                                            if rhs_has_rng { Some(rng) } else { None },
                                            Some(&mut rhs_sums),
                                            row,
                                        )
                                    } else if rhs_has_rng {
                                        bound_rhs.eval_with_rng(&ctx, rng, row)
                                    } else {
                                        bound_rhs.eval_pure(&ctx, row)
                                    }
                                };
                                replace_numeric_cell_in_place(
                                    target_col,
                                    row,
                                    val,
                                    &mut changes,
                                    &mut to_missing,
                                );
                            });
                        }
                    }
                    (changes, to_missing)
                },
            );
            ds.finish_replace(target_idx, false, changes);
            (changes, to_missing)
        })
    };
    emit_replace_summary(session, changes, to_missing);
}

/// The options of `assert`.
#[derive(Default)]
struct AssertOptions {
    rc0: bool,
    null: bool,
    fast: bool,
}

impl AssertOptions {
    /// Black-box Stata 19.5: each option abbreviates to one letter, takes a `no` prefix, is
    /// case-sensitive, and may be named once (`fast nofast` and `rc0 rc0` are r(198)).
    fn parse(raw: &str) -> Result<Self, SessionError> {
        if raw.matches('(').count() > raw.matches(')').count() {
            return Err(SessionError::runtime(100, "option incorrectly specified"));
        }
        let mut out = Self::default();
        let mut seen = [false; 3];
        for word in raw.split_whitespace() {
            let slot = |w: &str| {
                ["rc0", "null", "fast"]
                    .iter()
                    .position(|full| !w.is_empty() && full.starts_with(w))
            };
            let (slot, on) = match (slot(word), word.strip_prefix("no").and_then(slot)) {
                (Some(i), _) => (i, true),
                (None, Some(i)) => (i, false),
                _ => {
                    return Err(SessionError::option_not_allowed(word));
                }
            };
            if std::mem::replace(&mut seen[slot], true) {
                return Err(SessionError::option_not_allowed(word));
            }
            match slot {
                0 => out.rc0 = on,
                1 => out.null = on,
                _ => out.fast = on,
            }
        }
        Ok(out)
    }
}

/// Reject what `assert` refuses before it reads the expression: unbalanced parentheses or brackets
/// (r(132)), a leading qualifier word (r(111)), and weights or `using` (r(101)).
fn check_assert_text(main: &str) -> Result<(), SessionError> {
    let bytes = main.as_bytes();
    let mut open: Vec<u8> = Vec::new();
    let (mut in_quotes, mut compound) = (false, 0usize);
    let mut refused = None;
    let mut i = 0;
    while i < bytes.len() {
        let pair = (bytes[i], bytes.get(i + 1).copied());
        match pair {
            (b'`', Some(b'"')) => {
                compound += 1;
                i += 2;
                continue;
            }
            (b'"', Some(b'\'')) if compound > 0 => {
                compound -= 1;
                i += 2;
                continue;
            }
            (b'"', _) if compound == 0 => in_quotes = !in_quotes,
            _ if in_quotes || compound > 0 => {}
            (b'u', _)
                if open.is_empty()
                    && i > 0
                    && bytes[i - 1].is_ascii_whitespace()
                    && bytes[i..].starts_with(b"using") =>
            {
                // Not the start of a longer name (`using_ok`), nor an operand (`x & using`).
                let whole = bytes
                    .get(i + 5)
                    .is_none_or(|b| b.is_ascii_whitespace() || *b == b'"');
                let before = main[..i].trim_end();
                let operand =
                    before.ends_with(|c| "&|=<>!~+-*/^".contains(c)) || before.ends_with(" if");
                if whole && !operand {
                    refused.get_or_insert("using not allowed");
                }
            }
            (c @ (b'(' | b'['), _) => {
                if c == b'[' && open.is_empty() && i > 0 && bytes[i - 1].is_ascii_whitespace() {
                    refused.get_or_insert("weights not allowed");
                }
                open.push(c);
            }
            (c @ (b')' | b']'), _) => {
                let opener = if c == b')' { b'(' } else { b'[' };
                if open.pop() != Some(opener) {
                    return Err(SessionError::runtime(132, "too many ')' or ']'"));
                }
            }
            _ => {}
        }
        i += 1;
    }
    if !open.is_empty() {
        return Err(SessionError::runtime(132, "too many '(' or '['"));
    }
    if let Some(first @ ("if" | "in" | "using")) = main.split_whitespace().next() {
        return Err(SessionError::runtime(111, format!("{first} not found")));
    }
    match refused {
        Some(message) => Err(SessionError::runtime(101, message)),
        None => Ok(()),
    }
}

/// Black-box Stata 19.5: `if`, `in` or `using` in front of an operator, or alone, is a name at the
/// start of an assertion (`assert using == 1`). Here it gets parentheses, so that nothing takes it for
/// a clause.
fn with_leading_name(main: &str) -> Cow<'_, str> {
    let text = main.trim();
    let end = text.find(char::is_whitespace).unwrap_or(text.len());
    let (word, behind) = text.split_at(end);
    let next = behind.trim_start();
    let is_operand = next.is_empty()
        || next.starts_with(|c| "+-*/^=<>&|".contains(c))
        || ["!=", "~="].iter().any(|unequal| next.starts_with(unequal));
    if matches!(word, "if" | "in" | "using") && is_operand {
        return Cow::Owned(format!("({word}){behind}"));
    }
    Cow::Borrowed(main)
}

/// Whether the value of `expr` can differ between observations. Stata evaluates an expression that
/// cannot (`_N == 5`, `r(N) == 3`, `x[1] == 2`, `runiform() < 1`) once, even without observations.
fn expr_varies_by_row(session: &StataSession, expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) => false,
        Expr::Ident(name) => {
            name == "_n"
                || (!matches!(name.as_str(), "_N" | "_rc" | "_pi")
                    && crate::commands::abbreviated_variable_index(session.dataset(), name).is_ok())
        }
        Expr::TsVar { .. } => true,
        Expr::Subscript { index, .. } | Expr::Unary { expr: index, .. } => {
            expr_varies_by_row(session, index)
        }
        Expr::Binary { left, right, .. } => {
            expr_varies_by_row(session, left) || expr_varies_by_row(session, right)
        }
        Expr::Call { name, args } => match name.as_str() {
            // `tin()` reads the time variable without naming it.
            "sum" | "tin" | "twithin" => true,
            "e" => matches!(args.as_slice(), [Expr::Ident(what)] if what == "sample"),
            "r" | "c" | "s" | "scalar" => false,
            _ => args.iter().any(|arg| expr_varies_by_row(session, arg)),
        },
    }
}

/// Number of rows in `selection` where `ast` is false; with `stop_at_first`, any number above zero
/// if there is one. An expression that cannot fail and draws no random numbers is evaluated in
/// blocks, any other one row by row.
fn count_contradictions(
    session: &StataSession,
    ast: &Expr,
    selection: &RowSelection,
    stop_at_first: bool,
) -> Result<usize, SessionError> {
    let mut contradictions = 0usize;
    // The rows behind the first contradiction would not search.
    let regexes = match stop_at_first {
        false => Regexes::new(ast, selection, None),
        true => Regexes::one_by_one(),
    };
    let bound = regexes.bind(session, || BoundNumExpr::compile(ast, session, None, false));
    if let Some(bound) = bound {
        let ctx = BoundEvalCtx::from_session(session);
        let prep = bound.prepare_cols(&ctx);
        let mut buf = [0.0f64; FLAT_BLOCK_LEN];
        for_each_selection_chunk(selection, bound.whole_from(), |chunk| {
            if !(stop_at_first && contradictions > 0) {
                let values = bound.eval_row_block(&prep, &ctx, None, &chunk, &mut buf);
                contradictions += chunk.count(values, |value| value == 0.0);
            }
        });
        return Ok(contradictions);
    }
    let mut stopped = false;
    selection.try_for_each_row(|row| {
        if !stopped && !eval_expr(ast, session, Some(row))?.as_num()?.is_truthy() {
            contradictions += 1;
            stopped = stop_at_first;
        }
        Ok::<_, SessionError>(())
    })?;
    Ok(contradictions)
}

/// Execute `assert exp [if] [in] [, rc0 null fast]`. A contradiction is r(9) unless `rc0`; `null`
/// makes an assertion that no observation tests r(8). Under `by`, one count covers all groups.
pub fn exec_assert(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let main = &*with_leading_name(main);
    check_assert_text(main)?;
    let (exp_raw, if_expr, in_range) = extract_if_in_after_exp(main)?;
    if exp_raw.is_empty() {
        return Err(SessionError::syntax("assert requires an expression"));
    }
    let ast = parse_expr(&exp_raw)?;
    let if_ast = if_expr.as_deref().map(parse_expr).transpose()?;
    test_assertion(session, &ast, if_ast.as_ref(), in_range.as_ref(), opts_raw)
}

/// The expression of an `assert exp` that has nothing else.
pub(crate) fn simple_assertion(rest: &str) -> Option<Expr> {
    let (main, _) = split_options(rest);
    if main.len() < rest.len() || check_assert_text(main).is_err() {
        return None;
    }
    match extract_if_in_after_exp(main).ok()? {
        (exp, None, None) => parse_expr(&exp).ok(),
        _ => None,
    }
}

/// `assert ast [if if_ast] [in in_range] [, opts_raw]`.
pub(crate) fn test_assertion(
    session: &mut StataSession,
    ast: &Expr,
    if_ast: Option<&Expr>,
    in_range: Option<&crate::commands::InRange>,
    opts_raw: &str,
) -> Result<(), SessionError> {
    let n_obs = session.dataset().n_obs();
    // An unknown name or a string result is an error even when no observation is tested.
    let first_row = (n_obs > 0).then_some(0);
    if let Some(range) = in_range {
        range.resolve(n_obs)?;
    }
    if let Some(cond) = if_ast {
        probe_expr_side_effect_free(session, cond, first_row)?.as_num()?;
    }
    probe_expr_side_effect_free(session, ast, first_row)?.as_num()?;
    crate::runtime::expr_ext::reset_running_sums();

    let once = in_range.is_none()
        && session.by_group_context().is_none()
        && !expr_varies_by_row(session, ast)
        && !if_ast.is_some_and(|cond| expr_varies_by_row(session, cond));
    let selection = if once {
        RowSelection::Range(0, 0)
    } else {
        eval_row_selection_from_ast(session, if_ast, in_range)?
    };
    let opts = AssertOptions::parse(opts_raw)?;

    let (mut tested, mut contradictions) = (0usize, 0usize);
    if once {
        let selected = match if_ast {
            Some(cond) => eval_expr(cond, session, None)?.as_num()?.is_truthy(),
            None => true,
        };
        if selected {
            tested = 1;
            contradictions = usize::from(!eval_expr(ast, session, None)?.as_num()?.is_truthy());
        }
    }
    if !selection.is_empty() {
        tested = selection.count();
        contradictions = count_contradictions(session, ast, &selection, opts.fast)?;
    }
    crate::runtime::expr_ext::reset_running_sums();

    if tested == 0 && opts.null {
        return Err(SessionError::runtime(8, "assertion is null"));
    }
    if contradictions == 0 {
        return Ok(());
    }
    if !opts.fast && session.output_enabled() {
        session.write_output_line(&format!(
            "{contradictions} contradiction{} in {tested} observation{}",
            if contradictions == 1 { "" } else { "s" },
            if tested == 1 { "" } else { "s" },
        ));
    }
    if opts.rc0 {
        return Ok(());
    }
    Err(SessionError::runtime(9, "assertion is false"))
}

/// Probe `expr` for validation/type inference on an empty row selection without mutating
/// session RNG or regex capture state.
pub(crate) fn probe_expr_side_effect_free(
    session: &StataSession,
    expr: &Expr,
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    if !expr_may_have_side_effects(expr) {
        return eval_expr(expr, session, row);
    }
    let saved_regex = session.last_regex_captures();
    let res = session.without_drawing(|| eval_expr(expr, session, row));
    session.set_last_regex_captures(saved_regex);
    res
}

fn expr_may_have_side_effects(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Ident(_) | Expr::TsVar { .. } | Expr::Coef(_) => false,
        Expr::Subscript { index, .. } | Expr::Unary { expr: index, .. } => {
            expr_may_have_side_effects(index)
        }
        Expr::Binary { left, right, .. } => {
            expr_may_have_side_effects(left) || expr_may_have_side_effects(right)
        }
        Expr::Call { name, args } => {
            // RNG variates advance the RNG stream, and regex matchers update `regexs()` captures;
            // both must stay interleaved row-by-row with the RHS.
            let is_side_effect_fn = crate::expr::is_random_function(name)
                || matches!(name.to_ascii_lowercase().as_str(), "regexm" | "ustrregexm");
            is_side_effect_fn || args.iter().any(expr_may_have_side_effects)
        }
    }
}

fn split_top_level_assign(input: &str) -> Option<(&str, &str)> {
    let bytes = input.as_bytes();
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'`' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i] == b'"' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            compound_depth -= 1;
            i += 2;
            continue;
        }
        if compound_depth == 0 && bytes[i] == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes && compound_depth == 0 {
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

/// `char [define] evarname[charname] [text]`: set (or, with empty text, delete) a
/// characteristic of `_dta` or a variable. Quoting follows `local` (`"text"` stores `text`).
pub fn exec_char(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let mut body = rest.trim_start();
    if let Some(after) = body.strip_prefix("define")
        && after.starts_with(char::is_whitespace)
    {
        body = after.trim_start();
    } else if let Some(after) = body.strip_prefix("def")
        && after.starts_with(char::is_whitespace)
    {
        body = after.trim_start();
    }
    let (open, close) = match (body.find('['), body.find(']')) {
        (Some(o), Some(c)) if o < c => (o, c),
        _ => {
            return Err(SessionError::not_implemented(format!(
                "char {}",
                body.split_whitespace().next().unwrap_or("")
            )));
        }
    };
    let target_raw = body[..open].trim();
    let name = body[open + 1..close].trim();
    if name.is_empty() || !crate::runtime::source::is_valid_stata_name(name) {
        return Err(SessionError::syntax(format!("{name} invalid name")));
    }
    let target = if target_raw == "_dta" {
        "_dta".to_string()
    } else {
        crate::runtime::ado_loader::resolve_var_abbrev(session, target_raw)?
    };
    let text = body[close + 1..].trim();
    let value = if let Some(inner) = text.strip_prefix("`\"").and_then(|t| t.strip_suffix("\"'")) {
        inner
    } else if let Some(inner) = text.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        inner
    } else {
        text
    };
    let bytes = crate::byte_text::text_to_bytes(value).into_owned();
    let ds = session.dataset_mut();
    // Black-box Stata 19.5: the same text again leaves `c(changed)` at 0.
    let old = ds.characteristic_raw_bytes(&target, name);
    if old.unwrap_or_default() != bytes {
        ds.set_characteristic_bytes(target, name.to_string(), bytes);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without the table of failed places this takes hours.
    #[test]
    fn many_number_wildcards_end_soon_on_long_names() {
        let name: Vec<char> = "a1_2020_01_15_extra_long_name_12".chars().collect();
        let fits = |pattern: &str| {
            let pattern = parse_old_pattern(pattern).unwrap();
            old_captures(&pattern, &name).is_some()
        };
        assert!(!fits(&format!("{}q", "*#".repeat(12))));
        assert!(!fits(&format!("{}q", "*?".repeat(12))));
        assert!(!fits(&format!("{}q#", "*#_".repeat(4))));
        assert!(fits("*#_*#_*#_*#_*#"));
    }
}
