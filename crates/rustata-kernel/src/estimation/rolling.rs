//! `rolling` time-series prefix command.
//!
//! Executes `rolling [exp_list] [if] [in], window(#) [options] : command` across fixed-width,
//! `recursive`, or `rrecursive` calendar-period windows respecting `tsset` / `xtset` panel/time
//! declarations and `_TSdelta`, reusing [`super::bootstrap`]'s `exp_list` parser/evaluator spine.

use std::cmp::Ordering;

use crate::commands::{
    InRange, eval_row_mask, extract_if_in, parse_options, split_options, split_options_relocated,
};
use crate::dataset::{
    ColumnData, FixedStrColumn, PackedByte, PackedDouble, PackedInt, PackedLong, StataDataset,
    StataNum, StataStorageType, StataValue, StataVariable, StrLValue, panel_declaration,
};
use crate::estimation::bootstrap::{
    SavingSpec, canonical_bootstrap_cmdname, evaluate_stats, find_top_level, name_expressions,
    parse_exp_list, parse_saving, split_weight, stat_var_label,
};
use crate::estimation::sample::extract_raw_weight_clause;
use crate::estimation::simulate::{group_list, group_stats};
use crate::estimation::statsby::{
    list_reads_rows, load_programs, looks_at_other_periods, mask_strings, split_equations,
    split_prefixes, weight_reads_rows,
};
use crate::runtime::split_command_word;
use crate::session::{SessionError, StataScalar, StataSession};

/// Safety cap on total generated rolling windows so pathological `start()`/`end()` inputs fail
/// cleanly instead of exhausting memory.
const MAX_ROLLING_WINDOWS: usize = 1_000_000;

#[derive(Debug, Clone)]
struct KeepSpec {
    var_name: String,
    use_start: bool,
}

#[derive(Debug, Clone)]
struct RollingOptions {
    window: usize,
    recursive: bool,
    rrecursive: bool,
    clear: bool,
    saving: Option<SavingSpec>,
    stepsize: usize,
    start: Option<String>,
    end: Option<String>,
    keep: Option<KeepSpec>,
    noisily: bool,
    reject: Option<String>,
}

fn opt_matches(lower: &str, full: &str, min_len: usize) -> bool {
    lower.len() >= min_len && full.starts_with(lower)
}

fn parse_pos_int(name: &str, raw: Option<&str>) -> Result<usize, SessionError> {
    let text = raw.unwrap_or_default().trim();
    let v = text
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite() && *x >= 1.0 && x.fract() == 0.0 && *x <= (usize::MAX as f64))
        .ok_or_else(|| SessionError::runtime(198, format!("{name}({text}) invalid")))?;
    Ok(v as usize)
}

fn parse_keep(raw: &str) -> Result<KeepSpec, SessionError> {
    let (var_part, sub) = split_options(raw);
    let var_name = var_part.trim().to_string();
    if var_name.is_empty() || var_name.contains(char::is_whitespace) {
        return Err(SessionError::runtime(
            198,
            format!("keep({raw}) requires a single variable name"),
        ));
    }
    let mut use_start = false;
    for opt in parse_options(sub)? {
        let lower = opt.name.to_ascii_lowercase();
        if opt_matches(&lower, "start", 2) {
            use_start = true;
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed in keep()", opt.name),
            ));
        }
    }
    Ok(KeepSpec {
        var_name,
        use_start,
    })
}

fn parse_rolling_options(raw: &str) -> Result<RollingOptions, SessionError> {
    let mut window: Option<usize> = None;
    let mut recursive = false;
    let mut rrecursive = false;
    let mut clear = false;
    let mut saving: Option<SavingSpec> = None;
    let mut stepsize: usize = 1;
    let mut start: Option<String> = None;
    let mut end: Option<String> = None;
    let mut keep: Option<KeepSpec> = None;
    let mut noisily = false;
    let mut reject: Option<String> = None;

    for opt in parse_options(raw)? {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if opt_matches(&lower, "window", 1) {
            window = Some(parse_pos_int("window", arg)?);
        } else if opt_matches(&lower, "rrecursive", 2) {
            rrecursive = true;
        } else if opt_matches(&lower, "recursive", 1) {
            recursive = true;
        } else if lower == "clear" {
            clear = true;
        } else if opt_matches(&lower, "saving", 2) {
            saving = Some(parse_saving(arg.unwrap_or_default())?);
        } else if opt_matches(&lower, "stepsize", 4) {
            stepsize = parse_pos_int("stepsize", arg)?;
        } else if opt_matches(&lower, "start", 2) {
            let text = arg.unwrap_or_default().trim();
            if text.is_empty() {
                return Err(SessionError::runtime(198, "start() requires an argument"));
            }
            start = Some(text.to_string());
        } else if opt_matches(&lower, "end", 1) {
            let text = arg.unwrap_or_default().trim();
            if text.is_empty() {
                return Err(SessionError::runtime(198, "end() requires an argument"));
            }
            end = Some(text.to_string());
        } else if opt_matches(&lower, "keep", 1) {
            keep = Some(parse_keep(arg.unwrap_or_default())?);
        } else if lower == "nodots" {
            // Accepted reporting option.
        } else if lower == "dots" {
            let text = arg.unwrap_or_default().trim();
            let valid = text
                .parse::<f64>()
                .ok()
                .is_some_and(|x| x.is_finite() && x >= 0.0 && x.fract() == 0.0);
            if !valid {
                return Err(SessionError::runtime(198, format!("dots({text}) invalid")));
            }
        } else if opt_matches(&lower, "noisily", 3) || opt_matches(&lower, "trace", 2) {
            noisily = true;
        } else if lower == "reject" {
            let text = arg.unwrap_or_default().trim();
            if text.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    "reject() requires an expression",
                ));
            }
            reject = Some(text.to_string());
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let window = window.ok_or_else(|| SessionError::runtime(198, "option window() required"))?;
    if recursive && rrecursive {
        return Err(SessionError::runtime(
            198,
            "options recursive and rrecursive may not be combined",
        ));
    }
    Ok(RollingOptions {
        window,
        recursive,
        rrecursive,
        clear,
        saving,
        stepsize,
        start,
        end,
        keep,
        noisily,
        reject,
    })
}

/// Evaluate a `start(...)` or `end(...)` time bound: first as a Stata numeric scalar expression,
/// falling back to `%tq`/`%tm`/`%td`/`%tw`/`%th` date literals matching `time_fmt`.
fn eval_time_bound(session: &StataSession, raw: &str, time_fmt: &str) -> Result<f64, SessionError> {
    if let Ok(StataScalar::Float(v)) = crate::runtime::expr::eval_scalar_expr(session, raw)
        && v.is_finite()
    {
        return Ok(v);
    }
    let fmt_lower = time_fmt.to_ascii_lowercase();
    let date_fn = if fmt_lower.starts_with("%tq") {
        Some("tq")
    } else if fmt_lower.starts_with("%tm") {
        Some("tm")
    } else if fmt_lower.starts_with("%td") {
        Some("td")
    } else if fmt_lower.starts_with("%tw") {
        Some("tw")
    } else if fmt_lower.starts_with("%th") {
        Some("th")
    } else {
        None
    };
    if let Some(f) = date_fn
        && let Ok(StataScalar::Float(v)) =
            crate::runtime::expr::eval_scalar_expr(session, &format!("{f}({raw})"))
        && v.is_finite()
    {
        return Ok(v);
    }
    Err(SessionError::runtime(
        198,
        format!("invalid time bound `{raw}`"),
    ))
}

fn resolve_single_var(ds: &StataDataset, raw: &str) -> Result<String, SessionError> {
    if let Some(v) = ds.variable(raw) {
        return Ok(v.name.clone());
    }
    let resolved = crate::commands::resolve_varlist(ds, raw, false)?;
    if resolved.len() == 1 {
        Ok(resolved.into_iter().next().unwrap())
    } else {
        Err(SessionError::runtime(
            111,
            format!("variable {raw} not found"),
        ))
    }
}

pub(crate) fn f64_to_column(storage: StataStorageType, values: &[f64]) -> ColumnData {
    match storage {
        StataStorageType::Byte => ColumnData::Byte(
            values
                .iter()
                .map(|&v| {
                    if v.is_finite() {
                        PackedByte::finite(v.round().clamp(-127.0, 100.0) as i8)
                    } else {
                        PackedByte::MISSING_DOT
                    }
                })
                .collect(),
        ),
        StataStorageType::Int => ColumnData::Int(
            values
                .iter()
                .map(|&v| {
                    if v.is_finite() {
                        PackedInt::finite(v.round().clamp(-32_767.0, 32_740.0) as i16)
                    } else {
                        PackedInt::MISSING_DOT
                    }
                })
                .collect(),
        ),
        StataStorageType::Long => {
            ColumnData::Long(
                values
                    .iter()
                    .map(|&v| {
                        if v.is_finite() {
                            PackedLong::finite(
                                v.round().clamp(-2_147_483_647.0, 2_147_483_620.0) as i32
                            )
                        } else {
                            PackedLong::MISSING_DOT
                        }
                    })
                    .collect(),
            )
        }
        StataStorageType::Float => ColumnData::Float(
            values
                .iter()
                .map(|&v| StataNum::from_f64(v).to_packed_float())
                .collect(),
        ),
        StataStorageType::Double | StataStorageType::Str(_) | StataStorageType::StrL => {
            ColumnData::Double(
                values
                    .iter()
                    .map(|&v| PackedDouble::from_f64_lossy(v))
                    .collect(),
            )
        }
    }
}

#[derive(Debug, Clone)]
enum KeepCell {
    Num(f64),
    Str(Vec<u8>),
}

fn extract_keep_cell(ds: &StataDataset, var_name: &str, row: Option<usize>) -> KeepCell {
    let Some(var) = ds.variable(var_name) else {
        return KeepCell::Num(f64::NAN);
    };
    let is_str = var.storage_type().is_string();
    let Some(r) = row else {
        return if is_str {
            KeepCell::Str(Vec::new())
        } else {
            KeepCell::Num(f64::NAN)
        };
    };
    if is_str {
        let b = match var.data().get(r) {
            Some(StataValue::Str(v)) => v.into_bytes(),
            Some(StataValue::StrBytes(b)) => b,
            Some(StataValue::StrL(v)) => v.as_bytes().to_vec(),
            _ => Vec::new(),
        };
        KeepCell::Str(b)
    } else {
        let v = match var.data().get_num(r) {
            Some(StataNum::Finite(x)) => x,
            _ => f64::NAN,
        };
        KeepCell::Num(v)
    }
}

pub(crate) fn save_rolling_dataset(
    session: &StataSession,
    spec: &SavingSpec,
    ds: &StataDataset,
) -> Result<(), SessionError> {
    let mut resolved = session.lexical_path(&spec.path);
    if resolved.extension().is_none() {
        resolved = resolved.with_extension("dta");
    }
    let resolved = session.authorize_path(&resolved, crate::session::PathAccess::Write)?;
    let bytes = crate::dataset::dta_io::encode_dta(ds, &resolved)?;
    session
        .fs_write_bytes(&resolved, &bytes, spec.replace, false)
        .map_err(|err| match err.kind() {
            std::io::ErrorKind::AlreadyExists => {
                SessionError::runtime(602, format!("file {} already exists", resolved.display()))
            }
            _ => SessionError::IoError {
                message: format!("failed to write {}: {err}", resolved.display()),
                rc: 603,
            },
        })?;
    Ok(())
}

/// The rows that the command gets for a window. Stata always gives it all of the data, with an `if`
/// for the rows of the window.
#[derive(Clone, Copy, PartialEq)]
enum Sees {
    /// Those of the window: the same numbers from fewer rows.
    Window,
    /// Those of the panel, for a command that may look at the periods next to the window.
    Panel,
    /// All, for a program, which may ignore its `if` or ask for `_N`, for a weight that counts the
    /// rows, and for an expression in the list that reads the data.
    All,
}

/// The command without its own `if` and `in`, which count as those of `rolling`.
struct Windowed {
    /// What is in front of and behind the `if`, which stands before the colon of a program that is
    /// a prefix.
    text: (String, String),
    marker: String,
    sees: Sees,
}

/// A command with the `if` and `in` it had.
type Parts = (Windowed, Option<String>, Option<InRange>);

impl Windowed {
    /// That with the `if` and `in`, or `None` for `eststo:` and for a command with several equations.
    fn new(
        session: &StataSession,
        command: &str,
        list_reads: bool,
    ) -> Result<Option<Parts>, SessionError> {
        let (start, _, fixed) = split_prefixes(session, command);
        let own = &command[start..fixed];
        if own.is_empty() || split_equations(own).len() > 1 {
            let reads = |equation: &&str| {
                let weight = extract_raw_weight_clause(&mask_strings(equation)).1;
                weight.is_some_and(|weight| weight_reads_rows(&weight))
            };
            if list_reads || split_equations(own).iter().any(reads) {
                let what = "rolling with this command and a weight or list that counts the rows";
                return Err(SessionError::not_implemented(what));
            }
            return Ok(None);
        }
        let (main, options) = split_options_relocated(own)?;
        let (main, weight) = split_weight(&main)?;
        let weight_reads = weight.as_deref().is_some_and(weight_reads_rows);
        let sees = match session.program(split_command_word(&command[start..]).0) {
            _ if weight_reads || list_reads => Sees::All,
            Some(_) => Sees::All,
            None if looks_at_other_periods(own) => Sees::Panel,
            None => Sees::Window,
        };
        let (base, if_expr, in_range) = extract_if_in(&main)?;
        let mut behind = weight
            .map(|weight| format!(" {weight}"))
            .unwrap_or_default();
        if !options.trim().is_empty() {
            behind.push_str(&format!(", {}", options.trim()));
        }
        behind.push_str(&command[fixed..]);
        let taken = |name: &String| session.dataset().variable_index(name).is_some();
        let mut marker = (0..).map(|i| format!("__rolling_{i}")).skip_while(taken);
        let windowed = Self {
            text: (format!("{}{}", &command[..start], base.trim()), behind),
            marker: marker.next().unwrap_or_default(),
            sees,
        };
        Ok(Some((windowed, if_expr, in_range)))
    }

    /// The command for `rows` of `data`, and the data with the marker of these.
    fn marked(
        &self,
        data: &StataDataset,
        rows: impl Iterator<Item = usize>,
    ) -> Result<(String, StataDataset), SessionError> {
        let mut inside = vec![PackedByte::from_raw(0); data.n_obs()];
        rows.for_each(|row| inside[row] = PackedByte::from_raw(1));
        let mut data = data.clone();
        let column = ColumnData::Byte(inside.into());
        data.add_variable(StataVariable::with_metadata(
            &self.marker,
            None,
            "",
            None,
            column,
        ))?;
        let (front, behind) = &self.text;
        Ok((format!("{front} if {}{behind}", self.marker), data))
    }
}

/// Execute `rolling [exp_list] [if] [in], window(#) [options] : command`.
pub fn exec_rolling(
    session: &mut StataSession,
    rest: &str,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    let colon = find_top_level(rest, ':').ok_or_else(|| {
        SessionError::syntax("rolling requires a command after the `:` separator")
    })?;
    let head = &rest[..colon];
    let mut command = rest[colon + 1..].trim().to_string();
    if command.is_empty() {
        return Err(SessionError::syntax("rolling requires a command"));
    }

    let (main_head, opts_text) = split_options(head);
    let (exp_text, mut if_expr, mut in_range) = extract_if_in(main_head)?;
    let opts = parse_rolling_options(opts_text)?;
    let mut parsed_items = parse_exp_list(&group_list(&exp_text)?)?;
    name_expressions(&mut parsed_items, "_stat")?;
    load_programs(session, &command)?;
    let list_reads = list_reads_rows(session.dataset(), &parsed_items);
    let mut windowed = None;
    if let Some((parts, own_if, own_in)) = Windowed::new(session, &command, list_reads)? {
        if if_expr.is_some() && own_if.is_some() || in_range.is_some() && own_in.is_some() {
            return Err(SessionError::runtime(198, "if or in repeated"));
        }
        if own_if.is_some() || own_in.is_some() {
            command = format!("{}{}", parts.text.0, parts.text.1);
        }
        if_expr = if_expr.or(own_if);
        in_range = in_range.or(own_in);
        windowed = Some(parts).filter(|parts| parts.sees != Sees::Window);
    }

    // 1. Validate tsset / xtset declaration.
    let decl = panel_declaration(session.dataset()).ok_or_else(|| {
        SessionError::runtime(111, "time variable not set, use tsset varname ...")
    })?;
    let delta = if decl.delta.is_finite() && decl.delta > 0.0 {
        decl.delta
    } else {
        1.0
    };

    // 2. Dirty-dataset guard (`r(4)`) when replacing memory without `clear` or `saving()`.
    if !opts.clear && opts.saving.is_none() && session.dataset().is_dirty() {
        return Err(SessionError::runtime(
            4,
            "no; dataset in memory has changed since last saved",
        ));
    }

    // 3. Fail-fast `saving()` existence check when `replace` is omitted.
    if let Some(save_spec) = &opts.saving
        && !save_spec.replace
    {
        let mut p = session.lexical_path(&save_spec.path);
        if p.extension().is_none() {
            p = p.with_extension("dta");
        }
        let p = session.authorize_path(&p, crate::session::PathAccess::Write)?;
        if session.fs_exists(&p) {
            return Err(SessionError::runtime(
                602,
                format!("file {} already exists", p.display()),
            ));
        }
    }

    // 4. Resolve optional `keep(varname)` and `start()`/`end()` bounds.
    let time_var = session.dataset().variable(&decl.time_var).ok_or_else(|| {
        SessionError::runtime(111, format!("variable {} not found", decl.time_var))
    })?;
    let time_storage = time_var.storage_type();
    let time_fmt = time_var.display_format.clone();
    let panel_storage = decl.panel_var.as_deref().and_then(|p| {
        session
            .dataset()
            .variable(p)
            .map(StataVariable::storage_type)
    });
    let panel_fmt = decl.panel_var.as_deref().and_then(|p| {
        session
            .dataset()
            .variable(p)
            .map(|v| v.display_format.clone())
    });

    let keep_resolved = match &opts.keep {
        Some(k) => {
            let name = resolve_single_var(session.dataset(), &k.var_name)?;
            let var = session.dataset().variable(&name).unwrap();
            Some((
                name,
                k.use_start,
                var.storage_type(),
                var.display_format.clone(),
            ))
        }
        None => None,
    };

    let user_start = match &opts.start {
        Some(raw) => Some(eval_time_bound(session, raw, &time_fmt)?),
        None => None,
    };
    let user_end = match &opts.end {
        Some(raw) => Some(eval_time_bound(session, raw, &time_fmt)?),
        None => None,
    };
    if let (Some(s), Some(e)) = (user_start, user_end)
        && s > e
    {
        return Err(SessionError::runtime(
            198,
            "start() may not be greater than end()",
        ));
    }

    // 5. Sort the data by `(panel_var, time_var)`. Black-box Stata 19.5: `if` and `in` count on the
    //    sorted data, which stay in memory after an error too.
    let mut work = session.dataset().clone();
    let number = |name: &str, row| match work.variable(name).map(|v| v.data().get_num(row)) {
        Some(Some(StataNum::Finite(value))) => value,
        _ => f64::NAN,
    };
    let panel_var = decl.panel_var.as_deref();
    let mut row_keys: Vec<(Option<f64>, f64, usize)> = (0..work.n_obs())
        .map(|row| {
            let panel = panel_var.map(|name| number(name, row));
            (panel, number(&decl.time_var, row), row)
        })
        .collect();
    row_keys.sort_by(|a, b| {
        let p_ord = match (a.0, b.0) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            _ => Ordering::Equal,
        };
        p_ord
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let perm: Vec<usize> = row_keys.iter().map(|x| x.2).collect();
    let sort_keys: Vec<String> = match &decl.panel_var {
        Some(p) => vec![p.clone(), decl.time_var.clone()],
        None => vec![decl.time_var.clone()],
    };
    if !perm.is_sorted() {
        work.permute_rows(&perm)?;
        session.skip_sort(perm.len());
    }
    work.set_sort_keys(sort_keys.clone());
    session.set_dataset(work.clone());
    let original = work.clone();

    let mut keep_mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    for (keep, (panel, time, _)) in keep_mask.iter_mut().zip(&row_keys) {
        *keep &= !time.is_nan() && !panel.is_some_and(f64::is_nan);
    }
    if !keep_mask.contains(&true) {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if windowed.is_none() {
        work.retain_rows(&keep_mask)?;
        let mut kept = keep_mask.iter();
        row_keys.retain(|_| kept.next() == Some(&true));
    }
    let n_work = work.n_obs();

    // Group sorted `work` indices by panel.
    struct PanelGroup {
        panel: Option<f64>,
        rows: Vec<(usize, f64)>,
    }
    let mut panels: Vec<PanelGroup> = Vec::new();
    for (new_idx, &(p, t, _)) in row_keys.iter().enumerate() {
        if windowed.is_some() && !keep_mask[new_idx] {
            continue;
        }
        let same_panel = panels.last().is_some_and(|pg| match (pg.panel, p) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        });
        if same_panel {
            panels.last_mut().unwrap().rows.push((new_idx, t));
        } else {
            panels.push(PanelGroup {
                panel: p,
                rows: vec![(new_idx, t)],
            });
        }
    }

    // 6. Build lightweight window descriptors `(panel_idx, ws, we, lo, hi)` across all panels
    //    (O(W) memory instead of materializing per-window row vectors, preventing quadratic RSS on
    //    `recursive`/`rrecursive` panels).
    let span = ((opts.window - 1) as f64) * delta;
    let step = (opts.stepsize as f64) * delta;
    let eps = 1e-9 * delta.max(1.0);

    struct WindowDesc {
        panel_idx: usize,
        ws: f64,
        we: f64,
        lo: usize,
        hi: usize,
    }
    let mut windows: Vec<WindowDesc> = Vec::new();
    for (panel_idx, pg) in panels.iter().enumerate() {
        let rows = &pg.rows;
        if rows.is_empty() {
            continue;
        }
        let t_min = rows.first().unwrap().1;
        let t_max = rows.last().unwrap().1;
        let p_start = user_start.unwrap_or(t_min);
        let p_end = user_end.unwrap_or(t_max);
        if p_start + span > p_end + eps {
            continue;
        }
        let mut k = 0usize;
        loop {
            let (ws, we) = if opts.recursive {
                (p_start, p_start + span + (k as f64) * step)
            } else if opts.rrecursive {
                (p_start + (k as f64) * step, p_end)
            } else {
                let s = p_start + (k as f64) * step;
                (s, s + span)
            };
            if opts.rrecursive {
                if ws > p_end - span + eps {
                    break;
                }
            } else if we > p_end + eps {
                break;
            }
            if windows.len() >= MAX_ROLLING_WINDOWS {
                return Err(SessionError::runtime(
                    198,
                    format!("rolling window count exceeds limit ({MAX_ROLLING_WINDOWS})"),
                ));
            }
            // Binary-search the sorted panel rows in `[ws - eps, we + eps]`.
            let lo = rows.partition_point(|&(_, t)| t < ws - eps);
            let hi = rows.partition_point(|&(_, t)| t <= we + eps);
            windows.push(WindowDesc {
                panel_idx,
                ws,
                we,
                lo,
                hi,
            });
            k += 1;
        }
    }

    if windows.is_empty() {
        return Err(SessionError::runtime(
            198,
            "observation numbers out of range",
        ));
    }

    // Pre-validate `reject()` syntax before mutating session state.
    if let Some(rej_expr) = opts.reject.as_deref() {
        crate::runtime::expr::parse_expr(rej_expr).map_err(|_| {
            SessionError::runtime(198, format!("reject() incorrectly specified: {rej_expr}"))
        })?;
    }

    // Execute probe, rolling windows, dataset assembly, and optional `saving()` inside a guarded
    // closure so ANY error path unconditionally restores BOTH `original` in memory AND the
    // caller's prior estimation results.
    let orig_est_snapshot = session.estimation_snapshot();
    let run_result: Result<StataDataset, SessionError> = (|| {
        // 7. Run `command` once on the full working sample (matching Stata 19.5) to validate the
        //    command and resolve `exp_list` (`_b`/`_se`, unnamed `_stat_<pos>`, or default `_b`).
        let prev_output = session.output_enabled();
        let (mut first_command, mut first_data) = (command.clone(), work.clone());
        if let Some(windowed) = &windowed
            && (if_expr.is_some() || in_range.is_some())
        {
            let rows = panels.iter().flat_map(|panel| &panel.rows);
            (first_command, first_data) = windowed.marked(&work, rows.map(|row| row.0))?;
        }
        session.set_dataset(first_data);
        if parsed_items.is_empty() {
            session.r_returns_mut().clear();
        }
        // Black-box Stata 19.5: an older model is gone before the first run.
        session.clear_estimation();
        session.set_output_enabled(opts.noisily && prev_output);
        let probe_res = run(session, &first_command);
        session.set_output_enabled(prev_output);
        probe_res?;

        // Validate `reject()` expression on the probe results (matching Stata 19.5 r(198)).
        if let Some(rej_expr) = opts.reject.as_deref() {
            let val = crate::runtime::expr::eval_scalar_expr(session, rej_expr).map_err(|_| {
                SessionError::runtime(198, format!("reject() incorrectly specified: {rej_expr}"))
            })?;
            if !matches!(val, StataScalar::Float(_) | StataScalar::Missing(_)) {
                return Err(SessionError::runtime(
                    198,
                    format!("reject() incorrectly specified: {rej_expr}"),
                ));
            }
        }

        let stats = group_stats(session, &parsed_items, false, None)?;

        // 8. Execute each rolling window, streaming row indices one window at a time.
        let mut out_panels: Vec<f64> = Vec::with_capacity(windows.len());
        let mut out_starts: Vec<f64> = Vec::with_capacity(windows.len());
        let mut out_ends: Vec<f64> = Vec::with_capacity(windows.len());
        let mut out_keep: Vec<KeepCell> = Vec::with_capacity(windows.len());
        let mut out_values: Vec<Option<Vec<f64>>> = Vec::with_capacity(windows.len());
        let mut idx_buf: Vec<usize> = Vec::new();
        let use_double = opts.saving.as_ref().is_some_and(|s| s.double);

        // The data that the command sees, their panel and their first row in `work`.
        let mut seen = (work.clone(), None, 0);
        for w in &windows {
            session.check_cancelled()?;
            let pg = &panels[w.panel_idx];
            let slice = &pg.rows[w.lo..w.hi];
            out_panels.push(pg.panel.unwrap_or(f64::NAN));
            out_starts.push(w.ws);
            out_ends.push(w.we);
            if let Some((ref kvar, use_start, _, _)) = keep_resolved {
                let edge_row = if use_start {
                    slice.first().map(|&(r, _)| r)
                } else {
                    slice.last().map(|&(r, _)| r)
                };
                out_keep.push(extract_keep_cell(&work, kvar, edge_row));
            }

            if slice.is_empty() {
                out_values.push(None);
                continue;
            }

            idx_buf.clear();
            idx_buf.extend(slice.iter().map(|&(r, _)| r));
            let mut window_command = None;
            if let Some(windowed) = &windowed {
                if windowed.sees == Sees::Panel && pg.panel.is_some() && seen.1 != Some(w.panel_idx)
                {
                    let of_panel = |row: &usize| row_keys[*row].0 == pg.panel;
                    let before = (0..slice[0].0).rev().take_while(&of_panel).count();
                    let first = slice[0].0 - before;
                    let rows = (first..n_work).take_while(of_panel).collect();
                    let mut data = work.select_rows_when_read(rows)?;
                    data.set_sort_keys(sort_keys.clone());
                    seen = (data, Some(w.panel_idx), first);
                }
                let (text, data) = windowed.marked(&seen.0, idx_buf.iter().map(|r| r - seen.2))?;
                window_command = Some(text);
                session.set_dataset(data);
            } else {
                let mut win_ds = work.select_rows_when_read(idx_buf.clone())?;
                win_ds.set_sort_keys(sort_keys.clone());
                session.set_dataset(win_ds);
            }
            session.r_returns_mut().clear();
            session.e_returns_mut().clear();
            session.set_output_enabled(opts.noisily && prev_output);
            let res = run(session, window_command.as_ref().unwrap_or(&command));
            session.set_output_enabled(prev_output);

            match res {
                Ok(()) => {
                    let rejected = if let Some(expr) = opts.reject.as_deref() {
                        match crate::runtime::expr::eval_scalar_expr(session, expr) {
                            Ok(StataScalar::Float(x)) => x != 0.0,
                            Ok(StataScalar::Missing(_)) => false,
                            _ => {
                                return Err(SessionError::runtime(
                                    198,
                                    format!("reject() incorrectly specified: {expr}"),
                                ));
                            }
                        }
                    } else {
                        false
                    };
                    if rejected {
                        out_values.push(None);
                    } else {
                        let vals: Vec<f64> = evaluate_stats(session, &stats)
                            .into_iter()
                            .map(|v| {
                                if !v.is_finite() {
                                    f64::NAN
                                } else if use_double {
                                    v
                                } else {
                                    f64::from(v as f32)
                                }
                            })
                            .collect();
                        out_values.push(Some(vals));
                    }
                }
                Err(err) if err.ends_repetitions() => {
                    return Err(err);
                }
                Err(_) => {
                    out_values.push(None);
                }
            }
        }

        // 9. Assemble the output dataset.
        let n_out = windows.len();
        let mut out_ds = StataDataset::new();
        out_ds.set_obs(n_out)?;
        let own = &command[split_prefixes(session, &command).0..];
        let cmdname = canonical_bootstrap_cmdname(split_command_word(own).0);
        out_ds.set_dataset_label(Some(format!("rolling: {cmdname}")));

        if let Some(pvar_name) = &decl.panel_var {
            let p_storage = if use_double {
                StataStorageType::Double
            } else {
                panel_storage.unwrap_or(StataStorageType::Float)
            };
            let p_var = StataVariable::with_metadata(
                pvar_name.clone(),
                None,
                panel_fmt.clone().unwrap_or_default(),
                None,
                f64_to_column(p_storage, &out_panels),
            );
            out_ds.add_variable(p_var)?;
        }

        let start_var = StataVariable::with_metadata(
            "start",
            None,
            time_fmt.clone(),
            None,
            f64_to_column(time_storage, &out_starts),
        );
        out_ds.add_variable(start_var)?;

        let end_var = StataVariable::with_metadata(
            "end",
            None,
            time_fmt,
            None,
            f64_to_column(time_storage, &out_ends),
        );
        out_ds.add_variable(end_var)?;

        if let Some((_, _, k_storage, k_fmt)) = &keep_resolved {
            let col = if k_storage.is_string() {
                let cells: Vec<&[u8]> = out_keep
                    .iter()
                    .map(|c| match c {
                        KeepCell::Str(b) => b.as_slice(),
                        KeepCell::Num(_) => &[],
                    })
                    .collect();
                let max_len = cells.iter().map(|b| b.len()).max().unwrap_or(1).max(1);
                let max_fixed = usize::from(crate::dataset::MAX_FIXED_STR_WIDTH);
                if max_len <= max_fixed {
                    let width = max_len.max(match k_storage {
                        StataStorageType::Str(w) => *w as usize,
                        _ => 1,
                    });
                    let width = width.min(max_fixed);
                    ColumnData::Str(FixedStrColumn::from_bytes_iter(
                        width as u16,
                        cells.iter().copied(),
                    ))
                } else {
                    ColumnData::StrL(
                        cells
                            .into_iter()
                            .map(|b| match std::str::from_utf8(b) {
                                Ok(s) => StrLValue::Text(s.to_string()),
                                Err(_) => StrLValue::Binary(b.to_vec()),
                            })
                            .collect(),
                    )
                }
            } else {
                let nums: Vec<f64> = out_keep
                    .iter()
                    .map(|c| match c {
                        KeepCell::Num(v) => *v,
                        KeepCell::Str(_) => f64::NAN,
                    })
                    .collect();
                let st = if use_double {
                    StataStorageType::Double
                } else {
                    StataStorageType::Float
                };
                f64_to_column(st, &nums)
            };
            let date_var = StataVariable::with_metadata(
                "date",
                None,
                if k_storage.is_string() {
                    String::new()
                } else {
                    k_fmt.clone()
                },
                None,
                col,
            );
            out_ds.add_variable(date_var)?;
        }

        let stat_storage = if use_double {
            StataStorageType::Double
        } else {
            StataStorageType::Float
        };
        for (j, stat) in stats.iter().enumerate() {
            let col_vals: Vec<f64> = out_values
                .iter()
                .map(|row| {
                    row.as_ref()
                        .and_then(|vals| vals.get(j).copied())
                        .unwrap_or(f64::NAN)
                })
                .collect();
            let v = StataVariable::with_metadata(
                stat.var.clone(),
                Some(stat_var_label(stat)),
                "",
                None,
                f64_to_column(stat_storage, &col_vals),
            );
            out_ds.add_variable(v)?;
        }

        // 10. Persist `saving()`.
        if let Some(save_spec) = &opts.saving {
            save_rolling_dataset(session, save_spec, &out_ds)?;
        }
        Ok(out_ds)
    })();

    let out_ds = match run_result {
        Ok(ds) => ds,
        Err(err) => {
            session.set_dataset(original);
            session.restore_estimation_snapshot(orig_est_snapshot);
            return Err(err);
        }
    };

    if opts.clear || opts.saving.is_none() {
        session.set_dataset(out_ds);
    } else {
        session.set_dataset(original);
    }
    session.r_returns_mut().clear();
    session.clear_estimation();
    Ok(())
}
