//! Postestimation `predict [type] newvar [if] [in] [, xb stdp residuals score d xbd pr mu]`.

use std::cell::LazyCell;
use std::collections::HashMap;
use std::ops::Range;

use crate::commands::{
    RowSelection, eval_row_mask, eval_row_selection, extract_if_in, is_valid_stata_varname,
    parse_options, split_options,
};
use crate::dataset::{
    ColumnData, FxBuildHasher, PackedCol, StataNum, StataStorageType, StataValue, StataVariable,
};
use crate::estimation::factor::{DesignRows, UnseenLevelPolicy};
use crate::estimation::ml_common::abbrev;
use crate::estimation::ols_direct::terms_by_variance;
use crate::estimation::result::{
    AbsorbedFeRows, AregSampleSignature, EstimationResult, PredictionLink, UNSCALED_INVERSE,
};
use crate::estimation::xb_rows::{OffsetRows, XbRows};
use crate::runtime::ado_loader::{OptionToken, has_ado_on_path, split_option_tokens};
use crate::runtime::expr::{eval_expr, parse_expr};
use crate::session::{MatrixCell, SessionError, StataMissing, StataSession};

/// `equation()` among the options of `predict`, and the other options.
fn split_equation(options: &str) -> Result<(Option<String>, String), SessionError> {
    let (mut equation, mut others) = (None, Vec::new());
    for OptionToken { raw, name, arg } in split_option_tokens(options) {
        match arg.filter(|_| abbrev(&name, "equation", 2)) {
            Some(own) if equation.is_none() => equation = Some(own),
            Some(_) => return Err(SessionError::syntax("equation() given twice")),
            None => others.push(raw),
        }
    }
    Ok((equation, others.join(" ")))
}

/// The columns of `e(b)` that `equation()` stands for: `#2`, a name, or the first equation.
///
/// Black-box: r(198) if no equation has a name, and a free parameter (`/lnalpha`) is an equation.
fn equation_columns(
    stripes: &[(String, String)],
    equation: &str,
) -> Result<Range<usize>, SessionError> {
    let equation = equation.trim();
    let unnamed = |(own, _): &(String, String)| matches!(own.as_str(), "" | "_");
    if equation.contains(',') || stripes.iter().all(unnamed) {
        return Err(SessionError::syntax("equation() invalid"));
    }
    let mut all: Vec<Range<usize>> = Vec::new();
    for (at, (own, _)) in stripes.iter().enumerate() {
        match all.last_mut() {
            Some(last) if own != "/" && stripes[last.start].0 == *own => last.end = at + 1,
            _ => all.push(at..at + 1),
        }
    }
    let found = match equation.strip_prefix('#') {
        Some(number) => all.get(number.parse::<usize>().unwrap_or(0).wrapping_sub(1)),
        None if equation.is_empty() => all.first(),
        None => all.iter().find(|own| stripes[own.start].0 == equation),
    };
    let missing = || SessionError::runtime(303, format!("equation {equation} not found"));
    found.cloned().ok_or_else(missing)
}

/// `predict [type] newvar [if] [in] [, xb | stdp]` with no estimation command behind `e()`,
/// only a posted `e(b)` (and optionally `e(V)`, e.g. `_qreg`, `ereturn post b V`): the linear
/// prediction `x'b` or standard error `sqrt(x' V x)` over the variables named by the columns
/// of `e(b)` (`_cons` is the intercept). Black-box Stata 19.5: the default type is `float`,
/// observations outside `if` / `in` or with a missing regressor are missing, `stdp` without
/// `e(V)` is r(321), and the default statistic is that of the program named in `e(predict)`.
/// `equation()` picks another equation than the first one. The linear prediction adds the variable
/// or expression in `e(offset)`, else in `e(offset#)` of its equation, unless `nooffset` is there.
/// `inner` is `_predict`, which does not look at `e(predict)`.
fn predict_from_eb(
    session: &mut StataSession,
    rest: &str,
    inner: bool,
) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (equation, opts_raw) = split_equation(opts_raw)?;
    let mut assumed = true;
    let mut want_stdp = false;
    let mut chosen = false;
    let (mut has_offset, mut has_label) = (true, true);
    let (mut offsets, mut labels) = (0, 0);
    for opt in split_option_tokens(&opts_raw) {
        if opt.arg.is_some() {
            return Err(SessionError::syntax(format!(
                "option {} takes no argument on predict",
                opt.name
            )));
        }
        match opt.name.as_str() {
            name if name.contains(char::is_uppercase) => {
                return Err(SessionError::option_not_allowed(name));
            }
            name if name == "xb" || abbrev(name, "index", 2) => {
                if chosen {
                    return Err(SessionError::syntax(
                        "predict accepts at most one statistic option",
                    ));
                }
                assumed = false;
                chosen = true;
            }
            name if abbrev(name, "nooffset", 5) => (has_offset, offsets) = (false, offsets + 1),
            name if abbrev(name, "offset", 3) => offsets += 1,
            name if abbrev(name, "nolabel", 5) => (has_label, labels) = (false, labels + 1),
            name if abbrev(name, "label", 3) => labels += 1,
            "stdp" => {
                if chosen {
                    return Err(SessionError::syntax(
                        "predict accepts at most one statistic option",
                    ));
                }
                if session.e_returns().get_matrix("V").is_none() {
                    return Err(SessionError::runtime(
                        321,
                        "requested action not valid after most recent estimation command",
                    ));
                }
                assumed = false;
                want_stdp = true;
                chosen = true;
            }
            other => {
                return Err(SessionError::not_implemented(format!(
                    "predict, {other} after e(b)-only results"
                )));
            }
        }
    }
    if offsets.max(labels) > 1 {
        let text = "only one of offset and nooffset, and one of label and nolabel, is allowed";
        return Err(SessionError::syntax(text));
    }
    let e = session.e_returns();
    let program = e.get_macro("predict").filter(|_| !inner);
    let program = program.unwrap_or_default();
    if labels > 0 && !program.is_empty() {
        let what = format!("predict, label or nolabel by {program}");
        return Err(SessionError::not_implemented(what));
    }
    let own_cmd = match program {
        "factor_p" => Some("factor"),
        "gmm_p" => Some("gmm"),
        "pca_p" => Some("pca"),
        "sem_p" => Some("sem"),
        "xtabond_p" => Some("xtabond"),
        _ => None,
    };
    if own_cmd.is_some() && e.get_macro("cmd") != own_cmd {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    let refused = match program {
        // These need the other results or the parameters of their own model.
        "factor_p" | "meglm_p" | "mlogit_p" | "mprobit_p" | "pca_p" | "sem_p" | "stcox_p"
        | "streg_p" | "teffects_p" => true,
        "glim_p" => !want_stdp,
        "mixed_p" => e.get_macro("ivars").is_none(),
        "xtmelogit_p" => assumed || e.get_macro("ivars").is_none(),
        "bipr_p" | "heckprobit_p" => {
            let b = e.get_matrix("b");
            assumed || b.is_some_and(|b| b.col_stripes.iter().all(|(eq, _)| eq != "/"))
        }
        // So do the default statistics of these.
        "clogit_p" | "ologit_p" | "oprobi_p" | "ppmlhdfe_p" | "xtgee_p" | "xtlogit_fe_p"
        | "zip_p" => assumed,
        "reg3_p" => {
            let b = e.get_matrix("b").and_then(|b| b.col_stripes.first());
            assumed && b.is_some_and(|(eq, _)| eq.is_empty())
        }
        _ => equation.is_some() && !program.is_empty(),
    };
    if refused {
        return Err(SessionError::not_implemented(format!(
            "predict by {program} from these parameters"
        )));
    }
    let count = assumed
        && matches!(
            program,
            "gnbreg_p" | "nbreg_p" | "poisso_p" | "tnbreg_p" | "ztp_p"
        );
    let (target, if_expr, in_range) = extract_if_in(main)?;
    let words: Vec<&str> = target.split_whitespace().collect();
    let (storage, name) = match words.as_slice() {
        [ty] if StataStorageType::parse(ty).is_some() => {
            return Err(SessionError::runtime(103, "too few variables specified"));
        }
        [name] => (session.default_numeric_type(), *name),
        [ty, name] if StataStorageType::parse(ty).is_some() => {
            (parse_numeric_storage_type(ty)?, *name)
        }
        [ty, _, _, ..] if StataStorageType::parse(ty).is_some() => {
            return Err(SessionError::runtime(
                101,
                "predict: only one new variable allowed",
            ));
        }
        [_, _, ..] => {
            return Err(SessionError::runtime(103, "too many variables specified"));
        }
        _ => return Err(SessionError::syntax("predict [type] newvar")),
    };
    if !is_valid_stata_varname(name) {
        return Err(SessionError::runtime(198, format!("{name} invalid name")));
    }
    if session.dataset().variable(name).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("{name} already defined"),
        ));
    }
    // Black-box: `predict` without a program behind it has the plain label.
    let fitted = assumed && !program.is_empty();
    let b = session.e_returns().get_matrix("b").cloned().expect("e(b)");
    let first_eq = b.col_stripes.iter().map(|(eq, _)| eq);
    let k_eq = first_eq.take_while(|eq| **eq == b.col_stripes[0].0).count();
    let own = match &equation {
        Some(equation) => equation_columns(&b.col_stripes, equation)?,
        None if b.col_stripes[0].0 == "/" => 0..1,
        None => 0..k_eq,
    };
    let v_mat = if want_stdp {
        let v = session
            .e_returns()
            .get_matrix("V")
            .cloned()
            .ok_or_else(|| {
                SessionError::runtime(
                    321,
                    "requested action not valid after most recent estimation command",
                )
            })?;
        if v.rows != b.cols || v.cols != b.cols {
            return Err(SessionError::runtime(
                321,
                "e(V) dimensions do not match e(b)",
            ));
        }
        Some(v)
    } else {
        None
    };
    let mut names = Vec::with_capacity(own.len());
    for (eq, term) in &b.col_stripes[own.clone()] {
        names.push(if eq == "/" { "_cons" } else { term.as_str() });
    }
    let columns = super::postest::coefficient_columns(session, &names)?;
    let coefs: Vec<f64> = (b.values[own.clone()].iter())
        .map(|cell| match cell {
            MatrixCell::Finite(value) => *value,
            MatrixCell::Missing(_) => 0.0,
        })
        .collect();
    let starts = |at: &usize| {
        let (eq, before) = (&b.col_stripes[*at].0, &b.col_stripes[*at - 1].0);
        eq == "/" || eq != before
    };
    let number = 1 + (1..=own.start).filter(starts).count();
    let macros = ["offset".to_string(), format!("offset{number}")];
    let texts = (macros.iter()).filter_map(|name| session.e_returns().get_macro(name));
    let mut texts = texts.map(str::trim).filter(|text| !text.is_empty());
    let offset = texts.next().filter(|_| has_offset);
    // A variable that is gone is an error, also for `stdp` and where `if` leaves no row.
    let bare = |text| str::strip_prefix(text, "ln(").and_then(|rest| rest.strip_suffix(')'));
    let variable = offset.map(|text| bare(text).unwrap_or(text).trim());
    if let Some(name) = variable.filter(|name| is_valid_stata_varname(name))
        && session.dataset().n_obs() == 0
        && session.dataset().variable(name).is_none()
    {
        let text = format!("variable {name} not found");
        return Err(SessionError::runtime(111, text));
    }
    let offset = offset.map(parse_expr).transpose()?;
    if let Some(offset) = offset.as_ref().filter(|_| session.dataset().n_obs() > 0) {
        eval_expr(offset, session, Some(0))?;
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let k = columns.len();
    let v_flat: Option<Vec<f64>> = v_mat.map(|v| {
        (0..k * k)
            .map(|cell| (own.start + cell % k, own.start + cell / k))
            .map(|(row, col)| match v.values[row * v.cols + col] {
                crate::session::MatrixCell::Finite(x) => x,
                _ => 0.0,
            })
            .collect()
    });
    let values: Vec<Option<f64>> = (0..ds.n_obs())
        .map(|row| {
            if !mask[row] {
                return None;
            }
            if let Some(vf) = &v_flat {
                let x: Option<Vec<f64>> = columns.iter().map(|x| x.value(ds, row)).collect();
                return quad_form_sqrt(&x?, vf);
            }
            let mut xb = 0.0;
            for (column, coef) in columns.iter().zip(&coefs) {
                xb += coef * column.value(ds, row)?;
            }
            if let Some(offset) = &offset {
                match eval_expr(offset, session, Some(row)) {
                    Ok(StataValue::Numeric(StataNum::Finite(value))) => xb += value,
                    _ => return None,
                }
            }
            Some(if count { xb.exp() } else { xb })
        })
        .collect();
    let label = if !has_label {
        ""
    } else if want_stdp {
        "S.E. of the prediction"
    } else if count {
        "Predicted number of events"
    } else if fitted {
        "Fitted values"
    } else {
        "Linear prediction"
    };
    add_prediction_variable(session, name, storage, &values, label)?;
    if count {
        session.write_output_line("(option n assumed; predicted number of events)");
    } else if fitted {
        session.write_output_line("(option xb assumed; fitted values)");
    }
    Ok(())
}

/// `_predict [type] newvar [if] [in] [, xb index stdp nooffset nolabel equation()]`: the linear
/// prediction from `e(b)`, for the `predict` command of a program.
pub fn exec_inner_predict(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    if session.e_returns().get_matrix("b").is_none() {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    if split_options(rest).0.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    predict_from_eb(session, rest, true)
}

/// An option that `_pred_se` takes once: one of the program (`OPtion`, `noOPtion`, `OP(string)`),
/// or one of its own.
struct OwnOption {
    name: String,
    /// The length of the shortest form.
    shortest: usize,
    /// It starts with a small `no`.
    has_no: bool,
    has_arg: bool,
    is_own: bool,
}

impl OwnOption {
    /// `noFOO` also takes `foo`, and `FOO` of a program also takes `nofoo`.
    fn takes(&self, typed: &str, has_arg: bool) -> bool {
        let (name, least) = (self.name.as_str(), self.shortest);
        let other = match typed.strip_prefix("no") {
            _ if has_arg => false,
            _ if self.has_no => abbrev(typed, &name[2..], least - 2),
            Some(typed) => self.is_own && abbrev(typed, name, least),
            None => false,
        };
        self.has_arg == has_arg && (abbrev(typed, name, least) || other)
    }
}

/// `_pred_se "OWN OPtions" [type] newvar [if] [in] [, options]`, the first step of the `predict`
/// command of many programs. `xb` and `stdp` make the variable, with 1 in `s(done)`. Otherwise
/// `s()` hands back what was typed. An own option has its shortest form in capitals.
pub fn exec_pred_se(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.s_returns_mut().clear();
    let rest = rest.trim();
    let quoted = match rest.strip_prefix("`\"") {
        Some(rest) => rest.split_once("\"'"),
        None => (rest.strip_prefix('"')).and_then(|rest| rest.split_once('"')),
    };
    let Some((own, typed)) = quoted else {
        return Err(SessionError::syntax("list of options not in quotes"));
    };
    let mut own = split_option_tokens(own);
    if own.iter().any(|option| option.name == "no") {
        return Err(SessionError::runtime(197, "invalid syntax"));
    }
    // Capitals, then small letters, and before them perhaps a `no`. No option fits another name.
    own.retain(|OptionToken { name, arg, .. }| {
        let negated = name
            .strip_prefix("no")
            .filter(|rest| rest.starts_with(char::is_uppercase));
        let letters = negated
            .unwrap_or(name)
            .trim_start_matches(char::is_uppercase);
        !(letters.contains(char::is_uppercase) || negated.is_some() && arg.is_some())
    });
    let own = own.into_iter().map(|OptionToken { name, arg, .. }| {
        let small = if name.starts_with("no") { 2 } else { 0 };
        let is_small = |c: char| !c.is_uppercase();
        let capitals = name[small..].find(is_small).filter(|n| *n > 0);
        OwnOption {
            shortest: capitals.map_or(name.len(), |n| small + n),
            has_no: small > 0,
            has_arg: arg.is_some(),
            is_own: true,
            name: name.to_ascii_lowercase(),
        }
    });
    let linear = [
        ("xb", 2),
        ("index", 2),
        ("stdp", 4),
        ("nolabel", 5),
        ("nooffset", 5),
    ];
    let mut open: Vec<OwnOption> = own.collect();
    open.extend(linear.map(|(name, shortest)| OwnOption {
        shortest,
        has_no: name.starts_with("no"),
        has_arg: false,
        is_own: false,
        name: name.to_string(),
    }));
    let (main, options) = split_options(typed);
    if super::sample::extract_weight_clause(main)?.1.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (target, if_expr, in_range) = extract_if_in(main)?;
    let words: Vec<&str> = target.split_whitespace().collect();
    let (storage, name) = match words[..] {
        [name] => ("", name),
        [storage, name] => (storage, name),
        [] => {
            let text = "'' found where varname expected";
            return Err(SessionError::runtime(7, text));
        }
        _ => return Err(SessionError::syntax("too many variables specified")),
    };
    if !is_valid_stata_varname(name) {
        return Err(SessionError::runtime(198, format!("{name} invalid name")));
    }
    if session.dataset().variable(name).is_some() {
        let text = format!("variable {name} already defined");
        return Err(SessionError::runtime(110, text));
    }
    eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let (mut own_option, mut is_linear) = (None, false);
    for OptionToken { name, arg, .. } in split_option_tokens(options) {
        // What is typed takes the first option that fits and that is still open.
        let Some(at) = open.iter().position(|own| own.takes(&name, arg.is_some())) else {
            return Err(SessionError::option_not_allowed(&name));
        };
        let taken = open.remove(at);
        let is_offset = abbrev(&name, "nooffset", 5) || abbrev(&name, "offset", 3);
        let is_label = abbrev(&name, "nolabel", 5) || abbrev(&name, "label", 3);
        if !taken.is_own {
            is_linear |= !is_offset;
        } else if !is_offset && !is_label {
            // The others go with `xb` and `stdp`, also as own options.
            own_option.get_or_insert(name);
        }
    }
    let mut results = vec![("done", if is_linear { "1" } else { "0" })];
    if is_linear {
        if let Some(name) = own_option {
            return Err(SessionError::option_not_allowed(&name));
        }
        exec_inner_predict(session, typed)?;
    } else {
        let after = typed.trim_start()[storage.len()..].trim_start();
        let after = after[name.len()..].trim_end();
        results.extend([("typ", storage), ("varn", name), ("rest", after)]);
    }
    for (name, value) in results.into_iter().filter(|(_, value)| !value.is_empty()) {
        session.s_returns_mut().set_macro(name, value);
    }
    Ok(())
}

/// The program that `predict` runs: the one that a user's command named in `e(predict)`. The
/// commands that are built in here come with their own `predict`.
pub(crate) fn program_of_predict(session: &StataSession) -> Option<String> {
    let name = session.e_returns().get_macro("predict")?.trim();
    // `bootstrap` keeps the results of a user's command as a model. A kept `margins` is only put back
    // where there is no such program: `may_be_kept` asks.
    let is_built_in = |model: &&EstimationResult| !session.has_program_for(&model.cmd);
    let model = session.active_estimation().filter(is_built_in);
    let own = model.and_then(|model| model.macros.get("predict"));
    let is_other = own.is_none_or(|own| own != name);
    (is_other && (session.program(name).is_some() || has_ado_on_path(session, name)))
        .then(|| name.to_string())
}

/// The error variance of a linear fit and the residual sum of squares that belongs to it.
///
/// `rss / df_r` is exact where `e(rmse)^2` is rounded, so that `1 - h == 0` holds on rows of unit
/// leverage. After `regress, mse1` Stata 19.5 (black-box) goes by `e(rmse)`, which is 1, and so it
/// does with fractional iweights, where `e(df_r)` rests on the whole part of their sum.
fn error_variance(est: &crate::estimation::result::EstimationResult) -> (f64, f64) {
    let get = |name: &str| match est.scalars.get(name) {
        Some(crate::session::StataScalar::Float(value)) if value.is_finite() => *value,
        _ => f64::NAN,
    };
    let (rss, df_r, rmse) = (get("rss"), get("df_r"), get("rmse"));
    let is_whole = || (rss / df_r / (rmse * rmse) - 1.0).abs() < 1e-12;
    let has_iweights = est
        .macros
        .get("wtype")
        .is_some_and(|wtype| wtype == "iweight");
    if est.cmd == "regress" && rmse == 1.0 {
        (1.0, df_r)
    } else if has_iweights && rmse > 0.0 && !is_whole() {
        (rmse * rmse, rss)
    } else if rss.is_finite() && df_r > 0.0 {
        (rss / df_r, rss)
    } else {
        (rmse * rmse, rss)
    }
}

/// Up to this number of values that are not zero in a row one element of `V x` after the other is
/// faster.
const FEW: usize = 10;

/// Compute the quadratic form `q = x' V x` for a `k`-vector `x` and a `k × k` covariance matrix
/// whose columns follow each other in `v_columns` (`None` if dimensions mismatch or non-finite).
fn quad_form_value(x: &[f64], v_columns: &[f64]) -> Option<f64> {
    let k = x.len();
    if v_columns.len() != k * k {
        return None;
    }
    let used = (0..k).filter(|&b| x[b] != 0.0);
    if k <= FEW {
        return quad_form_of(x, v_columns, used);
    }
    let mut entries = Vec::with_capacity(k);
    entries.extend(used);
    if entries.len() <= FEW.max(k / 8) {
        return quad_form_of(x, v_columns, entries.iter().copied());
    }
    // All elements take a column together; each one adds its products in the same order.
    let mut vx = vec![0.0f64; k];
    rustata_mata::wide::wide(
        #[inline(always)]
        || {
            for (&xb, column) in x.iter().zip(v_columns.chunks_exact(k)) {
                if xb != 0.0 {
                    for (sum, v) in vx.iter_mut().zip(column) {
                        *sum += v * xb;
                    }
                }
            }
        },
    );
    let q = entries.iter().fold(0.0f64, |q, &a| q + x[a] * vx[a]);
    q.is_finite().then_some(q)
}

/// `x' V x` over the entries `used` of `x`, one element of `V x` after the other.
fn quad_form_of(
    x: &[f64],
    v_columns: &[f64],
    used: impl Iterator<Item = usize> + Clone,
) -> Option<f64> {
    let element = |a: usize| {
        let products = used.clone().map(|b| v_columns[b * x.len() + a] * x[b]);
        products.fold(0.0f64, |sum, product| sum + product)
    };
    let q = used.clone().fold(0.0f64, |q, a| q + x[a] * element(a));
    q.is_finite().then_some(q)
}

/// The rows of a design for a loop that needs quadratic forms with them.
struct FormRows<'a> {
    est: &'a EstimationResult,
    session: &'a StataSession,
    /// What reads only the columns that are not zero. `None` for designs that have to be evaluated.
    blocks: Option<XbRows<'a>>,
    rows: Option<DesignRows<'a>>,
    is_started: bool,
    are_far_apart: bool,
    x: FormRow,
}

/// A row of a design.
struct FormRow {
    all: Vec<f64>,
    /// The columns that are not zero, with their values, in order.
    found: Vec<(usize, f64)>,
    /// Whether the coefficients are finite, so that the other columns add nothing to `x' b`.
    are_finite: bool,
}

impl<'a> FormRows<'a> {
    /// `rows` are those that the loop reads, `None` for most rows of the data.
    fn new(est: &'a EstimationResult, session: &'a StataSession, rows: Option<&[usize]>) -> Self {
        Self {
            est,
            session,
            blocks: None,
            rows: None,
            is_started: false,
            are_far_apart: rows.is_some_and(are_far_apart),
            x: FormRow {
                all: Vec::new(),
                found: Vec::new(),
                are_finite: est.b.iter().all(|b| b.is_finite()),
            },
        }
    }

    /// `None` when the row evaluates to missing.
    fn get(&mut self, row: usize) -> Result<Option<&FormRow>, SessionError> {
        let (design, x) = (&self.est.design, &mut self.x);
        if !self.is_started {
            self.is_started = true;
            let data = self.session.dataset();
            let blocks =
                (!self.are_far_apart).then(|| XbRows::new(design, data, &self.est.b, true));
            self.blocks = blocks.filter(XbRows::is_in_blocks);
            if self.blocks.is_none() {
                self.rows = Some(design.rows(data));
            }
            x.all = vec![0.0; design.columns.len()];
        }
        if let Some(blocks) = &mut self.blocks {
            for (column, _) in &x.found {
                x.all[*column] = 0.0;
            }
            if !blocks.nonzeros(row, &mut x.found)? {
                return Ok(None);
            }
            for (column, value) in &x.found {
                x.all[*column] = *value;
            }
            return Ok(Some(x));
        }
        let rows = self.rows.as_mut().expect("one of the two readers");
        let Some(all) = rows.get(row)? else {
            return Ok(None);
        };
        x.all.copy_from_slice(all);
        x.found.clear();
        let nonzeros = all.iter().copied().enumerate().filter(|(_, x)| *x != 0.0);
        x.found.extend(nonzeros);
        Ok(Some(x))
    }
}

impl FormRow {
    /// [`quad_form_value`].
    fn quad_form(&self, v_columns: &[f64]) -> Option<f64> {
        let k = self.all.len();
        if v_columns.len() != k * k {
            return None;
        }
        if k > FEW && self.found.len() > FEW.max(k / 8) {
            return quad_form_value(&self.all, v_columns);
        }
        let element = |a: usize| {
            let products = self.found.iter().map(|&(b, x)| v_columns[b * k + a] * x);
            products.fold(0.0f64, |sum, product| sum + product)
        };
        let q = (self.found.iter()).fold(0.0f64, |q, &(a, x)| q + x * element(a));
        q.is_finite().then_some(q)
    }

    /// `x' b`.
    fn xb(&self, b: &[f64]) -> f64 {
        if self.are_finite && b.len() == self.all.len() {
            return self.found.iter().map(|&(c, x)| x * b[c]).sum();
        }
        self.all.iter().zip(b).map(|(x, b)| x * b).sum()
    }
}

/// Returns `None` if `q = x' V x` is negative or non-finite (matching black-box Stata 19.5
/// where `sqrt(negative)` becomes `.`, while `q == 0.0` produces `0.0`).
fn quad_form_sqrt(x: &[f64], v_columns: &[f64]) -> Option<f64> {
    let q = quad_form_value(x, v_columns)?;
    (q >= 0.0).then(|| q.sqrt())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PredictStat {
    Xb,
    Stdp,
    Residuals,
    Rstandard,
    Rstudent,
    Hat,
    Leverage,
    Cooksd,
    Score,
    Response,
    FixedEffectsD,
    Xbd,
    Eta,
    Pr,
    Mu,
    Stdr,
    Stdf,
    Dfits,
    Welsch,
    Covratio,
    Dfbeta,
}

impl PredictStat {
    /// The option of a residual or influence statistic, which needs `e(V)` and `e(rmse)`.
    fn residual_option(self) -> Option<&'static str> {
        Some(match self {
            PredictStat::Cooksd => "cooksd",
            PredictStat::Rstandard => "rstandard",
            PredictStat::Rstudent => "rstudent",
            PredictStat::Hat => "hat",
            PredictStat::Leverage => "leverage",
            PredictStat::Stdr => "stdr",
            PredictStat::Stdf => "stdf",
            _ if self.is_influence() => "dfits",
            _ => return None,
        })
    }

    /// Statistics that Stata gives after `regress` only, and only inside the estimation sample.
    fn is_influence(self) -> bool {
        matches!(
            self,
            PredictStat::Dfits | PredictStat::Welsch | PredictStat::Covratio | PredictStat::Dfbeta
        )
    }
}

/// The column of `e(b)` that `dfbeta(name)` names, with its name there (black-box Stata 19.5).
fn dfbeta_column(session: &StataSession, name: &str) -> Result<(usize, String), SessionError> {
    if name.split_whitespace().count() != 1 || name.starts_with("i.") {
        return Err(SessionError::runtime(103, "dfbeta() takes one variable"));
    }
    let b = session.e_returns().get_matrix("b");
    let stripes = b.map_or(&[][..], |b| b.col_stripes.as_slice());
    let options = super::postest::CoefLookupOpts {
        default_first_eq_only: true,
        allow_abbrev: true,
        strict_omit: false,
    };
    super::postest::find_coef_in_stripes(stripes, None, name, options)
        .filter(|&column| stripes[column].1 != "_cons")
        .map(|column| (column, stripes[column].1.clone()))
        .ok_or_else(|| SessionError::runtime(111, format!("{name} not found in the model")))
}

/// Execute `predict [type] newvar [if] [in] [, xb stdp residuals score res d xbd eta pr mu]`.
pub fn exec_predict(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    if session.has_old_dates() && reads_own_dates(session, rest) {
        return session.with_own_dates(|session| predict_by_model(session, rest, false));
    }
    predict_by_model(session, rest, false)
}

/// Whether `predict` reads the dates in its `if` by its own version, not by that of the caller.
/// Black-box Stata 19.5 under `version 9`, with the options of about 60 estimation commands.
fn reads_own_dates(session: &StataSession, rest: &str) -> bool {
    let options = split_option_tokens(split_options(rest).1);
    let given = |names: &[&str]| options.iter().any(|own| names.contains(&own.name.as_str()));
    match session.e_returns().get_macro("cmd").unwrap_or_default() {
        "cox" | "gmm" | "ivregress" | "meglm" | "sem" | "xtmelogit" | "xtologit" => true,
        "fracreg" => !options.iter().any(|own| abbrev(&own.name, "scores", 2)),
        "tnbreg" => !given(&["xb", "stdp"]),
        "xtlogit" | "xtprobit" => given(&["pr"]),
        _ => false,
    }
}

/// [`exec_predict`]. Black-box Stata 19.5: `equation()` predicts `all_rows`, also those that a
/// perfect predictor took out of the estimation.
fn predict_by_model(
    session: &mut StataSession,
    rest: &str,
    all_rows: bool,
) -> Result<(), SessionError> {
    // `mean`, `margins, post`, `nlcom, post`, and the like leave nothing to predict from. Results a
    // program posts under one of these names do, unless they say so too.
    if session.e_returns().get_macro("predict") == Some("_no_predict") {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    let active = session
        .active_estimation()
        .filter(|est| est.macros.get("predict").map(String::as_str) != Some("_no_predict"));
    let Some(mut est) = active.cloned() else {
        if session.e_returns().get_matrix("b").is_some() {
            return predict_from_eb(session, rest, false);
        }
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    if all_rows {
        for column in &mut est.design.columns {
            column.drops_predicted_obs = false;
        }
    }
    // Black-box Stata 19.5: `ereturn post b, noclear` keeps the model but drops `e(V)`, after
    // which every standard-error statistic (`stdp`, `stddp`, `stdpsel`, ...) is `r(321)`.
    let has_v = session.e_returns().get_matrix("V").is_some();
    let options = split_option_tokens(split_options(rest).1);
    if !has_v
        && !matches!(est.cmd.as_str(), "factor" | "pca")
        && options
            .iter()
            .any(|opt| opt.arg.is_none() && opt.name.to_ascii_lowercase().starts_with("std"))
    {
        return Err(SessionError::runtime(
            321,
            "requested action not valid after most recent estimation command",
        ));
    }
    // `pr` after `ivprobit` finds the equations of the endogenous variables by name.
    if est.cmd == "ivprobit"
        && options
            .iter()
            .any(|opt| matches!(opt.name.to_ascii_lowercase().as_str(), "p" | "pr"))
        && let Some(b) = session.e_returns().get_matrix("b")
        && est
            .stripes
            .iter()
            .zip(&b.col_stripes)
            .any(|(own, posted)| own.0 != posted.0 && own.0 != est.depvar)
    {
        return Err(SessionError::not_implemented(
            "predict, pr after renaming the equations of the endogenous variables",
        ));
    }
    // These have one equation with variables, and their `xb` and `stdp` are about that one.
    let named = ["probit", "logit", "logistic", "poisson", "nbreg", "tobit"];
    let (main, options) = split_options(rest);
    if named.contains(&est.cmd.as_str())
        && let (Some(equation), others) = split_equation(options)?
    {
        if equation_columns(&est.stripes, &equation)?.start > 0 {
            let text = "predict, equation() of an ancillary parameter";
            return Err(SessionError::not_implemented(text));
        }
        let words = others.split_whitespace();
        let words: Vec<&str> = words.filter(|own| !abbrev(own, "nooffset", 5)).collect();
        let statistic = match words[..] {
            [] => "xb",
            ["xb" | "stdp"] => "",
            _ => return Err(SessionError::syntax("equation() goes with xb or stdp")),
        };
        return predict_by_model(session, &format!("{main}, {others} {statistic}"), true);
    }
    if est.cmd == "xtreg" {
        return crate::estimation::xtreg::predict_xtreg(session, &est, rest);
    }
    if est.cmd == "pca" {
        return crate::estimation::pca::predict_pca(session, &est, rest);
    }
    if est.cmd == "factor" {
        return crate::estimation::psychometrics::predict_factor(session, &est, rest);
    }
    if est.cmd == "ml" {
        return crate::estimation::ml::predict_ml(session, &est, rest);
    }
    // Model-specific predict contracts (multi-variable stubs, `outcome()`, ...).
    match est.cmd.as_str() {
        "ologit" | "oprobit" | "mlogit" => {
            return crate::estimation::discrete::predict_discrete(session, &est, rest);
        }
        "poisson" | "glm" => {
            return crate::estimation::glm_count::predict_glm_count(session, &est, rest);
        }
        "ivregress" | "ivreg" | "newey" => {
            return crate::estimation::ivregress::predict_linear_v2(session, &est, rest);
        }
        "stcox" => return crate::estimation::survival::predict_stcox(session, &est, rest),
        "streg" => return crate::estimation::survival::predict_streg(session, &est, rest),
        "teffects" => return crate::estimation::teffects::predict_teffects(session, &est, rest),
        _ if est.macros.get("cmd2").map(String::as_str) == Some("streg") => {
            return crate::estimation::survival::predict_streg(session, &est, rest);
        }
        _ => {}
    }
    if crate::estimation::heavy_predict::handles_heavy_predict(&est.cmd) {
        return crate::estimation::heavy_predict::exec_heavy_predict(session, &est, rest);
    }
    if !has_v {
        // The checks below then reject the other statistics that need it (`hat`, `rstandard`).
        est.v.clear();
    }

    let is_ppmlhdfe = est.cmd == "ppmlhdfe";
    let is_logit_cmd = matches!(est.cmd.as_str(), "logit" | "logistic");
    let (main_raw, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;
    if matches!(est.cmd.as_str(), "probit" | "logit" | "logistic")
        && opts.len() == 1
        && opts[0].arg.is_none()
        && {
            let lower = opts[0].name.to_ascii_lowercase();
            lower.len() >= 2 && "score".starts_with(&lower)
        }
    {
        return predict_binary_score(session, &est, main_raw);
    }

    let mut chosen: Option<PredictStat> = None;
    let mut nooffset = false;
    let mut dfbeta_of = String::new();
    let is_regress = est.cmd == "regress";
    for opt in opts {
        let is_dfbeta =
            is_regress && opt.name.len() >= 3 && "dfbeta".starts_with(opt.name.as_str());
        if let Some(name) = opt.arg.as_ref().filter(|_| is_dfbeta) {
            // Black-box Stata 19.5: `dfbeta()` is the same as no option.
            if name.trim().is_empty() {
                continue;
            }
            dfbeta_of = name.trim().to_string();
        } else if opt.arg.is_some() {
            return Err(SessionError::syntax(format!(
                "option {} takes no argument on predict",
                opt.name
            )));
        }
        let lower = opt.name.to_ascii_lowercase();
        if lower.len() >= 5 && "nooffset".starts_with(&lower) {
            nooffset = true;
            continue;
        }
        let is_short_for = |full: &str, min: usize| {
            is_regress && lower.len() >= min && full.starts_with(opt.name.as_str())
        };
        let stat = if lower == "xb" {
            PredictStat::Xb
        } else if is_dfbeta && opt.arg.is_some() {
            PredictStat::Dfbeta
        } else if is_short_for("dfits", 3) {
            PredictStat::Dfits
        } else if is_short_for("welsch", 1) {
            PredictStat::Welsch
        } else if is_short_for("covratio", 3) {
            PredictStat::Covratio
        } else if matches!(est.cmd.as_str(), "regress" | "areg") && opt.name == "stdr" {
            PredictStat::Stdr
        } else if matches!(est.cmd.as_str(), "regress" | "areg") && opt.name == "stdf" {
            PredictStat::Stdf
        } else if lower == "stdp" {
            PredictStat::Stdp
        } else if lower.len() >= 2 && "score".starts_with(&lower) {
            PredictStat::Score
        } else if lower.len() >= 4 && "rstudent".starts_with(&lower) {
            PredictStat::Rstudent
        } else if (lower.len() >= 3 && "rstandard".starts_with(&lower))
            || (is_logit_cmd && lower == "rs")
        {
            PredictStat::Rstandard
        } else if !lower.is_empty() && "hat".starts_with(&lower) {
            PredictStat::Hat
        } else if !lower.is_empty() && "leverage".starts_with(&lower) {
            PredictStat::Leverage
        } else if is_ppmlhdfe && "response".starts_with(&lower) && lower.len() >= 3 {
            PredictStat::Response
        } else if !is_ppmlhdfe && "residuals".starts_with(&lower) && !lower.is_empty() {
            PredictStat::Residuals
        } else if !lower.is_empty() && "cooksd".starts_with(&lower) {
            PredictStat::Cooksd
        } else if lower == "d" {
            PredictStat::FixedEffectsD
        } else if lower == "xbd" {
            PredictStat::Xbd
        } else if lower == "eta" {
            PredictStat::Eta
        } else if lower == "pr" || lower == "p" {
            PredictStat::Pr
        } else if lower == "mu" {
            PredictStat::Mu
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        };
        if chosen.is_some() {
            return Err(SessionError::syntax(
                "predict accepts at most one statistic option",
            ));
        }
        chosen = Some(stat);
    }

    if nooffset && (chosen == Some(PredictStat::Score) || is_ppmlhdfe) {
        return Err(SessionError::runtime(198, "option nooffset not allowed"));
    }

    let (stat, assumed_default) = match chosen {
        Some(s) => (s, false),
        None => match est.prediction_link {
            PredictionLink::Linear | PredictionLink::Unsupported => (PredictStat::Xb, true),
            PredictionLink::PoissonExp => (PredictStat::Mu, true),
            PredictionLink::Logistic | PredictionLink::Probit => (PredictStat::Pr, true),
        },
    };

    let is_reghdfe =
        est.cmd == "reghdfe" || (est.cmd == "ivreghdfe" && est.macros.contains_key("absvars"));

    // Black-box Stata 19.5: `stdp` is rejected after `ppmlhdfe` (`rc = 9`) and requires `e(V)`
    // (`rc = 321` otherwise); `score` is supported after `regress`, `areg`, `logit`, and `probit`,
    // returning `rc = 9` after `reghdfe`/`ppmlhdfe` and `rc = 198` after other commands here.
    if stat == PredictStat::Stdp {
        if is_ppmlhdfe {
            return Err(SessionError::runtime(
                9,
                "option stdp not allowed after ppmlhdfe",
            ));
        }
        let k = est.b.len();
        if est.v.len() != k.saturating_mul(k) {
            return Err(SessionError::runtime(
                321,
                "requested action not valid after most recent estimation command",
            ));
        }
    }
    if let Some(opt_label) = stat.residual_option() {
        if stat == PredictStat::Leverage && est.cmd != "regress" {
            return Err(SessionError::runtime(198, "option leverage not allowed"));
        }
        if matches!(est.cmd.as_str(), "regress" | "areg") {
            // Black-box Stata 19.5: non-OLS VCE (`robust`, `cluster`, `hc2`, `hc3`) and `pweight`
            // are rejected with `r(198)` before the `aweight`/`iweight` `r(135)` check (`regress
            // [aw=...], vce(robust)` -> `r(198)`). `fweight` is allowed for all four; `aweight`
            // and `iweight` are allowed for `hat`/`leverage` and rejected (`r(135)`) for
            // `cooksd`, `rstandard`, and `rstudent`.
            let vce = est.macros.get("vce").map(String::as_str).unwrap_or("ols");
            let vcetype = est.macros.get("vcetype").map(String::as_str).unwrap_or("");
            let wtype = est.macros.get("wtype").map(String::as_str).unwrap_or("");
            if vce != "ols" || !vcetype.is_empty() || wtype == "pweight" {
                return Err(SessionError::option_not_allowed(opt_label));
            }
            if stat == PredictStat::Dfbeta && !wtype.is_empty() {
                return Err(SessionError::runtime(
                    398,
                    "dfbeta() is not possible with weighted data",
                ));
            }
            if !matches!(
                stat,
                PredictStat::Hat | PredictStat::Leverage | PredictStat::Covratio
            ) && matches!(wtype, "aweight" | "iweight")
            {
                return Err(SessionError::runtime(
                    135,
                    "not possible with weighted data",
                ));
            }
            let k = est.b.len();
            if est.v.len() != k.saturating_mul(k) {
                return Err(SessionError::runtime(
                    321,
                    "requested action not valid after most recent estimation command",
                ));
            }
        } else if is_logit_cmd && matches!(stat, PredictStat::Rstandard | PredictStat::Hat) {
            let wtype = est.macros.get("wtype").map(String::as_str).unwrap_or("");
            if matches!(wtype, "pweight" | "iweight" | "aweight") {
                return Err(SessionError::runtime(
                    135,
                    "not possible with weighted data",
                ));
            }
            let k = est.b.len();
            if est.v.len() != k.saturating_mul(k) {
                return Err(SessionError::runtime(
                    321,
                    "requested action not valid after most recent estimation command",
                ));
            }
        } else {
            return Err(SessionError::option_not_allowed(opt_label));
        }
    }
    if stat == PredictStat::Score && !matches!(est.cmd.as_str(), "regress" | "areg") {
        let code = if is_reghdfe || is_ppmlhdfe { 9 } else { 198 };
        return Err(SessionError::runtime(
            code,
            format!("option score not allowed after {}", est.cmd),
        ));
    }

    let dfbeta = match stat {
        PredictStat::Dfbeta => Some(dfbeta_column(session, &dfbeta_of)?),
        _ => None,
    };

    // Enforce model-appropriate prediction statistics.
    match (est.prediction_link, stat) {
        (
            PredictionLink::Linear,
            PredictStat::Pr | PredictStat::Mu | PredictStat::Eta | PredictStat::Response,
        ) => {
            return Err(SessionError::runtime(
                198,
                format!("option {:?} not allowed after {}", stat, est.cmd),
            ));
        }
        (PredictionLink::PoissonExp, PredictStat::Pr | PredictStat::Residuals) => {
            return Err(SessionError::runtime(
                198,
                format!("option not allowed after {}", est.cmd),
            ));
        }
        (PredictionLink::Probit, PredictStat::Residuals)
        | (
            PredictionLink::Logistic | PredictionLink::Probit,
            PredictStat::Mu | PredictStat::Eta | PredictStat::Response,
        ) => {
            return Err(SessionError::runtime(
                198,
                format!("option not allowed after {}", est.cmd),
            ));
        }
        _ => {}
    }

    let reghdfe_resid_var = if is_reghdfe
        && matches!(
            stat,
            PredictStat::FixedEffectsD | PredictStat::Xbd | PredictStat::Residuals
        ) {
        let Some(rv) = est.macros.get("resid").cloned() else {
            return Err(SessionError::runtime(
                9,
                "you must add the resid option to reghdfe before running this prediction",
            ));
        };
        if session.dataset().variable_index(&rv).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {rv} not found"),
            ));
        }
        Some(rv)
    } else {
        None
    };

    // `ppmlhdfe` non-`xb` predictions (`mu`, `eta`, `xbd`, `d`, `res`) require `d(varname)`
    // whenever FEs were absorbed (`e(absvars) != "_cons"`), returning `_rc = 9` otherwise.
    let ppml_has_fe = is_ppmlhdfe
        && est
            .macros
            .get("absvars")
            .is_some_and(|a| !a.is_empty() && a != "_cons");
    let ppml_d_var: Option<String> = if is_ppmlhdfe
        && matches!(
            stat,
            PredictStat::Mu
                | PredictStat::Eta
                | PredictStat::Xbd
                | PredictStat::FixedEffectsD
                | PredictStat::Response
        ) {
        if let Some(dv) = est.macros.get("d").cloned() {
            if session.dataset().variable_index(&dv).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {dv} not found"),
                ));
            }
            Some(dv)
        } else if ppml_has_fe || stat == PredictStat::FixedEffectsD {
            return Err(SessionError::runtime(
                9,
                "predict requires the -d- option of ppmlhdfe",
            ));
        } else {
            None
        }
    } else {
        None
    };

    if !is_reghdfe
        && !is_ppmlhdfe
        && matches!(stat, PredictStat::FixedEffectsD | PredictStat::Xbd)
        && est.absorbed_fe.is_empty()
    {
        return Err(SessionError::runtime(
            198,
            format!(
                "option {:?} requires an absorbed fixed-effects estimation",
                stat
            ),
        ));
    }

    let (head_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let default_type = if is_reghdfe || is_ppmlhdfe {
        StataStorageType::Double
    } else {
        session.default_numeric_type()
    };
    let (storage_type, newvar): (StataStorageType, String) = if stat == PredictStat::Score {
        // Black-box Stata 19.5: `predict [type] newvar|stub*, score` after `regress`/`areg`
        // accepts `stub*` (expanded to `stub1`) and rejects >1 new variable with `r(103)`.
        let targets = parse_predict_targets(session, &head_raw, 1, default_type)?;
        match targets.vars.as_slice() {
            [(name, st)] => (*st, name.clone()),
            _ => return Err(SessionError::runtime(103, "too many variables specified")),
        }
    } else {
        let tokens: Vec<&str> = head_raw.split_whitespace().collect();
        let (st, name) = match tokens.as_slice() {
            // Black-box Stata 19.5: `predict float` (a type and no name) is `r(103)`.
            [ty_raw] if StataStorageType::parse(ty_raw).is_some() => {
                return Err(SessionError::runtime(103, "too few variables specified"));
            }
            [name] => (default_type, *name),
            [ty_raw, name] if StataStorageType::parse(ty_raw).is_some() => {
                let st = parse_numeric_storage_type(ty_raw)?;
                (st, *name)
            }
            // Black-box Stata 19.5: `predict double a b, stdp` (with storage type) is `r(101)`,
            // while `predict a b, stdp` (without storage type) is `r(103)`.
            [ty_raw, _, _, ..] if StataStorageType::parse(ty_raw).is_some() => {
                return Err(SessionError::runtime(
                    101,
                    "predict: only one new variable allowed",
                ));
            }
            [_, _, ..] => {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            _ => {
                return Err(SessionError::syntax(
                    "predict expects `[type] newvar [if] [in] [, statistic]`",
                ));
            }
        };
        if !is_valid_stata_varname(name) {
            return Err(SessionError::syntax(format!(
                "invalid variable name `{name}`"
            )));
        }
        if session.dataset().variable_index(name).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
        (st, name.to_string())
    };
    let newvar = newvar.as_str();

    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let n_obs = session.dataset().n_obs();
    let few_rows = selection.few_rows(n_obs);
    let mask = match selection {
        RowSelection::Mask(mask) => mask,
        other => other.to_mask(n_obs),
    };

    // Validate all required design, FE, and dependent variables up front even if `if`/`in`
    // matches 0 rows (matching Stata: `predict p if 0` after `drop x` returns `_rc = 111`).
    if stat != PredictStat::FixedEffectsD {
        est.design.validate_variables_present(session.dataset())?;
    }
    if matches!(
        stat,
        PredictStat::FixedEffectsD
            | PredictStat::Xbd
            | PredictStat::Mu
            | PredictStat::Pr
            | PredictStat::Residuals
            | PredictStat::Score
    ) {
        for fe in &est.absorbed_fe {
            for gvar in &fe.group_vars {
                if session.dataset().variable_index(gvar).is_none() {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {gvar} not found"),
                    ));
                }
            }
            if let Some(svar) = &fe.slope_var {
                let v = session.dataset().variable(svar).ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {svar} not found"))
                })?;
                if !v.storage_type().is_numeric() {
                    return Err(SessionError::type_mismatch(format!(
                        "variable {svar} is string; numeric variable required"
                    )));
                }
            }
        }
    }
    let is_logit_pattern_stat = is_logit_cmd
        && matches!(
            stat,
            PredictStat::Residuals | PredictStat::Rstandard | PredictStat::Hat
        );
    if matches!(
        stat,
        PredictStat::Residuals
            | PredictStat::Rstandard
            | PredictStat::Rstudent
            | PredictStat::Cooksd
            | PredictStat::Score
            | PredictStat::Response
    ) || stat.is_influence()
        || is_logit_pattern_stat
        || (is_reghdfe && matches!(stat, PredictStat::FixedEffectsD | PredictStat::Xbd))
    {
        let dep = session.dataset().variable(&est.depvar).ok_or_else(|| {
            SessionError::runtime(111, format!("variable {} not found", est.depvar))
        })?;
        if !dep.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {} is string; numeric variable required",
                est.depvar
            )));
        }
    }

    let restrict_to_esample = ((est.cmd == "areg" || is_reghdfe)
        && matches!(
            stat,
            PredictStat::FixedEffectsD
                | PredictStat::Xbd
                | PredictStat::Residuals
                | PredictStat::Score
        ))
        || stat.is_influence()
        || is_logit_pattern_stat;
    let esample_mask = session.e_sample().map(|m| m.to_vec());

    // Stata `areg_p` verifies estimation-sample integrity for `d`, `xbd`, `residuals`, and `score`
    // and fails with `_rc = 459` if any estimation-sample observation was dropped or modified
    // (while staying invariant to `sort` and out-of-sample edits/drops).
    if est.cmd == "areg"
        && matches!(
            stat,
            PredictStat::FixedEffectsD
                | PredictStat::Xbd
                | PredictStat::Residuals
                | PredictStat::Score
        )
        && let Some(expected_sig) = &est.areg_sample_signature
    {
        let current_esample_rows: Vec<usize> = esample_mask
            .as_deref()
            .map(|m| {
                m.iter()
                    .enumerate()
                    .filter_map(|(r, &ok)| ok.then_some(r))
                    .collect()
            })
            .unwrap_or_default();
        let current_sig = AregSampleSignature::compute(
            session,
            &est.depvar,
            &est.design,
            &expected_sig.absorb_var,
            expected_sig.weight_expr.as_deref(),
            &current_esample_rows,
        )?;
        if current_sig.as_ref() != Some(expected_sig) {
            return Err(SessionError::runtime(
                459,
                "something that should be true of your data is not",
            ));
        }
    }

    // `e(V)` by column for the statistics with a quadratic form; its size is checked above.
    let v_columns = match stat == PredictStat::Stdp || stat.residual_option().is_some() {
        true => crate::estimation::ml_common::transpose(&est.v, est.b.len(), est.b.len()),
        false => Vec::new(),
    };

    if !nooffset && !matches!(stat, PredictStat::Stdp | PredictStat::FixedEffectsD) {
        validate_offset_present(&est, session)?;
    }

    let _rows = est.design.pin_rows(session.dataset(), &est.b);
    let effects = LazyCell::new(|| absorbed_fe_rows(&est, session));
    // The pattern statistics of `logit` go through the whole sample of the fit.
    let rows_read = few_rows.as_deref().filter(|_| !is_logit_pattern_stat);
    let mut xb_rows = IndexRows::new(&est, session, rows_read);
    let mut design_rows = FormRows::new(&est, session, rows_read);
    let ppml_offset = OffsetRows::new(&est, "offset", session.dataset());
    let offset = match nooffset {
        true => OffsetRows::NONE,
        false => OffsetRows::new(&est, "offset", session.dataset()),
    };

    // Stata `logit_p` computes covariate-pattern (grouped) Pearson residuals, leverage (`hat`),
    // and standardized Pearson residuals (`rstandard`) over `e(sample)` (rejecting resampling
    // VCEs with `_rc = 198` and `[pw]`/`[iw]`/reposted `[aw]` with `_rc = 135`, weighting groups
    // by `[fw]`).
    let logit_grouped_values: Option<Vec<Option<f64>>> = if is_logit_pattern_stat {
        let vce = est
            .macros
            .get("vce")
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if matches!(vce.as_str(), "jackknife" | "bootstrap" | "brr" | "sdr") {
            let opt_name = match stat {
                PredictStat::Residuals => "residuals",
                PredictStat::Rstandard => "rstandard",
                PredictStat::Hat => "hat",
                _ => "option",
            };
            return Err(SessionError::option_not_allowed(opt_name));
        }
        if matches!(
            est.macros.get("wtype").map(String::as_str),
            Some("pweight" | "iweight" | "aweight")
        ) {
            return Err(SessionError::runtime(
                135,
                "not possible with weighted data",
            ));
        }
        let fw_ast = if est.macros.get("wtype").map(String::as_str) == Some("fweight") {
            let expr = est
                .macros
                .get("wexp")
                .map(|s| s.trim().trim_start_matches('=').trim())
                .unwrap_or("");
            if expr.is_empty() {
                None
            } else {
                Some(parse_expr(expr)?)
            }
        } else {
            None
        };

        // `(m_j, y_j, p_j, xVx_j)` per distinct covariate pattern, and the pattern of each row.
        let mut groups: Vec<(f64, f64, f64, f64)> = Vec::new();
        let mut row_groups: Vec<Option<usize>> = vec![None; n_obs];
        // A pattern is known by its columns that are not zero, with their values, and the offset.
        let mut known: HashMap<Vec<u64>, usize, FxBuildHasher> = HashMap::default();
        let mut key = Vec::new();
        let has_offset = !nooffset && est.macros.contains_key("offset");
        for (row, row_group) in row_groups.iter_mut().enumerate() {
            if !esample_mask
                .as_deref()
                .and_then(|m| m.get(row).copied())
                .unwrap_or(false)
            {
                continue;
            }
            let Some(StataNum::Finite(yv)) = session
                .dataset()
                .variable(&est.depvar)
                .expect("validated depvar")
                .data()
                .get_num(row)
            else {
                continue;
            };
            let Some(x_row) = design_rows.get(row)? else {
                continue;
            };
            let off_val = if nooffset {
                0.0
            } else {
                match offset.get(row)? {
                    Some(v) => v,
                    None => continue,
                }
            };
            let Some(eta) = evaluate_linear_index(&est, &mut xb_rows, &offset, &effects, row)?
            else {
                continue;
            };
            let p = 1.0 / (1.0 + (-eta).exp());
            let w = if let Some(ast) = &fw_ast {
                match eval_expr(ast, session, Some(row))?.as_num()? {
                    StataNum::Finite(v) if v.is_finite() && v > 0.0 => v,
                    _ => continue,
                }
            } else {
                1.0
            };
            key.clear();
            for (column, value) in &x_row.found {
                key.extend([*column as u64, value.to_bits()]);
            }
            if has_offset {
                let norm_off = if off_val == 0.0 { 0.0 } else { off_val };
                key.push(norm_off.to_bits());
            }
            let group = match known.get(&key) {
                Some(group) => *group,
                None => {
                    let q_val = if matches!(stat, PredictStat::Hat | PredictStat::Rstandard) {
                        x_row.quad_form(&v_columns).unwrap_or(f64::NAN)
                    } else {
                        0.0
                    };
                    known.insert(key.clone(), groups.len());
                    groups.push((0.0, 0.0, p, q_val));
                    groups.len() - 1
                }
            };
            let yb = if yv == 0.0 { 0.0 } else { 1.0 };
            groups[group].0 += w;
            groups[group].1 += w * yb;
            *row_group = Some(group);
        }

        let mut per_row = vec![None; n_obs];
        for (row, group) in row_groups.into_iter().enumerate() {
            if let Some(group) = group {
                let (m_j, y_j, p_j, q_j) = groups[group];
                let v_j = m_j * p_j * (1.0 - p_j);
                match stat {
                    PredictStat::Residuals => {
                        let denom = v_j.sqrt();
                        if denom > 0.0 && denom.is_finite() {
                            per_row[row] = Some((y_j - m_j * p_j) / denom);
                        }
                    }
                    PredictStat::Hat => {
                        let h_j = v_j * q_j;
                        if h_j.is_finite() {
                            per_row[row] = Some(h_j.max(0.0));
                        }
                    }
                    PredictStat::Rstandard => {
                        let denom = v_j.sqrt();
                        let h_j = v_j * q_j;
                        let one_minus_h = 1.0 - h_j;
                        if denom > 0.0
                            && denom.is_finite()
                            && one_minus_h.is_finite()
                            && one_minus_h > 8.0 * f64::EPSILON
                        {
                            let r_j = (y_j - m_j * p_j) / denom;
                            let rs = r_j / one_minus_h.sqrt();
                            if rs.is_finite() {
                                per_row[row] = Some(rs);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        Some(per_row)
    } else {
        None
    };

    let (ols_s2, ols_rss) = error_variance(&est);
    // An exact fit has `e(V) = 0`, and the inverse that the fit kept gives the leverage.
    let unscaled_inverse = est.extra_matrices.get(UNSCALED_INVERSE).map(|inverse| {
        let cells = inverse.values.iter().map(|cell| match cell {
            MatrixCell::Finite(value) => *value,
            MatrixCell::Missing(_) => f64::NAN,
        });
        cells.collect::<Vec<f64>>()
    });

    let numeric = |name: &str| session.dataset().variable(name).map(StataVariable::data);
    let resid_col = reghdfe_resid_var
        .as_ref()
        .map(|name| numeric(name).expect("validated resid var"));
    let d_col = ppml_d_var
        .as_ref()
        .map(|name| numeric(name).expect("validated d var"));
    let finite = |data: &ColumnData, row: usize| match data.get_num(row) {
        Some(StataNum::Finite(v)) => Some(v),
        _ => None,
    };
    let normal = statrs::distribution::Normal::new(0.0, 1.0).expect("standard normal");
    let depvar = numeric(&est.depvar);
    let outcome = |row: usize| finite(depvar.expect("validated depvar"), row);
    let scalar = |name: &str| match est.scalars.get(name) {
        Some(crate::session::StataScalar::Float(v)) => *v,
        _ => f64::NAN,
    };
    let df_r = scalar("df_r");
    let constant = est.stripes.iter().any(|(_, name)| name == "_cons");
    // `e(rank)` leaves out terms with a tiny variance, like GDP in dollars. Cook's distance divides
    // by the number of all estimated terms. An exact fit has none. After `hascons` the constant has
    // another name, so the degrees of freedom tell of it.
    let by_variance = || terms_by_variance(&est.v, est.b.len()) as f64;
    let any_constant = constant || scalar("N") - scalar("df_m") - df_r == 1.0;
    let rank = match stat {
        PredictStat::Dfbeta => by_variance(),
        PredictStat::Cooksd => match scalar("rank").max(by_variance()) {
            0.0 => 0.0,
            found => found.max(scalar("df_m") + f64::from(u8::from(any_constant))),
        },
        _ => f64::NAN,
    };
    // Black-box Stata 19.5 counts a constant in COVRATIO and DFBETA after `noconstant` too.
    let k = scalar("df_m") + 1.0;
    // `e(df_r)` is another number after `regress, mse1`.
    let df = scalar("N") - k;
    // For `dfbeta()` Stata fits the rows of the sample that `if` and `in` keep, with a constant.
    let has_constant = rank >= k && constant;
    let mut sample = esample_mask.iter().flatten().zip(&mask);
    if stat == PredictStat::Dfbeta && (!has_constant || sample.any(|(used, kept)| *used && !kept)) {
        let command = "predict, dfbeta() without a constant or for a part of the sample";
        return Err(SessionError::not_implemented(command));
    }
    if stat == PredictStat::Dfbeta && df_r <= 1.0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    // Black-box Stata 19.5, equal to the last bits: DFITS = `rstudent * sqrt(h / (1 - h))`, Welsch
    // distance = `DFITS * sqrt((N - 1) / (1 - h))`, COVRATIO = `((df - rstandard^2) /
    // (df - 1))^k / (1 - h)`, and DFBETA = `rstudent * (Cx)_j / sqrt(C_jj * (1 - h))` with
    // `C = e(V) / e(rmse)^2`.
    let influence = |x_row: &[f64], e_i: f64, h_i: f64, rstudent: f64| {
        let rest = 1.0 - h_i;
        let dfits = rstudent * (h_i / rest).sqrt();
        let value = match (stat, &dfbeta) {
            (PredictStat::Dfits, _) => dfits,
            (PredictStat::Welsch, _) => dfits * ((scalar("N") - 1.0) / rest).sqrt(),
            (PredictStat::Covratio, _) => {
                ((df - e_i * e_i / (ols_s2 * rest)) / (df - 1.0)).powf(k) / rest
            }
            (_, Some((j, _))) => {
                let v = &v_columns[j * x_row.len()..(j + 1) * x_row.len()];
                let cx: f64 = x_row.iter().zip(v).map(|(x, v)| x * v).sum::<f64>() / ols_s2;
                rstudent * cx / (v[*j] / ols_s2 * rest).sqrt()
            }
            _ => rstudent,
        };
        value.is_finite().then_some(value)
    };
    // The residual sum of squares without an outlier, of which `rss - e^2 / (1 - h)` has few digits
    // left (`less`): added up over the other rows, unless the data or the coefficients are no longer
    // those of the fit.
    //
    // Black-box Stata 19.5: a row for which its difference is zero has no `rstudent` and is left out
    // of the fit of `x`, which changes all values. That is so only below 1e-15 of the sum; its value
    // for the row itself is noise up to where the terms of `h` and `e` round.
    let rss_without = |row: usize, x_row: &[f64], e_i: f64, h_i: f64, less: f64| {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let (mut step, mut terms) = (Vec::with_capacity(x_row.len()), 0.0);
        let size: f64 = x_row.iter().zip(&est.b).map(|(x, b)| (x * b).abs()).sum();
        for (v, x) in v_columns.chunks_exact(x_row.len()).zip(x_row) {
            step.push(dot(v, x_row) / ols_s2 * e_i / (1.0 - h_i));
            terms += v.iter().zip(x_row).map(|(v, x)| (v * x).abs()).sum::<f64>() * x.abs();
        }
        let mut others = 0.0;
        let mut rows = est.design.rows(session.dataset());
        let is_other = |(other, used): &(usize, &bool)| **used && *other != row;
        for (other, _) in esample_mask.iter().flatten().enumerate().filter(is_other) {
            let x = rows.get(other)?;
            let (e, change) = match (x, outcome(other)) {
                (Some(x), Some(y)) => (y - dot(x, &est.b), dot(x, &step)),
                _ => (f64::NAN, 0.0),
            };
            others += (e + change) * (e + change);
        }
        let rounding = 8.0 + terms / ols_s2 / (1.0 - h_i) / 2.0 + 8.0 * size / e_i.abs();
        let rounding = rounding * f64::EPSILON * ols_rss;
        // Of an untouched fit the two are at most 11 times this rounding apart.
        let is_same = (others - less).abs() <= 100.0 * rounding;
        let left = if is_same { others } else { less };
        match left.abs() <= rounding {
            true => Err(SessionError::not_implemented(
                "predict, dfbeta() with an exact outlier",
            )),
            false => Ok(left),
        }
    };
    let mut value_of = |row: usize| -> Result<Option<f64>, SessionError> {
        if !mask[row]
            || (restrict_to_esample
                && !esample_mask
                    .as_deref()
                    .and_then(|m| m.get(row).copied())
                    .unwrap_or(false))
        {
            return Ok(None);
        }
        Ok(if let Some(resid) = resid_col {
            let res_v = finite(resid, row);
            match stat {
                PredictStat::Residuals => res_v,
                PredictStat::Xbd => {
                    let y = outcome(row);
                    match (y, res_v) {
                        (Some(yv), Some(rv_val)) => Some(yv - rv_val),
                        _ => None,
                    }
                }
                PredictStat::FixedEffectsD => {
                    let y = outcome(row);
                    let xb = xb_rows.get(row)?;
                    match (y, res_v, xb) {
                        (Some(yv), Some(rv_val), Some(xb_val)) => Some((yv - rv_val) - xb_val),
                        _ => None,
                    }
                }
                _ => unreachable!("reghdfe_resid_var only set for d/xbd/residuals"),
            }
        } else if is_ppmlhdfe {
            let read_d = || d_col.map_or(Some(0.0), |data| finite(data, row));
            match stat {
                PredictStat::Xb => {
                    let xb = xb_rows.get(row)?;
                    let off = ppml_offset.get(row)?;
                    match (xb, off) {
                        (Some(a), Some(o)) => Some(a + o),
                        _ => None,
                    }
                }
                PredictStat::Stdp => {
                    // Black-box Stata 19.5: `stdp = sqrt(x_i' e(V) x_i)` over the active
                    // design columns (omitted/unseen columns contribute 0; perfect-prediction
                    // excluded rows on `logit`/`probit` evaluate to missing, matching `xb`).
                    (design_rows.get(row)?)
                        .and_then(|x_row| x_row.quad_form(&v_columns))
                        .filter(|q| *q >= 0.0)
                        .map(f64::sqrt)
                }
                PredictStat::FixedEffectsD => read_d(),
                PredictStat::Eta | PredictStat::Xbd => {
                    let xb = xb_rows.get(row)?;
                    let off = ppml_offset.get(row)?;
                    let dv = read_d();
                    match (xb, off, dv) {
                        (Some(a), Some(o), Some(b)) => Some(a + o + b),
                        _ => None,
                    }
                }
                PredictStat::Mu => {
                    let xb = xb_rows.get(row)?;
                    let off = ppml_offset.get(row)?;
                    let dv = read_d();
                    match (xb, off, dv) {
                        (Some(a), Some(o), Some(b)) => Some((a + o + b).exp()),
                        _ => None,
                    }
                }
                PredictStat::Response => {
                    let y = outcome(row);
                    let xb = xb_rows.get(row)?;
                    let off = ppml_offset.get(row)?;
                    let dv = read_d();
                    match (y, xb, off, dv) {
                        (Some(yv), Some(a), Some(o), Some(b)) => Some(yv - (a + o + b).exp()),
                        _ => None,
                    }
                }
                _ => unreachable!("invalid ppmlhdfe predict stat rejected above"),
            }
        } else {
            match stat {
                PredictStat::Xb => {
                    let xb = xb_rows.get(row)?;
                    let off = offset.get(row)?;
                    match (xb, off) {
                        (Some(a), Some(b)) => Some(a + b),
                        _ => None,
                    }
                }
                PredictStat::Stdp => {
                    // Black-box Stata 19.5: `stdp = sqrt(x_i' e(V) x_i)` over the active
                    // design columns (omitted/unseen columns contribute 0; perfect-prediction
                    // excluded rows on `logit`/`probit` evaluate to missing, matching `xb`).
                    (design_rows.get(row)?)
                        .and_then(|x_row| x_row.quad_form(&v_columns))
                        .filter(|q| *q >= 0.0)
                        .map(f64::sqrt)
                }
                PredictStat::FixedEffectsD => evaluate_absorbed_fe_sum(&est, &effects, row)?,
                PredictStat::Xbd | PredictStat::Eta => {
                    let xb = xb_rows.get(row)?;
                    let d = evaluate_absorbed_fe_sum(&est, &effects, row)?;
                    let off = offset.get(row)?;
                    match (xb, d, off) {
                        (Some(a), Some(b), Some(c)) => Some(a + b + c),
                        _ => None,
                    }
                }
                PredictStat::Mu => {
                    let eta = evaluate_linear_index(&est, &mut xb_rows, &offset, &effects, row)?;
                    eta.map(f64::exp)
                }
                PredictStat::Pr => {
                    let eta = evaluate_linear_index(&est, &mut xb_rows, &offset, &effects, row)?;
                    if est.prediction_link == PredictionLink::Probit {
                        eta.map(|z| statrs::distribution::ContinuousCDF::cdf(&normal, z))
                    } else {
                        eta.map(|z| 1.0 / (1.0 + (-z).exp()))
                    }
                }
                PredictStat::Residuals | PredictStat::Score => {
                    let y = outcome(row);
                    match est.prediction_link {
                        PredictionLink::Linear => {
                            if est.absorbed_fe.is_empty() {
                                let yhat = evaluate_linear_index(
                                    &est,
                                    &mut xb_rows,
                                    &offset,
                                    &effects,
                                    row,
                                )?;
                                match (y, yhat) {
                                    (Some(yv), Some(yh)) => Some(yv - yh),
                                    _ => None,
                                }
                            } else {
                                let xb = xb_rows.get(row)?;
                                let d = evaluate_absorbed_fe_sum(&est, &effects, row)?;
                                match (y, xb, d) {
                                    (Some(yv), Some(xbv), Some(dv)) => Some((yv - xbv) - dv),
                                    _ => None,
                                }
                            }
                        }
                        PredictionLink::PoissonExp => {
                            let yhat =
                                evaluate_linear_index(&est, &mut xb_rows, &offset, &effects, row)?
                                    .map(f64::exp);
                            match (y, yhat) {
                                (Some(yv), Some(yh)) => Some(yv - yh),
                                _ => None,
                            }
                        }
                        PredictionLink::Probit | PredictionLink::Unsupported => None,
                        PredictionLink::Logistic => {
                            if let Some(grouped) = &logit_grouped_values {
                                grouped[row]
                            } else {
                                let p = evaluate_linear_index(
                                    &est,
                                    &mut xb_rows,
                                    &offset,
                                    &effects,
                                    row,
                                )?
                                .map(|z| 1.0 / (1.0 + (-z).exp()));
                                match (y, p) {
                                    (Some(yv), Some(pv)) => {
                                        let yb = if yv == 0.0 { 0.0 } else { 1.0 };
                                        let denom = (pv * (1.0 - pv)).sqrt();
                                        if denom > 0.0 && denom.is_finite() {
                                            Some((yb - pv) / denom)
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                }
                            }
                        }
                    }
                }
                PredictStat::Hat | PredictStat::Leverage => {
                    if let Some(grouped) = &logit_grouped_values {
                        grouped[row]
                    } else {
                        match design_rows.get(row)? {
                            Some(x_row) => {
                                if ols_s2.is_finite() && ols_s2 > 0.0 {
                                    x_row.quad_form(&v_columns).map(|q| (q / ols_s2).max(0.0))
                                } else if let Some(inv) = &unscaled_inverse {
                                    x_row.quad_form(inv).map(|q| q.max(0.0))
                                } else {
                                    None
                                }
                            }
                            None => None,
                        }
                    }
                }
                PredictStat::Stdr | PredictStat::Stdf => {
                    let x_row = design_rows.get(row)?;
                    let q = x_row.and_then(|x_row| x_row.quad_form(&v_columns));
                    let sign = if stat == PredictStat::Stdr { -1.0 } else { 1.0 };
                    q.map(|q| match ols_s2 > 0.0 {
                        true => ols_s2.sqrt() * (1.0 + sign * (q / ols_s2)).sqrt(),
                        false => 0.0,
                    })
                    .filter(|se| se.is_finite())
                }
                PredictStat::Rstandard
                | PredictStat::Rstudent
                | PredictStat::Dfits
                | PredictStat::Welsch
                | PredictStat::Covratio
                | PredictStat::Dfbeta => {
                    if let Some(grouped) = &logit_grouped_values {
                        grouped[row]
                    } else {
                        let rmse = ols_s2.sqrt();
                        let rss = ols_rss;
                        let y = outcome(row);
                        let off = offset.get(row)?;
                        match (y, design_rows.get(row)?, off) {
                            (Some(yv), Some(x_row), Some(off_v)) => {
                                let e_i = yv - (x_row.xb(&est.b) + off_v);
                                match x_row.quad_form(&v_columns) {
                                    // Black-box Stata 19.5: after an exact fit these are below 1e-300,
                                    // and missing for a residual of zero. One of no more than the
                                    // rounding of the outcome counts as zero.
                                    _ if !(ols_s2.is_finite() && ols_s2 > 0.0) => {
                                        let ratios = [
                                            PredictStat::Rstudent,
                                            PredictStat::Dfits,
                                            PredictStat::Welsch,
                                        ];
                                        let is_residual = e_i.abs() > 2.0 * f64::EPSILON * yv.abs();
                                        (ratios.contains(&stat) && df_r > 1.0 && is_residual)
                                            .then_some(0.0)
                                    }
                                    Some(q) => {
                                        let h_i = (q / ols_s2).max(0.0);
                                        let one_minus_h = 1.0 - h_i;
                                        if one_minus_h <= 8.0 * f64::EPSILON {
                                            // Exact unit leverage (`1 - h == 0`) or out-of-sample
                                            // `h > 1`: missing `.` (consistent with `cooksd` and
                                            // Stata 19.5 exact `1 - h == 0`).
                                            None
                                        } else if stat == PredictStat::Rstandard {
                                            let rs = e_i / (rmse * one_minus_h.sqrt());
                                            rs.is_finite().then_some(rs)
                                        } else if df_r.is_finite() && df_r > 1.0 && rss.is_finite()
                                        {
                                            let mut rss_del = rss - (e_i * e_i) / one_minus_h;
                                            if stat == PredictStat::Dfbeta && rss_del <= 1e-4 * rss
                                            {
                                                rss_del = rss_without(
                                                    row, &x_row.all, e_i, h_i, rss_del,
                                                )?;
                                            }
                                            let s_del = (rss_del / (df_r - 1.0)).sqrt();
                                            match rss_del <= 0.0 {
                                                true if stat == PredictStat::Rstudent => Some(0.0),
                                                true => influence(&x_row.all, e_i, h_i, f64::NAN),
                                                false => {
                                                    let rt = e_i / (s_del * one_minus_h.sqrt());
                                                    influence(&x_row.all, e_i, h_i, rt)
                                                }
                                            }
                                        } else {
                                            None
                                        }
                                    }
                                    None => None,
                                }
                            }
                            _ => None,
                        }
                    }
                }
                PredictStat::Cooksd => {
                    // Black-box Stata 19.5 (`regress` & `areg`):
                    // `D_i = (e_i^2 / (e(rank) * s^2)) * h_i / (1 - h_i)^2` where
                    // `e_i = y_i - (x_i' b)` (without absorbed `d` for `areg`),
                    // `h_i = (x_i' e(V) x_i) / s^2`, and `s = e(rmse)`.
                    // Evaluates out-of-sample rows too; unit-leverage (`1 - h_i == 0`),
                    // perfect-fit (`s == 0`), or saturated (`df_r == 0`) rows return missing.
                    let s2 = ols_s2;
                    if !(s2.is_finite() && s2 > 0.0 && rank.is_finite() && rank > 0.0) {
                        None
                    } else {
                        let y = outcome(row);
                        let off = offset.get(row)?;
                        match (y, design_rows.get(row)?, off) {
                            (Some(yv), Some(x_row), Some(off_v)) => {
                                let e_i = yv - (x_row.xb(&est.b) + off_v);
                                match x_row.quad_form(&v_columns) {
                                    Some(q) => {
                                        let h_i = (q / s2).max(0.0);
                                        let one_minus_h = 1.0 - h_i;
                                        // Treat QR/sweep roundoff within 8 ULPs of exact `h == 1`
                                        // as unit leverage (missing `.`, matching Stata 19.5).
                                        if one_minus_h.abs() <= 8.0 * f64::EPSILON {
                                            None
                                        } else {
                                            let d = (e_i * e_i) / (rank * s2) * h_i
                                                / (one_minus_h * one_minus_h);
                                            d.is_finite().then_some(d)
                                        }
                                    }
                                    None => None,
                                }
                            }
                            _ => None,
                        }
                    }
                }
                PredictStat::Response => None,
            }
        })
    };
    let few_rows = few_rows.as_deref();
    let (col, missing_count) = prediction_column(storage_type, n_obs, few_rows, &mut value_of)?;

    let mut var = StataVariable::new(newvar, col);
    let label = if stat == PredictStat::Cooksd {
        "Cook's D".to_string()
    } else if stat == PredictStat::Rstandard {
        if is_logit_cmd {
            "standardized Pearson residual".to_string()
        } else {
            "Standardized residuals".to_string()
        }
    } else if stat == PredictStat::Rstudent {
        "Studentized residuals".to_string()
    } else if let Some((_, name)) = &dfbeta {
        format!("DFBETA, {name}")
    } else if stat.is_influence() || matches!(stat, PredictStat::Stdr | PredictStat::Stdf) {
        match stat {
            PredictStat::Dfits => "DFITS",
            PredictStat::Welsch => "Welsch distance",
            PredictStat::Covratio => "COVRATIO",
            PredictStat::Stdr => "S.E. of the residual",
            _ => "S.E. of the forecast",
        }
        .to_string()
    } else if matches!(stat, PredictStat::Hat | PredictStat::Leverage) {
        if is_logit_cmd {
            if est.macros.contains_key("wtype") {
                "weighted leverage".to_string()
            } else {
                "leverage".to_string()
            }
        } else {
            "Leverage".to_string()
        }
    } else if stat == PredictStat::Stdp {
        if est.cmd == "rreg" {
            format!("S.E. of prediction of {}", est.depvar)
        } else {
            "S.E. of the prediction".to_string()
        }
    } else if est.cmd == "areg" {
        let absvar = est.macros.get("absvar").map(String::as_str).unwrap_or("fe");
        match (stat, assumed_default) {
            (PredictStat::Xb, true) => "Xb".to_string(),
            (PredictStat::Xb, false) => "Linear prediction".to_string(),
            (PredictStat::Residuals | PredictStat::Score | PredictStat::Response, _) => {
                "Residuals".to_string()
            }
            (PredictStat::FixedEffectsD, _) => format!("d[{absvar}]"),
            (PredictStat::Xbd | PredictStat::Eta, _) => format!("Xb + d[{absvar}]"),
            (PredictStat::Pr, _) => "Pr(y=1)".to_string(),
            (PredictStat::Mu, _) => "Predicted mean".to_string(),
            _ => unreachable!("handled above"),
        }
    } else if is_reghdfe {
        let absvars = est
            .macros
            .get("absvars")
            .map(String::as_str)
            .unwrap_or("fe");
        match stat {
            PredictStat::Xb => "Linear prediction".to_string(),
            PredictStat::Residuals | PredictStat::Score | PredictStat::Response => {
                "Residuals".to_string()
            }
            PredictStat::FixedEffectsD => format!("d[{absvars}]"),
            PredictStat::Xbd | PredictStat::Eta => format!("Xb + d[{absvars}]"),
            PredictStat::Pr => "Pr(y=1)".to_string(),
            PredictStat::Mu => "Predicted mean".to_string(),
            _ => unreachable!("handled above"),
        }
    } else if is_ppmlhdfe {
        let absvars = est
            .macros
            .get("absvars")
            .map(String::as_str)
            .unwrap_or("_cons");
        match stat {
            PredictStat::Xb => "Linear prediction".to_string(),
            PredictStat::Mu => format!("Predicted mean of {}", est.depvar),
            PredictStat::FixedEffectsD => format!("d[{absvars}]"),
            PredictStat::Eta | PredictStat::Xbd => format!("Linear prediction: xb + d[{absvars}]"),
            PredictStat::Response | PredictStat::Residuals | PredictStat::Score => {
                "response residual".to_string()
            }
            PredictStat::Pr => format!("Pr({})", est.depvar),
            _ => unreachable!("handled above"),
        }
    } else if est.cmd == "probit" {
        match stat {
            PredictStat::Pr => format!("Pr({})", est.depvar),
            _ => "Linear prediction".to_string(),
        }
    } else if est.cmd == "logit" || est.cmd == "logistic" {
        match stat {
            PredictStat::Pr => format!("Pr({})", est.depvar),
            PredictStat::Xb if !all_rows => "Linear prediction (log odds)".to_string(),
            PredictStat::Residuals | PredictStat::Score | PredictStat::Response => {
                if est.macros.contains_key("wtype") {
                    "weighted Pearson residual".to_string()
                } else {
                    "Pearson residual".to_string()
                }
            }
            _ => "Linear prediction".to_string(),
        }
    } else if est.cmd == "ivreg2" || est.cmd == "ivreghdfe" {
        match stat {
            PredictStat::Xb => "Linear prediction",
            PredictStat::Residuals | PredictStat::Score | PredictStat::Response => "Residuals",
            PredictStat::FixedEffectsD => "Fixed effects",
            PredictStat::Xbd | PredictStat::Eta => "Linear prediction + fixed effects",
            PredictStat::Pr => "Pr(y=1)",
            PredictStat::Mu => "Predicted mean",
            _ => unreachable!("handled above"),
        }
        .to_string()
    } else {
        match (stat, assumed_default) {
            (PredictStat::Xb, true) if est.cmd != "qreg" && est.cmd != "bsqreg" => "Fitted values",
            (PredictStat::Xb, _) => "Linear prediction",
            (PredictStat::Residuals | PredictStat::Score | PredictStat::Response, _) => "Residuals",
            (PredictStat::FixedEffectsD, _) => "Fixed effects",
            (PredictStat::Xbd | PredictStat::Eta, _) => "Linear prediction + fixed effects",
            (PredictStat::Pr, _) => "Pr(y=1)",
            (PredictStat::Mu, _) => "Predicted mean",
            _ => unreachable!("handled above"),
        }
        .to_string()
    };
    var.label = Some(label);
    // They read the data that the new variable joins.
    drop((xb_rows, design_rows));
    session.dataset_mut().add_variable_unchecked_valid(var)?;

    if assumed_default {
        let desc = match stat {
            PredictStat::Xb => "(option xb assumed; fitted values)",
            PredictStat::Mu => "(option mu assumed; predicted mean)",
            PredictStat::Pr => "(option pr assumed; Pr(y=1))",
            _ => "",
        };
        if !desc.is_empty() {
            session.write_output_line(desc);
        }
    }
    if missing_count > 0 {
        session.write_output_line(&format!(
            "({missing_count} missing value{} generated)",
            if missing_count == 1 { "" } else { "s" }
        ));
    }
    Ok(())
}

/// The absorbed effects for a loop over rows that calls [`evaluate_absorbed_fe_sum`].
fn absorbed_fe_rows<'a>(
    est: &'a crate::estimation::result::EstimationResult,
    session: &'a StataSession,
) -> Vec<AbsorbedFeRows<'a>> {
    (est.absorbed_fe.iter())
        .map(|fe| AbsorbedFeRows::new(fe, session.dataset()))
        .collect()
}

fn evaluate_absorbed_fe_sum(
    est: &crate::estimation::result::EstimationResult,
    effects: &[AbsorbedFeRows<'_>],
    row: usize,
) -> Result<Option<f64>, SessionError> {
    let mut sum = est.absorbed_constant_shift;
    for fe in effects {
        let Some(v) = fe.evaluate_row(row)? else {
            return Ok(None);
        };
        sum += v;
    }
    Ok(Some(sum))
}

/// Parse `e(offset)` (`varname` or `ln(varname)`) into `(varname, take_ln)`.
fn parse_offset_spec(est: &crate::estimation::result::EstimationResult) -> Option<(&str, bool)> {
    let raw = est.macros.get("offset")?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Some(inner) = raw.strip_prefix("ln(").and_then(|s| s.strip_suffix(')')) {
        let name = inner.trim();
        (!name.is_empty()).then_some((name, true))
    } else {
        Some((raw, false))
    }
}

fn validate_offset_present(
    est: &crate::estimation::result::EstimationResult,
    session: &StataSession,
) -> Result<(), SessionError> {
    if let Some((var, _)) = parse_offset_spec(est)
        && session.dataset().variable(var).is_none()
    {
        return Err(SessionError::runtime(
            111,
            format!("variable {var} not found"),
        ));
    }
    Ok(())
}

/// `predict [type] newvar|stub* [if] [in], score` after `probit` / `logit`: the equation-level
/// score `d lnL / d xb` (one equation, so `stub*` names `stub1`). Observations with a missing
/// covariate or offset get `.`. Black-box Stata 19.5: the score includes `e(offset)`, is evaluated
/// from the fitted coefficients on every observation including those excluded by perfect-prediction
/// rules (`e(rules)`), and treats missing outcomes (`.`, `.a`..`.z`) as `y != 0` (positive),
/// including intercept-only models.
fn predict_binary_score(
    session: &mut StataSession,
    est: &crate::estimation::result::EstimationResult,
    main_raw: &str,
) -> Result<(), SessionError> {
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage_type)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    est.design.validate_variables_present(session.dataset())?;
    validate_offset_present(est, session)?;
    if session.dataset().variable(&est.depvar).is_none() {
        return Err(SessionError::runtime(
            111,
            format!("variable {} not found", est.depvar),
        ));
    }
    let n_obs = session.dataset().n_obs();
    let mut xb_rows = XbRows::new(&est.design, session.dataset(), &est.b, false);
    let offset = OffsetRows::new(est, "offset", session.dataset());
    let depvar = session.dataset().variable(&est.depvar);
    let depvar = depvar.expect("validated depvar").data();
    let effects = absorbed_fe_rows(est, session);
    let mut values = Vec::with_capacity(n_obs);
    for (row, keep) in mask.iter().enumerate().take(n_obs) {
        let y_positive = match depvar.get_num(row) {
            Some(StataNum::Finite(v)) => v != 0.0,
            // Black-box Stata 19.5: `y != 0` evaluates true for missing outcomes (`.` / `.a`..`.z`)
            // in binary `predict ..., score` (both with regressors and intercept-only).
            Some(StataNum::Missing(_)) => true,
            None => false,
        };
        let xb = match xb_rows.get(row)? {
            Some(xb) if !est.absorbed_fe.is_empty() => {
                evaluate_absorbed_fe_sum(est, &effects, row)?.map(|d| xb + d)
            }
            other => other,
        };
        let off = offset.get(row)?;
        let eta = match (xb, off) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };
        let score = match (keep, eta) {
            (true, Some(eta)) => Some(if est.cmd == "probit" {
                crate::estimation::probit::probit_score(y_positive, eta)
            } else {
                let p = 1.0 / (1.0 + (-eta).exp());
                if y_positive { 1.0 - p } else { -p }
            }),
            _ => None,
        };
        values.push(score);
    }
    drop(xb_rows);
    let label = format!("equation-level score from {}", est.cmd);
    add_prediction_variable(session, newvar, *storage_type, &values, &label)?;
    Ok(())
}

/// Whether reading a block of the variables around each of these `rows` costs more than one row after
/// the other.
fn are_far_apart(rows: &[usize]) -> bool {
    // As many rows cost as much one by one as a block.
    const ROWS_LIKE_A_BLOCK: usize = 4;
    const BLOCK: usize = 512;
    let blocks = rows.chunk_by(|a, b| a / BLOCK == b / BLOCK).count();
    rows.len() < ROWS_LIKE_A_BLOCK * blocks
}

/// `x_i' b` for a loop over the rows of `predict`.
enum IndexRows<'a> {
    Blocks(Box<XbRows<'a>>),
    /// Rows that lie far apart. A block would compute hundreds of others for each of them.
    Single(
        &'a crate::estimation::result::EstimationResult,
        &'a StataSession,
    ),
}

impl<'a> IndexRows<'a> {
    /// `rows` are those that the loop reads, `None` for most rows of the data.
    fn new(
        est: &'a crate::estimation::result::EstimationResult,
        session: &'a StataSession,
        rows: Option<&[usize]>,
    ) -> Self {
        match rows.is_some_and(are_far_apart) {
            true => Self::Single(est, session),
            false => Self::Blocks(Box::new(XbRows::new(
                &est.design,
                session.dataset(),
                &est.b,
                true,
            ))),
        }
    }

    #[inline]
    fn get(&mut self, row: usize) -> Result<Option<f64>, SessionError> {
        match self {
            Self::Blocks(rows) => rows.get(row),
            Self::Single(est, session) => {
                let zero = UnseenLevelPolicy::Zero;
                (est.design).evaluate_xb(session.dataset(), row, &est.b, zero)
            }
        }
    }
}

fn evaluate_linear_index(
    est: &crate::estimation::result::EstimationResult,
    xb_rows: &mut IndexRows<'_>,
    offset: &OffsetRows<'_>,
    effects: &[AbsorbedFeRows<'_>],
    row: usize,
) -> Result<Option<f64>, SessionError> {
    let Some(xb) = xb_rows.get(row)? else {
        return Ok(None);
    };
    let Some(off) = offset.get(row)? else {
        return Ok(None);
    };
    if est.absorbed_fe.is_empty() {
        return Ok(Some(xb + off));
    }
    let Some(d) = evaluate_absorbed_fe_sum(est, effects, row)? else {
        return Ok(None);
    };
    Ok(Some(xb + d + off))
}

fn parse_numeric_storage_type(raw: &str) -> Result<StataStorageType, SessionError> {
    match raw.to_ascii_lowercase().as_str() {
        "byte" => Ok(StataStorageType::Byte),
        "int" => Ok(StataStorageType::Int),
        "long" => Ok(StataStorageType::Long),
        "float" => Ok(StataStorageType::Float),
        "double" => Ok(StataStorageType::Double),
        _ => Err(SessionError::syntax(format!(
            "invalid numeric storage type `{raw}` on predict"
        ))),
    }
}

// ---------------------------------------------------------------------------------------------
// Multi-variable `predict` targets: `predict [type] newvar1 [[type] newvar2 ...]`,
// `predict [type] stub*`, shared by the model-specific predict implementations.
// ---------------------------------------------------------------------------------------------

/// Parsed `newvarlist` of a model-specific `predict`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PredictTargets {
    /// `(name, storage type)` of each new variable, in order.
    pub vars: Vec<(String, StataStorageType)>,
}

/// New-variable range `stem#a-stem#b` (e.g. `p1-p4` -> `p1 p2 p3 p4`).
fn new_var_range(a: &str, b: &str) -> Option<Vec<String>> {
    let split = |s: &str| {
        let digits = s.len() - s.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        let (stem, num) = s.split_at(s.len() - digits);
        (!stem.is_empty() && !num.is_empty())
            .then(|| num.parse::<u32>().ok().map(|n| (stem.to_string(), n)))
            .flatten()
    };
    let (stem_a, lo) = split(a)?;
    let (stem_b, hi) = split(b)?;
    (stem_a == stem_b && lo <= hi).then(|| (lo..=hi).map(|k| format!("{stem_a}{k}")).collect())
}

/// Parse `[type] newvar [[type] newvar ...]`, `[type] stub*` (expanded to `stub1 ...
/// stub<stub_count>`) or a `stem#a-stem#b` range. Black-box Stata 19.5: other wildcards
/// (`P*_*`) are `r(198)`; a type with no name is `r(103)`; an existing name is `r(110)`.
pub(crate) fn parse_predict_targets(
    session: &StataSession,
    head: &str,
    stub_count: usize,
    default_type: StataStorageType,
) -> Result<PredictTargets, SessionError> {
    let tokens: Vec<&str> = head.split_whitespace().collect();
    if tokens.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let mut vars: Vec<(String, StataStorageType)> = Vec::new();
    let mut pending_type: Option<StataStorageType> = None;
    let mut stub = false;
    for tok in tokens {
        if let Some(st) = StataStorageType::parse(tok)
            && pending_type.is_none()
            && !tok.contains('*')
        {
            if !st.is_numeric() {
                return Err(SessionError::type_mismatch(format!(
                    "{tok} not allowed: predictions are numeric"
                )));
            }
            pending_type = Some(st);
            continue;
        }
        let ty = pending_type.take().unwrap_or(default_type);
        if let Some(stem) = tok.strip_suffix('*') {
            if stem.contains(['*', '?', '~']) || stem.is_empty() || !vars.is_empty() || stub {
                return Err(SessionError::syntax(format!("{tok} invalid name")));
            }
            stub = true;
            for k in 1..=stub_count {
                vars.push((format!("{stem}{k}"), ty));
            }
            continue;
        }
        if !stub
            && let Some((a, b)) = tok.split_once('-')
            && let Some(range) = new_var_range(a, b)
        {
            vars.extend(range.into_iter().map(|name| (name, ty)));
            continue;
        }
        if tok.contains(['*', '?', '~', '-']) || stub {
            return Err(SessionError::syntax(format!("{tok} invalid name")));
        }
        vars.push((tok.to_string(), ty));
    }
    if pending_type.is_some() {
        return Err(SessionError::runtime(103, "too few variables specified"));
    }
    for (name, _) in &vars {
        if !is_valid_stata_varname(name) {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
        if session.dataset().variable_index(name).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    for (i, (a, _)) in vars.iter().enumerate() {
        if vars[..i].iter().any(|(b, _)| b == a) {
            return Err(SessionError::runtime(110, format!("{a} already defined")));
        }
    }
    Ok(PredictTargets { vars })
}

/// A column of type `storage` with the value of every row, `.` where it is `None` or not finite,
/// and the number of its missing values. All rows but the `few_rows`, if given, are `None`.
fn prediction_column(
    storage: StataStorageType,
    n_obs: usize,
    few_rows: Option<&[usize]>,
    value_of: &mut dyn FnMut(usize) -> Result<Option<f64>, SessionError>,
) -> Result<(ColumnData, usize), SessionError> {
    macro_rules! column {
        ($variant:ident, $to_cell:ident) => {{
            const NONE: StataNum = StataNum::Missing(StataMissing::Dot);
            let mut cell_of = |row: usize| -> Result<_, SessionError> {
                let value = value_of(row)?.filter(|v| v.is_finite());
                Ok(value.map_or(NONE, StataNum::from_f64).$to_cell())
            };
            let mut missing = 0usize;
            let cells = match few_rows {
                Some(rows) => {
                    let mut cells = vec![NONE.$to_cell(); n_obs];
                    missing += n_obs;
                    for &row in rows {
                        cells[row] = cell_of(row)?;
                        missing -= usize::from(!cells[row].is_missing());
                    }
                    cells
                }
                None => {
                    let mut cells = Vec::with_capacity(n_obs);
                    for row in 0..n_obs {
                        let cell = cell_of(row)?;
                        missing += usize::from(cell.is_missing());
                        cells.push(cell);
                    }
                    cells
                }
            };
            let cells = PackedCol::from_vec_with_hint(cells, Some(missing > 0));
            Ok((ColumnData::$variant(cells), missing))
        }};
    }
    match storage {
        StataStorageType::Byte => column!(Byte, to_packed_byte),
        StataStorageType::Int => column!(Int, to_packed_int),
        StataStorageType::Long => column!(Long, to_packed_long),
        StataStorageType::Float => column!(Float, to_packed_float),
        StataStorageType::Double => column!(Double, to_packed_double),
        StataStorageType::Str(_) | StataStorageType::StrL => {
            Err(SessionError::type_mismatch("type mismatch"))
        }
    }
}

/// Add one prediction variable (`None` / non-finite values are missing `.`) with `label`,
/// writing Stata's `(# missing values generated)` note; returns the missing count.
pub(crate) fn add_prediction_variable(
    session: &mut StataSession,
    name: &str,
    storage: StataStorageType,
    values: &[Option<f64>],
    label: &str,
) -> Result<usize, SessionError> {
    let n_obs = session.dataset().n_obs();
    let mut value_of = |row: usize| Ok(values.get(row).copied().flatten());
    let (col, missing) = prediction_column(storage, n_obs, None, &mut value_of)?;
    let mut var = StataVariable::new(name, col);
    var.label = (!label.is_empty()).then(|| label.to_string());
    session.dataset_mut().add_variable_unchecked_valid(var)?;
    if missing > 0 {
        session.write_output_line(&format!(
            "({missing} missing value{} generated)",
            if missing == 1 { "" } else { "s" }
        ));
    }
    Ok(missing)
}

/// The `if`/`in` row mask of a `predict` head (`newvars [if] [in]`), and the head text.
pub(crate) fn predict_head_and_mask(
    session: &StataSession,
    main_raw: &str,
) -> Result<(String, Vec<bool>), SessionError> {
    let (head, if_expr, in_range) = extract_if_in(main_raw)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    Ok((head, mask))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_forms_of_a_loop_have_the_bits_of_single_rows() {
        let mut session = StataSession::new(std::env::temp_dir());
        let data = "set obs 1300\nset seed 3\ngen double x = rnormal()\ngen float z = 1/(_n-400)\n\
                    gen byte g = mod(_n, 5)\ngen int h = mod(_n, 40)\ngen long w = _n\ngen long k = mod(_n, 13)\n\
                    gen y = x + z + g/3 + rnormal()\ngen byte d = y > 0\ngen byte p = g == 4\n\
                    replace d = 1 if p\nreplace x = .b in 700\nreplace h = . in 1290\ngen t = _n\ntsset t\n";
        session.run_script(data).unwrap();
        for (command, in_blocks) in [
            ("regress y x z w", true),
            ("regress y x i.h, noconstant", true),
            ("regress y c.(x z w)##c.(x z w) c.w#c.x#c.z i.g i.k", true),
            ("regress y x z i.h#c.w i.g", true),
            ("logit d x p i.h", true),
            ("areg y x i.g, absorb(h)", true),
            ("regress y L.x x i.g", false),
        ] {
            session.run_script(command).unwrap();
            let est = session.active_estimation().unwrap().clone();
            let size = est.b.len();
            let v = crate::estimation::ml_common::transpose(&est.v, size, size);
            let few = [3, 700, 1290];
            for rows in [None, Some(&few[..])] {
                let mut read = FormRows::new(&est, &session, rows);
                // Every row, then some again in another order.
                for row in (0..1300).chain([0, 1299, 700, 511, 512, 3]) {
                    let zero = UnseenLevelPolicy::Zero;
                    let x = est.design.evaluate_row(session.dataset(), row, zero);
                    let x = x.unwrap();
                    let found = read.get(row).unwrap();
                    assert_eq!(found.is_some(), x.is_some(), "{command} {row}");
                    let (Some(found), Some(x)) = (found, x) else {
                        continue;
                    };
                    assert_eq!(found.all, x);
                    let bits = |value: Option<f64>| value.map(f64::to_bits);
                    let expected = quad_form_value(&x, &v);
                    assert_eq!(bits(found.quad_form(&v)), bits(expected), "{command} {row}");
                    let xb: f64 = x.iter().zip(&est.b).map(|(x, b)| x * b).sum();
                    assert_eq!(found.xb(&est.b), xb, "{command} {row}");
                    assert_eq!(found.quad_form(&v[1..]), None);
                }
                assert_eq!(read.blocks.is_some(), in_blocks && rows.is_none());
            }
        }
    }
}
