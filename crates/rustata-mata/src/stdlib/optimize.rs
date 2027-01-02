//! `optimize()`: Mata's general function optimizer supporting Newton–Raphson (`nr`), BFGS
//! (`bfgs`), DFP (`dfp`), BHHH (`bhhh`), hybrid schedules, linear equality constraints, and
//! Nelder–Mead (`nm`).
//!
//! The problem handle `S = optimize_init()` is an ordinary struct value, so `S2 = S` copies it
//! and `optimize(S)` updates the caller's variable.

use std::collections::BTreeMap;

use super::*;
use crate::linalg::QuadSum;
use crate::opt_core::{
    ConstraintSystem, EvalOutput, OptConfig, OptEvaluator, OptResult, SingularHMethod,
    TechniqueSchedule, evaluate_once, optimize_derivative, sandwich_vce,
};
use crate::value::MataStruct;

const TYPE_NAME: &str = "optimize__struct";
const DEFAULT_MAXITER: f64 = 300.0;
/// Rows of `optimize_result_iterationlog()`.
const LOG_ROWS: usize = 20;
/// After one of these settings, changed or not, the next run starts at the starting values. After the
/// others, new starting values included, it goes on where the last one ended.
const RESTARTS: [&str; 7] = [
    "evaluator",
    "evaluatortype",
    "technique",
    "singularHmethod",
    "constraints",
    "colstripe",
    "nmsimplexdeltas",
];

pub(super) fn register(
    map: &mut std::collections::HashMap<&'static str, super::BuiltinEntry>,
    next_id: &mut u16,
) {
    use crate::effects::{BuiltinArgMode as B, BuiltinEffects as E, BuiltinMeta as M};
    super::register_builtins!(map, next_id,
        "optimize_init" [M::PURE_READONLY] => |c| {
            c.arity(0, 0)?;
            Ok(MataValue::structure(new_handle()?))
        },
        "optimize" | "_optimize" [M::mutate_slot(1 << 0, E::ALL)] => |c| {
            c.arity(1, 1)?;
            let mut s = handle(c, 0)?;
            let outcome = run(c, &mut s, false)?;
            c.set(0, MataValue::structure(s.clone()))?;
            if c.name == "_optimize" {
                say_error(c, &s, &outcome);
                return Ok(rs(outcome.errorcode));
            }
            if outcome.errorcode != 0.0 {
                return Err(MataError::runtime(outcome.returncode, outcome.errortext));
            }
            Ok(field(&s, "r_params"))
        },
        "optimize_evaluate" | "_optimize_evaluate" [M::mutate_slot(1 << 0, E::ALL)] => |c| {
            c.arity(1, 1)?;
            let mut s = handle(c, 0)?;
            let outcome = run(c, &mut s, true)?;
            c.set(0, MataValue::structure(s.clone()))?;
            if c.name == "_optimize_evaluate" {
                say_error(c, &s, &outcome);
                return Ok(rs(outcome.errorcode));
            }
            if outcome.errorcode != 0.0 {
                return Err(MataError::runtime(outcome.returncode, outcome.errortext));
            }
            Ok(MataValue::Void)
        },
        "optimize_query" [M::readonly(E::WRITES_HOST)] => |c| {
            c.arity(1, 1)?;
            let s = handle(c, 0)?;
            let msg = format!(
                "which:         {}\ntechnique:     {}\nevaluatortype: {}\n",
                string_of(&field(&s, "which")),
                string_of(&field(&s, "technique")),
                string_of(&field(&s, "evaluatortype")),
            );
            c.host_mut().write_output(&msg);
            Ok(MataValue::Void)
        },
        "optimize_init_evaluator" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| {
            setter(c, "evaluator", |v| match v {
                MataValue::Pointer(m) if m.is_scalar() => Ok(v.clone()),
                _ => Err(MataError::TypeMismatch {
                    rc: 3260,
                    message: "optimize_init_evaluator(): function pointer required".into(),
                }),
            })
        },
        "optimize_init_evaluatortype" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "evaluatortype", lowercase_choice),
        "optimize_init_which" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| {
            setter(c, "which", |v| {
                let s = lowercase_choice(v)?;
                match string_of(&s).as_str() {
                    "min" | "max" => Ok(s),
                    _ => Err(range_error("optimize_init_which()")),
                }
            })
        },
        "optimize_init_negH" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| {
            setter(c, "negH", |v| {
                let s = lowercase_choice(v)?;
                match string_of(&s).as_str() {
                    "on" | "off" => Ok(s),
                    _ => Err(range_error("optimize_init_negH()")),
                }
            })
        },
        "optimize_init_technique" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "technique", lowercase_choice),
        "optimize_init_singularHmethod" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "singularHmethod", lowercase_choice),
        "optimize_init_params" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "params", real_any),
        "optimize_init_nmsimplexdeltas" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "nmsimplexdeltas", simplex_deltas),
        "optimize_init_constraints" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "constraints", real_any),
        "optimize_init_cluster" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "cluster", |v| Ok(v.clone())),
        "optimize_init_colstripe" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "colstripe", |v| Ok(v.clone())),
        "optimize_init_conv_maxiter" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "maxiter", real_any),
        "optimize_init_conv_ptol" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "ptol", real_any),
        "optimize_init_conv_vtol" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "vtol", real_any),
        "optimize_init_conv_nrtol" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "nrtol", real_any),
        "optimize_init_conv_ignorenrtol" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "ignorenrtol", lowercase_choice),
        "optimize_init_conv_warning" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "warning", lowercase_choice),
        "optimize_init_tracelevel" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "tracelevel", lowercase_choice),
        "optimize_init_trace_dots" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "trace_dots", lowercase_choice),
        "optimize_init_trace_value" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "trace_value", lowercase_choice),
        "optimize_init_trace_tol" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "trace_tol", lowercase_choice),
        "optimize_init_trace_step" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "trace_step", lowercase_choice),
        "optimize_init_trace_paramdiffs" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "trace_paramdiffs", lowercase_choice),
        "optimize_init_trace_params" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "trace_params", lowercase_choice),
        "optimize_init_trace_gradient" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "trace_gradient", lowercase_choice),
        "optimize_init_trace_Hessian" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "trace_Hessian", lowercase_choice),
        "optimize_init_evaluations" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "evaluations", lowercase_choice),
        "optimize_init_verbose" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "verbose", real_any),
        "optimize_init_deriv_usemin" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "deriv_usemin", lowercase_choice),
        "optimize_init_deriv_min" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "deriv_min", real_any),
        "optimize_init_valueid" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "valueid", |v| Ok(v.clone())),
        "optimize_init_iterid" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "iterid", |v| Ok(v.clone())),
        "optimize_init_narguments" [M::mutate_from(2, B::MutateSlot(1 << 0), E::PURE)] => |c| setter(c, "nargs", real_any),
        "optimize_init_argument" [M::mutate_from(3, B::MutateSlot(1 << 0), E::PURE)] => |c| {
            c.arity(2, 3)?;
            let mut s = handle(c, 0)?;
            let k = c.real_scalar(1)?.value().unwrap_or(0.0);
            if !(1.0..=9.0).contains(&k) {
                return Err(range_error("optimize_init_argument()"));
            }
            let key = format!("arg{}", k as usize);
            if !c.has(2) {
                return Ok(field(&s, &key));
            }
            let v = c.value(2)?.into_owned();
            set_field(&mut s, &key, v);
            let nargs = field_f64(&s, "nargs").unwrap_or(0.0).max(k);
            set_field(&mut s, "nargs", rs(nargs));
            c.set(0, MataValue::structure(s))?;
            Ok(MataValue::Void)
        },
        "optimize_result_params" [M::PURE_READONLY] => |c| result(c, "r_params"),
        "optimize_result_value" [M::PURE_READONLY] => |c| result(c, "r_value"),
        "optimize_result_value0" [M::PURE_READONLY] => |c| result(c, "r_value0"),
        "optimize_result_gradient" [M::PURE_READONLY] => |c| result(c, "r_gradient"),
        "optimize_result_scores" [M::PURE_READONLY] => |c| result(c, "r_scores"),
        "optimize_result_Hessian" [M::PURE_READONLY] => |c| result(c, "r_Hessian"),
        "optimize_result_V" [M::PURE_READONLY] => |c| result(c, "r_V"),
        "optimize_result_Vtype" [M::PURE_READONLY] => |c| result(c, "r_Vtype"),
        "optimize_result_V_oim" [M::PURE_READONLY] => |c| result(c, "r_V_oim"),
        "optimize_result_V_opg" [M::PURE_READONLY] => |c| result(c, "r_V_opg"),
        "optimize_result_V_robust" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let s = handle(c, 0)?;
            let err = string_of(&field(&s, "r_V_robust_err"));
            if !err.is_empty() {
                return Err(MataError::host(3498, err));
            }
            Ok(field(&s, "r_V_robust"))
        },
        "optimize_result_iterations" [M::PURE_READONLY] => |c| result(c, "r_iterations"),
        "optimize_result_converged" [M::PURE_READONLY] => |c| result(c, "r_converged"),
        "optimize_result_iterationlog" [M::PURE_READONLY] => |c| result(c, "r_iterationlog"),
        "optimize_result_evaluations" [M::PURE_READONLY] => |c| result(c, "r_evaluations"),
        "optimize_result_errorcode" [M::PURE_READONLY] => |c| result(c, "r_errorcode"),
        "optimize_result_errortext" [M::PURE_READONLY] => |c| result(c, "r_errortext"),
        "optimize_result_returncode" [M::PURE_READONLY] => |c| result(c, "r_returncode"),
    );
}

fn optimize_handle_layout() -> std::sync::Arc<crate::value::StructLayout> {
    static LAYOUT: std::sync::OnceLock<std::sync::Arc<crate::value::StructLayout>> =
        std::sync::OnceLock::new();
    std::sync::Arc::clone(LAYOUT.get_or_init(|| {
        let mut names: Vec<String> = vec![
            "evaluator".into(),
            "evaluatortype".into(),
            "which".into(),
            "negH".into(),
            "technique".into(),
            "singularHmethod".into(),
            "params".into(),
            "nmsimplexdeltas".into(),
            "constraints".into(),
            "cluster".into(),
            "colstripe".into(),
            "maxiter".into(),
            "ptol".into(),
            "vtol".into(),
            "nrtol".into(),
            "ignorenrtol".into(),
            "warning".into(),
            "tracelevel".into(),
            "trace_dots".into(),
            "trace_value".into(),
            "trace_tol".into(),
            "trace_step".into(),
            "trace_paramdiffs".into(),
            "trace_params".into(),
            "trace_gradient".into(),
            "trace_Hessian".into(),
            "evaluations".into(),
            "verbose".into(),
            "deriv_usemin".into(),
            "deriv_min".into(),
            "valueid".into(),
            "iterid".into(),
            "nargs".into(),
            "r_params".into(),
            "r_value".into(),
            "r_value0".into(),
            "r_gradient".into(),
            "r_scores".into(),
            "r_Hessian".into(),
            "r_V".into(),
            "r_Vtype".into(),
            "r_V_oim".into(),
            "r_V_opg".into(),
            "r_V_robust".into(),
            "r_V_robust_err".into(),
            "r_iterations".into(),
            "r_converged".into(),
            "r_iterationlog".into(),
            "r_evaluations".into(),
            "r_errorcode".into(),
            "r_errortext".into(),
            "r_returncode".into(),
            "restart".into(),
            "log".into(),
        ];
        names.extend((1..=9).map(|k| format!("arg{k}")));
        crate::value::StructLayout::new(TYPE_NAME, names, false).expect("unique optimize fields")
    }))
}

fn new_handle() -> MataResult<MataStruct> {
    let mut values: Vec<MataValue> = vec![
        MataValue::null_pointer(),
        sv("d0"),
        sv("max"),
        sv("off"),
        sv("nr"),
        sv("m-marquardt"),
        MataValue::default(),
        MataValue::default(),
        MataValue::default(),
        MataValue::default(),
        MataValue::default(),
        rs(DEFAULT_MAXITER),
        rs(1e-6),
        rs(1e-7),
        rs(1e-5),
        sv("off"),
        sv("on"),
        sv("value"),
        sv("off"),
        sv("on"),
        sv("off"),
        sv("off"),
        sv("off"),
        sv("off"),
        sv("off"),
        sv("off"),
        sv("off"),
        rs(1.0),
        sv("off"),
        MataValue::default(),
        sv("f(p)"),
        sv("Iteration"),
        rs(0.0),
        MataValue::default(),
        MataValue::missing(MissingTag::Dot),
        MataValue::missing(MissingTag::Dot),
        MataValue::default(),
        MataValue::default(),
        MataValue::default(),
        MataValue::default(),
        sv("oim"),
        MataValue::default(),
        MataValue::default(),
        MataValue::default(),
        sv(""),
        rs(0.0),
        rs(0.0),
        real_mat_from_slice(LOG_ROWS, 1, &[0.0; LOG_ROWS]),
        rv(Matrix::row_vector(vec![MataReal::new(0.0); 3])),
        rs(0.0),
        sv(""),
        rs(0.0),
        rs(1.0),
        real_mat_from_slice(LOG_ROWS, 1, &[0.0; LOG_ROWS]),
    ];
    values.extend((1..=9).map(|_| MataValue::default()));
    MataStruct::from_layout(optimize_handle_layout(), values)
}

fn handle(c: &Call<'_>, i: usize) -> MataResult<MataStruct> {
    match &*c.value(i)? {
        MataValue::Struct(m) if m.is_scalar() && m.as_slice()[0].type_name() == TYPE_NAME => {
            Ok(m.as_slice()[0].clone())
        }
        _ => Err(MataError::type_mismatch(format!(
            "{}: optimize_init() handle required",
            c.what()
        ))),
    }
}

pub(super) fn field(s: &MataStruct, name: &str) -> MataValue {
    s.field(name).cloned().unwrap_or_default()
}

pub(super) fn field_f64(s: &MataStruct, name: &str) -> Option<f64> {
    match s.field(name) {
        Some(MataValue::RealMatrix(m)) if m.is_scalar() => m.as_slice()[0].value(),
        _ => None,
    }
}

pub(super) fn string_of(v: &MataValue) -> String {
    match v {
        MataValue::StringMatrix(m) if m.is_scalar() => m.as_slice()[0].to_str_lossy().into_owned(),
        _ => String::new(),
    }
}

pub(super) fn set_field(s: &mut MataStruct, name: &str, v: MataValue) {
    if let Some(slot) = s.field_mut(name) {
        *slot = v;
    }
}

fn lowercase_choice(v: &MataValue) -> MataResult<MataValue> {
    match v {
        MataValue::StringMatrix(m) if m.is_scalar() => Ok(sv(m.as_slice()[0]
            .to_str_lossy()
            .trim()
            .to_ascii_lowercase())),
        _ => Err(string_required("optimize_init_*()")),
    }
}

fn real_any(v: &MataValue) -> MataResult<MataValue> {
    match v {
        MataValue::RealMatrix(_) => Ok(v.clone()),
        _ => Err(real_required("optimize_init_*()")),
    }
}

/// `optimize_init_nmsimplexdeltas()` takes a row of numbers, also an empty one.
fn simplex_deltas(v: &MataValue) -> MataResult<MataValue> {
    let v = real_any(v)?;
    if let MataValue::RealMatrix(m) = &v {
        if m.rows() != 1 {
            return Err(MataError::runtime(3202, "rowvector required"));
        }
        if m.as_slice().iter().any(|x| x.is_missing()) {
            return Err(MataError::runtime(3498, "missing values not allowed"));
        }
    }
    Ok(v)
}

/// The edges of the first simplex, one for each of the `n` parameters. One number counts for all of
/// them, and so does any count of equal numbers, which Stata then keeps as one. A run that goes on with
/// the last one takes them as they are, whatever `ptol` has become.
fn simplex_edges(s: &mut MataStruct, n: usize) -> Result<Vec<f64>, Outcome> {
    let deltas = numbers(s, "nmsimplexdeltas");
    let ptol = field_f64(s, "ptol").unwrap_or(1e-6);
    let (code, returncode, text) = if deltas.is_empty() {
        (17.0, 111, "simplex delta required")
    } else if restarts(s) && deltas.iter().any(|d| d.abs() < 10.0 * ptol) {
        let text = "simplex delta value too small (must be greater than 10*ptol in absolute value)";
        (19.0, 198, text)
    } else if deltas.iter().all(|d| *d == deltas[0]) {
        set_field(s, "nmsimplexdeltas", rs(deltas[0]));
        return Ok(vec![deltas[0]; n]);
    } else if deltas.len() == n {
        return Ok(deltas);
    } else {
        let text = "simplex delta not conformable with parameter vector";
        (18.0, 3499, text)
    };
    // The results of an earlier run stay, but for the parameters.
    let converged = field(s, "r_converged");
    let failed = fail(s, code, returncode, text);
    set_field(s, "r_converged", converged);
    let params = field(s, "params");
    set_field(s, "r_params", params);
    Err(failed)
}

/// `optimize_init_X(S, v)` stores `v`; `optimize_init_X(S)` returns the setting.
fn setter(
    c: &mut Call<'_>,
    key: &str,
    check: impl Fn(&MataValue) -> MataResult<MataValue>,
) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let mut s = handle(c, 0)?;
    if !c.has(1) {
        return Ok(field(&s, key));
    }
    let v = check(&*c.value(1)?)?;
    set_field(&mut s, key, v);
    if RESTARTS.contains(&key) {
        set_field(&mut s, "restart", rs(1.0));
    }
    if key == "params" {
        set_field(&mut s, "r_value0", MataValue::missing(MissingTag::Dot));
    }
    c.set(0, MataValue::structure(s))?;
    Ok(MataValue::Void)
}

fn result(c: &mut Call<'_>, key: &str) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    let s = handle(c, 0)?;
    Ok(field(&s, key))
}

struct Outcome {
    errorcode: f64,
    returncode: i32,
    errortext: String,
}

/// One evaluator call; `+inf` stands for a missing value of the minimized objective.
struct Problem {
    name: String,
    gf: bool,
    maximize: bool,
    extra: Vec<MataValue>,
    calls: std::cell::Cell<usize>,
}

pub(super) fn missing_real_matrix(rows: usize, cols: usize) -> MataValue {
    let cells = vec![MataReal::MISSING; rows.saturating_mul(cols)];
    Matrix::from_vec(rows, cols, cells).map_or_else(|_| MataValue::default(), rv)
}

impl Problem {
    fn eval(&self, c: &mut Call<'_>, p: &[f64]) -> MataResult<(f64, MataReal)> {
        let dim = p.len();
        let mut args = Vec::with_capacity(self.extra.len() + 5);
        args.push(rs(0.0));
        args.push(rv(Matrix::row_vector(
            p.iter().map(|x| MataReal::new(*x)).collect(),
        )));
        args.extend(self.extra.iter().cloned());
        if self.gf {
            args.push(missing_real_matrix(0, 1));
            args.push(MataValue::default());
        } else {
            args.push(MataValue::missing(MissingTag::Dot));
            args.push(missing_real_matrix(1, dim));
        }
        args.push(missing_real_matrix(dim, dim));
        let v_index = args.len() - 3;
        self.calls.set(self.calls.get() + 1);
        let (_, outs) = c.vm.call_with_values(*c.host.get_mut(), &self.name, args)?;
        let value = match &outs[v_index] {
            MataValue::RealMatrix(m) if self.gf => {
                let mut total = Some(0.0);
                for x in m.as_slice() {
                    total = match (total, x.value()) {
                        (Some(t), Some(x)) => Some(t + x),
                        _ => None,
                    };
                }
                if m.is_empty() { None } else { total }
            }
            MataValue::RealMatrix(m) if m.is_scalar() => m.as_slice()[0].value(),
            _ => {
                return Err(MataError::type_mismatch(
                    "optimize(): evaluator returned a non-real value",
                ));
            }
        };
        let reported = value.map_or(MataReal::MISSING, MataReal::new);
        let objective = match value {
            Some(v) if self.maximize => -v,
            Some(v) => v,
            None => f64::INFINITY,
        };
        Ok((objective, reported))
    }
}

fn reldif(a: f64, b: f64) -> f64 {
    (a - b).abs() / (b.abs() + 1.0)
}

/// Best = last minimum, worst = first maximum.
fn extremes(vals: &[f64]) -> (usize, usize) {
    let mut lo = 0;
    let mut hi = 0;
    for (i, v) in vals.iter().enumerate() {
        if *v <= vals[lo] {
            lo = i;
        }
        if *v > vals[hi] {
            hi = i;
        }
    }
    (lo, hi)
}

fn fail(s: &mut MataStruct, errorcode: f64, returncode: i32, text: &str) -> Outcome {
    set_field(s, "r_errorcode", rs(errorcode));
    set_field(s, "r_returncode", rs(f64::from(returncode)));
    set_field(s, "r_errortext", sv(text));
    set_field(s, "r_converged", rs(0.0));
    Outcome {
        errorcode,
        returncode,
        errortext: text.to_string(),
    }
}

/// `_optimize()` returns the error, and prints its text unless `verbose` is 0.
fn say_error(c: &mut Call<'_>, s: &MataStruct, outcome: &Outcome) {
    if outcome.errorcode != 0.0 && field_f64(s, "verbose") != Some(0.0) {
        c.host_mut()
            .write_output(&format!("{}\n", outcome.errortext));
    }
}

fn restarts(s: &MataStruct) -> bool {
    field_f64(s, "restart") == Some(1.0)
}

pub(super) fn numbers(s: &MataStruct, name: &str) -> Vec<f64> {
    match s.field(name) {
        Some(MataValue::RealMatrix(m)) => {
            let cells = m.as_slice().iter();
            cells.map(|x| x.value().unwrap_or(f64::NAN)).collect()
        }
        _ => Vec::new(),
    }
}

/// Where the next run starts, see [`RESTARTS`].
fn start(s: &mut MataStruct) -> Result<Vec<f64>, Outcome> {
    let p = numbers(s, if restarts(s) { "params" } else { "r_params" });
    if p.is_empty() {
        let text = "starting values for parameters required";
        return Err(fail(s, 25.0, 198, text));
    }
    if p.iter().any(|x| !x.is_finite()) {
        let text = "missing parameter values not allowed";
        return Err(fail(s, 26.0, 198, text));
    }
    Ok(p)
}

/// The evaluator's name.
fn evaluator(s: &mut MataStruct) -> Result<String, Outcome> {
    if let MataValue::Pointer(m) = field(s, "evaluator")
        && m.is_scalar()
        && let MataPointer::Function(f) = &m.as_slice()[0]
    {
        return Ok(f.to_string());
    }
    Err(fail(s, 24.0, 111, "evaluator function required"))
}

/// Posts the last values by iteration. Stata writes them round and round into its rows, and what earlier
/// runs left there stays behind them.
fn post_log(s: &mut MataStruct, values: &[f64]) {
    let mut log = numbers(s, "log");
    for (i, value) in values.iter().enumerate() {
        log[i % LOG_ROWS] = *value;
    }
    set_field(s, "log", real_mat_from_slice(LOG_ROWS, 1, &log));
    if values.len() > LOG_ROWS {
        log.rotate_left(values.len() % LOG_ROWS);
    }
    set_field(s, "r_iterationlog", real_mat_from_slice(LOG_ROWS, 1, &log));
}

/// Adds evaluator calls by `todo` to those of earlier runs, if they are to be counted.
fn count_evaluations(s: &mut MataStruct, calls: [usize; 3]) {
    if string_of(&field(s, "evaluations")) == "on" {
        let before = numbers(s, "r_evaluations").into_iter();
        let sums: Vec<f64> = before.zip(calls).map(|(a, b)| a + b as f64).collect();
        set_field(s, "r_evaluations", real_mat_from_slice(1, 3, &sums));
    }
}

#[allow(clippy::too_many_lines)]
fn run(c: &mut Call<'_>, s: &mut MataStruct, evaluate_only: bool) -> MataResult<Outcome> {
    let technique = string_of(&field(s, "technique"));
    let is_nm = technique.split_whitespace().next() == Some("nm");
    if is_nm && !evaluate_only {
        return run_nelder_mead(c, s);
    }
    if is_nm
        && evaluator(s).is_ok()
        && let Ok(p) = start(s)
        && let Err(outcome) = simplex_edges(s, p.len())
    {
        return Ok(outcome);
    }
    run_derivative(c, s, &technique, evaluate_only)
}

struct MataOptEvaluator<'a, 'b> {
    c: &'a mut Call<'b>,
    name: String,
    dim: usize,
    gf: bool,
    has_grad: bool,
    has_hess: bool,
    is_debug: bool,
    prealloc_h: bool,
    neg_h: bool,
    maximize: bool,
    extra: Vec<MataValue>,
    /// What `g` holds when an evaluator that is not `gf` starts, as the last run left it; missing if
    /// `None`. A numerical Hessian has its own for the points above and below.
    last_g: Option<Vec<f64>>,
    /// Calls by `todo`.
    calls: [usize; 3],
}

impl MataOptEvaluator<'_, '_> {
    fn invoke(&mut self, p: &[f64], todo: u8) -> MataResult<(MataValue, MataValue, MataValue)> {
        let mut args = Vec::with_capacity(self.extra.len() + 5);
        args.push(rs(f64::from(todo)));
        args.push(rv(Matrix::row_vector(
            p.iter().map(|x| MataReal::new(*x)).collect(),
        )));
        args.extend(self.extra.iter().cloned());
        // Pre-allocate `(v, g, H)` to match StataNow/SE 19.5's evaluator input shapes so
        // typed evaluators (`real rowvector g`, `real colvector v`) and in-place element writes
        // (`g[i] = ...`, `H[i,j] = ...`) behave identically to Stata.
        if self.gf {
            args.push(missing_real_matrix(0, 1));
            args.push(MataValue::default());
        } else {
            args.push(MataValue::missing(MissingTag::Dot));
            if todo >= 1 || (self.has_grad && !self.is_debug) {
                args.push(match &self.last_g {
                    Some(g) => real_mat_from_slice(1, self.dim, g),
                    None => missing_real_matrix(1, self.dim),
                });
            } else {
                args.push(missing_real_matrix(1, 0));
            }
        }
        if todo >= 2
            || (self.is_debug && todo >= 1)
            || (!self.is_debug && self.has_grad && self.prealloc_h)
        {
            args.push(missing_real_matrix(self.dim, self.dim));
        } else {
            args.push(MataValue::default());
        }
        self.calls[usize::from(todo.min(2))] += 1;
        let v_index = args.len() - 3;
        let g_index = args.len() - 2;
        let h_index = args.len() - 1;
        let (_, outs) = self
            .c
            .vm
            .call_with_values(*self.c.host.get_mut(), &self.name, args)?;
        Ok((
            outs[v_index].clone(),
            outs[g_index].clone(),
            outs[h_index].clone(),
        ))
    }
}

impl OptEvaluator<MataError> for MataOptEvaluator<'_, '_> {
    fn dim(&self) -> usize {
        self.dim
    }
    fn has_grad(&self) -> bool {
        self.has_grad
    }
    fn has_hess(&self) -> bool {
        self.has_hess
    }
    fn has_scores(&self) -> bool {
        self.gf
    }
    /// Stata waits with this look until a result needs the Hessian, and only then counts it.
    fn looks_again(&self) -> bool {
        false
    }

    fn eval_obs_values(&mut self, p: &[f64]) -> MataResult<Option<Vec<f64>>> {
        if !self.gf {
            return Ok(None);
        }
        let (v_val, _, _) = self.invoke(p, 0)?;
        match v_val {
            MataValue::RealMatrix(m) if !m.is_empty() => {
                let mut out = Vec::with_capacity(m.len());
                for cell in m.as_slice() {
                    let Some(x) = cell.value() else {
                        return Ok(None);
                    };
                    out.push(x);
                }
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }

    fn eval_side(&mut self, p: &[f64], last: Option<Vec<f64>>) -> MataResult<Option<Vec<f64>>> {
        let at_b = std::mem::replace(&mut self.last_g, last);
        let out = self.eval(p, 1);
        let last = std::mem::replace(&mut self.last_g, at_b);
        let out = out?;
        if self.gf && out.value.is_none() {
            // Scores do not count where the value is missing
            return Ok(last.or_else(|| Some(vec![f64::NAN; self.dim])));
        }
        Ok(out.grad)
    }

    fn eval(&mut self, p: &[f64], todo: u8) -> MataResult<EvalOutput> {
        let (v_val, g_val, h_val) = self.invoke(p, todo)?;
        let mut value = match &v_val {
            MataValue::RealMatrix(m) if self.gf => {
                if m.is_empty() {
                    None
                } else {
                    // Black-box Stata 19.5: the sum of the rows is that of `quadsum()`.
                    let mut sum = QuadSum::default();
                    let mut ok = true;
                    for x in m.as_slice() {
                        match x.value() {
                            Some(v) => sum.add(v),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    ok.then_some(sum.value())
                }
            }
            MataValue::RealMatrix(m) if m.is_scalar() => m.as_slice()[0].value(),
            _ => {
                return Err(MataError::type_mismatch(
                    "optimize(): evaluator returned a non-real value",
                ));
            }
        };

        let mut grad: Option<Vec<f64>> = None;
        let mut scores: Option<(usize, Vec<f64>)> = None;
        if todo >= 1
            && self.has_grad
            && let MataValue::RealMatrix(m) = &g_val
        {
            if self.gf && m.cols() == self.dim && m.rows() > 0 {
                let n_obs = m.rows();
                let mut sc = Vec::with_capacity(n_obs * self.dim);
                let mut g_sum = vec![QuadSum::default(); self.dim];
                let mut ok = true;
                for r in 0..n_obs {
                    for (col, gs) in g_sum.iter_mut().enumerate().take(self.dim) {
                        match m.get(r, col).copied().and_then(MataReal::value) {
                            Some(x) => {
                                sc.push(x);
                                gs.add(x);
                            }
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok {
                    grad = Some(g_sum.into_iter().map(QuadSum::value).collect());
                    scores = Some((n_obs, sc));
                }
            } else if m.len() == self.dim {
                let cells = m.as_slice().iter();
                grad = Some(cells.map(|c| c.value().unwrap_or(f64::NAN)).collect());
            }
        }
        if todo >= 1 && self.has_grad && grad.is_none() {
            grad = Some(vec![f64::NAN; self.dim]);
            if self.gf {
                value = None; // a missing score counts as a missing value
            }
        }
        if todo >= 1 && !self.gf {
            self.last_g.clone_from(&grad);
        }

        let mut hess: Option<Vec<f64>> = None;
        if todo >= 2
            && self.has_hess
            && let MataValue::RealMatrix(m) = &h_val
            && m.rows() == self.dim
            && m.cols() == self.dim
        {
            let mut h = Vec::with_capacity(self.dim * self.dim);
            let mut ok = true;
            // Stata `negH "on"` means evaluator returns -H for max, +H for min.
            let h_sign = if self.neg_h && self.maximize {
                -1.0
            } else {
                1.0
            };
            for r in 0..self.dim {
                for col in 0..self.dim {
                    match m.get(r, col).copied().and_then(MataReal::value) {
                        Some(x) => h.push(h_sign * x),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                hess = Some(h);
            }
        }

        Ok(EvalOutput {
            value,
            grad,
            hess,
            scores,
            opg: None,
        })
    }
}

pub(super) fn real_mat_from_slice(rows: usize, cols: usize, data: &[f64]) -> MataValue {
    let cells: Vec<MataReal> = data
        .iter()
        .map(|&v| {
            if v.is_finite() {
                MataReal::new(v)
            } else {
                MataReal::MISSING
            }
        })
        .collect();
    Matrix::from_vec(rows, cols, cells).map_or_else(|_| MataValue::default(), rv)
}

fn extract_cluster_ids(v: &MataValue, n_obs: usize) -> Result<Option<(Vec<usize>, usize)>, String> {
    match v {
        MataValue::RealMatrix(m) if m.is_empty() => Ok(None),
        MataValue::StringMatrix(m) if m.is_empty() => Ok(None),
        MataValue::RealMatrix(m) => {
            if (m.rows() != 1 && m.cols() != 1) || m.len() != n_obs {
                return Err("conformability error".to_string());
            }
            let mut map: BTreeMap<(u8, u64), usize> = BTreeMap::new();
            let mut ids = Vec::with_capacity(n_obs);
            for cell in m.as_slice() {
                let key = match cell.value() {
                    Some(x) => {
                        let bits = if x == 0.0 {
                            0.0f64.to_bits()
                        } else {
                            x.to_bits()
                        };
                        (0u8, bits)
                    }
                    None => (1u8, cell.missing_tag().map_or(0u64, |t| t as u64)),
                };
                let next = map.len();
                let id = *map.entry(key).or_insert(next);
                ids.push(id);
            }
            Ok(Some((ids, map.len())))
        }
        MataValue::StringMatrix(m) => {
            if (m.rows() != 1 && m.cols() != 1) || m.len() != n_obs {
                return Err("conformability error".to_string());
            }
            let mut map: BTreeMap<String, usize> = BTreeMap::new();
            let mut ids = Vec::with_capacity(n_obs);
            for cell in m.as_slice() {
                let key = cell.to_str_lossy().into_owned();
                let next = map.len();
                let id = *map.entry(key).or_insert(next);
                ids.push(id);
            }
            Ok(Some((ids, map.len())))
        }
        _ => Err("conformability error".to_string()),
    }
}

#[allow(clippy::too_many_lines)]
fn run_derivative(
    c: &mut Call<'_>,
    s: &mut MataStruct,
    technique: &str,
    evaluate_only: bool,
) -> MataResult<Outcome> {
    let schedule = if evaluate_only && technique.split_whitespace().next() == Some("nm") {
        TechniqueSchedule::default()
    } else {
        match TechniqueSchedule::parse(technique) {
            Ok(sch) => sch,
            Err(msg) => return Ok(fail(s, 111.0, 3498, &msg)),
        }
    };
    let name = match evaluator(s) {
        Ok(name) => name,
        Err(outcome) => return Ok(outcome),
    };
    let evaltype = string_of(&field(s, "evaluatortype"));
    let (gf, has_grad, has_hess) = match evaltype.as_str() {
        "d0" => (false, false, false),
        "d1" | "d1debug" => (false, true, false),
        "d2" | "d2debug" => (false, true, true),
        "gf0" | "v0" => (true, false, false),
        "gf1" | "gf1debug" | "v1" | "v1debug" => (true, true, false),
        "gf2" | "gf2debug" | "v2" | "v2debug" => (true, true, true),
        other => {
            return Ok(fail(
                s,
                111.0,
                3498,
                &format!("evaluator type \"{other}\" not allowed"),
            ));
        }
    };
    let p0 = match start(s) {
        Ok(p0) => p0,
        Err(outcome) => return Ok(outcome),
    };
    let k = p0.len();

    let constraints = match &field(s, "constraints") {
        MataValue::RealMatrix(m) if !m.is_empty() => {
            if m.cols() != k + 1 {
                return Ok(fail(
                    s,
                    111.0,
                    3498,
                    "constraint matrix columns must equal number of parameters + 1",
                ));
            }
            let raw: Vec<f64> = m
                .as_slice()
                .iter()
                .map(|x| x.value().unwrap_or(f64::NAN))
                .collect();
            match ConstraintSystem::from_cns_matrix(&raw, m.rows(), k) {
                Ok(cns) => Some(cns),
                Err(msg) => return Ok(fail(s, 111.0, 3498, &msg)),
            }
        }
        _ => None,
    };

    let maximize = string_of(&field(s, "which")) != "min";
    let singular_h = match string_of(&field(s, "singularHmethod")).as_str() {
        "hybrid" => SingularHMethod::Hybrid,
        _ => SingularHMethod::ModifiedMarquardt,
    };
    let cfg = OptConfig {
        maximize,
        schedule: schedule.clone(),
        singular_h,
        max_iter: field_f64(s, "maxiter").unwrap_or(DEFAULT_MAXITER).max(0.0) as usize,
        ptol: field_f64(s, "ptol").unwrap_or(1e-6),
        vtol: field_f64(s, "vtol").unwrap_or(1e-7),
        nrtol: field_f64(s, "nrtol").unwrap_or(1e-5),
        ignore_nrtol: string_of(&field(s, "ignorenrtol")) == "on",
        constraints,
        ..OptConfig::default()
    };
    let ended = !restarts(s) && field_f64(s, "r_errorcode") != Some(1.0);
    let nargs = field_f64(s, "nargs").unwrap_or(0.0) as usize;
    let extra: Vec<MataValue> = (1..=nargs).map(|i| field(s, &format!("arg{i}"))).collect();
    let cluster_val = field(s, "cluster");
    let neg_h = string_of(&field(s, "negH")) == "on";

    let is_debug = evaltype.ends_with("debug");
    let first_tech = technique.split_whitespace().next().unwrap_or("nr");
    let prealloc_h = evaluate_only || !matches!(first_tech, "bfgs" | "dfp");
    let (mut res, calls): (OptResult, [usize; 3]) = {
        let mut ev = MataOptEvaluator {
            c,
            name,
            dim: k,
            gf,
            has_grad,
            has_hess,
            is_debug,
            prealloc_h,
            neg_h,
            maximize,
            extra,
            last_g: None,
            calls: [0; 3],
        };
        if evaluate_only {
            if ended {
                // After a run Stata tells the value where that ended, and nothing else changes
                let value = ev.eval(&p0, 0)?.value.unwrap_or(f64::NAN);
                set_field(s, "r_value", real_mat_from_slice(1, 1, &[value]));
                return Ok(Outcome {
                    errorcode: 0.0,
                    returncode: 0,
                    errortext: String::new(),
                });
            }
            (evaluate_once(&mut ev, &p0, &cfg)?, ev.calls)
        } else {
            (optimize_derivative(&mut ev, &p0, &cfg)?, ev.calls)
        }
    };

    if gf && res.error_code == 5 {
        res.error_code = 6;
        res.error_text =
            "could not calculate numerical derivatives -- flat or discontinuous region encountered"
                .to_string();
    }
    let failed = res.error_code != 0; // Stata still tells where it was then
    let counted = res.iterations + usize::from(!evaluate_only && !res.ilog.is_empty()); // the start counts, too
    set_field(s, "r_iterations", rs(counted as f64));
    set_field(s, "r_params", real_mat_from_slice(1, k, &res.params));
    set_field(s, "restart", rs(0.0));
    count_evaluations(s, calls);
    set_field(
        s,
        "r_value",
        MataValue::RealMatrix(Matrix::scalar(if res.value.is_finite() {
            MataReal::new(res.value)
        } else {
            MataReal::MISSING
        })),
    );
    set_field(
        s,
        "r_value0",
        MataValue::RealMatrix(Matrix::scalar(if res.value0.is_finite() {
            MataReal::new(res.value0)
        } else {
            MataReal::MISSING
        })),
    );
    set_field(s, "r_gradient", real_mat_from_slice(1, k, &res.grad));
    set_field(s, "r_Hessian", real_mat_from_slice(k, k, &res.hess));
    if failed {
        set_field(s, "r_V", real_mat_from_slice(k, k, &res.hess));
        set_field(s, "r_V_oim", real_mat_from_slice(k, k, &res.hess));
        let code = f64::from(res.error_code);
        return Ok(fail(s, code, res.return_code, &res.error_text));
    }
    let v_oim_val = real_mat_from_slice(k, k, &res.v_oim);
    set_field(s, "r_V_oim", v_oim_val.clone());

    let v_opg_val = match &res.v_opg {
        Some(v) => real_mat_from_slice(k, k, v),
        None => MataValue::default(),
    };
    set_field(s, "r_V_opg", v_opg_val.clone());

    let (v_robust_val, v_robust_err) = if let Some((n_obs, ref sc)) = res.scores {
        set_field(s, "r_scores", real_mat_from_slice(n_obs, k, sc));
        match extract_cluster_ids(&cluster_val, n_obs) {
            Ok(cl) => {
                let vr = sandwich_vce(
                    &res.v_oim,
                    k,
                    sc,
                    n_obs,
                    None,
                    false,
                    cl.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
                    n_obs as f64,
                );
                (real_mat_from_slice(k, k, &vr), String::new())
            }
            Err(msg) => (MataValue::default(), msg),
        }
    } else {
        set_field(s, "r_scores", MataValue::default());
        (MataValue::default(), String::new())
    };
    set_field(s, "r_V_robust", v_robust_val);
    set_field(s, "r_V_robust_err", sv(&v_robust_err));

    let (v_default, v_type) = if schedule.is_pure_bhhh() && res.v_opg.is_some() {
        (v_opg_val, "opg")
    } else {
        (v_oim_val, "oim")
    };
    set_field(s, "r_V", v_default);
    set_field(s, "r_Vtype", sv(v_type));

    set_field(s, "r_converged", rs(f64::from(res.converged)));
    if !evaluate_only {
        post_log(s, &res.ilog);
    }
    set_field(s, "r_errorcode", rs(0.0));
    set_field(s, "r_returncode", rs(0.0));
    set_field(s, "r_errortext", sv(""));
    Ok(Outcome {
        errorcode: 0.0,
        returncode: 0,
        errortext: String::new(),
    })
}

#[allow(clippy::too_many_lines)]
fn run_nelder_mead(c: &mut Call<'_>, s: &mut MataStruct) -> MataResult<Outcome> {
    let name = match evaluator(s) {
        Ok(name) => name,
        Err(outcome) => return Ok(outcome),
    };
    let evaltype = string_of(&field(s, "evaluatortype"));
    let p0 = match start(s) {
        Ok(p0) => p0,
        Err(outcome) => return Ok(outcome),
    };
    let n = p0.len();
    let deltas = match simplex_edges(s, n) {
        Ok(deltas) => deltas,
        Err(outcome) => return Ok(outcome),
    };
    if !numbers(s, "constraints").is_empty() {
        return Err(MataError::runtime(
            199,
            "optimize(): technique nm with constraints",
        ));
    }
    let nargs = field_f64(s, "nargs").unwrap_or(0.0) as usize;
    let problem = Problem {
        name,
        gf: evaltype.starts_with("gf") || evaltype.starts_with('v'),
        maximize: string_of(&field(s, "which")) != "min",
        extra: (1..=nargs).map(|k| field(s, &format!("arg{k}"))).collect(),
        calls: std::cell::Cell::new(0),
    };
    let maxiter = field_f64(s, "maxiter").unwrap_or(DEFAULT_MAXITER);
    let vtol = field_f64(s, "vtol").unwrap_or(1e-7);
    let ptol = field_f64(s, "ptol").unwrap_or(1e-6);

    // Initial simplex.
    let mut slots: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut v = p0.clone();
            v[i] += deltas[i];
            v
        })
        .collect();
    slots.push(p0.clone());
    let mut vals = Vec::with_capacity(n + 1);
    let mut reported = Vec::with_capacity(n + 1);
    for v in &slots {
        let (f, r) = problem.eval(c, v)?;
        vals.push(f);
        reported.push(r);
    }
    // There are no derivatives
    let none = vec![f64::NAN; n * n];
    set_field(s, "r_gradient", real_mat_from_slice(1, n, &none[..n]));
    for name in ["r_Hessian", "r_V", "r_V_oim", "r_V_robust"] {
        set_field(s, name, real_mat_from_slice(n, n, &none));
    }
    set_field(s, "r_V_robust_err", sv(""));
    set_field(s, "r_Vtype", sv("oim"));
    set_field(s, "restart", rs(0.0));
    if reported.iter().any(|r| r.is_missing()) {
        set_field(s, "r_params", real_mat_from_slice(1, n, &p0));
        for name in ["r_value", "r_value0"] {
            set_field(s, name, MataValue::missing(MissingTag::Dot));
        }
        set_field(s, "r_iterations", rs(0.0));
        count_evaluations(s, [problem.calls.get(), 0, 0]);
        let text = "missing values returned by evaluator";
        return Ok(fail(s, 3.0, 430, text));
    }
    let value0 = MataValue::RealMatrix(Matrix::scalar(reported[n]));
    set_field(s, "r_value0", value0);

    // The log has the values that are made larger, so those of a minimum with the other sign.
    let mut log = vec![-vals[n]];
    let mut it = 0.0f64;
    let mut best;
    let mut converged;
    let mut missing = false;
    // The order of the operations is Stata's, to the last bit: a value in the last place decides which
    // way the simplex goes on a function that is flat or has steps.
    loop {
        let (lo, hi) = extremes(&vals);
        // The parameters of an error are those of the start until the first step is done.
        let kept = if it > 0.0 { lo } else { n };
        best = (slots[kept].clone(), reported[kept], -vals[kept]);
        let mut pairs = slots[lo].iter().zip(&slots[hi]);
        converged = it > 0.0
            && (reldif(vals[lo], vals[hi]) < vtol || pairs.all(|(&a, &b)| reldif(a, b) < ptol));
        if converged || it >= maxiter {
            break;
        }
        it += 1.0;
        if it > 1.0 {
            log.push(-vals[lo]);
        }
        let second = (0..=n)
            .filter(|&i| i != hi)
            .map(|i| vals[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let worst = &slots[hi];
        let mut centroid = vec![0.0; n];
        for row in &slots {
            for (cj, vj) in centroid.iter_mut().zip(row) {
                *cj += vj;
            }
        }
        for (cj, wj) in centroid.iter_mut().zip(worst) {
            *cj = (*cj - wj) / n as f64;
        }
        let r: Vec<f64> = centroid
            .iter()
            .zip(worst)
            .map(|(cj, wj)| 2.0 * cj - wj)
            .collect();
        let (fr, rr) = problem.eval(c, &r)?;
        if rr.is_missing() {
            missing = true;
            break;
        }
        if fr < vals[lo] {
            let further = |by: f64| -> Vec<f64> {
                let pairs = r.iter().zip(&centroid);
                pairs.map(|(rj, cj)| by * rj - cj).collect()
            };
            let mut by = 2.0;
            let e = further(by);
            let (fe, re) = problem.eval(c, &e)?;
            if fe < fr {
                let (mut x, mut fx, mut rx) = (e, fe, re);
                loop {
                    by *= 2.0;
                    let y = further(by);
                    let (fy, ry) = problem.eval(c, &y)?;
                    if fy < fx {
                        (x, fx, rx) = (y, fy, ry);
                    } else {
                        break;
                    }
                }
                slots[hi] = x;
                vals[hi] = fx;
                reported[hi] = rx;
            } else {
                slots[hi] = r;
                vals[hi] = fr;
                reported[hi] = rr;
            }
        } else if fr < second {
            slots[hi] = r;
            vals[hi] = fr;
            reported[hi] = rr;
        } else {
            if fr < vals[hi] {
                slots[hi] = r;
                vals[hi] = fr;
                reported[hi] = rr;
            }
            let nearest = slots[lo].clone();
            for i in 0..=n {
                if i != lo {
                    let v: Vec<f64> = slots[i]
                        .iter()
                        .zip(&nearest)
                        .map(|(a, b)| (a + b) / 2.0)
                        .collect();
                    let (fv, rvv) = problem.eval(c, &v)?;
                    slots[i] = v;
                    vals[i] = fv;
                    reported[i] = rvv;
                }
            }
            missing = reported.iter().any(|value| value.is_missing());
            if missing {
                break;
            }
        }
    }
    let (params, value, logged) = best;
    let params = rv(Matrix::row_vector(
        params.into_iter().map(MataReal::new).collect(),
    ));
    set_field(s, "r_params", params);
    if it > 0.0 && !missing {
        log.push(logged);
    }
    post_log(s, &log);
    count_evaluations(s, [problem.calls.get(), 0, 0]);
    set_field(s, "r_value", MataValue::RealMatrix(Matrix::scalar(value)));
    if missing {
        set_field(s, "r_iterations", rs(it));
        let text = "missing values returned by evaluator";
        return Ok(fail(s, 3.0, 430, text));
    }
    set_field(s, "r_iterations", rs(it + 1.0));
    set_field(s, "r_converged", rs(if converged { 1.0 } else { 0.0 }));
    set_field(s, "r_errorcode", rs(0.0));
    set_field(s, "r_returncode", rs(0.0));
    set_field(s, "r_errortext", sv(""));
    Ok(Outcome {
        errorcode: 0.0,
        returncode: 0,
        errortext: String::new(),
    })
}

#[cfg(test)]
mod tests {
    use crate::vm::MataVm;
    use crate::vm::tests::{TestHost, run, scalar};

    fn solve(body: &str) -> TestHost {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let src = format!(
            "void qfun(todo, p, a, v, g, H) {{\n v = (p[1] - a)^2 + 2*(p[2] + 1)^2 + 3\n}}\n\
             void ros(todo, p, v, g, H) {{\n v = -(100*(p[2] - p[1]^2)^2 + (1 - p[1])^2)\n}}\n{body}"
        );
        run(&mut vm, &mut host, &src).unwrap();
        host
    }

    #[test]
    fn nelder_mead_reproduces_stata_minimization() {
        let h = solve(
            "S = optimize_init()\n optimize_init_evaluator(S, &qfun())\n\
             optimize_init_which(S, \"min\")\n optimize_init_technique(S, \"nm\")\n\
             optimize_init_argument(S, 1, 5)\n optimize_init_nmsimplexdeltas(S, (1, 1))\n\
             optimize_init_params(S, (0, 0))\n optimize_init_conv_ptol(S, 1e-8)\n\
             optimize_init_conv_vtol(S, 1e-10)\n optimize_init_tracelevel(S, \"none\")\n\
             p = optimize(S)\n st_numscalar(\"p1\", p[1])\n st_numscalar(\"p2\", p[2])\n\
             st_numscalar(\"v\", optimize_result_value(S))\n\
             st_numscalar(\"it\", optimize_result_iterations(S))\n\
             st_numscalar(\"conv\", optimize_result_converged(S))\n",
        );
        assert!((scalar(&h, "p1") - 5.0).abs() < 1e-4);
        assert!((scalar(&h, "p2") + 1.0).abs() < 1e-4);
        assert!((scalar(&h, "v") - 3.0).abs() < 1e-9);
        assert_eq!(scalar(&h, "it"), 26.0);
        assert_eq!(scalar(&h, "conv"), 1.0);
    }

    #[test]
    fn nelder_mead_stops_at_maxiter_without_converging() {
        let h = solve(
            "S = optimize_init()\n optimize_init_evaluator(S, &qfun())\n\
             optimize_init_which(S, \"min\")\n optimize_init_technique(S, \"nm\")\n\
             optimize_init_argument(S, 1, 5)\n optimize_init_nmsimplexdeltas(S, (1, 1))\n\
             optimize_init_params(S, (0, 0))\n optimize_init_conv_maxiter(S, 5)\n\
             rc = _optimize(S)\n p = optimize_result_params(S)\n\
             st_numscalar(\"p1\", p[1])\n st_numscalar(\"p2\", p[2])\n st_numscalar(\"rc\", rc)\n\
             st_numscalar(\"v\", optimize_result_value(S))\n\
             st_numscalar(\"it\", optimize_result_iterations(S))\n\
             st_numscalar(\"conv\", optimize_result_converged(S))\n",
        );
        assert_eq!(scalar(&h, "p1"), 3.8125);
        assert_eq!(scalar(&h, "p2"), -1.75);
        assert_eq!(scalar(&h, "v"), 5.53515625);
        assert_eq!(scalar(&h, "it"), 6.0);
        assert_eq!(scalar(&h, "conv"), 0.0);
        assert_eq!(scalar(&h, "rc"), 0.0);
    }

    #[test]
    fn nelder_mead_maximizes_rosenbrock_like_stata() {
        let h = solve(
            "S = optimize_init()\n optimize_init_evaluator(S, &ros())\n\
             optimize_init_technique(S, \"nm\")\n optimize_init_nmsimplexdeltas(S, (.1, .1))\n\
             optimize_init_params(S, (-1.2, 1))\n optimize_init_tracelevel(S, \"none\")\n\
             p = optimize(S)\n st_numscalar(\"p1\", p[1])\n st_numscalar(\"p2\", p[2])\n\
             st_numscalar(\"v\", optimize_result_value(S))\n\
             st_numscalar(\"it\", optimize_result_iterations(S))\n",
        );
        assert!((scalar(&h, "p1") - 1.000006807608257).abs() < 1e-12);
        assert!((scalar(&h, "p2") - 1.0000045366226717).abs() < 1e-12);
        let v = scalar(&h, "v");
        // The evaluator cancels catastrophically near the optimum: agree to 1e-6 relative.
        assert!((v / -8.288514292988454e-9 - 1.0).abs() < 1e-6, "{v:e}");
        assert_eq!(scalar(&h, "it"), 93.0);
    }

    #[test]
    fn derivative_techniques_nr_bfgs_dfp_bhhh_and_constraints() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let src = r#"
void myq(todo, p, v, g, H) {
    v = -((p[1] - 2)^2 + 3*(p[2] + 1)^2)
    if (todo >= 1) g = (-2*(p[1] - 2), -6*(p[2] + 1))
    if (todo >= 2) H = (-2, 0 \ 0, -6)
}
void mygf(todo, p, x, y, v, g, H) {
    v = -(y - (p[1] :* x :+ p[2])):^2 :/ 2
    if (todo >= 1) g = (y - (p[1] :* x :+ p[2])) :* (x, J(rows(x), 1, 1))
}
S = optimize_init()
optimize_init_evaluator(S, &myq())
optimize_init_evaluatortype(S, "d2")
optimize_init_params(S, (0, 0))
optimize_init_tracelevel(S, "none")
p_nr = optimize(S)
V_nr = optimize_result_V_oim(S)
st_numscalar("nr_p1", p_nr[1])
st_numscalar("nr_p2", p_nr[2])
st_numscalar("nr_v11", V_nr[1,1])
st_numscalar("nr_v22", V_nr[2,2])
st_numscalar("nr_conv", optimize_result_converged(S))

optimize_init_technique(S, "bfgs")
optimize_init_params(S, (0, 0))
p_bfgs = optimize(S)
st_numscalar("bfgs_p1", p_bfgs[1])
st_numscalar("bfgs_p2", p_bfgs[2])

optimize_init_technique(S, "dfp")
optimize_init_params(S, (0, 0))
p_dfp = optimize(S)
st_numscalar("dfp_p1", p_dfp[1])
st_numscalar("dfp_p2", p_dfp[2])

optimize_init_technique(S, "nr")
optimize_init_constraints(S, (1, 1, 0))
optimize_init_params(S, (0, 0))
p_cns = optimize(S)
V_cns = optimize_result_V_oim(S)
st_numscalar("cns_p1", p_cns[1])
st_numscalar("cns_p2", p_cns[2])
st_numscalar("cns_v11", V_cns[1,1])
st_numscalar("cns_v12", V_cns[1,2])

x = (1 \ 2 \ 3 \ 4 \ 5 \ 6)
y = (3.1 \ 4.9 \ 7.2 \ 8.8 \ 11.1 \ 12.9)
G = optimize_init()
optimize_init_evaluator(G, &mygf())
optimize_init_evaluatortype(G, "gf1")
optimize_init_technique(G, "bhhh")
optimize_init_argument(G, 1, x)
optimize_init_argument(G, 2, y)
optimize_init_params(G, (0, 0))
optimize_init_conv_nrtol(G, 1e-10)
optimize_init_tracelevel(G, "none")
p_bhhh = optimize(G)
V_opg = optimize_result_V_opg(G)
V_rob = optimize_result_V_robust(G)
st_numscalar("bhhh_p1", p_bhhh[1])
st_numscalar("bhhh_p2", p_bhhh[2])
st_numscalar("bhhh_opg11", V_opg[1,1])
st_numscalar("bhhh_rob11", V_rob[1,1])
"#;
        run(&mut vm, &mut host, src).unwrap();
        assert!((scalar(&host, "nr_p1") - 2.0).abs() < 1e-8);
        assert!((scalar(&host, "nr_p2") + 1.0).abs() < 1e-8);
        assert!((scalar(&host, "nr_v11") - 0.5).abs() < 1e-8);
        assert!((scalar(&host, "nr_v22") - 1.0 / 6.0).abs() < 1e-8);
        assert_eq!(scalar(&host, "nr_conv"), 1.0);
        assert!((scalar(&host, "bfgs_p1") - 2.0).abs() < 1e-5);
        assert!((scalar(&host, "bfgs_p2") + 1.0).abs() < 1e-5);
        assert!((scalar(&host, "dfp_p1") - 2.0).abs() < 1e-5);
        assert!((scalar(&host, "dfp_p2") + 1.0).abs() < 1e-5);
        assert!((scalar(&host, "cns_p1") - 1.25).abs() < 1e-7);
        assert!((scalar(&host, "cns_p2") + 1.25).abs() < 1e-7);
        assert!((scalar(&host, "cns_v11") - 0.125).abs() < 1e-7);
        assert!((scalar(&host, "cns_v12") + 0.125).abs() < 1e-7);
        assert!((scalar(&host, "bhhh_p1") - (34.6 / 17.5)).abs() < 1e-4);
        assert!((scalar(&host, "bhhh_p2") - 1.08).abs() < 1e-4);
        assert!(scalar(&host, "bhhh_opg11") > 0.0);
        assert!(scalar(&host, "bhhh_rob11") > 0.0);
    }
}
