//! Mata built-in functions.
//!
//! matrix construction and shape (`J`, `I`, `rows`, `cols`, ...), elementwise
//! math and distribution functions, reductions and statistics, selection, sorting, and panel
//! utilities, missing-value helpers, string functions, `printf`/`sprintf`, the
//! associative-array primitives over [`crate::AssocArray`], the linear-algebra wrappers over
//! [`crate::linalg`], and the `st_*` session interface forwarded to [`crate::MataHost`].
//!
//! Every built-in receives its arguments as [`Arg`]s: the caller's variable slot (so output
//! arguments such as `st_view(V, ...)`, `svd(A, U, s, Vt)`, or `_sort(X, idx)` write into the
//! caller's variable) or a temporary value.
//!
//! # Semantics established by black-box probes of StataNow/SE 19.5
//!
//! - `sum`, `colsum`, `rowsum`, `runningsum` and their `quad` variants treat missing as zero
//!   (`sum(J(0, 0, .))` is 0, `colsum(J(0, 3, .))` is `J(1, 3, 0)`); `min`/`max` and the
//!   row/column variants ignore missing and give `.` with no nonmissing data; `mean` and
//!   `variance` drop rows with any missing value.
//! - `sort`/`order` use Stata's missing order; a negative column sorts descending.
//! - `strofreal(x)` is `%9.0g`, trimmed. `printf`/`sprintf`: a bare `%g` or `%f` is `%11.0g`
//!   (trimmed), a bare `%e` is `%10.4e`; `%w.df` rounds the exact binary value half-to-even;
//!   `%s` pads right (`%-ws` left, `%~ws` centered); `%d` and `%x` are `r(3302)`.
//! - `tokens()` drops quotes and returns parse characters as tokens; `tokens("")` has no
//!   columns. `substr(s, -2, .)` takes the last two bytes; a start of 0 gives `""`.
//! - `round(x)` rounds half up (`round(-2.5)` is `-2`); `mod(x, y)` is `.` for `y <= 0`.
//! - `st_varindex()` of an unknown name is `r(3500)` (`_st_varindex()` gives `.`); absent
//!   Stata matrices and scalars read as `J(0, 0, .)` and absent stripes as `J(0, 2, "")`.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::OnceLock;

use statrs::function::gamma::{checked_gamma_lr, checked_gamma_ur, digamma, gamma, ln_gamma};

use crate::error::{MataError, MataResult};
use crate::host::{AddVarType, ExecStataOptions, MataHost, ObsSpec, SelectVar, VarRef, VarSpec};
use crate::linalg::{self, CrossSide, QuadSum};
use crate::sorted_rows::SortedRows;
use crate::value::{
    AssocArray, AssocKey, AssocKeyAtom, AssocKeyType, ComplexMatrix, MataComplex, MataPointer,
    MataReal, MataString, MataValue, Matrix, MissingTag, RealMatrix, StringMatrix, ViewHandle,
};
use crate::vm::{
    Arg, MataVm, RC_ARGS, arith, bcast, bool_value, colon_shape, conformability, eltype_name,
    format_real_plain, nonreal, orgtype_name, real_bool, real_required, real_scalar_value,
    scalar_required, string_required, truth, unary_real,
};
use crate::vmath;

/// `_rc` for "argument out of range".
const RC_RANGE: i32 = 3300;
/// `_rc` when a `stata()` command fails ("Stata returned error").
const RC_STATA_FAILED: i32 = 3598;
/// `_rc` for a variable that does not exist (`st_varindex`).
const RC_NO_VARIABLE: i32 = 3500;

type Builtin = fn(&mut Call<'_>) -> MataResult<MataValue>;

/// One registered Mata built-in function with a dense process-wide ID (used for O(1) trace dedup)
/// and its explicit [`crate::effects::BuiltinMeta`] argument-mutation and effect contract.
#[derive(Clone, Copy)]
pub(crate) struct BuiltinEntry {
    pub(crate) id: u16,
    pub(crate) name: &'static str,
    pub(crate) func: Builtin,
    pub(crate) meta: crate::effects::BuiltinMeta,
    /// What `func` does with real scalars, for each of [`Arguments`], if nothing but this.
    pub(crate) of_reals: &'static [Option<OfReals>; 4],
}

/// How a call gives real scalars to a function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Arguments {
    /// `f(x)`
    One,
    /// `f(x, y)`
    Two,
    /// `f((x, y))` or `f((x \ y))`
    Joined,
    /// `f()`
    None,
}

/// A function of one or two real scalars, or a constant, which gets a number and does not use it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OfReals {
    of_finite: OfFinite,
    /// The result if an argument is missing. A function of one number gets it twice.
    of_missing: fn(MataReal, MataReal) -> MataReal,
}

#[derive(Debug, Clone, Copy)]
enum OfFinite {
    One(fn(f64) -> f64),
    Two(fn(f64, f64) -> f64),
}

impl OfReals {
    #[inline]
    pub(crate) fn call(self, x: MataReal, y: Option<MataReal>) -> MataReal {
        let y = y.unwrap_or(x);
        if x.is_missing() || y.is_missing() {
            return (self.of_missing)(x, y);
        }
        MataReal::new(match self.of_finite {
            OfFinite::One(f) => f(x.to_stata_double()),
            OfFinite::Two(f) => f(x.to_stata_double(), y.to_stata_double()),
        })
    }
}

impl BuiltinEntry {
    /// The function of `x` or of `x` and `y`.
    #[inline]
    pub(crate) fn of_scalars(&self, has_second: bool) -> Option<OfReals> {
        self.of_reals[if has_second {
            Arguments::Two
        } else {
            Arguments::One
        } as usize]
    }
}

/// What the function `name` does with these arguments, which is all that it does.
pub(crate) fn of_reals(name: &str, arguments: Arguments) -> Option<OfReals> {
    use Arguments as A;
    use OfFinite::{One, Two};
    let of_missing: fn(MataReal, MataReal) -> MataReal = match (name, arguments) {
        ("pi", A::None) => |_, _| MataReal::new(std::f64::consts::PI),
        ("floor" | "ceil" | "trunc" | "round", A::One) => |x, _| x,
        ("round", A::Two) => |x, y| if y.is_missing() { MataReal::MISSING } else { x },
        ("reldif", A::Two) => reldif_cell,
        ("editmissing", A::Two) => |x, y| if x.is_missing() { y } else { x },
        ("missing" | "hasmissing", A::One) => |_, _| MataReal::ONE,
        ("nonmissing", A::One) => |_, _| MataReal::ZERO,
        // The other one, if that is a number.
        ("min" | "max", A::Joined) => |x, y| match (x.is_missing(), y.is_missing()) {
            (false, _) => x,
            (_, false) => y,
            _ => MataReal::MISSING,
        },
        _ => |_, _| MataReal::MISSING,
    };
    let of_finite = match (name, arguments) {
        ("pi", A::None) => One(|_| std::f64::consts::PI),
        ("abs", A::One) => One(f64::abs),
        ("sqrt", A::One) => One(f64::sqrt),
        ("exp", A::One) => One(elementary::exp),
        ("ln" | "log", A::One) => One(f64::ln),
        ("ln1p", A::One) => One(f64::ln_1p),
        ("log10", A::One) => One(elementary::log10),
        ("sin", A::One) => One(elementary::sin),
        ("cos", A::One) => One(elementary::cos),
        ("tan", A::One) => One(elementary::tan),
        ("asin", A::One) => One(elementary::asin),
        ("acos", A::One) => One(elementary::acos),
        ("atan", A::One) => One(f64::atan),
        ("sinh", A::One) => One(elementary::sinh),
        ("cosh", A::One) => One(elementary::cosh),
        ("tanh", A::One) => One(elementary::tanh),
        ("asinh", A::One) => One(elementary::asinh),
        ("acosh", A::One) => One(elementary::acosh),
        ("atanh", A::One) => One(elementary::atanh),
        ("atan2", A::Two) => Two(|x, y| y.atan2(x)),
        ("floor", A::One) => One(f64::floor),
        ("ceil", A::One) => One(f64::ceil),
        ("trunc", A::One) => One(f64::trunc),
        ("round", A::One) => One(|x| (x + 0.5).floor()),
        ("round", A::Two) => Two(round_real),
        ("sign", A::One) => One(sign_real),
        ("mod", A::Two) => Two(mod_real),
        ("reldif", A::Two) => Two(reldif_real),
        ("logit", A::One) => One(|p| (p / (1.0 - p)).ln()),
        ("invlogit", A::One) => One(elementary::inv_logit),
        ("normal", A::One) => One(normal),
        ("invnormal", A::One) => One(elementary::inv_normal),
        ("normalden", A::One) => One(normal_den),
        ("missing" | "hasmissing", A::One) => One(|_| 0.0),
        ("nonmissing", A::One) => One(|_| 1.0),
        ("editmissing", A::Two) => Two(|x, _| x),
        ("min" | "max", A::One) => One(|x| x),
        // The first of two equal numbers, as in a longer list.
        ("min", A::Joined) => Two(|x, y| if y < x { y } else { x }),
        ("max", A::Joined) => Two(|x, y| if y > x { y } else { x }),
        (
            "lngamma" | "gamma" | "digamma" | "trigamma" | "factorial" | "lnfactorial" | "expm1"
            | "ln1m" | "log1m" | "log1p" | "cloglog" | "invcloglog",
            A::One,
        ) => match numeric_function(name, 1)? {
            Numeric::One(f) => One(f),
            _ => return None,
        },
        (
            "comb" | "t" | "ttail" | "invt" | "invttail" | "tden" | "chi2" | "chi2tail" | "chi2den"
            | "invchi2" | "invchi2tail" | "poisson" | "poissontail" | "poissonp",
            A::Two,
        ) => match numeric_function(name, 2)? {
            Numeric::Two(f) => Two(f),
            _ => return None,
        },
        _ => return None,
    };
    Some(OfReals {
        of_finite,
        of_missing,
    })
}

fn sign_real(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn mod_real(x: f64, y: f64) -> f64 {
    if y <= 0.0 {
        f64::NAN
    } else {
        // Rounding can make this negative, as in `mod(1.7, .1)`.
        let rest = x - y * (x / y).floor();
        if rest < 0.0 { rest + y } else { rest }
    }
}

fn round_real(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        x
    } else {
        (x / y + 0.5).floor() * y
    }
}

fn reldif_real(x: f64, y: f64) -> f64 {
    (x - y).abs() / (y.abs() + 1.0)
}

/// Zero for two equal missing values.
fn reldif_cell(x: MataReal, y: MataReal) -> MataReal {
    if x.is_missing() && x.stata_cmp(y) == Ordering::Equal {
        return MataReal::ZERO;
    }
    arith(x, y, reldif_real)
}

/// `f` of the pairs of elements of two matrices of one shape.
fn relative_differences<T>(
    c: &Call<'_>,
    a: &Matrix<T>,
    b: &Matrix<T>,
    f: impl FnMut(&T, &T) -> MataReal,
) -> MataResult<RealMatrix> {
    if a.shape() != b.shape() {
        return Err(conformability(c.what()));
    }
    crate::vm::colon_map(a, b, f)
}

/// The largest element, zero without any and missing with a missing one.
fn largest(m: &RealMatrix) -> MataReal {
    let larger = |x: MataReal, y: &MataReal| arith(x, *y, f64::max);
    m.as_slice().iter().fold(MataReal::ZERO, larger)
}

macro_rules! register_builtins_meta {
    () => {
        crate::effects::BuiltinMeta::CONSERVATIVE_DEFAULT
    };
    ($meta:expr) => {
        $meta
    };
}
use register_builtins_meta;

macro_rules! register_builtins {
    ($map:expr, $next_id:expr, $($($name:literal)|+ $([$meta:expr])? => $func:expr),* $(,)?) => {{
        $({
            let f: Builtin = $func;
            let meta: crate::effects::BuiltinMeta = crate::stdlib::register_builtins_meta!($($meta)?);
            $(
                let id = *$next_id;
                *$next_id += 1;
                let earlier = $map.insert(
                    $name,
                    crate::stdlib::BuiltinEntry {
                        id,
                        name: $name,
                        func: f,
                        meta,
                        of_reals: &[None; 4],
                    },
                );
                debug_assert!(earlier.is_none(), "{} is registered twice", $name);
            )+
        })*
    }};
}
use register_builtins;

pub(crate) mod complex;
mod date;
mod deriv;
mod dist;
pub mod elementary;
pub use date::DateMask;
pub(crate) use deriv::{TYPE_NAME as DERIV_HANDLE, refuse_handle_copy};
use dist::ttail;
pub use dist::{Numeric, count, numeric_function};
use elementary::{normal, normal_den};
mod ext;
mod files;
pub(crate) use files::others_ran;
mod old_date;
mod optimize;
pub mod random;
mod regex;
pub use regex::icu_replacement;
mod tokens;

/// Per-VM state of the stateful built-ins: the captures of the last `regexm()` and
/// `ustrregexm()`, open files, the VM's own timers, and fallback `setmore()` pagination flag.
#[derive(Debug, Clone, Default)]
pub(crate) struct Runtime {
    pub(crate) regex: Option<Vec<Option<Vec<u8>>>>,
    pub(crate) uregex: Option<Vec<Option<Vec<u8>>>>,
    pub(crate) files: files::FileTable,
    pub(crate) timers: files::Timers,
    pub(crate) more: bool,
    /// `true` after `setbreakintr(0)` inside a function; reset to `false` after each
    /// outermost top-level Mata statement.
    pub(crate) break_intr_disabled: bool,
}

fn registry() -> &'static HashMap<&'static str, BuiltinEntry> {
    static TABLE: OnceLock<HashMap<&'static str, BuiltinEntry>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut map = HashMap::with_capacity(512);
        let mut next_id = 0u16;
        register_core(&mut map, &mut next_id);
        date::register(&mut map, &mut next_id);
        ext::register(&mut map, &mut next_id);
        optimize::register(&mut map, &mut next_id);
        deriv::register(&mut map, &mut next_id);
        regex::register(&mut map, &mut next_id);
        tokens::register(&mut map, &mut next_id);
        files::register(&mut map, &mut next_id);
        for (name, entry) in &mut map {
            // In the order of their numbers.
            use Arguments as A;
            let functions = [A::One, A::Two, A::Joined, A::None];
            let functions = functions.map(|arguments| of_reals(name, arguments));
            if functions.iter().any(Option::is_some) {
                entry.of_reals = Box::leak(Box::new(functions));
            }
        }
        map
    })
}

/// Look up a built-in function in O(1).
#[inline]
pub(crate) fn lookup_builtin(name: &str) -> Option<BuiltinEntry> {
    registry().get(name).copied()
}

/// Whether `name` is a built-in function.
#[inline]
pub(crate) fn is_builtin(name: &str) -> bool {
    lookup_builtin(name).is_some()
}

#[cfg(test)]
pub(crate) fn all_builtins() -> impl Iterator<Item = BuiltinEntry> {
    registry().values().copied()
}

/// Argument source for a built-in call: either an explicit slice (e.g. from `call_named` or
/// fast 1-arg paths) or a live `PendingArgFrame` kept on `vm.pending_args[idx]` so overlapping
/// member output arguments (`swap(b, b.child)`, `svd`, etc.) detach cleanly when an earlier
/// `c.set(...)` overwrites an enclosing container.
enum CallArgs<'a> {
    Slice(&'a [Arg<'a>]),
    Pending(usize),
}

/// Execute an already-resolved built-in entry (single lookup, zero-alloc trace dedup).
#[inline]
pub(crate) fn call_builtin_entry<'a>(
    vm: &mut MataVm,
    host: &mut dyn MataHost,
    entry: BuiltinEntry,
    args: &[Arg<'a>],
) -> MataResult<MataValue> {
    if args.iter().any(|a| vm.element(a).is_some()) {
        // Only for reading: what a built-in can change is in `vm.pending_args`
        let copy = |(i, a): (usize, &Arg<'a>)| match vm.element(a) {
            Some(s) => MataVm::element_copy(&entry, i, s).map(Arg::Temp),
            None => Ok(a.clone()),
        };
        let args = args.iter().enumerate().map(copy);
        let args = args.collect::<MataResult<Vec<Arg<'a>>>>()?;
        return call_builtin_entry(vm, host, entry, &args);
    }
    // Every built-in entry is an interrupt point: a pending break ends the call with `r(1)`
    // before the built-in has any side effect.
    if host.is_interrupted() {
        return Err(MataError::Interrupted);
    }
    vm.trace_builtin_call(host, entry.id, entry.name);
    let mut call = Call {
        vm,
        host: std::cell::RefCell::new(host),
        name: entry.name,
        meta: entry.meta,
        args: CallArgs::Slice(args),
    };
    let out = (entry.func)(&mut call).or_else(|e| complex::instead_of(&mut call, e))?;
    call.vm.new_matrix(out)
}

/// Execute an already-resolved built-in entry whose arguments remain live in
/// `vm.pending_args[pending_idx]` throughout the call.
#[inline]
pub(crate) fn call_builtin_pending(
    vm: &mut MataVm,
    host: &mut dyn MataHost,
    entry: BuiltinEntry,
    pending_idx: usize,
) -> MataResult<MataValue> {
    let args = vm.pending_args_slice(pending_idx);
    if vm.in_parallel_worker {
        let changes = entry.meta.arg_mode.mode_for_arity(args.len());
        let changes = changes.mutated_mask();
        vm.check_worker_args(args, |i| i >= 32 || (changes >> i) & 1 == 1)?;
    }
    if args.iter().any(|a| vm.element(a).is_some()) {
        return vm.with_elements(pending_idx, entry, |vm| {
            call_builtin_pending(vm, host, entry, pending_idx)
        });
    }
    if host.is_interrupted() {
        return Err(MataError::Interrupted);
    }
    vm.trace_builtin_call(host, entry.id, entry.name);
    let mut call = Call {
        vm,
        host: std::cell::RefCell::new(host),
        name: entry.name,
        meta: entry.meta,
        args: CallArgs::Pending(pending_idx),
    };
    let out = (entry.func)(&mut call).or_else(|e| complex::instead_of(&mut call, e))?;
    call.vm.new_matrix(out)
}

/// One built-in call: the VM, the host, and the arguments.
pub(crate) struct Call<'a> {
    vm: &'a mut MataVm,
    host: std::cell::RefCell<&'a mut dyn MataHost>,
    name: &'a str,
    meta: crate::effects::BuiltinMeta,
    args: CallArgs<'a>,
}

fn rv(m: RealMatrix) -> MataValue {
    MataValue::RealMatrix(m)
}

fn rs(x: f64) -> MataValue {
    real_scalar_value(x)
}

fn rcount(n: usize) -> MataValue {
    real_scalar_value(n as f64)
}

fn sv(s: impl Into<MataString>) -> MataValue {
    MataValue::string(s)
}

/// A draw from a generator state the host cannot reproduce bit-exactly (`set rngstream`).
fn unsupported_rng_draw() -> MataError {
    MataError::NotImplemented(random::NO_DRAWS.to_string())
}

fn range_error(what: &str) -> MataError {
    MataError::runtime(RC_RANGE, format!("{what}: argument out of range"))
}

impl Call<'_> {
    /// What the built-in `name` gives for `args`.
    fn call(&mut self, name: &str, args: &[Arg<'_>]) -> MataResult<MataValue> {
        let entry = lookup_builtin(name).expect("a built-in");
        call_builtin_entry(self.vm, *self.host.get_mut(), entry, args)
    }

    fn n(&self) -> usize {
        match self.args {
            CallArgs::Slice(args) => args.len(),
            CallArgs::Pending(idx) => self.vm.pending_args_slice(idx).len(),
        }
    }

    fn arity(&self, min: usize, max: usize) -> MataResult<()> {
        if self.n() < min || self.n() > max {
            return Err(MataError::runtime(
                RC_ARGS,
                format!(
                    "{}(): expected {min} to {max} arguments, received {}",
                    self.name,
                    self.n()
                ),
            ));
        }
        Ok(())
    }

    /// Wrong argument count for C built-in Mata functions, which Stata rejects at compile time
    /// with `r(3000)` (`wrong number of arguments`) rather than runtime `r(3001)`.
    fn builtin_arity(&self, min: usize, max: usize) -> MataResult<()> {
        if self.n() < min || self.n() > max {
            return Err(MataError::runtime(
                3000,
                format!(
                    "{}(): wrong number of arguments (expected {min} to {max}, received {})",
                    self.name,
                    self.n()
                ),
            ));
        }
        Ok(())
    }

    fn has(&self, i: usize) -> bool {
        i < self.n()
    }

    fn what(&self) -> String {
        format!("{}()", self.name)
    }

    fn arg(&self, i: usize) -> MataResult<&Arg<'_>> {
        let slice = match self.args {
            CallArgs::Slice(args) => args,
            CallArgs::Pending(idx) => self.vm.pending_args_slice(idx),
        };
        slice.get(i).ok_or_else(|| {
            MataError::runtime(RC_ARGS, format!("{}: too few arguments", self.what()))
        })
    }

    /// True when arguments `i` and `j` resolve to the same or overlapping mutable lvalue
    /// location (e.g., `st_vlload("lab", v, v)` or `st_vlload("lab", s.a, s.a)`).
    fn same_lvalue(&self, i: usize, j: usize) -> MataResult<bool> {
        let a = self.arg(i)?;
        let b = self.arg(j)?;
        Ok(match (a, b) {
            (Arg::Slot(s1), Arg::Slot(s2)) => s1 == s2,
            (Arg::Slot(s1), Arg::Member { slot: s2, .. })
            | (Arg::Member { slot: s2, .. }, Arg::Slot(s1)) => s1 == s2,
            (Arg::Member { slot: s1, path: p1 }, Arg::Member { slot: s2, path: p2 }) => {
                s1 == s2 && (p1.starts_with(p2) || p2.starts_with(p1))
            }
            _ => false,
        })
    }

    /// True when arguments `i` and `j` resolve to the exact same mutable lvalue location
    /// (identical slot and canonical path, NOT an ancestor/descendant pair such as `q.s` and `q`).
    fn same_exact_lvalue(&self, i: usize, j: usize) -> MataResult<bool> {
        let a = self.arg(i)?;
        let b = self.arg(j)?;
        Ok(self.vm.args_same_exact_lvalue(a, b))
    }

    /// Argument `i` as stored (views not materialized).
    fn raw(&self, i: usize) -> MataResult<&MataValue> {
        self.vm.arg_raw(self.arg(i)?)
    }

    /// Exclusive access to the host (compile-time checked against any active `c.value()` borrow).
    #[inline]
    pub(crate) fn host_mut(&mut self) -> &mut dyn MataHost {
        *self.host.get_mut()
    }

    /// Argument `i`'s value (views read through the host, including cross-frame views).
    fn value(&self, i: usize) -> MataResult<Cow<'_, MataValue>> {
        let raw = self.vm.arg_raw(self.arg(i)?)?;
        match raw {
            MataValue::View(view) => Ok(Cow::Owned(
                self.host.borrow_mut().view_read_mut(view, None, None)?,
            )),
            other => Ok(Cow::Borrowed(other)),
        }
    }

    fn real(&self, i: usize) -> MataResult<Cow<'_, RealMatrix>> {
        match self.value(i)? {
            Cow::Borrowed(MataValue::RealMatrix(m)) => Ok(Cow::Borrowed(m)),
            Cow::Owned(MataValue::RealMatrix(m)) => Ok(Cow::Owned(m)),
            _ if is_native_math(self.name) => Err(nonreal(&self.what())),
            _ => Err(real_required(&self.what())),
        }
    }

    fn string(&self, i: usize) -> MataResult<Cow<'_, StringMatrix>> {
        match self.value(i)? {
            Cow::Borrowed(MataValue::StringMatrix(m)) => Ok(Cow::Borrowed(m)),
            Cow::Owned(MataValue::StringMatrix(m)) => Ok(Cow::Owned(m)),
            _ => Err(string_required(&self.what())),
        }
    }

    #[inline]
    fn real_scalar(&self, i: usize) -> MataResult<MataReal> {
        if let MataValue::RealMatrix(m) = self.raw(i)? {
            return m
                .as_scalar_copy()
                .ok_or_else(|| scalar_required(&self.what()));
        }
        let m = self.real(i)?;
        m.as_scalar_copy()
            .ok_or_else(|| scalar_required(&self.what()))
    }

    fn opt_scalar(&self, i: usize) -> MataResult<Option<MataReal>> {
        if self.has(i) {
            Ok(Some(self.real_scalar(i)?))
        } else {
            Ok(None)
        }
    }

    /// Optional real scalar; absent or missing gives `None`.
    fn opt_f64(&self, i: usize) -> MataResult<Option<f64>> {
        Ok(self.opt_scalar(i)?.and_then(MataReal::value))
    }

    fn flag(&self, i: usize, default: bool) -> MataResult<bool> {
        if self.has(i) {
            let value = self.value(i)?;
            if value.shape() != (1, 1) {
                return Err(scalar_required(&self.what()));
            }
            if !matches!(&*value, MataValue::RealMatrix(_)) {
                return Err(real_required(&self.what()));
            }
        }
        Ok(match self.opt_scalar(i)? {
            None => default,
            Some(v) => v.value() != Some(0.0),
        })
    }

    /// A nonnegative integer argument (truncated); missing or negative is `r(3300)`, values
    /// exceeding `usize::MAX` return `r(3900)` without saturating on narrow targets (`wasm32`).
    fn count(&self, i: usize) -> MataResult<usize> {
        let Some(v) = self.real_scalar(i)?.value() else {
            return Err(range_error(&self.what()));
        };
        crate::value::f64_to_count_usize(v, &self.what())
    }

    /// A string scalar argument as text (invalid UTF-8 replaced): names, formats, options.
    fn str_scalar(&self, i: usize) -> MataResult<String> {
        Ok(self.str_bytes(i)?.to_str_lossy().into_owned())
    }

    /// A string scalar argument with its exact bytes.
    fn str_bytes(&self, i: usize) -> MataResult<MataString> {
        let m = self.string(i)?;
        if !m.is_scalar() {
            return Err(scalar_required(&self.what()));
        }
        Ok(m.as_slice()[0].clone())
    }

    /// Store `v` into output argument `i` (the caller's variable).
    fn set(&mut self, i: usize, v: MataValue) -> MataResult<()> {
        debug_assert!(
            self.meta.arg_mode.mode_for_arity(self.n()).allows_set(i),
            "built-in {}() called c.set({i}, ...) violating declared {:?}",
            self.name,
            self.meta.arg_mode
        );
        match self.args {
            CallArgs::Slice(args) => {
                let a = args.get(i).ok_or_else(|| {
                    MataError::runtime(RC_ARGS, format!("{}(): too few arguments", self.name))
                })?;
                self.vm.set_arg(a, v)
            }
            CallArgs::Pending(idx) => self.vm.set_pending_arg(idx, i, self.name, v),
        }
    }

    /// Store `v` into in-place argument `i`: writes through to the host dataset when argument `i`
    /// is an `st_view`/`st_sview` (preserving the view handle), otherwise rebinds via [`Self::set`].
    fn set_in_place(&mut self, i: usize, v: MataValue) -> MataResult<()> {
        debug_assert!(
            self.meta.arg_mode.mode_for_arity(self.n()).allows_set(i),
            "built-in {}() called c.set_in_place({i}, ...) violating declared {:?}",
            self.name,
            self.meta.arg_mode
        );
        if let MataValue::View(view) = self.raw(i)? {
            let view = view.clone();
            return self.host_mut().view_write(&view, None, None, &v);
        }
        self.set(i, v)
    }

    /// Mutable borrow of argument `i` (for in-place containers like `asarray*`).
    fn arg_mut(&mut self, i: usize) -> MataResult<&mut MataValue> {
        debug_assert!(
            self.meta
                .arg_mode
                .mode_for_arity(self.n())
                .allows_arg_mut(i),
            "built-in {}() called c.arg_mut({i}) violating declared {:?}",
            self.name,
            self.meta.arg_mode
        );
        match self.args {
            CallArgs::Slice(args) => {
                let a = args.get(i).ok_or_else(|| {
                    MataError::runtime(RC_ARGS, format!("{}(): too few arguments", self.name))
                })?;
                self.vm.arg_mut(a)
            }
            CallArgs::Pending(idx) => self.vm.pending_arg_mut(idx, i, self.name),
        }
    }
}

/// Built-ins Stata implements natively (elementwise math, reductions): a non-real argument is
/// `r(3251)` rather than the library functions' `r(3253)`.
fn is_native_math(name: &str) -> bool {
    matches!(
        name,
        "sqrt"
            | "abs"
            | "exp"
            | "ln"
            | "log"
            | "log10"
            | "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "sum"
            | "quadsum"
            | "colsum"
            | "rowsum"
            | "quadcolsum"
            | "quadrowsum"
            | "max"
            | "min"
            | "colmax"
            | "colmin"
            | "rowmax"
            | "rowmin"
            | "lngamma"
            | "gamma"
            | "digamma"
            | "runningsum"
            | "quadrunningsum"
            | "diag"
            | "isdiagonal"
            | "cholesky"
            | "_cholesky"
            | "trace"
            | "colmissing"
            | "rowmissing"
            | "favorspeed"
            | "colnonmissing"
            | "rownonmissing"
            | "editmissing"
            | "_editmissing"
            | "reldif"
            | "mreldif"
            | "factorial"
            | "lnfactorial"
    )
}

/// The type name of a scalar class (`class`) or struct (`!class`) instance; `""` for
/// non-scalar matrices and all other values (matches StataNow/SE 19.5).
fn instance_name(v: &MataValue, class: bool) -> String {
    match v {
        MataValue::Struct(m) if m.is_scalar() => m
            .as_slice()
            .first()
            .filter(|s| s.is_class() == class)
            .map_or_else(String::new, |s| s.type_name().to_string()),
        _ => String::new(),
    }
}

/// Refuses what an underscore function cannot empty or replace: `r(3251)` for an argument that is
/// not numeric, `r(3103)` for a view.
fn require_numeric_array(c: &Call<'_>, i: usize) -> MataResult<()> {
    let value = c.raw(i)?;
    if !matches!(eltype_name(value), "real" | "complex") {
        return Err(MataError::TypeMismatch {
            rc: 3251,
            message: format!("{}: nonnumeric found where numeric required", c.what()),
        });
    }
    if matches!(value, MataValue::View(_)) {
        let why = format!("{}: view found where array required", c.what());
        return Err(MataError::runtime(3103, why));
    }
    Ok(())
}

/// The matrix an underscore LAPACK function takes and empties.
fn destroyed_matrix(c: &Call<'_>, i: usize) -> MataResult<RealMatrix> {
    require_numeric_array(c, i)?;
    Ok(c.real(i)?.into_owned())
}

/// The eigenvalues of a symmetric matrix, largest first; missing if any element is missing.
fn symmetric_eigenvalues(a: &RealMatrix) -> MataResult<MataValue> {
    Ok(rv(match linalg::symeigen(a)? {
        Some((_, vals)) => vals,
        None => linalg::missing_matrix(1, a.rows())?,
    }))
}

fn b_symeigensystem(c: &mut Call<'_>, clear_input: bool) -> MataResult<MataValue> {
    c.arity(3, 3)?;
    let a = c.real(0)?.into_owned();
    match linalg::symeigen(&a)? {
        Some((vecs, vals)) => {
            c.set(1, rv(vecs))?;
            c.set(2, rv(vals))?;
        }
        None => {
            let n = a.rows();
            c.set(1, rv(linalg::missing_matrix(n, n)?))?;
            c.set(2, rv(linalg::missing_matrix(1, n)?))?;
        }
    }
    if clear_input {
        c.set(0, rv(Matrix::empty(0, 0)?))?;
    }
    Ok(MataValue::Void)
}

fn register_core(map: &mut HashMap<&'static str, BuiltinEntry>, next_id: &mut u16) {
    use crate::effects::{
        ArgModeSpec as A, BuiltinArgMode as B, BuiltinEffects as E, BuiltinMeta as M,
    };
    register_builtins!(map, next_id,
        // ----- shape and type -----
        "rows" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rcount(c.raw(0)?.shape().0))
        },
        "cols" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rcount(c.raw(0)?.shape().1))
        },
        "length" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let (r, k) = c.raw(0)?.shape();
            Ok(rcount(r * k))
        },
        "eltype" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(sv(eltype_name(c.raw(0)?)))
        },
        "orgtype" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(sv(orgtype_name(c.raw(0)?.shape())))
        },
        // The class of a class instance (`""` otherwise) and the struct of a struct instance.
        "classname" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(sv(instance_name(c.raw(0)?, true)))
        },
        "structname" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(sv(instance_name(c.raw(0)?, false)))
        },
        "isreal" [M::PURE_READONLY] => |c| type_test(c, "real"),
        "isstring" [M::PURE_READONLY] => |c| type_test(c, "string"),
        "iscomplex" [M::PURE_READONLY] => |c| type_test(c, "complex"),
        "ispointer" [M::PURE_READONLY] => |c| type_test(c, "pointer"),
        "isview" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(bool_value(matches!(c.raw(0)?, MataValue::View(_))))
        },
        "isrealvalues" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(bool_value(match &*c.value(0)? {
                MataValue::RealMatrix(_) => true,
                MataValue::ComplexMatrix(m) => {
                    let real = |z: &MataComplex| z.im.value().is_none_or(|im| im == 0.0);
                    m.as_slice().iter().all(real)
                }
                _ => return Err(nonreal("isrealvalues()")),
            }))
        },
        "isscalar" [M::PURE_READONLY] => |c| shape_test(c, |r, k| r == 1 && k == 1),
        "isvector" [M::PURE_READONLY] => |c| shape_test(c, |r, k| r == 1 || k == 1),
        "isrowvector" [M::PURE_READONLY] => |c| shape_test(c, |r, _| r == 1),
        "iscolvector" [M::PURE_READONLY] => |c| shape_test(c, |_, k| k == 1),
        "issquare" [M::PURE_READONLY] => |c| shape_test(c, |r, k| r == k),
        "issymmetric" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.value(0)?;
            let (r, k) = v.shape();
            if r != k {
                return Ok(bool_value(false));
            }
            Ok(bool_value(match &*v {
                MataValue::RealMatrix(m) => (0..r).all(|i| {
                    (0..i).all(|j| {
                        m.as_slice()[i * r + j].stata_cmp(m.as_slice()[j * r + i])
                            == Ordering::Equal
                    })
                }),
                MataValue::StringMatrix(m) => (0..r)
                    .all(|i| (0..i).all(|j| m.as_slice()[i * r + j] == m.as_slice()[j * r + i])),
                MataValue::ComplexMatrix(m) => complex::is_symmetric(m),
                MataValue::Pointer(m) => (0..r)
                    .all(|i| (0..i).all(|j| m.as_slice()[i * r + j] == m.as_slice()[j * r + i])),
                _ => false,
            }))
        },
        "issymmetriconly" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            let v = c.value(0)?;
            let (r, k) = v.shape();
            if r != k {
                return Ok(bool_value(false));
            }
            if r <= 1 {
                return Ok(bool_value(true));
            }
            Ok(bool_value(match &*v {
                MataValue::RealMatrix(m) => (0..r).all(|i| {
                    (0..i).all(|j| {
                        m.as_slice()[i * r + j].stata_cmp(m.as_slice()[j * r + i])
                            == Ordering::Equal
                    })
                }),
                MataValue::ComplexMatrix(m) => (0..r).all(|i| {
                    (0..i).all(|j| {
                        let a = m.as_slice()[i * r + j];
                        let b = m.as_slice()[j * r + i];
                        a.re.stata_cmp(b.re) == Ordering::Equal
                            && a.im.stata_cmp(b.im) == Ordering::Equal
                    })
                }),
                MataValue::StringMatrix(m) => (0..r)
                    .all(|i| (0..i).all(|j| m.as_slice()[i * r + j] == m.as_slice()[j * r + i])),
                MataValue::Pointer(m) => (0..r)
                    .all(|i| (0..i).all(|j| m.as_slice()[i * r + j] == m.as_slice()[j * r + i])),
                MataValue::Struct(_) => false,
                _ => false,
            }))
        },
        "isdiagonal" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let m = c.real(0)?;
            let k = m.cols();
            Ok(bool_value(m.as_slice().iter().enumerate().all(
                |(idx, v)| idx / k.max(1) == idx % k.max(1) || v.value() == Some(0.0),
            )))
        },

        // ----- construction -----
        "J" [M::PURE_READONLY] => b_j,
        "I" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let r = c.count(0)?;
            let k = if c.has(1) { c.count(1)? } else { r };
            let mut m = Matrix::filled(r, k, MataReal::ZERO)?;
            for i in 0..r.min(k) {
                m.set(i, i, MataReal::ONE)?;
            }
            Ok(rv(m))
        },
        "e" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let i = c.count(0)?;
            let n = c.count(1)?;
            if i < 1 || i > n {
                return Err(range_error("e()"));
            }
            let mut m = Matrix::filled(1, n, MataReal::ZERO)?;
            m.set(0, i - 1, MataReal::ONE)?;
            Ok(rv(m))
        },
        "diag" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.real(0)?;
            let d: Vec<MataReal> = if v.rows() == 1 || v.cols() == 1 {
                v.as_slice().to_vec()
            } else {
                (0..v.rows().min(v.cols()))
                    .map(|i| v.as_slice()[i * v.cols() + i])
                    .collect()
            };
            let n = d.len();
            let mut m = Matrix::filled(n, n, MataReal::ZERO)?;
            for (i, x) in d.into_iter().enumerate() {
                m.set(i, i, x)?;
            }
            Ok(rv(m))
        },
        "_diag" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            // `_diag(Z, s)` replaces the diagonal of `Z` in place with the scalar `s` or the
            // elements of the vector `s`.
            c.arity(2, 2)?;
            let mut z = (*c.real(0)?).clone();
            let s = c.real(1)?;
            let n = z.rows().min(z.cols());
            if s.len() != 1 && (s.len() != n || (s.rows() != 1 && s.cols() != 1)) {
                return Err(conformability("_diag()"));
            }
            for i in 0..n {
                let x = if s.len() == 1 {
                    s.as_slice()[0]
                } else {
                    s.as_slice()[i]
                };
                z.set(i, i, x)?;
            }
            c.set(0, rv(z))?;
            Ok(MataValue::Void)
        },
        "diagonal" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.value(0)?;
            let (r, k) = v.shape();
            let idx: Vec<usize> = (0..r.min(k)).collect();
            Ok(match &*v {
                MataValue::RealMatrix(m) => rv(Matrix::col_vector(
                    idx.iter().map(|&i| m.as_slice()[i * k + i]).collect(),
                )),
                MataValue::StringMatrix(m) => MataValue::StringMatrix(Matrix::col_vector(
                    idx.iter()
                        .map(|&i| m.as_slice()[i * k + i].clone())
                        .collect(),
                )),
                MataValue::ComplexMatrix(m) => MataValue::ComplexMatrix(Matrix::col_vector(
                    idx.iter().map(|&i| m.as_slice()[i * k + i]).collect(),
                )),
                _ => return Err(real_required("diagonal()")),
            })
        },
        "range" [M::PURE_READONLY] => |c| {
            c.arity(3, 3)?;
            let (Some(a), Some(b), Some(d)) = (
                c.real_scalar(0)?.value(),
                c.real_scalar(1)?.value(),
                c.real_scalar(2)?.value(),
            ) else {
                return Err(range_error("range()"));
            };
            if d == 0.0 {
                return Err(range_error("range()"));
            }
            if a == b {
                return Ok(rv(Matrix::scalar(MataReal::new(a))));
            }
            let intervals_f = ((b - a).abs() / d.abs()).round();
            if !intervals_f.is_finite() || intervals_f < 0.0 {
                return Err(MataError::runtime(3900, "range(): out of memory"));
            }
            let intervals = crate::value::f64_to_count_usize(intervals_f, "range()")?.max(1);
            let n = intervals
                .checked_add(1)
                .ok_or_else(|| MataError::runtime(3900, "range(): out of memory"))?;
            let step = (b - a) / intervals as f64;
            let mut builder = crate::value::RealMatrixBuilder::new(n, 1)?;
            for i in 0..n {
                let x = if i == 0 {
                    a
                } else if i + 1 == n {
                    b
                } else {
                    a + (i as f64) * step
                };
                builder.push(MataReal::new(x));
            }
            Ok(rv(builder.finish()?))
        },
        "rangen" [M::PURE_READONLY] => |c| {
            c.arity(3, 3)?;
            let (Some(a), Some(b)) = (c.real_scalar(0)?.value(), c.real_scalar(1)?.value()) else {
                return Err(range_error("rangen()"));
            };
            let n = c.count(2)?;
            let mut builder = crate::value::RealMatrixBuilder::new(n, 1)?;
            if n == 1 {
                builder.push(MataReal::new(a));
            } else if n > 1 {
                let step = (b - a) / (n - 1) as f64;
                for i in 0..n {
                    let x = if i == 0 {
                        a
                    } else if i + 1 == n {
                        b
                    } else {
                        a + (i as f64) * step
                    };
                    builder.push(MataReal::new(x));
                }
            }
            Ok(rv(builder.finish()?))
        },
        "vec" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let t = match c.value(0)?.into_owned() {
                MataValue::ComplexMatrix(m) => MataValue::ComplexMatrix(m.try_transpose_tracked()?.0),
                v => c.vm.eval_transpose_value(&v)?,
            };
            let (r, k) = t.shape();
            Ok(
                crate::vm::map_matrix!(t, m => m.reshape(r * k, 1)?, {
                    return Err(real_required("vec()"));
                }),
            )
        },
        "vech" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let m = c.real(0)?;
            let n = m.rows();
            if m.cols() != n {
                return Err(MataError::runtime(3205, "vech(): square matrix required"));
            }
            let len = n
                .checked_mul(n + 1)
                .map(|p| p / 2)
                .ok_or_else(|| MataError::runtime(3900, "vech(): out of memory"))?;
            let mut out = crate::value::alloc_elements(len, 1)?;
            for j in 0..n {
                for i in j..n {
                    out.push(m.as_slice()[i * n + j]);
                }
            }
            Ok(rv(Matrix::col_vector(out)))
        },
        "invvech" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.real(0)?;
            let len = v.len();
            let n = ((((8 * len + 1) as f64).sqrt() - 1.0) / 2.0).round() as usize;
            if n * (n + 1) / 2 != len || !(v.rows() == 1 || v.cols() == 1 || len == 0) {
                return Err(conformability(
                    "invvech(): vector of length n(n+1)/2 required",
                ));
            }
            let mut m = Matrix::filled(n, n, MataReal::ZERO)?;
            let mut k = 0;
            for j in 0..n {
                for i in j..n {
                    let x = v.as_slice()[k];
                    m.set(i, j, x)?;
                    m.set(j, i, x)?;
                    k += 1;
                }
            }
            Ok(rv(m))
        },
        // `Lmatrix(n) * vec(A) == vech(A)`, `Dmatrix(n) * vech(A) == vec(A)` for a symmetric `A`, and
        // `Kmatrix(m, n) * vec(A) == vec(A')`.
        "Lmatrix" | "Dmatrix" | "Kmatrix" [M::PURE_READONLY] => |c| {
            let exchange = c.name == "Kmatrix";
            let arity = 1 + usize::from(exchange);
            c.arity(arity, arity)?;
            // -0.5 is 0 here, but not in `J()`.
            let count = |i: usize| match c.real_scalar(i)?.value() {
                Some(x) if x > -1.0 && x < 0.0 => Ok(0),
                _ => c.count(i),
            };
            let m = count(0)?;
            let n = if exchange { count(1)? } else { m };
            let too_large = || MataError::runtime(3900, format!("{}(): out of memory", c.name));
            let all = n.checked_mul(m.max(n) + 1).and(m.checked_mul(n)).ok_or_else(too_large)?;
            let half = n * (n + 1) / 2;
            let (rows, cols) = match c.name {
                "Lmatrix" => (half, all),
                "Dmatrix" => (all, half),
                _ => (all, all),
            };
            let mut out = Matrix::filled(rows, cols, MataReal::ZERO)?;
            for (j, i) in (0..n).flat_map(|j| (0..m).map(move |i| (j, i))) {
                let (at, low) = (j * m + i, i.min(j));
                let in_half = low * (2 * n - low - 1) / 2 + i.max(j);
                match c.name {
                    "Lmatrix" if i >= j => out.set(in_half, at, MataReal::ONE)?,
                    "Lmatrix" => {}
                    "Dmatrix" => out.set(at, in_half, MataReal::ONE)?,
                    _ => out.set(i * n + j, at, MataReal::ONE)?,
                }
            }
            Ok(rv(out))
        },
        "rowshape" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let r = c.count(1)?;
            reshape(c, |len| (r, if r == 0 { 0 } else { len / r }))
        },
        "colshape" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let k = c.count(1)?;
            reshape(c, |len| (if k == 0 { 0 } else { len / k }, k))
        },
        "lowertriangle" [M::PURE_READONLY] => |c| triangle(c, true),
        "uppertriangle" [M::PURE_READONLY] => |c| triangle(c, false),
        "_lowertriangle" [M::mutate_slot(1 << 0, E::PURE)] => |c| inplace_triangle(c, true),
        "_uppertriangle" [M::mutate_slot(1 << 0, E::PURE)] => |c| inplace_triangle(c, false),
        "sublowertriangle" [M::PURE_READONLY] => sublowertriangle,
        "_sublowertriangle" [M::mutate_slot(1 << 0, E::PURE)] => inplace_sublowertriangle,
        "makesymmetric" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rv(make_symmetric(&*c.real(0)?)?))
        },
        "_makesymmetric" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(1, 1)?;
            let m = make_symmetric(&*c.real(0)?)?;
            c.set(0, rv(m))?;
            Ok(MataValue::Void)
        },
        "blockdiag" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let a = c.real(0)?;
            let b = c.real(1)?;
            let (ar, ac) = a.shape();
            let (br, bc) = b.shape();
            let rows = ar
                .checked_add(br)
                .ok_or_else(|| MataError::runtime(3900, "blockdiag(): out of memory"))?;
            let cols = ac
                .checked_add(bc)
                .ok_or_else(|| MataError::runtime(3900, "blockdiag(): out of memory"))?;
            let mut cells = crate::value::alloc_elements(rows, cols)?;
            for i in 0..ar {
                cells.extend_from_slice(&a.as_slice()[i * ac..(i + 1) * ac]);
                cells.resize(cells.len() + bc, MataReal::ZERO);
            }
            for i in 0..br {
                cells.resize(cells.len() + ac, MataReal::ZERO);
                cells.extend_from_slice(&b.as_slice()[i * bc..(i + 1) * bc]);
            }
            Ok(rv(Matrix::from_vec(rows, cols, cells)?))
        },
        "designmatrix" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.real(0)?;
            let mut idx = Vec::with_capacity(v.len());
            for x in v.as_slice() {
                match x.value() {
                    Some(f) if f >= 1.0 => idx.push(f.trunc() as usize),
                    _ => return Err(range_error("designmatrix()")),
                }
            }
            let k = idx.iter().copied().max().unwrap_or(0);
            let mut m = Matrix::filled(idx.len(), k, MataReal::ZERO)?;
            for (i, j) in idx.into_iter().enumerate() {
                m.set(i, j - 1, MataReal::ONE)?;
            }
            Ok(rv(m))
        },
        "transposeonly" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let (out, used_opt) = match &*c.value(0)? {
                MataValue::RealMatrix(m) => {
                    let (t, u) = m.try_transpose_tracked()?;
                    (MataValue::RealMatrix(t), u)
                }
                MataValue::StringMatrix(m) => {
                    let (t, u) = m.try_transpose_tracked()?;
                    (MataValue::StringMatrix(t), u)
                }
                MataValue::ComplexMatrix(m) => {
                    let (t, u) = m.try_transpose_tracked()?;
                    (MataValue::ComplexMatrix(t), u)
                }
                MataValue::Pointer(m) => {
                    let (t, u) = m.try_transpose_tracked()?;
                    (MataValue::Pointer(t), u)
                }
                MataValue::Struct(_) => {
                    let why = "transposeonly(): structs not allowed";
                    return Err(MataError::runtime(3251, why));
                }
                _ => return Err(real_required("transposeonly()")),
            };
            if used_opt {
                c.vm.record_quick_win_op();
            }
            Ok(out)
        },
        "_transpose" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(1, 1)?;
            let v = c.value(0)?.into_owned();
            let t = c.vm.eval_transpose_value(&v)?;
            c.set(0, t)?;
            Ok(MataValue::Void)
        },
        // The transpose of a numeric matrix without conjugation, in place.
        "_transposeonly" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.builtin_arity(1, 1)?;
            require_numeric_array(c, 0)?;
            let t = match &*c.value(0)? {
                MataValue::ComplexMatrix(m) => {
                    MataValue::ComplexMatrix(m.try_transpose_tracked()?.0)
                }
                _ => rv(c.real(0)?.try_transpose_tracked()?.0),
            };
            c.set(0, t)?;
            Ok(MataValue::Void)
        },
        "swap" [M::mutate_slot((1 << 0) | (1 << 1), E::PURE)] => |c| {
            c.arity(2, 2)?;
            let a = (c.vm.arg_loc(c.arg(0)?)?, c.raw(0)?.clone());
            let b = (c.vm.arg_loc(c.arg(1)?)?, c.raw(1)?.clone());
            c.vm.swap_values(a, b)?;
            Ok(MataValue::Void)
        },
        "Re" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(match &*c.value(0)? {
                MataValue::RealMatrix(m) => rv(m.clone()),
                MataValue::ComplexMatrix(m) => rv(m.try_map(|z| z.re)?),
                _ => return Err(real_required("Re()")),
            })
        },
        "Im" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(match &*c.value(0)? {
                MataValue::RealMatrix(m) => rv(m.try_map(|_| MataReal::ZERO)?),
                MataValue::ComplexMatrix(m) => rv(m.try_map(|z| z.im)?),
                _ => return Err(real_required("Im()")),
            })
        },
        "conj" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            Ok(match &*c.value(0)? {
                MataValue::RealMatrix(m) => rv(m.clone()),
                MataValue::ComplexMatrix(m) => {
                    MataValue::ComplexMatrix(m.try_map(|z| complex::conj(*z))?)
                }
                _ => return Err(nonreal("conj()")),
            })
        },
        "arg" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.value(0)?;
            let MataValue::ComplexMatrix(m) = &*v else {
                return Err(MataError::TypeMismatch {
                    rc: 3252,
                    message: "arg(): noncomplex found where complex required".into(),
                });
            };
            let angle = |z: &MataComplex| arith(z.re, z.im, |x, y| y.atan2(x));
            Ok(rv(m.try_map(angle)?))
        },
        "C" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let re = c.real(0)?;
            if !c.has(1) {
                return Ok(MataValue::ComplexMatrix(
                    re.try_map(|x| MataComplex::from_real(*x))?,
                ));
            }
            let im = c.real(1)?;
            let m = broadcast(&re, &im, |a, b| MataComplex::from_parts(*a, *b))?;
            Ok(MataValue::ComplexMatrix(m))
        },

        // ----- constants -----
        "pi" [M::PURE_READONLY] => |c| {
            c.arity(0, 0)?;
            Ok(rs(std::f64::consts::PI))
        },
        "maxdouble" [M::PURE_READONLY] => |c| {
            c.arity(0, 0)?;
            Ok(rs(crate::value::MAX_MATA_DOUBLE))
        },
        "mindouble" [M::PURE_READONLY] => |c| {
            c.arity(0, 0)?;
            Ok(rs(-crate::value::MAX_MATA_DOUBLE))
        },
        "smallestdouble" [M::PURE_READONLY] => |c| {
            c.arity(0, 0)?;
            Ok(rs(f64::MIN_POSITIVE))
        },
        "epsilon" [M::PURE_READONLY] => |c| map1(c, |x| x.abs() * f64::EPSILON),

        // ----- elementwise math -----
        "abs" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            if let MataValue::ComplexMatrix(m) = &*c.value(0)? {
                return Ok(rv(m.try_map(|z| match (z.re.value(), z.im.value()) {
                    (Some(a), Some(b)) => MataReal::new(a.hypot(b)),
                    _ => MataReal::MISSING,
                })?));
            }
            let m = c.real(0)?.into_owned();
            if !m.has_missing() {
                let (out, used_simd) =
                    crate::simd_kernels::unary_simd_owned(m, crate::simd_kernels::SimdUnaryOp::Abs)?;
                if used_simd {
                    c.vm.record_simd_op();
                }
                return Ok(rv(out));
            }
            Ok(rv(m.try_map_owned(|x| unary_real(x, f64::abs))?))
        },
        "sign" [M::PURE_READONLY] => |c| {
            map1(c, sign_real)
        },
        "sqrt" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let m = c.real(0)?.into_owned();
            if !m.has_missing() {
                let (out, used_simd) = crate::simd_kernels::unary_simd_owned(
                    m,
                    crate::simd_kernels::SimdUnaryOp::Sqrt,
                )?;
                if used_simd {
                    c.vm.record_simd_op();
                }
                return Ok(rv(out));
            }
            Ok(rv(m.try_map_owned(|x| unary_real(x, f64::sqrt))?))
        },
        "exp" [M::PURE_READONLY] => |c| map_slices(c, elementary::exps, elementary::exp),
        "ln" | "log" [M::PURE_READONLY] => |c| map_slices(c, vmath::ln, f64::ln),
        "ln1p" [M::PURE_READONLY] => |c| map_slices(c, vmath::ln_1p, f64::ln_1p),
        "log10" [M::PURE_READONLY] => |c| map1(c, elementary::log10),
        "sin" [M::PURE_READONLY] => |c| map1(c, elementary::sin),
        "cos" [M::PURE_READONLY] => |c| map1(c, elementary::cos),
        "tan" [M::PURE_READONLY] => |c| map1(c, elementary::tan),
        "asin" [M::PURE_READONLY] => |c| map1(c, elementary::asin),
        "acos" [M::PURE_READONLY] => |c| map1(c, elementary::acos),
        "atan" [M::PURE_READONLY] => |c| map1(c, f64::atan),
        "sinh" [M::PURE_READONLY] => |c| map1(c, elementary::sinh),
        "cosh" [M::PURE_READONLY] => |c| map1(c, elementary::cosh),
        "tanh" [M::PURE_READONLY] => |c| map1(c, elementary::tanh),
        "asinh" [M::PURE_READONLY] => |c| map1(c, elementary::asinh),
        "acosh" [M::PURE_READONLY] => |c| map1(c, elementary::acosh),
        "atanh" [M::PURE_READONLY] => |c| map1(c, elementary::atanh),
        "floor" [M::PURE_READONLY] => |c| map_whole(c, f64::floor),
        "ceil" [M::PURE_READONLY] => |c| map_whole(c, f64::ceil),
        "trunc" [M::PURE_READONLY] => |c| map_whole(c, f64::trunc),
        // Stata/Mata `atan2(x, y)` takes `(x, y)` (reversed relative to C/Rust `y.atan2(x)`).
        "atan2" [M::PURE_READONLY] => |c| map2(c, 0, 1, |x, y| y.atan2(x)),
        "round" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            if !c.has(1) {
                return map_whole(c, |x| (x + 0.5).floor());
            }
            let cell = |x: &MataReal, y: &MataReal| {
                if x.is_missing() && !y.is_missing() {
                    return *x;
                }
                arith(*x, *y, round_real)
            };
            Ok(rv(broadcast(&*c.real(0)?, &*c.real(1)?, cell)?))
        },
        "mod" [M::PURE_READONLY] => |c| {
            map2(c, 0, 1, mod_real)
        },
        "reldif" | "mreldif" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let (a, b) = (c.real(0)?, c.real(1)?);
            let cells = relative_differences(c, &a, &b, |x, y| reldif_cell(*x, *y))?;
            Ok(rv(if c.name == "reldif" {
                cells
            } else {
                Matrix::scalar(largest(&cells))
            }))
        },
        "lngamma" | "gamma" | "digamma" | "trigamma" | "factorial" | "lnfactorial" | "comb" | "t"
        | "ttail" | "invt" | "invttail" | "tden" | "chi2" | "chi2tail" | "invchi2" | "invchi2tail"
        | "chi2den" | "gammap" | "gammaptail" | "invgammap" | "invgammaptail" | "gammaden" | "F"
        | "Ftail" | "invF" | "invFtail" | "Fden" | "ibeta" | "ibetatail" | "invibeta" | "betaden"
        | "binomial" | "binomialtail" | "binomialp" | "poisson" | "poissontail" | "poissonp"
        | "expm1" | "ln1m" | "log1m" | "log1p" | "cloglog" | "invcloglog" | "invibetatail"
        | "invbinomial" | "invbinomialtail" | "nbinomial" | "nbinomialtail" | "nbinomialp"
        | "invnbinomial" | "invnbinomialtail" | "invpoisson" | "invpoissontail" | "exponential"
        | "exponentialtail" | "exponentialden" | "invexponential" | "invexponentialtail"
        | "weibull" | "weibulltail" | "weibullden" | "invweibull" | "invweibulltail"
        | "weibullph" | "weibullphtail" | "weibullphden" | "invweibullph" | "invweibullphtail"
        | "logistic" | "logistictail" | "logisticden" | "invlogistic" | "invlogistictail"
        | "cauchy" | "cauchytail" | "cauchyden" | "lncauchyden" | "invcauchy" | "invcauchytail"
        | "laplace" | "laplacetail" | "laplaceden" | "lnlaplaceden" | "invlaplace"
        | "invlaplacetail" | "igaussian" | "igaussiantail" | "igaussianden" | "lnigaussianden"
        | "invigaussian" | "invigaussiantail" | "hypergeometric" | "hypergeometricp" | "nchi2"
        | "nchi2tail" | "invnchi2" | "invnchi2tail" | "nchi2den" | "npnchi2" | "nibeta" | "nbetaden"
        | "invnibeta" | "nF" | "nFtail" | "nFden" | "invnF" | "invnFtail" | "npnF" | "nt"
        | "nttail" | "ntden" | "invnt" | "invnttail" | "npnt" | "tukeyprob" | "invtukeyprob"
        | "dunnettprob" | "invdunnettprob" | "lnigammaden"
            [M::PURE_READONLY] => dist::call,
        "logit" [M::PURE_READONLY] => |c| map1(c, |p| (p / (1.0 - p)).ln()),
        "invlogit" [M::PURE_READONLY] => |c| map1(c, elementary::inv_logit),
        // ----- distributions -----
        "normal" [M::PURE_READONLY] => |c| map_slices(c, elementary::normals, normal),
        "lnnormal" [M::PURE_READONLY] => |c| map_slices(c, elementary::ln_normals, elementary::ln_normal),
        "invnormal" [M::PURE_READONLY] => |c| map_slices(c, elementary::inv_normals, elementary::inv_normal),
        "normalden" [M::PURE_READONLY] => |c| {
            c.arity(1, 3)?;
            match c.n() {
                1 => map1(c, normal_den),
                2 => {
                    let density = |x: f64, s: f64| {
                        if s > 0.0 {
                            normal_den(x / s) / s
                        } else {
                            f64::NAN
                        }
                    };
                    // `normalden(., 1)` is missing, but `normalden(., 2)` is 0 (black-box).
                    let cell = |x: &MataReal, s: &MataReal| {
                        if x.is_missing() && s.value().is_some_and(|s| s > 1.0) {
                            return MataReal::ZERO;
                        }
                        arith(*x, *s, density)
                    };
                    Ok(rv(broadcast(&*c.real(0)?, &*c.real(1)?, cell)?))
                }
                _ => map3(c, |x, m, s| {
                    if s > 0.0 {
                        normal_den((x - m) / s) / s
                    } else {
                        f64::NAN
                    }
                }),
            }
        },
        "lnnormalden" [M::PURE_READONLY] => |c| {
            c.arity(1, 3)?;
            match c.n() {
                1 => map1(c, elementary::ln_normal_den),
                2 => map2(c, 0, 1, |x, s| {
                    if s > 0.0 {
                        elementary::ln_normal_den(x / s) - s.ln()
                    } else {
                        f64::NAN
                    }
                }),
                _ => map3(c, |x, m, s| {
                    if s > 0.0 {
                        elementary::ln_normal_den((x - m) / s) - s.ln()
                    } else {
                        f64::NAN
                    }
                }),
            }
        },

        // ----- missing values -----
        "missing" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rcount(count_missing(&*c.value(0)?)))
        },
        "nonmissing" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.value(0)?;
            let (r, k) = v.shape();
            Ok(rcount(r * k - count_missing(&v)))
        },
        "hasmissing" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(bool_value(count_missing(&*c.value(0)?) > 0))
        },
        "rowmissing" [M::PURE_READONLY] => |c| row_col_missing(c, true, true),
        "colmissing" [M::PURE_READONLY] => |c| row_col_missing(c, false, true),
        "rownonmissing" [M::PURE_READONLY] => |c| row_col_missing(c, true, false),
        "colnonmissing" [M::PURE_READONLY] => |c| row_col_missing(c, false, false),
        "missingof" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(match c.raw(0)? {
                MataValue::StringMatrix(_) => sv(""),
                MataValue::ComplexMatrix(_) => {
                    MataValue::ComplexMatrix(Matrix::scalar(MataComplex::MISSING))
                }
                _ => rs(f64::NAN),
            })
        },
        "editmissing" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            edit_missing(c)
        },
        "_editmissing" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(2, 2)?;
            let v = edit_missing(c)?;
            c.set(0, v)?;
            Ok(MataValue::Void)
        },
        "editvalue" [M::PURE_READONLY] => |c| {
            c.arity(3, 3)?;
            edit_value(c)
        },
        "_editvalue" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(3, 3)?;
            let v = edit_value(c)?;
            c.set(0, v)?;
            Ok(MataValue::Void)
        },
        "edittozero" [M::PURE_READONLY] => |c| edit_tol(c, false, false),
        "edittozerotol" [M::PURE_READONLY] => |c| edit_tol(c, false, true),
        "edittoint" [M::PURE_READONLY] => |c| edit_tol(c, true, false),
        "edittointtol" [M::PURE_READONLY] => |c| edit_tol(c, true, true),
        "_edittozero" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            let v = edit_tol(c, false, false)?;
            c.set_in_place(0, v)?;
            Ok(MataValue::Void)
        },
        "_edittozerotol" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            let v = edit_tol(c, false, true)?;
            c.set_in_place(0, v)?;
            Ok(MataValue::Void)
        },
        "_edittoint" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            let v = edit_tol(c, true, false)?;
            c.set_in_place(0, v)?;
            Ok(MataValue::Void)
        },
        "_edittointtol" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            let v = edit_tol(c, true, true)?;
            c.set_in_place(0, v)?;
            Ok(MataValue::Void)
        },

        // ----- reductions and statistics -----
        "sum" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let m = c.real(0)?.into_owned();
            let strict = c.flag(1, false)?;
            if !m.has_missing() {
                let xf = m.as_finite_f64_slice().expect("missing-free");
                return Ok(rv(Matrix::scalar(crate::simd_kernels::sum_finite_seq(xf))));
            }
            Ok(rv(Matrix::scalar(sum_reals_fast(m.as_slice(), strict))))
        },
        "quadsum" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let m = c.real(0)?;
            let strict = c.flag(1, false)?;
            Ok(rv(Matrix::scalar(sum_reals(
                m.as_slice().iter().copied(),
                strict,
            ))))
        },
        "colsum" | "quadcolsum" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let strict = c.flag(1, false)?;
            let quad = c.name == "quadcolsum";
            let m = c.real(0)?.into_owned();
            let (r, k) = m.shape();
            if k == 0 {
                return Ok(rv(Matrix::empty(1, 0)?));
            }
            if !quad && !m.has_missing() {
                let (out, used_simd) = crate::simd_kernels::colsum_finite_simd(&m)?;
                if used_simd {
                    c.vm.record_simd_op();
                }
                return Ok(rv(out));
            }
            let s = m.as_slice();
            if k == 1 {
                let v = if quad {
                    sum_reals(s.iter().copied(), strict)
                } else {
                    sum_reals_fast(s, strict)
                };
                return Ok(rv(Matrix::scalar(v)));
            }
            if r == 0 {
                return Ok(rv(Matrix::filled(1, k, MataReal::ZERO)?));
            }
            if !quad {
                const TILE: usize = 256;
                let mut builder = crate::value::RealMatrixBuilder::new(1, k)?;
                let mut accs = [0.0f64; TILE];
                let mut missing = [false; TILE];
                let mut j0 = 0;
                while j0 < k {
                    let len = (k - j0).min(TILE);
                    accs[..len].fill(0.0);
                    if strict {
                        missing[..len].fill(false);
                    }
                    for row in s.chunks_exact(k) {
                        let tile = &row[j0..j0 + len];
                        for j in 0..len {
                            if strict && missing[j] {
                                continue;
                            }
                            match tile[j].value() {
                                Some(x) => accs[j] += x,
                                None if strict => missing[j] = true,
                                None => {}
                            }
                        }
                    }
                    for j in 0..len {
                        builder.push(if strict && missing[j] {
                            MataReal::MISSING
                        } else {
                            MataReal::new(accs[j])
                        });
                    }
                    j0 += len;
                }
                return Ok(rv(builder.finish()?));
            }
            const TILE: usize = 256;
            let mut builder = crate::value::RealMatrixBuilder::new(1, k)?;
            let mut accs = [QuadSum::default(); TILE];
            let mut missing = [false; TILE];
            let mut j0 = 0;
            while j0 < k {
                let len = (k - j0).min(TILE);
                accs[..len].fill(QuadSum::default());
                if strict {
                    missing[..len].fill(false);
                }
                for row in s.chunks_exact(k) {
                    let tile = &row[j0..j0 + len];
                    for j in 0..len {
                        if strict && missing[j] {
                            continue;
                        }
                        match tile[j].value() {
                            Some(x) => accs[j].add(x),
                            None if strict => missing[j] = true,
                            None => {}
                        }
                    }
                }
                for j in 0..len {
                    builder.push(if strict && missing[j] {
                        MataReal::MISSING
                    } else {
                        MataReal::new(accs[j].value())
                    });
                }
                j0 += len;
            }
            Ok(rv(builder.finish()?))
        },
        "rowsum" | "quadrowsum" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let strict = c.flag(1, false)?;
            let quad = c.name == "quadrowsum";
            let m = c.real(0)?.into_owned();
            let (r, k) = m.shape();
            if r == 0 {
                return Ok(rv(Matrix::empty(0, 1)?));
            }
            if k == 0 {
                return Ok(rv(Matrix::filled(r, 1, MataReal::ZERO)?));
            }
            if !quad && !m.has_missing() {
                return Ok(rv(crate::simd_kernels::rowsum_finite_seq(&m)?));
            }
            let s = m.as_slice();
            let mut builder = crate::value::RealMatrixBuilder::new(r, 1)?;
            if quad {
                for row in s.chunks_exact(k) {
                    builder.push(sum_reals(row.iter().copied(), strict));
                }
            } else {
                for row in s.chunks_exact(k) {
                    builder.push(sum_reals_fast(row, strict));
                }
            }
            Ok(rv(builder.finish()?))
        },
        "runningsum" | "quadrunningsum" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let quad = c.name == "quadrunningsum";
            let propagate_missing = c.flag(1, false)?;
            let (r, k, owned_arg0) = match c.real(0)? {
                Cow::Borrowed(m) => (m.rows(), m.cols(), None),
                Cow::Owned(m) => (m.rows(), m.cols(), Some(m)),
            };
            if r != 1 && k != 1 {
                let why = format!("{}: vector required", c.what());
                return Err(MataError::runtime(crate::vm::RC_VECTOR_REQUIRED, why));
            }
            if r == 0 || k == 0 {
                return Ok(rv(match owned_arg0 {
                    Some(m) => m,
                    None => c.real(0)?.into_owned(),
                }));
            }
            let mut out = c.vm.scratch_pool.take_overwritten_reals(r, k)?;
            let borrowed_cow;
            let m: &RealMatrix = match owned_arg0.as_ref() {
                Some(m) => m,
                None => {
                    borrowed_cow = c.real(0)?;
                    borrowed_cow.as_ref()
                }
            };
            let out_missing = if quad {
                let add = |mut acc: QuadSum, v| {
                    acc.add(v);
                    acc
                };
                running_sums(m, &mut out, propagate_missing, add, QuadSum::value)
            } else {
                running_sums(m, &mut out, propagate_missing, |acc: f64, v| acc + v, |acc| acc)
            };
            Ok(rv(RealMatrix::from_certified_vec(r, k, out, out_missing)?))
        },
        "min" [M::PURE_READONLY] => |c| extreme(c, Ordering::Less, Axis::All),
        "max" [M::PURE_READONLY] => |c| extreme(c, Ordering::Greater, Axis::All),
        "colmin" [M::PURE_READONLY] => |c| extreme(c, Ordering::Less, Axis::Col),
        "colmax" [M::PURE_READONLY] => |c| extreme(c, Ordering::Greater, Axis::Col),
        "rowmin" [M::PURE_READONLY] => |c| extreme(c, Ordering::Less, Axis::Row),
        "rowmax" [M::PURE_READONLY] => |c| extreme(c, Ordering::Greater, Axis::Row),
        "rowmaxabs" | "colmaxabs" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            let sizes = c.value(0)?.into_owned();
            let sizes = c.call("abs", &[Arg::Temp(sizes)])?;
            let max = if c.name == "rowmaxabs" { "rowmax" } else { "colmax" };
            c.call(max, &[Arg::Temp(sizes)])
        },
        "minmax" [M::PURE_READONLY] => |c| {
            let lo = extreme(c, Ordering::Less, Axis::All)?;
            let hi = extreme(c, Ordering::Greater, Axis::All)?;
            crate::vm::join_values(&lo, &hi, true)
        },
        "colminmax" [M::PURE_READONLY] => |c| {
            let lo = extreme(c, Ordering::Less, Axis::Col)?;
            let hi = extreme(c, Ordering::Greater, Axis::Col)?;
            crate::vm::join_values(&lo, &hi, false)
        },
        "rowminmax" [M::PURE_READONLY] => |c| {
            let lo = extreme(c, Ordering::Less, Axis::Row)?;
            let hi = extreme(c, Ordering::Greater, Axis::Row)?;
            crate::vm::join_values(&lo, &hi, true)
        },
        "mean" | "quadmean" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let is_quad_builtin = c.name == "quadmean";
            // Validate weight argument before data argument to preserve exact error precedence
            // (matching `variance()` and the frozen baseline).
            let w = if c.has(1) {
                Some(c.real(1)?.into_owned())
            } else {
                None
            };
            let x = c.real(0)?.into_owned();
            // Black-box Stata 19.5: `mean()` always accumulates in quad precision (`QuadSum`).
            // Keep `quadmean()` on the untouched scalar `QuadSum` path per the parity ADR while
            // `mean()` uses the bit-identical SIMD Neumaier `QuadSum` kernel.
            let (out, used_simd) =
                linalg::mean_with_quad_tracked(&x, w.as_ref(), true, !is_quad_builtin)?;
            if used_simd {
                c.vm.record_simd_op();
            }
            Ok(rv(out))
        },
        "variance" | "quadvariance" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let is_quad = c.name == "quadvariance";
            let w = if c.has(1) {
                Some(c.real(1)?.into_owned())
            } else {
                None
            };
            let (out, used_simd) = linalg::variance_tracked(&*c.real(0)?, w.as_ref(), !is_quad)?;
            if used_simd {
                c.vm.record_simd_op();
            }
            Ok(rv(out))
        },
        "meanvariance" | "quadmeanvariance" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let is_quad = c.name == "quadmeanvariance";
            let w = if c.has(1) {
                Some(c.real(1)?.into_owned())
            } else {
                None
            };
            let x = c.real(0)?;
            let (m, used_m) = linalg::mean_with_quad_tracked(&x, w.as_ref(), true, !is_quad)?;
            let (v, used_v) = linalg::variance_tracked(&x, w.as_ref(), !is_quad)?;
            if used_m {
                c.vm.record_simd_op();
            }
            if used_v {
                c.vm.record_simd_op();
            }
            crate::vm::join_values(&rv(m), &rv(v), false)
        },
        "corr" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            cov_to_corr(c)
        },
        "_corr" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(1, 1)?;
            let v = cov_to_corr(c)?;
            c.set_in_place(0, v)?;
            Ok(MataValue::Void)
        },
        "correlation" | "quadcorrelation" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let is_quad = c.name == "quadcorrelation";
            let w = if c.has(1) {
                Some(c.real(1)?.into_owned())
            } else {
                None
            };
            let (out, used_simd) =
                linalg::correlation_tracked(&*c.real(0)?, w.as_ref(), !is_quad)?;
            if used_simd {
                c.vm.record_simd_op();
            }
            Ok(rv(out))
        },
        "trace" [M::PURE_READONLY] => b_trace,
        "cross" [M::PURE_READONLY] => |c| b_cross(c, false, false),
        "quadcross" [M::PURE_READONLY] => |c| b_cross(c, true, false),
        "crossdev" [M::PURE_READONLY] => |c| b_cross(c, false, true),
        "quadcrossdev" [M::PURE_READONLY] => |c| b_cross(c, true, true),
        "norm" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let m = c.real(0)?;
            if m.as_slice().iter().any(|v| v.is_missing()) {
                return Ok(rs(f64::NAN));
            }
            let p = c.opt_scalar(1)?.unwrap_or(MataReal::new(2.0));
            let mut vals = crate::value::alloc_elements(m.rows(), m.cols())?;
            for v in m.as_slice() {
                vals.push(v.to_stata_double());
            }
            if m.rows() == 1 || m.cols() == 1 {
                return Ok(rs(match p.value() {
                    None => vals.iter().fold(0.0f64, |a, &b| a.max(b.abs())),
                    Some(p) if p >= 1.0 => vals
                        .iter()
                        .map(|x| x.abs().powf(p))
                        .sum::<f64>()
                        .powf(1.0 / p),
                    _ => return Err(range_error("norm()")),
                }));
            }
            let (r, k) = m.shape();
            Ok(rs(match p.value() {
                None => (0..r)
                    .map(|i| (0..k).map(|j| vals[i * k + j].abs()).sum::<f64>())
                    .fold(0.0, f64::max),
                Some(0.0) => vals.iter().map(|x| x * x).sum::<f64>().sqrt(),
                Some(1.0) => (0..k)
                    .map(|j| (0..r).map(|i| vals[i * k + j].abs()).sum::<f64>())
                    .fold(0.0, f64::max),
                Some(2.0) => linalg::singular_values(&m)?
                    .and_then(|s| s.first().copied())
                    .unwrap_or(0.0),
                _ => return Err(range_error("norm()")),
            }))
        },

        // ----- selection, sorting, panels -----
        "select" [M::PURE_READONLY] => b_select,
        "selectindex" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let m = c.real(0)?;
            let idx: Vec<MataReal> = m
                .as_slice()
                .iter()
                .enumerate()
                .filter(|(_, v)| truth(**v))
                .map(|(i, _)| MataReal::new((i + 1) as f64))
                .collect();
            if m.rows() != 1 && m.cols() == 1 {
                Ok(rv(Matrix::col_vector(idx)))
            } else if m.rows() == 1 || m.is_empty() {
                Ok(rv(Matrix::row_vector(idx)))
            } else {
                Err(MataError::runtime(
                    crate::vm::RC_VECTOR_REQUIRED,
                    "selectindex(): vector required",
                ))
            }
        },
        "sort" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            if c.raw(1)?.shape().0 != 1 {
                return Err(MataError::TypeMismatch {
                    rc: 3202,
                    message: "sort(): rowvector required".into(),
                });
            }
            let idx_m = c.real(1)?;
            if matches!(c.raw(1)?, MataValue::View(_)) {
                return Err(MataError::runtime(
                    3103,
                    "sort(): view found where array required",
                ));
            }
            let v = c.value(0)?.into_owned();
            let keys = sort_keys_from_real(c, &idx_m, v.shape().1)?;
            let perm = random_sort_perm(c, &v, &keys)?;
            crate::vm::select_value(&v, Some(&perm), None)
        },
        "_sort" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(2, 2)?;
            if c.raw(1)?.shape().0 != 1 {
                return Err(MataError::TypeMismatch {
                    rc: 3202,
                    message: "_sort(): rowvector required".into(),
                });
            }
            let idx_m = c.real(1)?;
            if matches!(c.raw(1)?, MataValue::View(_)) {
                return Err(MataError::runtime(
                    3103,
                    "_sort(): view found where array required",
                ));
            }
            let keys = sort_keys_from_real(c, &idx_m, c.raw(0)?.shape().1)?;
            if matches!(c.raw(0)?, MataValue::View(_)) {
                return Err(MataError::runtime(
                    3103,
                    "_sort(): view found where array required",
                ));
            }
            let v = c.raw(0)?.clone();
            let perm = random_sort_perm(c, &v, &keys)?;
            let sorted = crate::vm::select_value(&v, Some(&perm), None)?;
            c.set(0, sorted)?;
            Ok(MataValue::Void)
        },
        "collate" [M::PURE_READONLY] => b_collate,
        "order" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            if matches!(c.raw(1)?, MataValue::View(_)) {
                return Err(MataError::runtime(
                    3103,
                    "order(): view found where array required",
                ));
            }
            let idx_m = c.real(1)?;
            if idx_m.rows() != 1 {
                return Err(MataError::TypeMismatch {
                    rc: 3202,
                    message: "order(): rowvector required".into(),
                });
            }
            let v = c.value(0)?.into_owned();
            let keys = sort_keys_from_real(c, &idx_m, v.shape().1)?;
            let perm = random_sort_perm(c, &v, &keys)?;
            Ok(rv(Matrix::col_vector(
                perm.into_iter()
                    .map(|i| MataReal::new((i + 1) as f64))
                    .collect(),
            )))
        },
        "invorder" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.value(0)?;
            let (rows, cols) = v.shape();
            if rows != 1 && cols != 1 {
                return Err(MataError::TypeMismatch {
                    rc: 3201,
                    message: "invorder(): vector required".into(),
                });
            }
            let MataValue::RealMatrix(p) = v.as_ref() else {
                return Err(MataError::TypeMismatch {
                    rc: 3253,
                    message: "invorder(): real vector required".into(),
                });
            };
            let n = p.len();
            let mut out = p.as_slice().to_vec();
            for (i, x) in p.as_slice().iter().enumerate() {
                match x.value() {
                    Some(v) if v >= 1.0 && v <= n as f64 => {
                        out[(v.trunc() as usize) - 1] = MataReal::new((i + 1) as f64);
                    }
                    _ => {
                        return Err(MataError::runtime(3301, "invorder(): subscript invalid"));
                    }
                }
            }
            Ok(rv(Matrix::from_vec(rows, cols, out)?))
        },
        "revorder" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.value(0)?;
            let (rows, cols) = v.shape();
            if rows != 1 && cols != 1 {
                return Err(MataError::TypeMismatch {
                    rc: 3201,
                    message: "revorder(): vector required".into(),
                });
            }
            let MataValue::RealMatrix(p) = v.as_ref() else {
                return Err(MataError::TypeMismatch {
                    rc: 3253,
                    message: "revorder(): real vector required".into(),
                });
            };
            let mut out = crate::value::alloc_elements(rows, cols)?;
            out.extend_from_slice(p.as_slice());
            out.reverse();
            Ok(rv(Matrix::from_vec(rows, cols, out)?))
        },
        "uniqrows" [M::PURE_READONLY] => b_uniqrows,
        "panelsetup" [M::PURE_READONLY] => b_panelsetup,
        "panelstats" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let info = c.real(0)?;
            if info.rows() == 0 {
                return Ok(rv(Matrix::row_vector(vec![
                    MataReal::ZERO,
                    MataReal::MISSING,
                    MataReal::MISSING,
                    MataReal::MISSING,
                ])));
            }
            if info.cols() < 2 {
                return Err(MataError::runtime(3301, "panelstats(): subscript invalid"));
            }
            let stride = info.cols();
            let sizes: Vec<f64> = (0..info.rows())
                .map(|i| {
                    info.as_slice()[i * stride + 1].to_stata_double()
                        - info.as_slice()[i * stride].to_stata_double()
                        + 1.0
                })
                .collect();
            let n: f64 = sizes.iter().sum();
            let lo = sizes.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = sizes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            Ok(rv(Matrix::row_vector(vec![
                MataReal::new(sizes.len() as f64),
                MataReal::new(n),
                MataReal::new(lo),
                MataReal::new(hi),
            ])))
        },
        "panelsubmatrix" [M::PURE_READONLY] => |c| {
            c.arity(3, 3)?;
            let rows = panel_rows(c, 1, 2)?;
            // Of a view only the rows of this panel are read, not the whole view for each panel
            if let MataValue::View(view) = c.raw(0)?
                && rows.iter().all(|&r| r < view.rows())
            {
                return c.host.borrow_mut().view_read_mut(view, Some(&rows), None);
            }
            crate::vm::select_value(&*c.value(0)?, Some(&rows), None)
        },
        "panelsubview" [M::explicit(A::Fixed(B::ViewTarget), E::READS_HOST)] => |c| {
            c.arity(4, 4)?;
            let rows = panel_rows(c, 2, 3)?;
            let sub = match c.raw(1)? {
                MataValue::View(view) => {
                    // A panel is a contiguous block of rows, so a subview of a contiguous view
                    // stays a range (`st_viewobs()` then reports `(first, last)`).
                    MataValue::View(view.subview_with(Some(&rows), true, None)?)
                }
                _ => crate::vm::select_value(&*c.value(1)?, Some(&rows), None)?,
            };
            c.set(0, sub)?;
            Ok(MataValue::Void)
        },

        // ----- strings -----
        "strlen" | "bstrlen" [M::PURE_READONLY] => |c| str_to_real(c, |s| s.len() as f64),
        "ustrlen" [M::PURE_READONLY] => |c| str_to_real(c, |s| s.to_str_lossy().chars().count() as f64),
        "udstrlen" [M::PURE_READONLY] => |c| str_to_real(c, |s| count_display_cols(s.as_bytes()) as f64),
        "strupper" [M::PURE_READONLY] => |c| {
            bytes_map(c, |s| {
                let mut out = crate::value::alloc_elements(1, s.len())?;
                out.extend(s.iter().map(u8::to_ascii_uppercase));
                Ok(out)
            })
        },
        "strlower" [M::PURE_READONLY] => |c| {
            bytes_map(c, |s| {
                let mut out = crate::value::alloc_elements(1, s.len())?;
                out.extend(s.iter().map(u8::to_ascii_lowercase));
                Ok(out)
            })
        },
        "ustrupper" [M::PURE_READONLY] => |c| unicode_map(c, UnicodeTransform::Upper),
        "ustrlower" [M::PURE_READONLY] => |c| unicode_map(c, UnicodeTransform::Lower),
        "strproper" | "ustrtitle" [M::PURE_READONLY] => |c| unicode_map(c, UnicodeTransform::Proper),
        "strtrim" | "ustrtrim" [M::PURE_READONLY] => |c| bytes_map(c, |s| try_copy_bytes(trim_spaces(s, true, true))),
        "strltrim" | "ustrltrim" [M::PURE_READONLY] => {
            |c| bytes_map(c, |s| try_copy_bytes(trim_spaces(s, true, false)))
        },
        "strrtrim" | "ustrrtrim" [M::PURE_READONLY] => {
            |c| bytes_map(c, |s| try_copy_bytes(trim_spaces(s, false, true)))
        },
        "stritrim" [M::PURE_READONLY] => |c| bytes_map(c, try_itrim),
        "strreverse" [M::PURE_READONLY] => |c| {
            bytes_map(c, |s| {
                let mut out = crate::value::alloc_elements(1, s.len())?;
                out.extend(s.iter().rev().copied());
                Ok(out)
            })
        },
        "ustrreverse" [M::PURE_READONLY] => |c| unicode_map(c, UnicodeTransform::Reverse),
        "substr" | "bsubstr" [M::PURE_READONLY] => |c| substr(c, SubstrMode::Bytes),
        "usubstr" [M::PURE_READONLY] => |c| substr(c, SubstrMode::UnicodeChars),
        "udsubstr" [M::PURE_READONLY] => |c| substr(c, SubstrMode::UnicodeDisplay),
        "strpos" [M::PURE_READONLY] => |c| {
            c.builtin_arity(2, 2)?;
            let hay = c.string(0)?;
            let needle = c.string(1)?;
            let shape = fn_broadcast_shape(&[hay.shape(), needle.shape()])?;
            if shape.0 == 0 || shape.1 == 0 {
                return Ok(rv(Matrix::empty(shape.0, shape.1)?));
            }
            let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
            for i in 0..shape.0 {
                for j in 0..shape.1 {
                    let s = bcast(&hay, i, j).as_bytes();
                    let n = bcast(&needle, i, j).as_bytes();
                    out.push(MataReal::new(
                        find_bytes(s, n).map_or(0.0, |p| (p + 1) as f64),
                    ));
                }
            }
            Ok(rv(Matrix::from_vec(shape.0, shape.1, out)?))
        },
        "ustrpos" [M::PURE_READONLY] => |c| ustrpos_builtin(c, false),
        "indexnot" [M::PURE_READONLY] => |c| {
            c.builtin_arity(2, 2)?;
            let s1 = c.string(0)?;
            let s2 = c.string(1)?;
            let shape = fn_broadcast_shape(&[s1.shape(), s2.shape()])?;
            if shape.0 == 0 || shape.1 == 0 {
                return Ok(rv(Matrix::empty(shape.0, shape.1)?));
            }
            let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
            for i in 0..shape.0 {
                for j in 0..shape.1 {
                    let a = bcast(&s1, i, j).as_bytes();
                    let b = bcast(&s2, i, j).as_bytes();
                    out.push(MataReal::new(
                        a.iter()
                            .position(|byte| !b.contains(byte))
                            .map_or(0.0, |p| (p + 1) as f64),
                    ));
                }
            }
            Ok(rv(Matrix::from_vec(shape.0, shape.1, out)?))
        },
        "strrpos" [M::PURE_READONLY] => |c| {
            c.builtin_arity(2, 2)?;
            let hay = c.string(0)?;
            let needle = c.string(1)?;
            let shape = fn_broadcast_shape(&[hay.shape(), needle.shape()])?;
            if shape.0 == 0 || shape.1 == 0 {
                return Ok(rv(Matrix::empty(shape.0, shape.1)?));
            }
            let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
            for i in 0..shape.0 {
                for j in 0..shape.1 {
                    let s = bcast(&hay, i, j).as_bytes();
                    let n = bcast(&needle, i, j).as_bytes();
                    out.push(MataReal::new(
                        rfind_bytes(s, n).map_or(0.0, |p| (p + 1) as f64),
                    ));
                }
            }
            Ok(rv(Matrix::from_vec(shape.0, shape.1, out)?))
        },
        "ustrrpos" [M::PURE_READONLY] => |c| ustrpos_builtin(c, true),
        "subinstr" [M::PURE_READONLY] => |c| subinstr_builtin(c, false),
        "usubinstr" [M::PURE_READONLY] => |c| subinstr_builtin(c, true),
        "subinword" [M::PURE_READONLY] => |c| {
            c.builtin_arity(3, 4)?;
            let s = c.string(0)?;
            let old = c.string(1)?;
            let new = c.string(2)?;
            let cnt = if c.has(3) { Some(c.real(3)?) } else { None };
            let shape = if let Some(ref cnt_m) = cnt {
                fn_broadcast_shape(&[s.shape(), old.shape(), new.shape(), cnt_m.shape()])?
            } else {
                fn_broadcast_shape(&[s.shape(), old.shape(), new.shape()])?
            };
            if shape.0 == 0 || shape.1 == 0 {
                return Ok(MataValue::StringMatrix(Matrix::empty(shape.0, shape.1)?));
            }
            let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
            for i in 0..shape.0 {
                for j in 0..shape.1 {
                    let limit = decode_replace_count_i32(cnt.as_ref().map(|m| *bcast(m, i, j)));
                    let replaced = try_subinword_bytes(
                        bcast(&s, i, j).as_bytes(),
                        bcast(&old, i, j).as_bytes(),
                        bcast(&new, i, j).as_bytes(),
                        limit,
                    )?;
                    out.push(MataString::from_bytes(replaced));
                }
            }
            Ok(MataValue::StringMatrix(Matrix::from_vec(
                shape.0, shape.1, out,
            )?))
        },
        "strmatch" [M::PURE_READONLY] => |c| {
            c.builtin_arity(2, 2)?;
            let s = c.string(0)?;
            let pat = c.string(1)?;
            let shape = fn_broadcast_shape(&[s.shape(), pat.shape()])?;
            if shape.0 == 0 || shape.1 == 0 {
                return Ok(rv(Matrix::empty(shape.0, shape.1)?));
            }
            let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
            for i in 0..shape.0 {
                for j in 0..shape.1 {
                    out.push(real_bool(glob_match(
                        bcast(&pat, i, j).as_bytes(),
                        bcast(&s, i, j).as_bytes(),
                    )));
                }
            }
            Ok(rv(Matrix::from_vec(shape.0, shape.1, out)?))
        },
        "strtoreal" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rv(c.string(0)?.try_map(|s| parse_real(&s.to_str_lossy()))?))
        },
        "_strtoreal" [M::mutate_slot(1 << 1, E::PURE)] => |c| {
            c.builtin_arity(2, 2)?;
            let s = c.string(0)?.into_owned();
            let (rows, cols) = s.shape();
            if c.same_exact_lvalue(0, 1)? {
                let n = rows.saturating_mul(cols);
                let out = Matrix::filled(rows, cols, MataReal::MISSING)?;
                c.set(1, rv(out))?;
                return Ok(rs(n as f64));
            }
            let mut nfail = 0usize;
            let out = s.try_map(|cell| {
                let (val, ok) = parse_real_checked(&cell.to_str_lossy());
                if !ok {
                    nfail += 1;
                }
                val
            })?;
            c.set(1, rv(out))?;
            Ok(rs(nfail as f64))
        },
        "strofreal" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 2)?;
            let fmt = if c.has(1) {
                let fmt = c.str_bytes(1)?;
                Some(String::from_utf8_lossy(before_nul(fmt.as_bytes())).into_owned())
            } else {
                None
            };
            let m = c.real(0)?;
            let host = c.host.borrow();
            // A format that is none for numbers gives empty texts. Missing values follow it too.
            let text = |x: MataReal| match &fmt {
                Some(fmt) => host.format_real(x, fmt).unwrap_or_default(),
                None => format_with(&**host, x, "%9.0g"),
            };
            if let Some(x) = m.as_scalar_copy() {
                return Ok(sv(text(x)));
            }
            Ok(MataValue::StringMatrix(
                m.try_map(|x| MataString::from(text(*x)))?,
            ))
        },
        "tokens" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let s = c.str_bytes(0)?;
            let parse = if c.has(1) {
                c.str_bytes(1)?
            } else {
                MataString::from(" ")
            };
            Ok(MataValue::StringMatrix(Matrix::row_vector(tokens_bytes(
                s.as_bytes(),
                parse.as_bytes(),
            ))))
        },
        "frombase" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let is_base_view = matches!(c.raw(0)?, MataValue::View(_));
            let v0 = c.value(0)?;
            if v0.shape() != (1, 1) {
                return Err(scalar_required(&c.what()));
            }
            let MataValue::RealMatrix(b_mat) = v0.as_ref() else {
                return Err(real_required(&c.what()));
            };
            let base_cell = b_mat.as_slice()[0];
            drop(v0);
            let s_mat = c.string(1)?;
            if is_base_view {
                return Err(MataError::runtime(
                    3103,
                    format!("{}: view found where array required", c.what()),
                ));
            }
            if s_mat.is_empty() {
                return Ok(rv(Matrix::empty(s_mat.rows(), s_mat.cols())?));
            }
            let Some(base) = parse_base_arg(base_cell) else {
                return Ok(rv(Matrix::filled(
                    s_mat.rows(),
                    s_mat.cols(),
                    MataReal::MISSING,
                )?));
            };
            Ok(rv(s_mat.try_map(|s| frombase_bytes(base, s.as_bytes()))?))
        },
        "inbase" [M::mutate_from(4, B::MutateSlot(1 << 3), E::PURE)] => |c| {
            c.arity(2, 4)?;
            let is_base_view = matches!(c.raw(0)?, MataValue::View(_));
            let v0 = c.value(0)?;
            if v0.shape() != (1, 1) {
                return Err(scalar_required(&c.what()));
            }
            let MataValue::RealMatrix(b_mat) = v0.as_ref() else {
                return Err(real_required(&c.what()));
            };
            let mut base_cell = b_mat.as_slice()[0];
            drop(v0);
            let mut x_mat = c.real(1)?.into_owned();
            let mut fdigits_opt = if c.has(2) {
                let v2 = c.value(2)?;
                if v2.shape() != (1, 1) {
                    return Err(scalar_required(&c.what()));
                }
                let MataValue::RealMatrix(fd_mat) = v2.as_ref() else {
                    return Err(real_required(&c.what()));
                };
                let fd_cell = fd_mat.as_slice()[0];
                drop(v2);
                parse_inbase_fdigits(fd_cell)
            } else {
                Some(8usize)
            };
            if is_base_view {
                return Err(MataError::runtime(
                    3103,
                    format!("{}: view found where array required", c.what()),
                ));
            }
            let (rows, cols) = (x_mat.rows(), x_mat.cols());
            if x_mat.is_empty() {
                if c.has(3) {
                    c.set(3, rv(Matrix::empty(rows, cols)?))?;
                }
                return Ok(MataValue::StringMatrix(Matrix::empty(rows, cols)?));
            }
            let want_err = c.has(3);
            if want_err {
                // Stata 19.5 pre-allocates the 4th output argument (`err`) with `J(rows, cols, .)`
                // before evaluating elements, so aliasing `err` with `base`, `x`, or `fdigits`
                // observes the pre-allocated matrix (and re-checks scalar shape on `base`/`fdigits`).
                c.set(3, rv(Matrix::filled(rows, cols, MataReal::MISSING)?))?;
                let v0 = c.value(0)?;
                if v0.shape() != (1, 1) {
                    return Err(scalar_required(&c.what()));
                }
                let MataValue::RealMatrix(b_mat) = v0.as_ref() else {
                    return Err(real_required(&c.what()));
                };
                base_cell = b_mat.as_slice()[0];
                drop(v0);
                x_mat = c.real(1)?.into_owned();
                if c.has(2) {
                    let v2 = c.value(2)?;
                    if v2.shape() != (1, 1) {
                        return Err(scalar_required(&c.what()));
                    }
                    let MataValue::RealMatrix(fd_mat) = v2.as_ref() else {
                        return Err(real_required(&c.what()));
                    };
                    let fd_cell = fd_mat.as_slice()[0];
                    drop(v2);
                    fdigits_opt = parse_inbase_fdigits(fd_cell);
                }
            }
            let (Some(base), Some(fdigits)) = (parse_base_arg(base_cell), fdigits_opt) else {
                if want_err {
                    c.set(3, rv(Matrix::filled(rows, cols, MataReal::MISSING)?))?;
                }
                return Ok(MataValue::StringMatrix(Matrix::filled(
                    rows,
                    cols,
                    MataString::from("."),
                )?));
            };
            let n = x_mat.as_slice().len();
            let mut out_s = crate::value::alloc_elements(1, n)?;
            let mut out_e = if want_err {
                crate::value::alloc_elements(1, n)?
            } else {
                Vec::new()
            };
            for &cell in x_mat.as_slice() {
                if let Some(v) = cell.value() {
                    let (s, err_f64) = inbase_scalar(base, v, fdigits);
                    out_s.push(MataString::from(s));
                    if want_err {
                        out_e.push(MataReal::new(err_f64));
                    }
                } else {
                    out_s.push(MataString::from("."));
                    if want_err {
                        out_e.push(MataReal::ZERO);
                    }
                }
            }
            if want_err {
                c.set(3, rv(Matrix::from_vec(rows, cols, out_e)?))?;
            }
            Ok(MataValue::StringMatrix(Matrix::from_vec(
                rows, cols, out_s,
            )?))
        },
        "invtokens" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let s = c.string(0)?;
            let sep = if c.has(1) {
                c.str_bytes(1)?
            } else {
                MataString::from(" ")
            };
            let elems = s.as_slice();
            if elems.is_empty() {
                return Ok(sv(""));
            }
            let sep_bytes = sep.as_bytes();
            let mut total = (elems.len() - 1)
                .checked_mul(sep_bytes.len())
                .ok_or_else(|| MataError::runtime(3900, "invtokens(): out of memory"))?;
            for el in elems {
                total = total
                    .checked_add(el.len())
                    .ok_or_else(|| MataError::runtime(3900, "invtokens(): out of memory"))?;
            }
            let mut out = crate::value::alloc_elements(1, total)?;
            for (i, el) in elems.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(sep_bytes);
                }
                out.extend_from_slice(el.as_bytes());
            }
            Ok(sv(out))
        },
        "strtoname" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let prefix = match c.has(1) {
                // From 2^31 on it counts as zero.
                true => {
                    let is_yes = |p: f64| p.trunc() != 0.0 && p.trunc().abs() < 2_147_483_648.0;
                    c.real_scalar(1)?.value().is_some_and(is_yes)
                }
                false => true,
            };
            Ok(MataValue::StringMatrix(
                c.string(0)?
                    .try_map(|s| MataString::from_bytes(strtoname(s.as_bytes(), prefix)))?,
            ))
        },
        "plural" [M::PURE_READONLY] => |c| {
            // Black-box StataNow/SE 19.5 Mata `plural(real scalar n, string scalar s)`:
            // exact 2-argument form (`r(3001)` otherwise); scalar check (`r(3204)`) precedes
            // type check (`r(3253)` / `r(3254)`); returns `s` iff `n == 1`, else `s + "s"`
            // preserving exact raw bytes (including embedded NUL and non-UTF-8 bytes).
            c.arity(2, 2)?;
            let v0 = c.value(0)?;
            if v0.shape() != (1, 1) {
                return Err(scalar_required(&c.what()));
            }
            let MataValue::RealMatrix(n_mat) = v0.as_ref() else {
                return Err(real_required(&c.what()));
            };
            let n = n_mat.as_slice()[0];
            drop(v0);
            let v1 = c.value(1)?;
            if v1.shape() != (1, 1) {
                return Err(scalar_required(&c.what()));
            }
            let MataValue::StringMatrix(s_mat) = v1.as_ref() else {
                return Err(string_required(&c.what()));
            };
            let s = &s_mat.as_slice()[0];
            if n.value() == Some(1.0) {
                Ok(sv(s.clone()))
            } else {
                let bytes = s.as_bytes();
                let len = bytes
                    .len()
                    .checked_add(1)
                    .ok_or_else(|| MataError::runtime(3900, "plural(): out of memory"))?;
                let mut out = crate::value::alloc_elements(1, len)?;
                out.extend_from_slice(bytes);
                out.push(b's');
                Ok(sv(MataString::from_bytes(out)))
            }
        },
        "char" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let m = c.real(0)?;
            if m.rows() != 1 {
                let message = format!("{}: rowvector required", c.what());
                return Err(MataError::runtime(3202, message));
            }
            // The first number that is no byte ends the text.
            let bytes = m.as_slice().iter().map_while(|v| {
                let byte = v.value().filter(|b| (0.0..=255.0).contains(b));
                byte.map(|b| b as u8)
            });
            let mut text = crate::value::alloc_elements(1, bytes.clone().count())?;
            text.extend(bytes);
            Ok(sv(MataString::from_bytes(text)))
        },
        "uchar" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let m = c.real(0)?;
            Ok(MataValue::StringMatrix(m.try_map(|v| {
                v.value()
                    .and_then(|x| char::from_u32(x as u32).filter(|&c| c != '\0'))
                    .map_or_else(MataString::new, |ch| MataString::from(ch.to_string()))
            })?))
        },
        "ascii" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let s = c.str_bytes(0)?;
            Ok(rv(Matrix::row_vector(
                s.as_bytes()
                    .iter()
                    .map(|&b| MataReal::new(f64::from(b)))
                    .collect(),
            )))
        },
        "st_isname" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rv(c
                .string(0)?
                .try_map(|s| real_bool(is_stata_name(&s.to_str_lossy())))?))
        },
        "st_islmname" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let v = c.value(0)?;
            if v.shape() != (1, 1) {
                return Err(scalar_required(&c.what()));
            }
            match v.as_ref() {
                MataValue::StringMatrix(m) => Ok(bool_value(is_stata_local_macro_name(
                    m.as_slice()[0].as_bytes(),
                ))),
                MataValue::RealMatrix(_) => Err(string_required(&c.what())),
                other => Err(MataError::type_mismatch(format!(
                    "{}: {} found where string required",
                    c.what(),
                    other.type_name()
                ))),
            }
        },
        "hash1" [M::PURE_READONLY] => b_hash1,
        "sprintf" [M::PURE_READONLY] => |c| {
            let bytes = sprintf(c)?;
            Ok(MataValue::string(MataString::from_bytes(bytes)))
        },
        "printf" [M::readonly(E::WRITES_HOST)] => |c| {
            let bytes = sprintf(c)?;
            c.host_mut().write_smcl(&String::from_utf8_lossy(&bytes), false);
            Ok(MataValue::Void)
        },
        "errprintf" [M::readonly(E::WRITES_HOST)] => |c| {
            let bytes = sprintf(c)?;
            c.host_mut().write_smcl(&String::from_utf8_lossy(&bytes), false);
            Ok(MataValue::Void)
        },
        "display" [M::readonly(E::WRITES_HOST)] => |c| {
            c.arity(1, 2)?;
            let s = c.string(0)?.into_owned();
            // Any second argument but 0 prints the text as it is.
            let as_is = c.has(1) && c.real_scalar(1)?.value() != Some(0.0);
            for line in s.as_slice() {
                c.host_mut().write_smcl(&format!("{line}\n"), as_is);
            }
            Ok(MataValue::Void)
        },
        "displayflush" [M::readonly(E::WRITES_HOST)] => |c| {
            c.builtin_arity(0, 0)?;
            // Batch/non-interactive execution: no buffered interactive terminal to flush.
            Ok(MataValue::Void)
        },
        "displayas" [M::readonly(E::WRITES_HOST)] => |c| {
            c.builtin_arity(1, 1)?;
            if matches!(c.raw(0)?, MataValue::View(_)) {
                return Err(MataError::runtime(
                    3103,
                    "displayas(): view found where scalar required",
                ));
            }
            let v = c.value(0)?;
            if v.shape() != (1, 1) {
                return Err(scalar_required(&c.what()));
            }
            match v.as_ref() {
                MataValue::RealMatrix(m) => {
                    if !m.as_slice()[0]
                        .value()
                        .is_some_and(|x| (1.0..=4.0).contains(&x))
                    {
                        return Err(range_error(&c.what()));
                    }
                    Ok(MataValue::Void)
                }
                MataValue::StringMatrix(m) => {
                    let bytes = m.as_slice()[0].as_bytes();
                    let head = match bytes.iter().position(|&b| b == 0) {
                        Some(pos) => &bytes[..pos],
                        None => bytes,
                    };
                    let valid = matches!(
                        head,
                        b"txt"
                            | b"text"
                            | b"res"
                            | b"resu"
                            | b"resul"
                            | b"result"
                            | b"err"
                            | b"erro"
                            | b"error"
                            | b"inp"
                            | b"inpu"
                            | b"input"
                    );
                    if !valid {
                        return Err(range_error(&c.what()));
                    }
                    Ok(MataValue::Void)
                }
                _ => Err(MataError::TypeMismatch {
                    rc: 3255,
                    message: format!("{}: real or string required", c.what()),
                }),
            }
        },

        // ----- associative arrays -----
        "asarray_create" [M::PURE_READONLY] => |c| {
            c.arity(0, 3)?;
            let kt = if c.has(0) {
                c.str_scalar(0)?
            } else {
                "string".to_string()
            };
            let key_type =
                AssocKeyType::parse(&kt).ok_or_else(|| range_error("asarray_create()"))?;
            let dim = if c.has(1) { c.count(1)? } else { 1 };
            Ok(MataValue::AssocArray(Box::new(AssocArray::new(
                key_type, dim,
            )?)))
        },
        "asarray" [M::mutate_from(3, B::MutateRefRequired(1 << 0), E::PURE)] => |c| {
            c.arity(2, 3)?;
            let key = assoc_key(c)?;
            if c.has(2) {
                let value = c.value(2)?.into_owned();
                assoc_mut(c.arg_mut(0)?)?.insert(key, value)?;
                return Ok(MataValue::Void);
            }
            Ok(assoc_ref(c.raw(0)?)?.get_or_not_found(&key)?.clone())
        },
        "asarray_remove" [M::explicit(A::Fixed(B::MutateRefRequired(1 << 0)), E::PURE)] => |c| {
            c.arity(2, 2)?;
            let key = assoc_key(c)?;
            assoc_mut(c.arg_mut(0)?)?.remove(&key)?;
            Ok(MataValue::Void)
        },
        "asarray_contains" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let key = assoc_key(c)?;
            Ok(bool_value(assoc_ref(c.raw(0)?)?.contains(&key)?))
        },
        "asarray_elements" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rcount(assoc_ref(c.raw(0)?)?.len()))
        },
        "asarray_keys" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            assoc_keys(assoc_ref(c.raw(0)?)?)
        },
        "asarray_notfound" [M::mutate_from(2, B::MutateRefRequired(1 << 0), E::PURE)] => |c| {
            c.arity(1, 2)?;
            if c.has(1) {
                let v = c.value(1)?.into_owned();
                assoc_mut(c.arg_mut(0)?)?.set_not_found(v);
                return Ok(MataValue::Void);
            }
            Ok(assoc_ref(c.raw(0)?)?.not_found().clone())
        },

        // ----- linear algebra -----
        "invsym" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let order = if c.has(1) {
                Some(index_vector(&*c.real(1)?, "invsym()")?)
            } else {
                None
            };
            let (m, used_opt) = linalg::invsym_tracked(&*c.real(0)?, order.as_deref())?;
            if used_opt {
                c.vm.record_quick_win_op();
            }
            Ok(rv(m))
        },
        "_invsym" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(1, 2)?;
            let order = if c.has(1) {
                Some(index_vector(&*c.real(1)?, "_invsym()")?)
            } else {
                None
            };
            let (m, used_opt) = linalg::invsym_tracked(&*c.real(0)?, order.as_deref())?;
            if used_opt {
                c.vm.record_quick_win_op();
            }
            c.set(0, rv(m))?;
            Ok(MataValue::Void)
        },
        "diag0cnt" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rcount(linalg::diag0cnt(&*c.real(0)?)?))
        },
        "luinv" [M::PURE_READONLY] => |c| unary_linalg(c, linalg::luinv),
        "_luinv" [M::mutate_slot(1 << 0, E::PURE)] => |c| inplace_linalg(c, linalg::luinv),
        "cholinv" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let tol = c.opt_f64(1)?;
            let (m, used_opt) = linalg::cholinv_tracked(&*c.real(0)?, tol)?;
            if used_opt {
                c.vm.record_quick_win_op();
            }
            Ok(rv(m))
        },
        "_cholinv" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(1, 2)?;
            let tol = c.opt_f64(1)?;
            let (m, used_opt) = linalg::cholinv_tracked(&*c.real(0)?, tol)?;
            if used_opt {
                c.vm.record_quick_win_op();
            }
            c.set(0, rv(m))?;
            Ok(MataValue::Void)
        },
        "qrinv" [M::mutate_from(2, B::MutateSlot(1 << 1), E::PURE)] => |c| {
            // qrinv(A [, rank [, tol]])
            c.arity(1, 3)?;
            let tol = c.opt_f64(2)?;
            let (x, r) = linalg::qrinv(&*c.real(0)?, tol)?;
            if c.has(1) {
                c.set(1, rank_value(r))?;
            }
            Ok(rv(x))
        },
        "_qrinv" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            // _qrinv(A [, tol]): A becomes its inverse; returns the rank.
            c.arity(1, 2)?;
            let tol = c.opt_f64(1)?;
            let (x, r) = linalg::qrinv(&*c.real(0)?, tol)?;
            c.set(0, rv(x))?;
            Ok(rank_value(r))
        },
        "cholesky" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rv(linalg::cholesky(&*c.real(0)?)?))
        },
        "_cholesky" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(1, 1)?;
            let m = linalg::cholesky(&*c.real(0)?)?;
            c.set(0, rv(m))?;
            Ok(MataValue::Void)
        },
        "pinv" [M::mutate_from(2, B::MutateSlot(1 << 1), E::PURE)] => |c| {
            // pinv(A [, rank [, tol]])
            c.arity(1, 3)?;
            let tol = c.opt_f64(2)?;
            let (p, r) = linalg::pinv(&*c.real(0)?, tol)?;
            if c.has(1) {
                c.set(1, rank_value(r))?;
            }
            Ok(rv(p))
        },
        "lusolve" [M::PURE_READONLY] => |c| binary_linalg(c, linalg::lusolve),
        "_lusolve" [M::mutate_slot((1 << 0) | (1 << 1), E::PURE)] => |c| inplace_binary_linalg(c, linalg::lusolve),
        "cholsolve" [M::PURE_READONLY] => |c| binary_linalg(c, linalg::cholsolve),
        "_cholsolve" [M::mutate_slot((1 << 0) | (1 << 1), E::PURE)] => |c| inplace_binary_linalg(c, linalg::cholsolve),
        "qrsolve" [M::mutate_from(3, B::MutateSlot(1 << 2), E::PURE)] => |c| ranked_solve(c, linalg::qrsolve),
        "_qrsolve" [M::mutate_slot((1 << 0) | (1 << 1), E::PURE)] => |c| {
            // _qrsolve(A, B [, tol]): B becomes the solution, A is destroyed (0 x 0, as in
            // Stata 19.5); returns the rank.
            c.arity(2, 3)?;
            let tol = c.opt_f64(2)?;
            let (x, r) = linalg::qrsolve(&*c.real(0)?, &*c.real(1)?, tol)?;
            c.set(1, rv(x))?;
            c.set(0, rv(Matrix::default()))?;
            Ok(rank_value(r))
        },
        "svsolve" [M::mutate_from(3, B::MutateSlot(1 << 2), E::PURE)] => |c| {
            c.arity(2, 4)?;
            let tol = c.opt_f64(3)?;
            let a = c.real(0)?.into_owned();
            let b = c.real(1)?.into_owned();
            let (x, r, used_qw, used_simd) = linalg::svsolve_tracked(&a, &b, tol)?;
            if used_qw {
                c.vm.record_quick_win_op();
            }
            if used_simd {
                c.vm.record_simd_op();
            }
            if c.has(2) {
                c.set(2, rank_value(r))?;
            }
            Ok(rv(x))
        },
        "_svsolve" [M::mutate_slot((1 << 0) | (1 << 1), E::PURE)] => |c| {
            // _svsolve(A, B [, tol]): B becomes the solution and A is overwritten with Stata
            // 19.5's workspace: `0 x 0` for a wide A (rows(A) < cols(A)); otherwise the thin
            // left singular vectors U (rows(A) x cols(A)) at rank 0, else the rank x cols(B)
            // projection U[., 1..rank]'B. Returns the rank.
            c.arity(2, 3)?;
            let tol = c.opt_f64(2)?;
            let a = c.real(0)?.into_owned();
            let b = c.real(1)?.into_owned();
            let (x, r, used_qw, used_simd) = linalg::svsolve_tracked(&a, &b, tol)?;
            if used_qw {
                c.vm.record_quick_win_op();
            }
            if used_simd {
                c.vm.record_simd_op();
            }
            let rank = r.unwrap_or(0);
            // The singular vectors' signs are not unique, so the workspace matches Stata in
            // shape and magnitude while each column's (row's) sign follows this engine's SVD.
            let (m, k) = b.shape();
            let svd = if a.rows() < a.cols() {
                None
            } else {
                linalg::svd_thin(&a)?
            };
            let projection = match svd {
                None if a.rows() < a.cols() => Matrix::default(),
                Some((u, _, _)) if rank == 0 && u.nrows() == m => {
                    let cols = u.ncols();
                    let mut data = crate::value::alloc_elements(m, cols)?;
                    for i in 0..m {
                        for j in 0..cols {
                            data.push(MataReal::new(u[(i, j)]));
                        }
                    }
                    Matrix::from_vec(m, cols, data)?
                }
                Some((u, _, _)) if rank > 0 && u.nrows() == m => {
                    let bs = b.as_slice();
                    // A column of `B` holding a missing value projects to a missing column.
                    let mut col_missing = crate::value::alloc_elements(1, k)?;
                    for j in 0..k {
                        col_missing.push((0..m).any(|i| bs[i * k + j].is_missing()));
                    }
                    let mut data = crate::value::alloc_elements(rank, k)?;
                    for r in 0..rank {
                        for j in 0..k {
                            if col_missing[j] {
                                data.push(MataReal::missing(MissingTag::Dot));
                            } else {
                                data.push(MataReal::new((0..m).fold(0.0, |acc, i| {
                                    acc + u[(i, r)] * bs[i * k + j].value().unwrap_or(0.0)
                                })));
                            }
                        }
                    }
                    Matrix::from_vec(rank, k, data)?
                }
                _ => Matrix::empty(0, k)?,
            };
            c.set(1, rv(x))?;
            c.set(0, rv(projection))?;
            Ok(rank_value(r))
        },
        "_pinv" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            // _pinv(A [, tol]): A becomes its Moore-Penrose inverse; returns the rank.
            c.arity(1, 2)?;
            let tol = c.opt_f64(1)?;
            let (p, r) = linalg::pinv(&*c.real(0)?, tol)?;
            c.set(0, rv(p))?;
            Ok(rank_value(r))
        },
        "det" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rv(Matrix::scalar(linalg::det(&*c.real(0)?)?)))
        },
        "rank" [M::PURE_READONLY] => |c| {
            c.arity(1, 2)?;
            let tol = c.opt_f64(1)?;
            Ok(rank_value(linalg::rank(&*c.real(0)?, tol)?))
        },
        "cond" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let s = linalg::singular_values(&*c.real(0)?)?;
            Ok(rs(match s {
                Some(s) if !s.is_empty() => {
                    let lo = s[s.len() - 1];
                    if lo == 0.0 { f64::NAN } else { s[0] / lo }
                }
                _ => f64::NAN,
            }))
        },
        "symeigensystem" [M::mutate_slot((1 << 1) | (1 << 2), E::PURE)] => |c| b_symeigensystem(c, false),
        "_symeigensystem" [M::mutate_slot((1 << 0) | (1 << 1) | (1 << 2), E::PURE)] => |c| b_symeigensystem(c, true),
        "eigensystemselecti" [M::mutate_slot((1 << 2) | (1 << 3), E::PURE)] => |c| {
            // eigensystemselecti(A, i, X, L): eigenvalues i[1]..i[2] in descending modulus
            // (complex 1 x k) and their eigenvectors (complex n x k). Black-box Stata 19.5:
            // `i[1] > i[2]` is r(3300).
            c.arity(4, 4)?;
            let a = c.real(0)?.into_owned();
            let range = c.real(1)?;
            let n = a.rows();
            let bounds: Vec<Option<f64>> = range.as_slice().iter().map(|x| x.value()).collect();
            let (lo, hi) = match bounds.as_slice() {
                [Some(lo), Some(hi)] => (*lo, *hi),
                _ => return Err(range_error("eigensystemselecti()")),
            };
            if lo < 1.0 || hi < lo || hi > n as f64 {
                return Err(range_error("eigensystemselecti()"));
            }
            let (lo, hi) = (lo as usize - 1, hi as usize);
            let k = hi - lo;
            let (vecs, vals) = match linalg::general_eigen(&a, "eigensystemselecti()")? {
                Some(pairs) => {
                    let chosen = &pairs[lo..hi];
                    let vals: Vec<MataComplex> = chosen
                        .iter()
                        .map(|(z, _)| MataComplex::new(z.re, z.im))
                        .collect();
                    let mut vecs = crate::value::alloc_elements(n, k)?;
                    for i in 0..n {
                        for (_, v) in chosen {
                            vecs.push(MataComplex::new(v[i].re, v[i].im));
                        }
                    }
                    (Matrix::from_vec(n, k, vecs)?, Matrix::row_vector(vals))
                }
                None => (
                    Matrix::filled(n, k, MataComplex::MISSING)?,
                    Matrix::filled(1, k, MataComplex::MISSING)?,
                ),
            };
            c.set(2, MataValue::ComplexMatrix(vecs))?;
            c.set(3, MataValue::ComplexMatrix(vals))?;
            Ok(MataValue::Void)
        },
        "symeigenvalues" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            symmetric_eigenvalues(&*c.real(0)?)
        },
        "_symeigenvalues" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(1, 1)?;
            let values = symmetric_eigenvalues(&destroyed_matrix(c, 0)?)?;
            c.set(0, rv(Matrix::empty(0, 0)?))?;
            Ok(values)
        },
        "svd" [M::mutate_slot((1 << 1) | (1 << 2) | (1 << 3), E::PURE)] => |c| {
            // svd(A, U, s, Vt): thin SVD; rows(A) < cols(A) is r(3200).
            c.arity(4, 4)?;
            let a = c.real(0)?.into_owned();
            let (u, sv, vt) = thin_svd_outputs(&a, "svd()")?;
            c.set(1, rv(u))?;
            c.set(2, rv(sv))?;
            c.set(3, rv(vt))?;
            Ok(MataValue::Void)
        },
        "_svd" [M::mutate_slot((1 << 0) | (1 << 1) | (1 << 2), E::PURE)] => |c| {
            // _svd(A, s, Vt): A becomes U.
            c.arity(3, 3)?;
            let a = c.real(0)?.into_owned();
            let (u, sv, vt) = thin_svd_outputs(&a, "_svd()")?;
            c.set(0, rv(u))?;
            c.set(1, rv(sv))?;
            c.set(2, rv(vt))?;
            Ok(MataValue::Void)
        },
        "fullsvd" [M::mutate_slot((1 << 1) | (1 << 2) | (1 << 3), E::PURE)] => |c| {
            c.arity(4, 4)?;
            let a = c.real(0)?.into_owned();
            let (u, sv, vt) = full_svd_outputs(&a)?;
            c.set(1, rv(u))?;
            c.set(2, rv(sv))?;
            c.set(3, rv(vt))?;
            Ok(MataValue::Void)
        },
        "_fullsvd" [M::mutate_slot((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3), E::PURE)] => |c| {
            // _fullsvd(A, U, s, Vt): A is cleared to 0 x 0.
            c.arity(4, 4)?;
            let a = c.real(0)?.into_owned();
            let (u, sv, vt) = full_svd_outputs(&a)?;
            c.set(0, rv(Matrix::empty(0, 0)?))?;
            c.set(1, rv(u))?;
            c.set(2, rv(sv))?;
            c.set(3, rv(vt))?;
            Ok(MataValue::Void)
        },
        "svdsv" | "_svdsv" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let a = c.real(0)?;
            Ok(rv(match linalg::singular_values(&a)? {
                Some(s) => Matrix::col_vector(s.into_iter().map(MataReal::new).collect()),
                None => linalg::missing_matrix(a.rows().min(a.cols()), 1)?,
            }))
        },
        "lud" [M::mutate_slot((1 << 1) | (1 << 2) | (1 << 3), E::PURE)] => |c| {
            c.arity(4, 4)?;
            let a = c.real(0)?.into_owned();
            let (l, u, p) = linalg::lud(&a)?;
            c.set(1, rv(l))?;
            c.set(2, rv(u))?;
            c.set(3, rv(p))?;
            Ok(MataValue::Void)
        },
        "qrd" [M::mutate_slot((1 << 1) | (1 << 2), E::PURE)] => |c| {
            c.arity(3, 3)?;
            let a = c.value(0)?.into_owned();
            let (q, r) = linalg::qrd_any(qr_numeric_ref(&a, &c.what())?)?;
            c.set(1, qr_into_value(q))?;
            c.set(2, qr_into_value(r))?;
            Ok(MataValue::Void)
        },
        "qrdp" [M::mutate_slot((1 << 1) | (1 << 2) | (1 << 3), E::PURE)] => |c| {
            c.arity(4, 4)?;
            let a = c.value(0)?.into_owned();
            let a_ref = qr_numeric_ref(&a, &c.what())?;
            let p_in = qr_read_pin_arg(c, 3)?;
            let pin = parse_qr_pin(&p_in, a.shape().1, &c.what())?;
            let (q, r, p) = linalg::qrdp(a_ref, &pin)?;
            c.set(1, qr_into_value(q))?;
            c.set(2, qr_into_value(r))?;
            c.set(3, rv(p))?;
            Ok(MataValue::Void)
        },
        "hqrd" [M::mutate_slot((1 << 1) | (1 << 2) | (1 << 3), E::PURE)] => |c| {
            c.arity(4, 4)?;
            let a = c.value(0)?.into_owned();
            let (h, tau, r) = linalg::hqrd(qr_numeric_ref(&a, &c.what())?)?;
            c.set(1, qr_into_value(h))?;
            c.set(2, qr_into_value(tau))?;
            c.set(3, qr_into_value(r))?;
            Ok(MataValue::Void)
        },
        "_hqrd" [M::mutate_slot((1 << 0) | (1 << 1) | (1 << 2), E::PURE)] => |c| {
            c.arity(3, 3)?;
            let a = c.value(0)?.into_owned();
            let a_ref = qr_numeric_ref(&a, &c.what())?;
            qr_reject_view(c, 0)?;
            let (h, tau, r) = linalg::hqrd(a_ref)?;
            c.set(0, qr_into_value(h))?;
            c.set(1, qr_into_value(tau))?;
            c.set(2, qr_into_value(r))?;
            Ok(MataValue::Void)
        },
        "hqrdp" [M::mutate_slot((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4), E::PURE)] => |c| {
            c.arity(5, 5)?;
            let a = c.value(0)?.into_owned();
            let a_ref = qr_numeric_ref(&a, &c.what())?;
            let p_in = qr_read_pin_arg(c, 4)?;
            let pin = parse_qr_pin(&p_in, a.shape().1, &c.what())?;
            let (h, tau, r, p) = linalg::hqrdp(a_ref, &pin, &c.what())?;
            c.set(1, qr_into_value(h))?;
            c.set(2, qr_into_value(tau))?;
            c.set(3, qr_into_value(r))?;
            c.set(4, rv(p))?;
            Ok(MataValue::Void)
        },
        "_hqrdp" [M::mutate_slot((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3), E::PURE)] => |c| {
            c.arity(4, 4)?;
            let a = c.value(0)?.into_owned();
            let a_ref = qr_numeric_ref(&a, &c.what())?;
            let p_in = qr_read_pin_arg(c, 3)?;
            qr_reject_view(c, 0)?;
            let pin = parse_qr_pin(&p_in, a.shape().1, &c.what())?;
            let (h, tau, r, p) = linalg::hqrdp(a_ref, &pin, &c.what())?;
            c.set(0, qr_into_value(h))?;
            c.set(1, qr_into_value(tau))?;
            c.set(2, qr_into_value(r))?;
            c.set(3, rv(p))?;
            Ok(MataValue::Void)
        },
        "hqrdq" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let h = c.value(0)?;
            let tau = c.value(1)?;
            let (h_ref, tau_ref) = qr_validate_h_tau(&h, &tau, &c.what())?;
            qr_reject_view(c, 0)?;
            qr_reject_view(c, 1)?;
            Ok(qr_into_value(linalg::hqrdq(h_ref, tau_ref, false)?))
        },
        "hqrdq1" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let h = c.value(0)?;
            let tau = c.value(1)?;
            let (h_ref, tau_ref) = qr_validate_h_tau(&h, &tau, &c.what())?;
            qr_reject_view(c, 1)?;
            Ok(qr_into_value(linalg::hqrdq(h_ref, tau_ref, true)?))
        },
        "_hqrdq1" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(2, 2)?;
            qr_reject_view(c, 0)?;
            let h = c.value(0)?.into_owned();
            let tau = c.value(1)?.into_owned();
            let (h_ref, tau_ref) = qr_validate_h_tau(&h, &tau, &c.what())?;
            qr_reject_view(c, 1)?;
            let q1 = linalg::hqrdq(h_ref, tau_ref, true)?;
            c.set(0, qr_into_value(q1))?;
            Ok(MataValue::Void)
        },
        "hqrdr" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let h = c.value(0)?;
            Ok(qr_into_value(linalg::hqrdr(
                qr_numeric_ref(&h, &c.what())?,
                false,
            )?))
        },
        "hqrdr1" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let h = c.value(0)?;
            Ok(qr_into_value(linalg::hqrdr(
                qr_numeric_ref(&h, &c.what())?,
                true,
            )?))
        },
        "hqrdmultq" [M::PURE_READONLY] => |c| {
            c.arity(4, 5)?;
            let h = c.value(0)?;
            let tau = c.value(1)?;
            let x = c.value(2)?;
            let (h_ref, tau_ref) = qr_validate_h_tau(&h, &tau, &c.what())?;
            let x_ref = qr_numeric_ref(&x, &c.what())?;
            let transpose = c.real_scalar(3)?.value() != Some(0.0);
            qr_reject_view(c, 3)?;
            if c.has(4) {
                qr_check_opt_binary_flag(c, 4)?;
            }
            Ok(qr_into_value(linalg::hqrdmultq(
                h_ref, tau_ref, x_ref, transpose,
            )?))
        },
        "hqrdmultq1t" [M::PURE_READONLY] => |c| {
            c.arity(3, 4)?;
            let h = c.value(0)?;
            let tau = c.value(1)?;
            let x = c.value(2)?;
            let (h_ref, tau_ref) = qr_validate_h_tau(&h, &tau, &c.what())?;
            let x_ref = qr_numeric_ref(&x, &c.what())?;
            let (m, n) = h.shape();
            let (xr, xc) = x.shape();
            if !matches!(
                (h_ref, x_ref),
                (linalg::QrMatrixRef::Real(_), linalg::QrMatrixRef::Real(_))
                    | (
                        linalg::QrMatrixRef::Complex(_),
                        linalg::QrMatrixRef::Complex(_)
                    )
            ) {
                return Err(MataError::type_mismatch(format!(
                    "{}: H, tau, and X must have the same eltype",
                    c.what()
                )));
            }
            if xr != m {
                return Err(MataError::Conformability(format!(
                    "{}: rows(X) ({xr}) != rows(H) ({m})",
                    c.what()
                )));
            }
            if c.has(3) {
                qr_check_opt_binary_flag(c, 3)?;
            }
            if m == 0 || n == 0 || m < n || xc == 0 {
                return Err(MataError::IndexOutOfBounds(format!(
                    "{}: subscript invalid",
                    c.what()
                )));
            }
            let full = linalg::hqrdmultq(h_ref, tau_ref, x_ref, true)?;
            qr_take_top_rows(full, n)
        },

        // ----- Stata interface -----
        "st_nobs" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(0, 0)?;
            Ok(rcount(c.host_mut().st_nobs()))
        },
        "st_nvar" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(0, 0)?;
            Ok(rcount(c.host_mut().st_nvar()))
        },
        "st_data" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(2, 3)?;
            if c.n() == 2
                && let Some((i, j)) = one_cell(c, false)
                && let Ok(x) = c.host_mut()._st_data(i, j)
            {
                return Ok(rv(Matrix::scalar(x)));
            }
            let (obs, vars, sel) = data_specs(c, 0)?;
            Ok(rv(c.host_mut().st_data(&obs, &vars, sel.as_ref())?))
        },
        "st_sdata" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(2, 3)?;
            if c.n() == 2
                && let Some((i, j)) = one_cell(c, true)
                && let Ok(x) = c.host_mut()._st_sdata(i, j)
            {
                return Ok(MataValue::StringMatrix(Matrix::scalar(x)));
            }
            let (obs, vars, sel) = data_specs(c, 0)?;
            Ok(MataValue::StringMatrix(c.host_mut().st_sdata(
                &obs,
                &vars,
                sel.as_ref(),
            )?))
        },
        "st_store" [M::readonly(E::WRITES_HOST)] => |c| {
            c.arity(3, 4)?;
            if c.n() == 3
                && let MataValue::RealMatrix(x) = c.raw(2)?
                && let Some(x) = x.as_scalar_copy()
                && let Some((i, j)) = one_cell(c, false)
                && c.host_mut()._st_store(i, j, x).is_ok()
            {
                return Ok(MataValue::Void);
            }
            let (obs, vars, sel) = store_specs(c)?;
            let x = c.real(c.n() - 1)?.into_owned();
            c.host_mut().st_store(&obs, &vars, sel.as_ref(), &x)?;
            Ok(MataValue::Void)
        },
        "st_sstore" [M::readonly(E::WRITES_HOST)] => |c| {
            c.arity(3, 4)?;
            let (obs, vars, sel) = store_specs(c)?;
            let x = c.string(c.n() - 1)?.into_owned();
            c.host_mut().st_sstore(&obs, &vars, sel.as_ref(), &x)?;
            Ok(MataValue::Void)
        },
        "_st_data" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(2, 2)?;
            let slice = match c.args {
                CallArgs::Slice(args) => args,
                CallArgs::Pending(idx) => c.vm.pending_args_slice(idx),
            };
            if let (MataValue::RealMatrix(ri), MataValue::RealMatrix(rj)) =
                (c.vm.arg_raw(&slice[0])?, c.vm.arg_raw(&slice[1])?)
                && let (Some(i), Some(j)) = (ri.as_scalar_copy(), rj.as_scalar_copy())
            {
                return Ok(rv(Matrix::scalar(c.host_mut()._st_data(i, j)?)));
            }
            Err(underscore_st_arg_error(c, &[true, true]))
        },
        "_st_sdata" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(2, 2)?;
            let slice = match c.args {
                CallArgs::Slice(args) => args,
                CallArgs::Pending(idx) => c.vm.pending_args_slice(idx),
            };
            if let (MataValue::RealMatrix(ri), MataValue::RealMatrix(rj)) =
                (c.vm.arg_raw(&slice[0])?, c.vm.arg_raw(&slice[1])?)
                && let (Some(i), Some(j)) = (ri.as_scalar_copy(), rj.as_scalar_copy())
            {
                return Ok(MataValue::StringMatrix(Matrix::scalar(
                    c.host_mut()._st_sdata(i, j)?,
                )));
            }
            Err(underscore_st_arg_error(c, &[true, true]))
        },
        "_st_store" [M::readonly(E::WRITES_HOST)] => |c| {
            c.arity(3, 3)?;
            let slice = match c.args {
                CallArgs::Slice(args) => args,
                CallArgs::Pending(idx) => c.vm.pending_args_slice(idx),
            };
            if let (
                MataValue::RealMatrix(ri),
                MataValue::RealMatrix(rj),
                MataValue::RealMatrix(rx),
            ) = (
                c.vm.arg_raw(&slice[0])?,
                c.vm.arg_raw(&slice[1])?,
                c.vm.arg_raw(&slice[2])?,
            ) && let (Some(i), Some(j), Some(x)) =
                (ri.as_scalar_copy(), rj.as_scalar_copy(), rx.as_scalar_copy())
            {
                c.host_mut()._st_store(i, j, x)?;
                return Ok(MataValue::Void);
            }
            Err(underscore_st_arg_error(c, &[true, true, true]))
        },
        "_st_sstore" [M::readonly(E::WRITES_HOST)] => |c| {
            c.arity(3, 3)?;
            let slice = match c.args {
                CallArgs::Slice(args) => args,
                CallArgs::Pending(idx) => c.vm.pending_args_slice(idx),
            };
            if let (
                MataValue::RealMatrix(ri),
                MataValue::RealMatrix(rj),
                MataValue::StringMatrix(rs),
            ) = (
                c.vm.arg_raw(&slice[0])?,
                c.vm.arg_raw(&slice[1])?,
                c.vm.arg_raw(&slice[2])?,
            ) && let (Some(i), Some(j)) = (ri.as_scalar_copy(), rj.as_scalar_copy())
                && rs.is_scalar()
            {
                let val = rs.as_slice()[0].clone();
                c.host_mut()._st_sstore(i, j, &val)?;
                return Ok(MataValue::Void);
            }
            Err(underscore_st_arg_error(c, &[true, true, false]))
        },
        "st_view" [M::explicit(A::Fixed(B::ViewTarget), E::READS_HOST)] => |c| {
            c.arity(3, 4)?;
            let (obs, vars, sel) = data_specs(c, 1)?;
            let view = c.host_mut().st_view(&obs, &vars, sel.as_ref())?;
            c.set(0, MataValue::View(view))?;
            Ok(MataValue::Void)
        },
        "st_sview" [M::explicit(A::Fixed(B::ViewTarget), E::READS_HOST)] => |c| {
            c.arity(3, 4)?;
            let (obs, vars, sel) = data_specs(c, 1)?;
            let view = c.host_mut().st_sview(&obs, &vars, sel.as_ref())?;
            c.set(0, MataValue::View(view))?;
            Ok(MataValue::Void)
        },
        "st_subview" [M::explicit(A::Fixed(B::ViewTarget), E::READS_HOST)] => |c| {
            c.arity(4, 4)?;
            let shape = c.raw(1)?.shape();
            let (rows, contiguous) = subview_selector(&*c.value(2)?, shape.0, true)?;
            let (cols, _) = subview_selector(&*c.value(3)?, shape.1, false)?;
            let sub = match c.raw(1)? {
                MataValue::View(view) => MataValue::View(view.subview_with(
                    rows.as_deref(),
                    contiguous,
                    cols.as_deref(),
                )?),
                _ => crate::vm::select_value(&*c.value(1)?, rows.as_deref(), cols.as_deref())?,
            };
            c.set(0, sub)?;
            Ok(MataValue::Void)
        },
        // `st_select(S, X, v)`: `S = select(X, v)`, except that a view `X` makes `S` a view.
        "st_select" [M::explicit(A::Fixed(B::ViewTarget), E::READS_HOST)] => |c| {
            c.builtin_arity(3, 3)?;
            if c.same_exact_lvalue(0, 1)? {
                return Err(MataError::runtime(
                    3002,
                    "st_select(): identical arguments not allowed",
                ));
            }
            let v = c.real(2)?;
            let out = if let MataValue::View(view) = c.raw(1)? {
                let (by_row, by_col) = select_direction((view.rows(), view.cols()), v.shape())?;
                let keep = kept_indices(&v);
                // Keeping every row keeps the view's own `(first, last)` range.
                let rows = (by_row && keep.len() < v.len()).then_some(&keep[..]);
                let cols = (by_col && !by_row).then_some(&keep[..]);
                MataValue::View(view.subview_with(rows, false, cols)?)
            } else {
                select_by_vector(&*c.value(1)?, &v)?
            };
            c.set(0, out)?;
            Ok(MataValue::Void)
        },
        "st_viewvars" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 1)?;
            let view = view_arg(c.raw(0)?)?;
            Ok(rv(Matrix::row_vector(
                (0..view.cols())
                    .map(|col| {
                        view.col_var_number(col)
                            .map_or(MataReal::MISSING, |n| MataReal::new(n as f64))
                    })
                    .collect(),
            )))
        },
        "st_viewobs" [M::readonly(E::READS_HOST)] => |c| {
            // A contiguous view reports its `(first, last)` range; others list observations.
            c.arity(1, 1)?;
            let view = view_arg(c.raw(0)?)?;
            if let Some((first, last)) = view.row_map().as_range() {
                return Ok(rv(Matrix::row_vector(vec![
                    MataReal::new(first as f64),
                    MataReal::new(last as f64),
                ])));
            }
            Ok(rv(Matrix::col_vector(
                (0..view.rows())
                    .map(|r| {
                        view.obs_index(r)
                            .map_or(MataReal::MISSING, |o| MataReal::new((o + 1) as f64))
                    })
                    .collect(),
            )))
        },
        "st_addvar" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(2, 3)?;
            let types: Vec<AddVarType> = match &*c.value(0)? {
                MataValue::StringMatrix(m) => m
                    .as_slice()
                    .iter()
                    .map(|s| AddVarType::Named(s.to_str_lossy().into_owned()))
                    .collect(),
                MataValue::RealMatrix(m) => m
                    .as_slice()
                    .iter()
                    .map(|v| AddVarType::StrWidth(v.value().unwrap_or(1.0).max(1.0) as usize))
                    .collect(),
                _ => return Err(string_required("st_addvar()")),
            };
            let names: Vec<String> = c
                .string(1)?
                .as_slice()
                .iter()
                .map(|s| s.to_str_lossy().into_owned())
                .collect();
            let nofill = c.flag(2, false)?;
            let idx = c.host_mut().st_addvar(&types, &names, nofill)?;
            Ok(rv(Matrix::row_vector(
                idx.into_iter().map(|i| MataReal::new(i as f64)).collect(),
            )))
        },
        "st_addobs" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 2)?;
            let n = c.count(0)?;
            let nofill = c.flag(1, false)?;
            c.host_mut().st_addobs(n, nofill)?;
            Ok(MataValue::Void)
        },
        "st_varindex" [M::readonly(E::READS_HOST)] => |c| varindex(c, true),
        "_st_varindex" [M::readonly(E::READS_HOST)] => |c| varindex(c, false),
        "st_varname" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 2)?;
            let m = c.real(0)?.into_owned();
            let mut out = Vec::with_capacity(m.len());
            for v in m.as_slice() {
                let k = v
                    .value()
                    .filter(|k| *k >= 1.0)
                    .ok_or_else(|| range_error("st_varname()"))?;
                out.push(MataString::from(c.host_mut().st_varname(k as usize)?));
            }
            Ok(MataValue::StringMatrix(Matrix::from_vec(
                m.rows(),
                m.cols(),
                out,
            )?))
        },
        "st_isnumvar" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 1)?;
            let v = var_ref(c, 0)?;
            Ok(bool_value(c.host_mut().st_isnumvar(&v)?))
        },
        "st_isstrvar" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 1)?;
            let v = var_ref(c, 0)?;
            Ok(bool_value(c.host_mut().st_isstrvar(&v)?))
        },
        "st_vartype" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 1)?;
            let v = var_ref(c, 0)?;
            Ok(sv(c.host_mut().st_vartype(&v)?))
        },
        "st_varformat" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 2)?;
            let v = var_ref(c, 0)?;
            if c.has(1) {
                let fmt = c.str_scalar(1)?;
                c.host_mut().st_varformat_set(&v, &fmt)?;
                return Ok(MataValue::Void);
            }
            Ok(sv(c.host_mut().st_varformat(&v)?))
        },
        "st_varlabel" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 2)?;
            let v = var_ref(c, 0)?;
            if c.has(1) {
                let lbl = c.str_bytes(1)?;
                c.host_mut().st_varlabel_set(&v, &lbl)?;
                return Ok(MataValue::Void);
            }
            Ok(MataValue::StringMatrix(Matrix::scalar(
                c.host_mut().st_varlabel(&v)?,
            )))
        },
        "st_varvaluelabel" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 2)?;
            let v = var_ref(c, 0)?;
            if c.has(1) {
                let vlbl = c.str_scalar(1)?;
                c.host_mut().st_varvaluelabel_set(&v, &vlbl)?;
                return Ok(MataValue::Void);
            }
            Ok(sv(c.host_mut().st_varvaluelabel(&v)?))
        },
        "st_vlexists" [M::readonly(E::READS_HOST)] => |c| {
            c.builtin_arity(1, 1)?;
            let name = c.str_scalar(0)?;
            validate_vlname("st_vlexists()", &name)?;
            Ok(bool_value(c.host_mut().st_vlexists(&name)?))
        },
        "st_vldir" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(0, 0)?;
            let names = c.host_mut().st_vldir()?;
            if names.is_empty() {
                return Ok(sv(""));
            }
            Ok(MataValue::StringMatrix(Matrix::row_vector(
                names.into_iter().map(MataString::from).collect(),
            )))
        },
        "st_dir" [M::readonly(E::READS_HOST)] => |c| {
            c.builtin_arity(3, 4)?;
            let (place, kind) = (c.str_scalar(0)?, c.str_scalar(1)?);
            let pattern = c.str_bytes(2)?;
            let adorned = c.flag(3, false)?;
            let names = c.host.borrow().st_dir(&place, &kind)?;
            let mut names = names.ok_or_else(|| range_error("st_dir()"))?;
            names.retain(|name| glob_match(pattern.as_bytes(), name.as_bytes()));
            let shown = |name: String| match place.strip_suffix(')') {
                Some(open) if adorned => format!("{open}{name})"),
                _ if adorned && place == "char" => format!("{kind}[{name}]"),
                _ => name,
            };
            let names = names.into_iter().map(|name| MataString::from(shown(name)));
            Ok(MataValue::StringMatrix(Matrix::col_vector(names.collect())))
        },
        "st_vlmap" [M::readonly(E::READS_HOST)] => |c| {
            c.builtin_arity(2, 2)?;
            let name = c.str_scalar(0)?;
            validate_vlname("st_vlmap()", &name)?;
            let values = c.real(1)?;
            let res = c.host.borrow().st_vlmap(&name, &values)?;
            Ok(MataValue::StringMatrix(res))
        },
        "st_vlload" [M::mutate_slot((1 << 1) | (1 << 2), E::READS_HOST)] => |c| {
            c.builtin_arity(3, 3)?;
            let name = c.str_scalar(0)?;
            validate_vlname("st_vlload()", &name)?;
            if c.same_lvalue(1, 2)? {
                return Err(MataError::runtime(
                    3002,
                    "st_vlload(): identical arguments not allowed",
                ));
            }
            let (values, text) = c.host_mut().st_vlload(&name)?;
            let n = values.len();
            c.set(1, rv(Matrix::from_vec(n, 1, values)?))?;
            c.set(2, MataValue::StringMatrix(Matrix::from_vec(n, 1, text)?))?;
            Ok(MataValue::Void)
        },
        "st_vlsearch" [M::readonly(E::READS_HOST)] => |c| {
            c.builtin_arity(2, 2)?;
            let name = c.str_scalar(0)?;
            validate_vlname("st_vlsearch()", &name)?;
            let text = c.string(1)?;
            let res = c.host.borrow().st_vlsearch(&name, &text)?;
            Ok(rv(res))
        },
        "st_vlmodify" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.builtin_arity(3, 3)?;
            let name = c.str_scalar(0)?;
            validate_vlname("st_vlmodify()", &name)?;
            let values = c.real(1)?.into_owned();
            if values.cols() != 1 {
                return Err(MataError::runtime(
                    crate::vm::RC_COLVECTOR_REQUIRED,
                    "st_vlmodify(): colvector required",
                ));
            }
            let text = c.string(2)?.into_owned();
            if text.cols() != 1 {
                return Err(MataError::runtime(
                    crate::vm::RC_COLVECTOR_REQUIRED,
                    "st_vlmodify(): colvector required",
                ));
            }
            if values.rows() != text.rows() {
                return Err(conformability("st_vlmodify(): nonconformable arguments"));
            }
            c.host_mut()
                .st_vlmodify(&name, values.as_slice(), text.as_slice())?;
            Ok(MataValue::Void)
        },
        "st_vldrop" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.builtin_arity(1, 1)?;
            let name = c.str_scalar(0)?;
            validate_vlname("st_vldrop()", &name)?;
            c.host_mut().st_vldrop(&name)?;
            Ok(MataValue::Void)
        },
        "st_matrix" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 2)?;
            let name = c.str_scalar(0)?;
            if c.has(1) {
                // A view is r(3103); a matrix with no rows removes the Stata matrix, while an
                // r x 0 matrix is stored as such (Stata 19.5).
                if matches!(c.raw(1)?, MataValue::View(_)) {
                    return Err(MataError::runtime(
                        3103,
                        "st_matrix(): view found where array required",
                    ));
                }
                let x = c.real(1)?.into_owned();
                c.host_mut()
                    .st_matrix_set(&name, if x.rows() == 0 { None } else { Some(&x) })?;
                return Ok(MataValue::Void);
            }
            Ok(rv(match c.host_mut().st_matrix(&name)? {
                Some(m) => m,
                None => Matrix::empty(0, 0)?,
            }))
        },
        "st_replacematrix" [M::readonly(E::WRITES_HOST)] => |c| {
            c.arity(2, 2)?;
            let name = c.str_scalar(0)?;
            let x = c.real(1)?.into_owned();
            c.host_mut().st_replacematrix(&name, &x)?;
            Ok(MataValue::Void)
        },
        "st_matrixrowstripe" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| stripe(c, true),
        "st_matrixcolstripe" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| stripe(c, false),
        "st_numscalar" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 2)?;
            let name = c.str_scalar(0)?;
            if c.has(1) {
                let value = {
                    let x = c.real(1)?;
                    match x.len() {
                        0 => None,
                        1 => Some(x.as_slice()[0]),
                        _ => return Err(scalar_required("st_numscalar()")),
                    }
                };
                c.host_mut().st_numscalar_set(&name, value)?;
                return Ok(MataValue::Void);
            }
            Ok(rv(match c.host_mut().st_numscalar(&name)? {
                Some(v) => Matrix::scalar(v),
                None => Matrix::empty(0, 0)?,
            }))
        },
        "st_strscalar" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 2)?;
            let name = c.str_scalar(0)?;
            if c.has(1) {
                let value = {
                    let x = c.string(1)?;
                    match x.len() {
                        0 => None,
                        1 => Some(x.as_slice()[0].clone()),
                        _ => return Err(scalar_required("st_strscalar()")),
                    }
                };
                // Byte for byte: Stata string scalars hold any bytes, `\0` included.
                c.host_mut()
                    .st_strscalar_set(&name, value.as_ref().map(MataString::as_bytes))?;
                return Ok(MataValue::Void);
            }
            Ok(match c.host_mut().st_strscalar(&name)? {
                Some(v) => sv(v),
                None => MataValue::StringMatrix(Matrix::empty(0, 0)?),
            })
        },
        "st_local" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 2)?;
            let name = c.str_scalar(0)?;
            if c.has(1) {
                let v = c.str_bytes(1)?;
                c.host_mut().st_local_set(&name, v.as_bytes())?;
                return Ok(MataValue::Void);
            }
            Ok(sv(c.host_mut().st_local(&name)?))
        },
        "st_global" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 2)?;
            let name = c.str_scalar(0)?;
            if c.has(1) {
                let v = c.str_bytes(1)?;
                c.host_mut().st_global_set(&name, v.as_bytes())?;
                return Ok(MataValue::Void);
            }
            Ok(sv(c.host_mut().st_global(&name)?))
        },
        "st_tempname" [M::readonly(E::READS_HOST.union(E::WRITES_HOST).union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(0, 1)?;
            let n = if c.has(0) { c.count(0)? } else { 1 };
            let mut names = Vec::with_capacity(n);
            for _ in 0..n {
                names.push(MataString::from(c.host_mut().st_tempname()?));
            }
            Ok(MataValue::StringMatrix(Matrix::row_vector(names)))
        },
        "st_tempfilename" [M::readonly(E::READS_HOST.union(E::WRITES_HOST).union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(0, 1)?;
            let n = if c.has(0) { c.count(0)? } else { 1 };
            let mut names = Vec::with_capacity(n);
            for _ in 0..n {
                names.push(MataString::from(
                    c.host_mut().st_tempfilename()?.to_string_lossy().into_owned(),
                ));
            }
            Ok(MataValue::StringMatrix(Matrix::row_vector(names)))
        },
        "stata" [M::readonly(E::ALL)] => |c| {
            c.arity(1, 3)?;
            let cmd = c.str_bytes(0)?;
            let opts = ExecStataOptions {
                nooutput: c.flag(1, false)?,
                nomacrolocal: c.flag(2, false)?,
            };
            let rc = c.vm.exec_stata(*c.host.get_mut(), cmd.as_bytes(), opts)?;
            if rc != 0 {
                // Mata aborts with "Stata returned error" whatever the command's own code.
                return Err(MataError::runtime(
                    RC_STATA_FAILED,
                    format!("stata(\"{cmd}\") returned error r({rc})"),
                ));
            }
            Ok(MataValue::Void)
        },
        "_stata" [M::readonly(E::ALL)] => |c| {
            c.arity(1, 3)?;
            let cmd = c.str_bytes(0)?;
            let opts = ExecStataOptions {
                nooutput: c.flag(1, false)?,
                nomacrolocal: c.flag(2, false)?,
            };
            let rc = c.vm.exec_stata(*c.host.get_mut(), cmd.as_bytes(), opts)?;
            Ok(rs(f64::from(rc)))
        },
        "c" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 1)?;
            let name = c.str_scalar(0)?;
            c.host_mut().c_value(&name)
        },
        // 1 under `set matafavor speed`, else 0 (the default `space`).
        "favorspeed" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(0, 0)?;
            let favor = c.host_mut().c_value("matafavor")?;
            let speed = favor
                .as_string_scalar()
                .is_some_and(|s| s.as_bytes() == b"speed");
            Ok(rs(if speed { 1.0 } else { 0.0 }))
        },
        "pwd" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(0, 0)?;
            let p = c.host_mut().resolve_path(".")?;
            let mut s = p.to_string_lossy().into_owned();
            if s.ends_with("/.") {
                s.truncate(s.len() - 1);
            }
            if !s.ends_with('/') {
                s.push('/');
            }
            Ok(sv(s))
        },
        "fileexists" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 1)?;
            let f = c.str_scalar(0)?;
            let host = c.host_mut();
            Ok(bool_value(
                host.resolve_path(&f).is_ok_and(|p| host.fs_is_file(&p)),
            ))
        },
        "direxists" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 1)?;
            let f = c.str_scalar(0)?;
            let host = c.host_mut();
            Ok(bool_value(
                host.resolve_path(&f).is_ok_and(|p| host.fs_is_dir(&p)),
            ))
        },
        "runiform" | "uniform" [M::readonly(E::DRAWS_RNG)] => |c| {
            c.arity(2, 4)?;
            let r = c.count(0)?;
            let k = c.count(1)?;
            let (a, b) = if c.has(2) {
                (c.real_scalar(2)?.value(), c.real_scalar(3)?.value())
            } else {
                (Some(0.0), Some(1.0))
            };
            let mut data = c.vm.scratch_pool.take_reals(r, k)?.0;
            for _ in 0..r * k {
                let u = c.host_mut().rng_uniform();
                if u.is_nan() {
                    return Err(unsupported_rng_draw());
                }
                data.push(match (a, b) {
                    (Some(a), Some(b)) if a < b => MataReal::new(a + (b - a) * u),
                    _ => MataReal::MISSING,
                });
            }
            Ok(rv(Matrix::from_vec(r, k, data)?))
        },
        "rnormal" [M::readonly(E::DRAWS_RNG)] => |c| {
            c.arity(4, 4)?;
            let r = c.count(0)?;
            let k = c.count(1)?;
            let m = c.real_scalar(2)?.value();
            let s = c.real_scalar(3)?.value();
            let mut data = c.vm.scratch_pool.take_reals(r, k)?.0;
            for _ in 0..r * k {
                let z = c.host_mut().rng_normal();
                if z.is_nan() {
                    return Err(unsupported_rng_draw());
                }
                data.push(match (m, s) {
                    (Some(m), Some(s)) if s >= 0.0 => MataReal::new(m + s * z),
                    _ => MataReal::MISSING,
                });
            }
            Ok(rv(Matrix::from_vec(r, k, data)?))
        },
        // ----- program control -----
        "args" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(0, 0)?;
            Ok(rcount(c.vm.current_nargs()))
        },
        "assert" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            let v = c.real_scalar(0)?;
            if v.value() == Some(0.0) {
                return Err(MataError::runtime(3498, "assertion is false"));
            }
            Ok(MataValue::Void)
        },
        "asserteq" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(2, 2)?;
            let a = c.value(0)?.into_owned();
            let b = c.value(1)?.into_owned();
            if a != b {
                return Err(MataError::runtime(3498, "assertion is false"));
            }
            Ok(MataValue::Void)
        },
        "exit" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(0, 1)?;
            let rc = match c.opt_scalar(0)? {
                None => 0,
                Some(v) => v.value().map_or(0, |x| x as i32),
            };
            Err(MataError::Exit(rc))
        },
        // `error(rc)` only displays the standard message for `rc` and returns `rc`.
        "error" [M::readonly(E::WRITES_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(1, 1)?;
            let rc = c.real_scalar(0)?;
            if let Some(code) = rc.value().filter(|&x| x != 0.0) {
                c.host_mut().write_error(&format!("r({code});\n"));
            }
            Ok(MataValue::RealMatrix(Matrix::scalar(rc)))
        },
        // `_error([rc,] msg)` aborts with `rc` (default 3498).
        "_error" [M::readonly(E::WRITES_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(1, 2)?;
            let first_is_string = matches!(c.value(0)?.as_ref(), MataValue::StringMatrix(_));
            let (rc, msg) = if first_is_string {
                (3498, c.str_scalar(0)?)
            } else {
                let rc = c.real_scalar(0)?.value().map_or(3498, |x| x as i32);
                let msg = if c.has(1) {
                    c.str_scalar(1)?
                } else {
                    String::new()
                };
                (rc, msg)
            };
            if !msg.is_empty() {
                c.host_mut().write_error(&format!("{msg}\n"));
            }
            Err(MataError::runtime(rc, msg))
        },
        "findexternal" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            let name = c.str_scalar(0)?;
            let (base, is_fn) = match name.strip_suffix("()") {
                Some(fn_name) => (fn_name, true),
                None => (name.as_str(), false),
            };
            let valid = !base.is_empty()
                && base.chars().count() <= 32
                && base
                    .chars()
                    .next()
                    .is_some_and(|ch| ch == '_' || (ch.is_alphabetic() && !ch.is_numeric()))
                && base
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || !ch.is_ascii());
            if !valid {
                return Err(MataError::runtime(
                    3300,
                    format!("findexternal(): invalid name `{name}`"),
                ));
            }
            if is_fn {
                return Ok(c
                    .vm
                    .find_function_external(*c.host.get_mut(), base)?
                    .unwrap_or_else(MataValue::null_pointer));
            }
            Ok(match c.vm.global_slot(base) {
                Some(id) => {
                    c.vm.pin(id);
                    MataValue::pointer(id)
                }
                None => MataValue::null_pointer(),
            })
        },
        "crexternal" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            let name = c.str_scalar(0)?;
            if c.vm.global_slot(&name).is_some() {
                return Ok(MataValue::null_pointer());
            }
            let id = c.vm.create_global(&name, MataValue::default())?;
            c.vm.pin(id);
            Ok(MataValue::pointer(id))
        },
        "rmexternal" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            let name = c.str_scalar(0)?;
            c.vm.remove_global(&name);
            Ok(MataValue::Void)
        },
        "valofexternal" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            let name = c.str_scalar(0)?;
            Ok(match c.vm.global(&name) {
                Some(v) => v.clone(),
                None => MataValue::default(),
            })
        },
        // Global variable directory matching a single `*`/`?` wildcard pattern (case-sensitive).
        // Returns a `k x 1` string column vector (`0 x 1` when no live globals match or `pat == ""`).
        // Note: Stata scans patterns up to the first NUL byte and returns globals in internal
        // hash-table order; Rustata returns sorted order.
        "direxternal" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.builtin_arity(1, 1)?;
            if matches!(c.raw(0)?, MataValue::View(_)) {
                return Err(MataError::runtime(
                    3103,
                    "direxternal(): view found where string scalar required",
                ));
            }
            let raw = c.str_bytes(0)?;
            let bytes = raw.as_bytes();
            let head = match bytes.iter().position(|&b| b == 0) {
                Some(pos) => &bytes[..pos],
                None => bytes,
            };
            if head.is_empty() {
                return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
            }
            let pat_chars: Vec<char> = String::from_utf8_lossy(head).chars().collect();
            let mut matched = Vec::new();
            for name in c.vm.live_global_names() {
                if glob_match_chars(&pat_chars, name) {
                    matched.push(MataString::from(name));
                }
            }
            Ok(MataValue::StringMatrix(Matrix::col_vector(matched)))
        },
        "callersversion" [M::readonly(E::READS_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.builtin_arity(0, 0)?;
            let ver = match c.host_mut().c_value("version") {
                Ok(MataValue::RealMatrix(m)) if m.is_scalar() => {
                    m.as_slice()[0].value().unwrap_or(19.5)
                }
                Ok(_) | Err(MataError::NotImplemented(_)) => 19.5,
                Err(e) => return Err(e),
            };
            Ok(rs(ver))
        },
        "stataversion" [M::readonly(E::READS_HOST)] => |c| {
            c.builtin_arity(0, 0)?;
            let ver = match c.host_mut().c_value("stata_version") {
                Ok(MataValue::RealMatrix(m)) if m.is_scalar() => m.as_slice()[0]
                    .value()
                    .map_or(1950.0, |v| (v * 100.0).round()),
                Ok(_) | Err(MataError::NotImplemented(_)) => 1950.0,
                Err(e) => return Err(e),
            };
            Ok(rs(ver))
        },
        "statasetversion" [M::readonly(E::ALL)] => |c| {
            c.builtin_arity(0, 1)?;
            if !c.has(0) {
                let ver = match c.host_mut().c_value("version") {
                    Ok(MataValue::RealMatrix(m)) if m.is_scalar() => {
                        m.as_slice()[0].value().unwrap_or(19.5)
                    }
                    Ok(_) | Err(MataError::NotImplemented(_)) => 19.5,
                    Err(e) => return Err(e),
                };
                return Ok(rs((ver * 100.0).round()));
            }
            let Some(raw) = c.real_scalar(0)?.value() else {
                return Err(range_error(&c.what()));
            };
            let max_ver = match c.host_mut().c_value("stata_version") {
                Ok(MataValue::RealMatrix(m)) if m.is_scalar() => m.as_slice()[0]
                    .value()
                    .map_or(1950.0, |v| (v * 100.0).round()),
                Ok(_) | Err(MataError::NotImplemented(_)) => 1950.0,
                Err(e) => return Err(e),
            };
            let rounded = raw.round();
            if !rounded.is_finite() || rounded < 100.0 || rounded > max_ver {
                return Err(range_error(&c.what()));
            }
            let code = rounded as u32;
            let cmd = format!("version {}.{:02}", code / 100, code % 100);
            match c.vm.exec_stata(
                *c.host.get_mut(),
                cmd.as_bytes(),
                ExecStataOptions {
                    nooutput: true,
                    nomacrolocal: false,
                },
            ) {
                Ok(0) | Err(MataError::NotImplemented(_)) => Ok(MataValue::Void),
                Ok(rc) => Err(MataError::runtime(
                    RC_STATA_FAILED,
                    format!("statasetversion(): version command returned error r({rc})"),
                )),
                Err(e) => Err(e),
            }
        },
        "more" [M::readonly(E::READS_HOST.union(E::WRITES_HOST).union(E::STATEFUL_RUNTIME))] => |c| {
            c.builtin_arity(0, 0)?;
            // Batch/non-interactive execution: no-op, returns void (0x0 real if assigned).
            Ok(MataValue::Void)
        },
        "setmore" [M::readonly(E::READS_HOST.union(E::WRITES_HOST).union(E::STATEFUL_RUNTIME))] => |c| {
            c.builtin_arity(0, 1)?;
            if c.has(0) {
                let on = c.real_scalar(0)?.value() != Some(0.0);
                match c.host_mut().setmore_set(on) {
                    Ok(()) => {}
                    Err(MataError::NotImplemented(_)) => {
                        c.vm.runtime.more = on;
                    }
                    Err(e) => return Err(e),
                }
                return Ok(MataValue::Void);
            }
            let on = match c.host_mut().setmore() {
                Ok(v) => v,
                Err(MataError::NotImplemented(_)) => c.vm.runtime.more,
                Err(e) => return Err(e),
            };
            Ok(bool_value(on))
        },
        "setbreakintr" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.builtin_arity(1, 1)?;
            let enable = c.real_scalar(0)?.value() != Some(0.0);
            let prev = !c.vm.runtime.break_intr_disabled;
            c.vm.runtime.break_intr_disabled = !enable;
            Ok(bool_value(prev))
        },
        "querybreakintr" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.builtin_arity(0, 0)?;
            Ok(bool_value(!c.vm.runtime.break_intr_disabled))
        },
        "breakkey" [M::readonly(E::READS_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.builtin_arity(0, 0)?;
            Ok(bool_value(c.host_mut().is_interrupted()))
        },
        "breakkeyreset" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.builtin_arity(0, 0)?;
            Ok(MataValue::Void)
        },
        "now" [M::readonly(E::READS_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.builtin_arity(0, 0)?;
            Ok(rs(now_stata_ms(c)?))
        },
        "today" [M::readonly(E::READS_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.builtin_arity(0, 0)?;
            let ms = now_stata_ms(c)?;
            Ok(rs((ms / 86_400_000.0).floor()))
        },
        "byteorder" [M::PURE_READONLY] => |c| {
            c.builtin_arity(0, 0)?;
            #[cfg(target_endian = "big")]
            const ORDER: f64 = 1.0;
            #[cfg(target_endian = "little")]
            const ORDER: f64 = 2.0;
            Ok(rs(ORDER))
        },
    );
}

// ---------------------------------------------------------------------------------------------
// Helpers: shape and type
// ---------------------------------------------------------------------------------------------

fn type_test(c: &mut Call<'_>, ty: &str) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    Ok(bool_value(eltype_name(c.raw(0)?) == ty))
}

fn shape_test(c: &mut Call<'_>, f: fn(usize, usize) -> bool) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    let (r, k) = c.raw(0)?.shape();
    Ok(bool_value(f(r, k)))
}

fn b_j(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(3, 3)?;
    let r = c.count(0)?;
    let k = c.count(1)?;
    let v = c.value(2)?.into_owned();
    eval_j_counts(c.vm, r, k, &v)
}

/// Shared implementation of `J(r, k, v)` after `(r, k)` have already been validated left-to-right.
pub(crate) fn eval_j_counts(
    vm: &mut MataVm,
    r: usize,
    k: usize,
    v: &MataValue,
) -> MataResult<MataValue> {
    let (vr, vc) = v.shape();
    fn tile<T: Clone>(m: &Matrix<T>, r: usize, k: usize) -> MataResult<Matrix<T>> {
        if m.is_scalar() {
            return Matrix::filled(r, k, m.as_slice()[0].clone());
        }
        let (vr, vc) = m.shape();
        let rows = r
            .checked_mul(vr)
            .ok_or_else(|| MataError::runtime(3900, "J(): out of memory"))?;
        let cols = k
            .checked_mul(vc)
            .ok_or_else(|| MataError::runtime(3900, "J(): out of memory"))?;
        if rows == 0 || cols == 0 {
            return Matrix::empty(rows, cols);
        }
        let src = m.as_slice();
        let mut data = crate::value::alloc_elements(rows, cols)?;
        if k == 1 {
            // Vertical tiling `J(r, 1, M)`: pure whole-matrix `memcpy`.
            for _ in 0..r {
                data.extend_from_slice(src);
            }
        } else if vr == 1 {
            // Horizontal + vertical tiling of a row vector `J(r, k, row)`: build one row then `memcpy`.
            for _ in 0..k {
                data.extend_from_slice(src);
            }
            for _ in 1..r {
                data.extend_from_within(..cols);
            }
        } else {
            // General block tiling: build one `vr × cols` horizontal strip then `memcpy` it `r` times.
            for sr in 0..vr {
                let srow = &src[sr * vc..(sr + 1) * vc];
                for _ in 0..k {
                    data.extend_from_slice(srow);
                }
            }
            let strip_len = vr * cols;
            for _ in 1..r {
                data.extend_from_within(..strip_len);
            }
        }
        Matrix::from_vec(rows, cols, data)
    }
    if (vr, vc) == (0, 0) && !v.is_empty() {
        return Err(conformability("J()"));
    }
    if let MataValue::RealMatrix(m) = v {
        if m.is_scalar() {
            let val = m.as_slice()[0];
            if r == 0 || k == 0 {
                return Ok(rv(Matrix::empty(r, k)?));
            }
            if r == 1 && k == 1 {
                return Ok(rv(Matrix::scalar(val)));
            }
            let data = vm.scratch_pool.take_filled_reals(r, k, val)?;
            return Ok(rv(RealMatrix::from_certified_vec(
                r,
                k,
                data,
                val.is_missing(),
            )?));
        }
        let (vr, vc) = m.shape();
        let rows = r
            .checked_mul(vr)
            .ok_or_else(|| MataError::runtime(3900, "J(): out of memory"))?;
        let cols = k
            .checked_mul(vc)
            .ok_or_else(|| MataError::runtime(3900, "J(): out of memory"))?;
        if rows == 0 || cols == 0 {
            return Ok(rv(Matrix::empty(rows, cols)?));
        }
        let src = m.as_slice();
        let (mut data, _) = vm.scratch_pool.take_reals(rows, cols)?;
        if k == 1 {
            for _ in 0..r {
                data.extend_from_slice(src);
            }
        } else if vr == 1 {
            for _ in 0..k {
                data.extend_from_slice(src);
            }
            for _ in 1..r {
                data.extend_from_within(..cols);
            }
        } else {
            for sr in 0..vr {
                let srow = &src[sr * vc..(sr + 1) * vc];
                for _ in 0..k {
                    data.extend_from_slice(srow);
                }
            }
            let strip_len = vr * cols;
            for _ in 1..r {
                data.extend_from_within(..strip_len);
            }
        }
        let out = if m.missing_state() == crate::value::MissingState::None {
            RealMatrix::from_certified_vec(rows, cols, data, false)?
        } else {
            Matrix::from_vec(rows, cols, data)?
        };
        return Ok(rv(out));
    }
    Ok(match v {
        MataValue::RealMatrix(_) => unreachable!(),
        MataValue::StringMatrix(m) => MataValue::StringMatrix(tile(m, r, k)?),
        MataValue::ComplexMatrix(m) => MataValue::ComplexMatrix(tile(m, r, k)?),
        MataValue::Pointer(m) => MataValue::Pointer(tile(m, r, k)?),
        MataValue::Struct(m) => {
            let out = tile(m, r, k)?;
            if vm.has_live_member_refs() && out.is_scalar() {
                let mut mv = MataValue::Struct(out);
                vm.prepare_struct_copy(&mut mv)?;
                return Ok(mv);
            }
            MataValue::Struct(out)
        }
        _ => return Err(MataError::type_mismatch("J(): unsupported element type")),
    })
}

fn reshape(c: &mut Call<'_>, dims: impl Fn(usize) -> (usize, usize)) -> MataResult<MataValue> {
    let v = c.value(0)?.into_owned();
    let (r, k) = v.shape();
    let len = r * k;
    let (nr, nc) = dims(len);
    if nr * nc != len {
        return Err(conformability(format!(
            "cannot reshape {r} x {k} to {nr} x {nc}"
        )));
    }
    Ok(crate::vm::map_matrix!(v, m => m.reshape(nr, nc)?, {
        return Err(real_required(&c.what()));
    }))
}

fn triangle(c: &mut Call<'_>, lower: bool) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let m = c.real(0)?.into_owned();
    let d = c.opt_scalar(1)?;
    // What lies beyond the square is left out: of 2 x 3, the lower triangle is 2 x 2.
    let square = m.rows().min(m.cols());
    let (r, k) = if lower {
        (m.rows(), square)
    } else {
        (square, m.cols())
    };
    let mut out = if m.shape() == (r, k) {
        m
    } else {
        let rows = m.as_slice().chunks_exact(m.cols().max(1)).take(r);
        let cells = rows.flat_map(|row| &row[..k]).copied().collect();
        Matrix::from_vec(r, k, cells)?
    };
    for i in 0..r {
        for j in 0..k {
            if (lower && j > i) || (!lower && j < i) {
                out.set(i, j, MataReal::ZERO)?;
            } else if i == j
                && let Some(d) = d
                && !d.is_missing()
            {
                out.set(i, j, d)?;
            }
        }
    }
    Ok(rv(out))
}

fn inplace_triangle(c: &mut Call<'_>, lower: bool) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let is_view = matches!(c.raw(0)?, MataValue::View(_));
    let v0 = c.value(0)?.into_owned();
    if !matches!(v0, MataValue::RealMatrix(_) | MataValue::ComplexMatrix(_)) {
        return Err(MataError::TypeMismatch {
            rc: 3251,
            message: format!("{}: numeric matrix required", c.what()),
        });
    }
    enum DiagVal {
        Keep,
        Real(MataReal),
        Complex(MataComplex),
    }
    let diag = if c.has(1) {
        let v1 = c.value(1)?;
        if v1.shape() != (1, 1) {
            return Err(scalar_required(&c.what()));
        }
        match v1.as_ref() {
            MataValue::RealMatrix(m) => {
                let x = m.as_slice()[0];
                if x.is_missing() {
                    DiagVal::Keep
                } else {
                    DiagVal::Real(x)
                }
            }
            MataValue::ComplexMatrix(m) => {
                let z = m.as_slice()[0];
                if z.is_missing() {
                    DiagVal::Keep
                } else {
                    DiagVal::Complex(z)
                }
            }
            _ => {
                return Err(MataError::TypeMismatch {
                    rc: 3251,
                    message: format!("{}: numeric scalar required", c.what()),
                });
            }
        }
    } else {
        DiagVal::Keep
    };
    let (r, k) = v0.shape();
    if r != k {
        return Err(MataError::runtime(
            3205,
            format!("{}: square matrix required", c.what()),
        ));
    }
    if r == 0 {
        return Ok(MataValue::Void);
    }
    if is_view && matches!(diag, DiagVal::Complex(_)) {
        return Err(MataError::runtime(
            3103,
            format!("{}: cannot assign complex values to real view", c.what()),
        ));
    }
    match (v0, diag) {
        (MataValue::RealMatrix(mut m), DiagVal::Keep) => {
            for i in 0..r {
                for j in 0..k {
                    if (lower && j > i) || (!lower && j < i) {
                        m.set(i, j, MataReal::ZERO)?;
                    }
                }
            }
            c.set_in_place(0, rv(m))?;
        }
        (MataValue::RealMatrix(mut m), DiagVal::Real(d)) => {
            for i in 0..r {
                for j in 0..k {
                    if (lower && j > i) || (!lower && j < i) {
                        m.set(i, j, MataReal::ZERO)?;
                    } else if i == j {
                        m.set(i, j, d)?;
                    }
                }
            }
            c.set_in_place(0, rv(m))?;
        }
        (MataValue::RealMatrix(m), DiagVal::Complex(z)) => {
            let mut data = crate::value::alloc_elements(r, k)?;
            let src = m.as_slice();
            for i in 0..r {
                for j in 0..k {
                    let cell = if (lower && j > i) || (!lower && j < i) {
                        MataComplex::from_real(MataReal::ZERO)
                    } else if i == j {
                        z
                    } else {
                        MataComplex::from_real(src[i * k + j])
                    };
                    data.push(cell);
                }
            }
            c.set(0, MataValue::ComplexMatrix(Matrix::from_vec(r, k, data)?))?;
        }
        (MataValue::ComplexMatrix(mut m), diag) => {
            let diag_c = match diag {
                DiagVal::Keep => None,
                DiagVal::Real(d) => Some(MataComplex::from_real(d)),
                DiagVal::Complex(z) => Some(z),
            };
            for i in 0..r {
                for j in 0..k {
                    if (lower && j > i) || (!lower && j < i) {
                        m.set(i, j, MataComplex::from_real(MataReal::ZERO))?;
                    } else if i == j
                        && let Some(z) = diag_c
                    {
                        m.set(i, j, z)?;
                    }
                }
            }
            c.set(0, MataValue::ComplexMatrix(m))?;
        }
        _ => unreachable!(),
    }
    Ok(MataValue::Void)
}

enum SubLowerOffset {
    AllZero,
    KeepAll,
    Floor(isize),
}

fn parse_sublowertriangle_offset(
    c: &mut Call<'_>,
    rows: usize,
    cols: usize,
) -> MataResult<SubLowerOffset> {
    let d_val = if c.has(1) {
        let v1 = c.value(1)?;
        if v1.shape() != (1, 1) {
            return Err(scalar_required(&c.what()));
        }
        match v1.as_ref() {
            MataValue::RealMatrix(m) => m.as_slice()[0],
            _ => return Err(real_required(&c.what())),
        }
    } else {
        MataReal::ZERO
    };
    let Some(dv) = d_val.value() else {
        return Ok(SubLowerOffset::AllZero);
    };
    let df = dv.floor();
    if df >= rows as f64 {
        return Ok(SubLowerOffset::AllZero);
    }
    if df <= -(cols as f64) {
        return Ok(SubLowerOffset::KeepAll);
    }
    let d_int = df as isize;
    // Black-box StataNow/SE 19.5 parity: on an r×0 matrix (r > 0, c == 0) with 0 < floor(d) < r,
    // both sublowertriangle() and _sublowertriangle() raise r(3301) (subscript invalid).
    if cols == 0 && rows > 0 && d_int > 0 {
        return Err(MataError::runtime(
            3301,
            format!("{}: subscript invalid", c.what()),
        ));
    }
    Ok(SubLowerOffset::Floor(d_int))
}

fn sublowertriangle(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let v0 = c.value(0)?.into_owned();
    if !matches!(v0, MataValue::RealMatrix(_) | MataValue::ComplexMatrix(_)) {
        return Err(MataError::TypeMismatch {
            rc: 3251,
            message: format!("{}: numeric matrix required", c.what()),
        });
    }
    let (r, k) = v0.shape();
    let offset = parse_sublowertriangle_offset(c, r, k)?;
    match (v0, offset) {
        (v, SubLowerOffset::KeepAll) => Ok(v),
        (MataValue::RealMatrix(_), SubLowerOffset::AllZero) => {
            let mut data = crate::value::alloc_elements(r, k)?;
            data.resize(r * k, MataReal::ZERO);
            Ok(rv(Matrix::from_vec(r, k, data)?))
        }
        (MataValue::ComplexMatrix(_), SubLowerOffset::AllZero) => {
            let mut data = crate::value::alloc_elements(r, k)?;
            data.resize(r * k, MataComplex::from_real(MataReal::ZERO));
            Ok(MataValue::ComplexMatrix(Matrix::from_vec(r, k, data)?))
        }
        (MataValue::RealMatrix(mut m), SubLowerOffset::Floor(d_int)) => {
            for i in 0..r {
                let start_col = (i as isize - d_int + 1).max(0) as usize;
                for j in start_col..k {
                    m.set(i, j, MataReal::ZERO)?;
                }
            }
            Ok(rv(m))
        }
        (MataValue::ComplexMatrix(mut m), SubLowerOffset::Floor(d_int)) => {
            let zero = MataComplex::from_real(MataReal::ZERO);
            for i in 0..r {
                let start_col = (i as isize - d_int + 1).max(0) as usize;
                for j in start_col..k {
                    m.set(i, j, zero)?;
                }
            }
            Ok(MataValue::ComplexMatrix(m))
        }
        _ => unreachable!(),
    }
}

fn inplace_sublowertriangle(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let view_handle = match c.raw(0)? {
        MataValue::View(v) => Some(v.clone()),
        _ => None,
    };
    let v0 = c.value(0)?.into_owned();
    if !matches!(v0, MataValue::RealMatrix(_) | MataValue::ComplexMatrix(_)) {
        return Err(MataError::TypeMismatch {
            rc: 3251,
            message: format!("{}: numeric matrix required", c.what()),
        });
    }
    let (r, k) = v0.shape();
    let offset = parse_sublowertriangle_offset(c, r, k)?;
    match (v0, offset) {
        (_, SubLowerOffset::KeepAll) => Ok(MataValue::Void),
        (MataValue::RealMatrix(_), SubLowerOffset::AllZero) => {
            // Rebinds views to a non-view zero matrix without modifying dataset cells (matches Stata).
            let mut data = crate::value::alloc_elements(r, k)?;
            data.resize(r * k, MataReal::ZERO);
            c.set(0, rv(Matrix::from_vec(r, k, data)?))?;
            Ok(MataValue::Void)
        }
        (MataValue::ComplexMatrix(_), SubLowerOffset::AllZero) => {
            let mut data = crate::value::alloc_elements(r, k)?;
            data.resize(r * k, MataComplex::from_real(MataReal::ZERO));
            c.set(0, MataValue::ComplexMatrix(Matrix::from_vec(r, k, data)?))?;
            Ok(MataValue::Void)
        }
        (MataValue::RealMatrix(mut m), SubLowerOffset::Floor(d_int)) => {
            if let Some(view) = view_handle {
                // Write only zeroed cells row-by-row so duplicate-row views never restore
                // previously zeroed entries and untouched dataset cells remain undisturbed.
                for i in 0..r {
                    let start_col = (i as isize - d_int + 1).max(0) as usize;
                    if start_col < k {
                        let cols: Vec<usize> = (start_col..k).collect();
                        let zeros = rv(Matrix::from_vec(
                            1,
                            cols.len(),
                            vec![MataReal::ZERO; cols.len()],
                        )?);
                        c.host_mut()
                            .view_write(&view, Some(&[i]), Some(&cols), &zeros)?;
                    }
                }
            } else {
                for i in 0..r {
                    let start_col = (i as isize - d_int + 1).max(0) as usize;
                    for j in start_col..k {
                        m.set(i, j, MataReal::ZERO)?;
                    }
                }
                c.set(0, rv(m))?;
            }
            Ok(MataValue::Void)
        }
        (MataValue::ComplexMatrix(mut m), SubLowerOffset::Floor(d_int)) => {
            let zero = MataComplex::from_real(MataReal::ZERO);
            for i in 0..r {
                let start_col = (i as isize - d_int + 1).max(0) as usize;
                for j in start_col..k {
                    m.set(i, j, zero)?;
                }
            }
            c.set(0, MataValue::ComplexMatrix(m))?;
            Ok(MataValue::Void)
        }
        _ => unreachable!(),
    }
}

fn qr_reject_view(c: &Call<'_>, i: usize) -> MataResult<()> {
    if matches!(c.raw(i)?, MataValue::View(_)) {
        return Err(MataError::runtime(
            3103,
            format!("{}: view found where array required", c.what()),
        ));
    }
    Ok(())
}

fn qr_numeric_ref<'a>(v: &'a MataValue, what: &str) -> MataResult<linalg::QrMatrixRef<'a>> {
    match v {
        MataValue::RealMatrix(m) => Ok(linalg::QrMatrixRef::Real(m)),
        MataValue::ComplexMatrix(m) => Ok(linalg::QrMatrixRef::Complex(m)),
        _ => Err(MataError::TypeMismatch {
            rc: 3251,
            message: format!("{what}: numeric matrix required"),
        }),
    }
}

fn qr_into_value(m: linalg::QrMatrix) -> MataValue {
    match m {
        linalg::QrMatrix::Real(r) => MataValue::RealMatrix(r),
        linalg::QrMatrix::Complex(c) => MataValue::ComplexMatrix(c),
    }
}

fn qr_read_pin_arg(c: &Call<'_>, i: usize) -> MataResult<RealMatrix> {
    let v = c.value(i)?.into_owned();
    if v.shape().0 != 1 {
        return Err(MataError::runtime(
            3202,
            format!("{}: rowvector required for p", c.what()),
        ));
    }
    let m = match v {
        MataValue::RealMatrix(m) => m,
        _ => return Err(real_required(&c.what())),
    };
    qr_reject_view(c, i)?;
    Ok(m)
}

fn qr_validate_h_tau<'a>(
    h: &'a MataValue,
    tau: &'a MataValue,
    what: &str,
) -> MataResult<(linalg::QrMatrixRef<'a>, linalg::QrMatrixRef<'a>)> {
    let h_ref = qr_numeric_ref(h, what)?;
    let (tr, tc) = tau.shape();
    if tr != 1 {
        return Err(MataError::runtime(
            3202,
            format!("{what}: rowvector required for tau"),
        ));
    }
    let tau_ref = qr_numeric_ref(tau, what)?;
    if !matches!(
        (h_ref, tau_ref),
        (linalg::QrMatrixRef::Real(_), linalg::QrMatrixRef::Real(_))
            | (
                linalg::QrMatrixRef::Complex(_),
                linalg::QrMatrixRef::Complex(_)
            )
    ) {
        return Err(MataError::type_mismatch(format!(
            "{what}: H and tau must have the same eltype"
        )));
    }
    let (m, n) = h.shape();
    if tc != m.min(n) {
        return Err(MataError::Conformability(format!(
            "{what}: cols(tau) ({tc}) != min(rows(H), cols(H)) ({})",
            m.min(n)
        )));
    }
    Ok((h_ref, tau_ref))
}

fn parse_qr_pin<'a>(p: &'a RealMatrix, n: usize, what: &str) -> MataResult<linalg::QrPinInput<'a>> {
    if p.rows() != 1 {
        return Err(MataError::runtime(
            3202,
            format!("{what}: rowvector required for p"),
        ));
    }
    if p.cols() == 1 && p.as_slice()[0].is_missing() {
        return Ok(linalg::QrPinInput::Free);
    }
    if p.cols() == 1 && n != 1 {
        return Err(range_error(what));
    }
    if p.cols() != n {
        return Err(MataError::Conformability(format!(
            "{what}: cols(p) ({}) != cols(A) ({n})",
            p.cols()
        )));
    }
    Ok(linalg::QrPinInput::Explicit(p))
}

fn qr_check_opt_binary_flag(c: &Call<'_>, i: usize) -> MataResult<()> {
    match c.real_scalar(i)?.value() {
        Some(v) if v == 0.0 || v == 1.0 => Ok(()),
        _ => Err(range_error(&c.what())),
    }
}

fn qr_take_top_rows(m: linalg::QrMatrix, rows: usize) -> MataResult<MataValue> {
    match m {
        linalg::QrMatrix::Real(mat) => {
            let cols = mat.cols();
            let mut out = crate::value::alloc_elements(rows, cols)?;
            out.extend_from_slice(&mat.as_slice()[..rows * cols]);
            Ok(MataValue::RealMatrix(Matrix::from_vec(rows, cols, out)?))
        }
        linalg::QrMatrix::Complex(mat) => {
            let cols = mat.cols();
            let mut out = crate::value::alloc_elements(rows, cols)?;
            out.extend_from_slice(&mat.as_slice()[..rows * cols]);
            Ok(MataValue::ComplexMatrix(Matrix::from_vec(rows, cols, out)?))
        }
    }
}

fn make_symmetric(m: &RealMatrix) -> MataResult<RealMatrix> {
    let n = m.rows();
    if m.cols() != n {
        return Err(MataError::runtime(
            3205,
            "makesymmetric(): square matrix required",
        ));
    }
    let mut out = m.clone();
    let (from, to) = (m.as_slice(), out.try_make_mut()?);
    crate::linalg::for_each_below_diagonal(n, |i, j| to[j * n + i] = from[i * n + j]);
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Helpers: elementwise math
// ---------------------------------------------------------------------------------------------

/// `map1` for rounding to whole numbers: `.a` stays `.a`.
fn map_whole(c: &mut Call<'_>, f: impl Fn(f64) -> f64) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    let cell = |x: &MataReal| x.value().map_or(*x, |v| MataReal::new(f(v)));
    Ok(rv(c.real(0)?.try_map(cell)?))
}

fn map1(c: &mut Call<'_>, f: impl Fn(f64) -> f64) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    let m = c.real(0)?;
    Ok(rv(m.try_map(|x| unary_real(*x, &f))?))
}

/// `one` of every cell, where `slice` gives the same bits for many values at once.
fn map_slices(
    c: &mut Call<'_>,
    slice: fn(&mut [f64]),
    one: fn(f64) -> f64,
) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    let m = c.real(0)?;
    if m.len() < 4 {
        return Ok(rv(m.try_map(|x| unary_real(*x, one))?));
    }
    let mut out = crate::value::alloc_elements(m.rows(), m.cols())?;
    let mut block = [0.0; 256];
    for cells in m.as_slice().chunks(block.len()) {
        let block = &mut block[..cells.len()];
        for (v, cell) in block.iter_mut().zip(cells) {
            // A missing cell stays missing, whatever stands in for it here.
            *v = cell.value().unwrap_or(0.5);
        }
        slice(block);
        let results = cells.iter().zip(block);
        out.extend(results.map(|(cell, v)| unary_real(*cell, |_| *v)));
    }
    Ok(rv(RealMatrix::from_vec(m.rows(), m.cols(), out)?))
}

fn map2(
    c: &mut Call<'_>,
    i: usize,
    j: usize,
    f: impl Fn(f64, f64) -> f64,
) -> MataResult<MataValue> {
    c.arity(j + 1, j + 1)?;
    let cell = |x: &MataReal, y: &MataReal| arith(*x, *y, &f);
    Ok(rv(broadcast(&*c.real(i)?, &*c.real(j)?, cell)?))
}

/// `f` of each pair of cells. A row and a column give a matrix, unlike with a colon operator.
fn broadcast<A, B, C>(
    a: &Matrix<A>,
    b: &Matrix<B>,
    mut f: impl FnMut(&A, &B) -> C,
) -> MataResult<Matrix<C>> {
    let (rows, cols) = fn_broadcast_shape(&[a.shape(), b.shape()])?;
    if colon_shape(a.shape(), b.shape()).is_ok() {
        return crate::vm::colon_map(a, b, f);
    }
    let mut out = crate::value::alloc_elements(rows, cols)?;
    for i in 0..rows {
        for j in 0..cols {
            out.push(f(bcast(a, i, j), bcast(b, i, j)));
        }
    }
    Matrix::from_vec(rows, cols, out)
}

fn map3(c: &mut Call<'_>, f: impl Fn(f64, f64, f64) -> f64) -> MataResult<MataValue> {
    map3_or(c, None, f)
}

/// [`map3`] where a missing second argument stands for `second`.
fn map3_or(
    c: &mut Call<'_>,
    second: Option<f64>,
    f: impl Fn(f64, f64, f64) -> f64,
) -> MataResult<MataValue> {
    c.arity(3, 3)?;
    let a = c.real(0)?;
    let b = c.real(1)?;
    let x = c.real(2)?;
    let shape = fn_broadcast_shape(&[a.shape(), b.shape(), x.shape()])?;
    let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
    for i in 0..shape.0 {
        for j in 0..shape.1 {
            let v = match (
                bcast(&a, i, j).value(),
                bcast(&b, i, j).value().or(second),
                bcast(&x, i, j).value(),
            ) {
                (Some(p), Some(q), Some(r)) => MataReal::new(f(p, q, r)),
                _ => MataReal::MISSING,
            };
            out.push(v);
        }
    }
    Ok(rv(Matrix::from_vec(shape.0, shape.1, out)?))
}

fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

fn invttail(df: f64, p: f64) -> f64 {
    if !(df > 0.0 && p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    if p == 0.5 {
        return 0.0 * ttail(df, 1.0);
    }
    if p > 0.5 {
        return -invttail(df, 1.0 - p);
    }
    // Stata has no larger number than this, whose square is hardly below the largest `double`.
    let most = (1000.0 * 2_f64.powi(1013)).sqrt();
    let t = dist::quantile(f64::MAX, p, false, |t| ttail(df, t));
    if t > most { f64::NAN } else { t }
}

// ---------------------------------------------------------------------------------------------
// Helpers: missing values
// ---------------------------------------------------------------------------------------------

fn count_missing(v: &MataValue) -> usize {
    match v {
        MataValue::RealMatrix(m) => m.as_slice().iter().filter(|x| x.is_missing()).count(),
        MataValue::StringMatrix(m) => m.as_slice().iter().filter(|x| x.is_empty()).count(),
        MataValue::ComplexMatrix(m) => m.as_slice().iter().filter(|x| x.is_missing()).count(),
        _ => 0,
    }
}

fn row_col_missing(c: &mut Call<'_>, by_row: bool, missing: bool) -> MataResult<MataValue> {
    fn counts<T>(m: &Matrix<T>, by_row: bool, hit: impl Fn(&T) -> bool) -> RealMatrix {
        let (r, k) = m.shape();
        let row = |i: usize| m.as_slice()[i * k..(i + 1) * k].iter();
        let real = |n: usize| MataReal::new(n as f64);
        if by_row {
            let of_row = |i| real(row(i).filter(|&x| hit(x)).count());
            return Matrix::col_vector((0..r).map(of_row).collect());
        }
        let mut of_col = vec![0usize; k];
        for i in 0..r {
            for (n, x) in of_col.iter_mut().zip(row(i)) {
                *n += usize::from(hit(x));
            }
        }
        Matrix::row_vector(of_col.into_iter().map(real).collect())
    }
    c.arity(1, 1)?;
    match &*c.value(0)? {
        MataValue::RealMatrix(m) => Ok(rv(counts(m, by_row, |x| x.is_missing() == missing))),
        MataValue::ComplexMatrix(m) => Ok(rv(counts(m, by_row, |x| x.is_missing() == missing))),
        _ => Err(nonreal(&c.what())),
    }
}

fn edit_missing(c: &mut Call<'_>) -> MataResult<MataValue> {
    let v = c.value(0)?.into_owned();
    if !matches!(v, MataValue::RealMatrix(_)) {
        return Err(nonreal(&c.what()));
    }
    Ok(match (v, &*c.value(1)?) {
        (MataValue::RealMatrix(m), MataValue::RealMatrix(r)) if r.is_scalar() => {
            let to = r.as_slice()[0];
            rv(m.try_map(|x| if x.is_missing() { to } else { *x })?)
        }
        (MataValue::StringMatrix(m), MataValue::StringMatrix(r)) if r.is_scalar() => {
            let to = r.as_slice()[0].clone();
            MataValue::StringMatrix(
                m.try_map(|x| if x.is_empty() { to.clone() } else { x.clone() })?,
            )
        }
        _ => return Err(MataError::type_mismatch("editmissing()")),
    })
}

fn edit_value(c: &mut Call<'_>) -> MataResult<MataValue> {
    let v = c.value(0)?.into_owned();
    let from = c.value(1)?.into_owned();
    let to = c.value(2)?.into_owned();
    Ok(match (v, from, to) {
        (MataValue::RealMatrix(m), MataValue::RealMatrix(f), MataValue::RealMatrix(t))
            if f.is_scalar() && t.is_scalar() =>
        {
            let (f, t) = (f.as_slice()[0], t.as_slice()[0]);
            rv(m.try_map(|x| {
                if x.stata_cmp(f) == Ordering::Equal {
                    t
                } else {
                    *x
                }
            })?)
        }
        (MataValue::StringMatrix(m), MataValue::StringMatrix(f), MataValue::StringMatrix(t))
            if f.is_scalar() && t.is_scalar() =>
        {
            let (f, t) = (f.as_slice()[0].clone(), t.as_slice()[0].clone());
            MataValue::StringMatrix(m.try_map(|x| if *x == f { t.clone() } else { x.clone() })?)
        }
        _ => return Err(MataError::type_mismatch("editvalue()")),
    })
}

fn cov_to_corr(c: &mut Call<'_>) -> MataResult<MataValue> {
    let v = c.real(0)?;
    let (n, cols) = v.shape();
    if n != cols {
        return Err(MataError::runtime(
            3205,
            format!("{}(): square matrix required ({n} x {cols})", c.name),
        ));
    }
    if n == 0 {
        return Ok(rv(Matrix::empty(0, 0)?));
    }
    let data = v.as_slice();
    let mut sds = Vec::with_capacity(n);
    for i in 0..n {
        sds.push(data[i * n + i].value().filter(|&d| d > 0.0).map(f64::sqrt));
    }
    let mut out = crate::value::alloc_elements(n, n)?;
    out.resize(n * n, MataReal::MISSING);
    for i in 0..n {
        out[i * n + i] = MataReal::ONE;
        let Some(si) = sds[i] else {
            continue;
        };
        for (j, sj) in sds.iter().enumerate().take(i) {
            let Some(sj) = *sj else {
                continue;
            };
            if let Some(vij) = data[i * n + j].value() {
                let denom = si * sj;
                if denom > 0.0 {
                    let r = MataReal::new(vij / denom);
                    out[i * n + j] = r;
                    out[j * n + i] = r;
                }
            }
        }
    }
    Ok(rv(Matrix::from_vec(n, n, out)?))
}

fn edit_tol(c: &mut Call<'_>, to_int: bool, absolute: bool) -> MataResult<MataValue> {
    c.arity(2, 2)?;
    let amt = c.real_scalar(1)?.value().map_or(0.0, f64::abs);
    let edit_scalar = |v: f64, tol: f64| -> f64 {
        if to_int {
            // Black-box Stata 19.5: halves round toward +infinity (`-0.5 -> 0`, `-1.5 -> -1`).
            let r = (v + 0.5).floor();
            let r = if r == 0.0 { 0.0 } else { r };
            if (v - r).abs() <= tol { r } else { v }
        } else if v.abs() <= tol {
            0.0
        } else {
            v
        }
    };
    match c.value(0)?.into_owned() {
        MataValue::RealMatrix(m) => {
            let tol = if absolute {
                amt
            } else {
                let mut sum = 0.0f64;
                let mut count = 0usize;
                for v in m.as_slice() {
                    if let Some(x) = v.value() {
                        sum += x.abs();
                        count += 1;
                    }
                }
                let scale = if count == 0 { 0.0 } else { sum / count as f64 };
                amt * scale * f64::EPSILON
            };
            Ok(rv(m.try_map(|x| match x.value() {
                Some(v) => MataReal::new(edit_scalar(v, tol)),
                None => *x,
            })?))
        }
        MataValue::ComplexMatrix(m) => {
            let tol = if absolute {
                amt
            } else {
                let mut sum = 0.0f64;
                let mut count = 0usize;
                for z in m.as_slice() {
                    if let (Some(re), Some(im)) = (z.re.value(), z.im.value()) {
                        sum += re.hypot(im);
                        count += 1;
                    }
                }
                let scale = if count == 0 { 0.0 } else { sum / count as f64 };
                amt * scale * f64::EPSILON
            };
            Ok(MataValue::ComplexMatrix(m.try_map(|z| {
                match (z.re.value(), z.im.value()) {
                    (Some(re), Some(im)) => {
                        MataComplex::new(edit_scalar(re, tol), edit_scalar(im, tol))
                    }
                    _ => *z,
                }
            })?))
        }
        _ => Err(MataError::TypeMismatch {
            rc: 3251,
            message: format!("{}(): nonnumeric found where numeric required", c.name),
        }),
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers: reductions
// ---------------------------------------------------------------------------------------------

pub(crate) fn sum_reals_fast(values: &[MataReal], strict: bool) -> MataReal {
    let mut acc = 0.0f64;
    if strict {
        for &v in values {
            match v.value() {
                Some(x) => acc += x,
                None => return MataReal::MISSING,
            }
        }
    } else {
        for &v in values {
            if let Some(x) = v.value() {
                acc += x;
            }
        }
    }
    MataReal::new(acc)
}

fn sum_reals(values: impl Iterator<Item = MataReal>, strict: bool) -> MataReal {
    let mut acc = QuadSum::default();
    for v in values {
        match v.value() {
            Some(x) => acc.add(x),
            None if strict => return MataReal::MISSING,
            None => {}
        }
    }
    MataReal::new(acc.value())
}

/// Write the running sums of `m`, row by row, to `out` and return whether any of them is missing.
/// A missing element adds nothing, or with `strict` makes every sum from there on missing.
///
/// `add` and `value` pass the accumulator by value: one captured by reference is stored and
/// reloaded for every element, which costs more than the addition itself.
fn running_sums<S: Copy + Default>(
    m: &RealMatrix,
    out: &mut [MataReal],
    strict: bool,
    add: impl Fn(S, f64) -> S,
    value: impl Fn(S) -> f64,
) -> bool {
    let mut acc = S::default();
    let mut any_missing = false;
    if let Some(src) = m.as_finite_f64_slice() {
        for (cell, &v) in out.iter_mut().zip(src) {
            acc = add(acc, v);
            *cell = MataReal::new(value(acc));
            any_missing |= cell.is_missing();
        }
        return any_missing;
    }
    for (i, x) in m.as_slice().iter().enumerate() {
        match x.value() {
            Some(v) => acc = add(acc, v),
            None if strict => {
                out[i..].fill(MataReal::MISSING);
                return true;
            }
            None => {}
        }
        out[i] = MataReal::new(value(acc));
        any_missing |= out[i].is_missing();
    }
    any_missing
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis {
    All,
    Row,
    Col,
}

pub(crate) fn extreme_real_slice(slice: &[MataReal], want: Ordering) -> MataReal {
    let mut best: Option<MataReal> = None;
    for &x in slice {
        if x.is_missing() {
            continue;
        }
        if best.is_none_or(|b| x.stata_cmp(b) == want) {
            best = Some(x);
        }
    }
    best.unwrap_or(MataReal::MISSING)
}

fn extreme(c: &mut Call<'_>, want: Ordering, axis: Axis) -> MataResult<MataValue> {
    // Only `minmax()` and its like take a second argument, for missing values to count.
    c.arity(1, if c.name.ends_with("minmax") { 2 } else { 1 })?;
    let count_missing = c.flag(1, false)?;
    let v = c.value(0)?.into_owned();
    let MataValue::RealMatrix(m) = v else {
        return Err(nonreal(&c.what()));
    };
    if !m.has_missing() {
        let want_less = want == Ordering::Less;
        let (out, used_simd) = match axis {
            Axis::All => {
                let (val, used) = crate::simd_kernels::extreme_all_finite_simd(
                    m.as_finite_f64_slice().expect("missing-free"),
                    want_less,
                );
                (Matrix::scalar(val), used)
            }
            Axis::Row => crate::simd_kernels::extreme_row_finite_simd(&m, want_less)?,
            Axis::Col => crate::simd_kernels::extreme_col_finite_simd(&m, want_less)?,
        };
        if used_simd {
            c.vm.record_simd_op();
        }
        return Ok(rv(out));
    }
    let (r, k) = m.shape();
    let s = m.as_slice();
    if count_missing {
        let best = |cells: &mut dyn Iterator<Item = &MataReal>| {
            let better = |a: MataReal, b: MataReal| if b.stata_cmp(a) == want { b } else { a };
            cells.copied().reduce(better).unwrap_or(MataReal::MISSING)
        };
        return Ok(rv(match axis {
            Axis::All => Matrix::scalar(best(&mut s.iter())),
            Axis::Row => Matrix::col_vector(s.chunks(k).map(|row| best(&mut row.iter())).collect()),
            Axis::Col => {
                let column = |j: usize| best(&mut s.iter().skip(j).step_by(k));
                Matrix::row_vector((0..k).map(column).collect())
            }
        }));
    }
    Ok(rv(match axis {
        Axis::All => Matrix::scalar(extreme_real_slice(s, want)),
        Axis::Row => {
            if r == 0 {
                Matrix::empty(0, 1)?
            } else if k == 0 {
                Matrix::filled(r, 1, MataReal::MISSING)?
            } else {
                let mut builder = crate::value::RealMatrixBuilder::new(r, 1)?;
                for row in s.chunks_exact(k) {
                    builder.push(extreme_real_slice(row, want));
                }
                builder.finish()?
            }
        }
        Axis::Col => {
            if k == 0 {
                Matrix::empty(1, 0)?
            } else if r == 0 {
                Matrix::filled(1, k, MataReal::MISSING)?
            } else if k == 1 {
                Matrix::scalar(extreme_real_slice(s, want))
            } else {
                const TILE: usize = 256;
                let mut builder = crate::value::RealMatrixBuilder::new(1, k)?;
                let mut best = [None::<MataReal>; TILE];
                let mut j0 = 0;
                while j0 < k {
                    let len = (k - j0).min(TILE);
                    best[..len].fill(None);
                    for row in s.chunks_exact(k) {
                        let tile = &row[j0..j0 + len];
                        for (slot, &x) in best[..len].iter_mut().zip(tile) {
                            if !x.is_missing() && slot.is_none_or(|b| x.stata_cmp(b) == want) {
                                *slot = Some(x);
                            }
                        }
                    }
                    for &o in &best[..len] {
                        builder.push(o.unwrap_or(MataReal::MISSING));
                    }
                    j0 += len;
                }
                builder.finish()?
            }
        }
    }))
}

/// Argument positions of a `cross()` / `crossdev()` call: `X`, `xc`, `x` (means), `w`, `Z`,
/// `zc`, `z`.
type CrossArgs = (
    usize,
    Option<usize>,
    Option<usize>,
    Option<usize>,
    usize,
    Option<usize>,
    Option<usize>,
);

fn b_cross(c: &mut Call<'_>, quad: bool, dev: bool) -> MataResult<MataValue> {
    // cross(X, Z) | cross(X, w, Z) | cross(X, xc, Z, zc) | cross(X, xc, w, Z, zc)
    // crossdev(X, x, Z, z) | crossdev(X, x, w, Z, z) | crossdev(X, xc, x, Z, zc, z)
    // | crossdev(X, xc, x, w, Z, zc, z)
    let n = c.n();
    let (xi, xc, xm, wi, zi, zc, zm): CrossArgs = match (dev, n) {
        (false, 2) => (0, None, None, None, 1, None, None),
        (false, 3) => (0, None, None, Some(1), 2, None, None),
        (false, 4) => (0, Some(1), None, None, 2, Some(3), None),
        (false, 5) => (0, Some(1), None, Some(2), 3, Some(4), None),
        (true, 4) => (0, None, Some(1), None, 2, None, Some(3)),
        (true, 5) => (0, None, Some(1), Some(2), 3, None, Some(4)),
        (true, 6) => (0, Some(1), Some(2), None, 3, Some(4), Some(5)),
        (true, 7) => (0, Some(1), Some(2), Some(3), 4, Some(5), Some(6)),
        _ => {
            return Err(MataError::runtime(
                RC_ARGS,
                format!("{}: wrong number of arguments", c.what()),
            ));
        }
    };
    let flag = |c: &Call<'_>, i: Option<usize>| -> MataResult<bool> {
        Ok(match i {
            Some(i) => truth(c.real_scalar(i)?),
            None => false,
        })
    };
    let (out, used_simd) = {
        let x = c.real(xi)?;
        let z = c.real(zi)?;
        let xmean = xm.map(|i| c.real(i)).transpose()?;
        let zmean = zm.map(|i| c.real(i)).transpose()?;
        let w = wi.map(|i| c.real(i)).transpose()?;
        let x_const = flag(c, xc)?;
        let z_const = flag(c, zc)?;
        linalg::cross_tracked(
            CrossSide {
                data: x.as_ref(),
                constant: x_const,
                mean: xmean.as_deref(),
            },
            w.as_deref(),
            CrossSide {
                data: z.as_ref(),
                constant: z_const,
                mean: zmean.as_deref(),
            },
            quad,
            true,
        )?
    };
    if used_simd {
        c.vm.record_simd_op();
    }
    Ok(rv(out))
}

// ---------------------------------------------------------------------------------------------
// Helpers: selection, sorting, panels
// ---------------------------------------------------------------------------------------------

/// Whether the selection vector `v` of `select()` picks rows and whether it picks columns of `x`.
/// Both hold only for a 1 x 1 `x`, where a zero leaves 0 x 0.
pub(crate) fn select_direction(x: (usize, usize), v: (usize, usize)) -> MataResult<(bool, bool)> {
    if v.0 != 1 && v.1 != 1 {
        return Err(MataError::runtime(
            crate::vm::RC_VECTOR_REQUIRED,
            "select(): v must be a vector",
        ));
    }
    let direction = (v == (x.0, 1), v == (1, x.1));
    if direction == (false, false) {
        return Err(conformability("select(): v must be r x 1 or 1 x c"));
    }
    Ok(direction)
}

/// The positions of the elements of `v` that are not zero.
fn kept_indices(v: &RealMatrix) -> Vec<usize> {
    let v = v.as_slice().iter().enumerate();
    v.filter(|(_, b)| truth(**b)).map(|(i, _)| i).collect()
}

fn select_by_vector(x: &MataValue, v: &RealMatrix) -> MataResult<MataValue> {
    let (by_row, by_col) = select_direction(x.shape(), v.shape())?;
    let keep = &kept_indices(v)[..];
    crate::vm::select_value(x, by_row.then_some(keep), by_col.then_some(keep))
}

fn b_select(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(2, 2)?;
    select_by_vector(&*c.value(0)?, &*c.real(1)?)
}

/// Sort keys: 0-based column and descending flag from a validated real rowvector.
fn sort_keys_from_real(
    c: &Call<'_>,
    m: &RealMatrix,
    cols: usize,
) -> MataResult<Vec<(usize, bool)>> {
    if m.cols() > cols {
        return Err(conformability(format!(
            "{}: conformability error",
            c.what()
        )));
    }
    let mut out = Vec::with_capacity(m.len());
    for cell in m.as_slice() {
        let raw = cell.value().ok_or_else(|| range_error(&c.what()))?;
        if raw == 0.0 || raw.abs() > cols as f64 {
            return Err(range_error(&c.what()));
        }
        let k = raw.trunc();
        let col = k.abs() as usize;
        if col == 0 {
            continue;
        }
        out.push((col - 1, k < 0.0));
    }
    Ok(out)
}

/// The order of the rows (0-based) in `sort()` and `order()`: Stata puts equal rows in a random order.
fn random_sort_perm(
    c: &mut Call<'_>,
    v: &MataValue,
    keys: &[(usize, bool)],
) -> MataResult<Vec<usize>> {
    let sorted = SortedRows::new(v, keys)?;
    if keys.is_empty() || sorted.len() == 0 {
        return sorted.rows();
    }
    let has_ties = sorted.has_ties();
    let numbers = c.host_mut().sort_numbers(sorted.len(), has_ties)?;
    if has_ties {
        crate::sort_order::place_ties(&sorted, numbers)
    } else {
        sorted.rows()
    }
}

/// Whether Stata finds the rows `uniq` among `rows` of them without a sort, so that the random numbers of
/// `sort` stay where they are. `uniq` has its values from the least to the largest, and then those
/// that are missing.
///
/// Black-box Stata 19.5: more than 10,000 rows, a single column whose numbers are whole, and at least
/// one of them, with the largest less than two numbers per row above the smallest. Missing values
/// do not matter. A matrix without columns is not sorted either.
fn unique_without_sort(uniq: &MataValue, rows: usize) -> bool {
    const FEW_ROWS: usize = 10_000;
    let cols = uniq.shape().1;
    let MataValue::RealMatrix(m) = uniq else {
        return cols == 0;
    };
    if cols != 1 || rows <= FEW_ROWS {
        return cols == 0;
    }
    let numbers = || m.as_slice().iter().map_while(|cell| cell.value());
    let (Some(least), Some(most)) = (numbers().next(), numbers().last()) else {
        return false;
    };
    most - least < 2.0 * rows as f64 && numbers().all(|x| x.fract() == 0.0)
}

fn b_uniqrows(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let v = c.value(0)?.into_owned();
    let with_count = c.flag(1, false)?;
    let k = v.shape().1;
    let keys: Vec<(usize, bool)> = (0..k).map(|j| (j, false)).collect();
    let sorted = SortedRows::new(&v, &keys)?;
    let (firsts, counts) = sorted.firsts()?;
    let uniq = crate::vm::select_value(&v, Some(&firsts), None)?;
    let sorts = sorted.len() > 1 && !unique_without_sort(&uniq, sorted.len());
    // Black-box Stata 19.5: a matrix without columns gets no counts, and texts cannot have them,
    // which is said before the sort.
    let result = if with_count && k > 0 {
        let counts = counts.into_iter().map(|n| MataReal::new(n as f64));
        let counts = rv(Matrix::col_vector(counts.collect()));
        crate::vm::join_values(&uniq, &counts, true)?
    } else {
        uniq
    };
    if sorts {
        c.host_mut().sort_numbers(sorted.len(), false)?;
    }
    Ok(result)
}

/// `panelsetup(V, col [, minobs [, maxobs]])`: one `(first, last)` row per run of equal
/// values in column `col`. A panel needs at least `minobs` rows (default 1; `.` selects none).
/// Longer panels are truncated to their first `maxobs` rows; `maxobs = 0` truncates every
/// panel to the smallest eligible size (balanced), and `.` (the default) means no limit.
fn b_panelsetup(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(2, 4)?;
    let v = c.value(0)?.into_owned();
    let (r, k) = v.shape();
    let col_raw = c.opt_scalar(1)?.and_then(MataReal::value);
    let min = match c.opt_scalar(2)? {
        None => Some(1.0),
        Some(x) => x.value(),
    };
    let max = c.opt_scalar(3)?.and_then(MataReal::value);
    if max.is_some_and(|m| m < 0.0) {
        return Err(range_error("panelsetup()"));
    }
    // Stata 19.5: with no rows there are no panels, after scalar and `maxobs` validation.
    if r == 0 {
        return Ok(rv(Matrix::empty(0, 2)?));
    }
    // `.` selects the first column (none at all for a `r x 0` matrix, whose rows then form a
    // single panel); anything else must be an integer column index in range (`_rc = 3301`).
    let col = match col_raw {
        None => (k > 0).then_some(1),
        Some(x) if x.fract() == 0.0 && x >= 1.0 && x <= k as f64 => Some(x as usize),
        Some(x) => {
            return Err(MataError::IndexOutOfBounds(format!(
                "panelsetup(): column {x} of a matrix with {k} columns"
            )));
        }
    };
    let same = |a: usize, b: usize| match (col, &v) {
        (None, _) => true,
        (Some(col), MataValue::RealMatrix(m)) => {
            m.as_slice()[a * k + col - 1].stata_cmp(m.as_slice()[b * k + col - 1])
                == Ordering::Equal
        }
        (Some(col), MataValue::StringMatrix(m)) => {
            m.as_slice()[a * k + col - 1] == m.as_slice()[b * k + col - 1]
        }
        _ => false,
    };
    let mut panels: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    while start < r {
        let mut end = start;
        while end + 1 < r && same(start, end + 1) {
            end += 1;
        }
        let size = end - start + 1;
        if min.is_some_and(|min| size as f64 >= min) {
            panels.push((start, size));
        }
        start = end + 1;
    }
    // `maxobs = 0` balances to the smallest eligible panel; a positive `maxobs` (fractional
    // included, as in Stata 19.5) ends a longer panel at `(first + maxobs) - 1` in double
    // arithmetic, so `panelsetup(X, 1, 1, 0.5)` reports `(1, 0.5)`.
    let limit = match max {
        Some(0.0) => panels.iter().map(|&(_, size)| size as f64).reduce(f64::min),
        m => m,
    };
    let mut out = Vec::with_capacity(panels.len() * 2);
    for (first, size) in panels {
        let start = (first + 1) as f64;
        let end = match limit {
            Some(l) if size as f64 > l => start + l - 1.0,
            _ => (first + size) as f64,
        };
        out.push(MataReal::new(start));
        out.push(MataReal::new(end));
    }
    let rows = out.len() / 2;
    Ok(rv(Matrix::from_vec(rows, 2, out)?))
}

fn panel_rows(c: &Call<'_>, i: usize, info: usize) -> MataResult<Vec<usize>> {
    let p = c.count(i)?;
    let info = c.real(info)?;
    if p < 1 || p > info.rows() || info.cols() != 2 {
        return Err(range_error("panelsubmatrix()"));
    }
    let a = info.as_slice()[(p - 1) * 2].value().unwrap_or(0.0) as usize;
    let b = info.as_slice()[(p - 1) * 2 + 1].value().unwrap_or(0.0) as usize;
    if a < 1 || b < a {
        return Err(range_error("panelsubmatrix()"));
    }
    Ok((a - 1..b).collect())
}

fn index_vector(m: &RealMatrix, what: &str) -> MataResult<Vec<usize>> {
    let mut out = crate::value::alloc_elements(1, m.len())?;
    for v in m.as_slice() {
        match v.value() {
            Some(k) if k >= 1.0 => out.push(k.trunc() as usize - 1),
            _ => return Err(range_error(what)),
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Helpers: strings
// ---------------------------------------------------------------------------------------------

fn str_to_real(c: &mut Call<'_>, f: impl Fn(&MataString) -> f64) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    Ok(rv(c.string(0)?.try_map(|s| MataReal::new(f(s)))?))
}

fn try_copy_bytes(s: &[u8]) -> MataResult<Vec<u8>> {
    let mut out = crate::value::alloc_elements(1, s.len())?;
    out.extend_from_slice(s);
    Ok(out)
}

/// A fallible byte function applied to each element (`strupper()`, `strtrim()`, ...).
fn bytes_map(c: &mut Call<'_>, f: impl Fn(&[u8]) -> MataResult<Vec<u8>>) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    Ok(MataValue::StringMatrix(c.string(0)?.try_map_result(
        |s| Ok(MataString::from_bytes(f(s.as_bytes())?)),
    )?))
}

/// Checked byte-length accumulation for streaming string operations (`r(3900)` on `usize`
/// overflow so `wasm32` release builds can never wrap a measurement counter).
#[inline]
fn checked_add_bytes(acc: usize, add: usize, what: &str) -> MataResult<usize> {
    acc.checked_add(add)
        .ok_or_else(|| MataError::runtime(3900, format!("{what}: out of memory")))
}

#[derive(Clone, Copy)]
enum UnicodeTransform {
    Upper,
    Lower,
    Proper,
    Reverse,
}

/// Exact Unicode `Cased` predicate derived from Rust's built-in `str::to_lowercase()` `Final_Sigma`
/// rule on a tiny stack-allocated UTF-8 probe (invoked only when lowering an actual `'Σ'`).
#[inline]
fn char_is_cased_unicode(c: char) -> bool {
    let mut buf = [0u8; 8];
    let n = c.encode_utf8(&mut buf).len();
    let m = 'Σ'.encode_utf8(&mut buf[n..]).len();
    let probe = std::str::from_utf8(&buf[..n + m]).expect("valid UTF-8");
    probe.to_lowercase().ends_with('ς')
}

/// Exact Unicode `Cased || Case_Ignorable` predicate derived from Rust's built-in
/// `str::to_lowercase()` `Final_Sigma` rule on a tiny stack-allocated UTF-8 probe (invoked only
/// when lowering an actual `'Σ'`).
#[inline]
fn char_is_cased_or_ignorable_unicode(c: char) -> bool {
    let mut buf = [0u8; 12];
    let n0 = 'Α'.encode_utf8(&mut buf).len();
    let n1 = c.encode_utf8(&mut buf[n0..]).len();
    let n2 = 'Σ'.encode_utf8(&mut buf[n0 + n1..]).len();
    let probe = std::str::from_utf8(&buf[..n0 + n1 + n2]).expect("valid UTF-8");
    probe.to_lowercase().ends_with('ς')
}

#[inline]
fn is_final_sigma_at(valid: &str, byte_idx: usize) -> bool {
    let mut before = false;
    for ch in valid[..byte_idx].chars().rev() {
        if char_is_cased_unicode(ch) {
            before = true;
            break;
        }
        if !char_is_cased_or_ignorable_unicode(ch) {
            break;
        }
    }
    if !before {
        return false;
    }
    for ch in valid[byte_idx + 'Σ'.len_utf8()..].chars() {
        if char_is_cased_unicode(ch) {
            return false;
        }
        if !char_is_cased_or_ignorable_unicode(ch) {
            break;
        }
    }
    true
}

/// Two-pass streaming, fallible Unicode text transformation over `bytes.utf8_chunks()`.
/// Never allocates an intermediate `String` via `to_str_lossy()` or infallible `String::with_capacity`,
/// returning `r(3900)` on `usize` overflow or allocator refusal.
fn try_unicode_transform(bytes: &[u8], kind: UnicodeTransform, what: &str) -> MataResult<Vec<u8>> {
    let repl_len = char::REPLACEMENT_CHARACTER.len_utf8();
    let mut repl_buf = [0u8; 4];
    let repl_bytes = char::REPLACEMENT_CHARACTER
        .encode_utf8(&mut repl_buf)
        .as_bytes();
    let mut char_buf = [0u8; 4];
    match kind {
        UnicodeTransform::Upper => {
            let mut total = 0usize;
            for chunk in bytes.utf8_chunks() {
                for ch in chunk.valid().chars() {
                    for u in ch.to_uppercase() {
                        total = checked_add_bytes(total, u.len_utf8(), what)?;
                    }
                }
                if !chunk.invalid().is_empty() {
                    total = checked_add_bytes(total, repl_len, what)?;
                }
            }
            let mut out = crate::value::alloc_elements(1, total)?;
            for chunk in bytes.utf8_chunks() {
                for ch in chunk.valid().chars() {
                    for u in ch.to_uppercase() {
                        out.extend_from_slice(u.encode_utf8(&mut char_buf).as_bytes());
                    }
                }
                if !chunk.invalid().is_empty() {
                    out.extend_from_slice(repl_bytes);
                }
            }
            Ok(out)
        }
        UnicodeTransform::Lower => {
            let mut total = 0usize;
            for chunk in bytes.utf8_chunks() {
                for ch in chunk.valid().chars() {
                    // `'σ'` and `'ς'` are both 2 UTF-8 bytes, so Pass 1 needs no context scan.
                    for l in ch.to_lowercase() {
                        total = checked_add_bytes(total, l.len_utf8(), what)?;
                    }
                }
                if !chunk.invalid().is_empty() {
                    total = checked_add_bytes(total, repl_len, what)?;
                }
            }
            let mut out = crate::value::alloc_elements(1, total)?;
            for chunk in bytes.utf8_chunks() {
                let valid = chunk.valid();
                for (idx, ch) in valid.char_indices() {
                    if ch == 'Σ' && is_final_sigma_at(valid, idx) {
                        out.extend_from_slice('ς'.encode_utf8(&mut char_buf).as_bytes());
                    } else {
                        for l in ch.to_lowercase() {
                            out.extend_from_slice(l.encode_utf8(&mut char_buf).as_bytes());
                        }
                    }
                }
                if !chunk.invalid().is_empty() {
                    out.extend_from_slice(repl_bytes);
                }
            }
            Ok(out)
        }
        // Plain letters keep their length, so one pass without the Unicode tables is enough.
        UnicodeTransform::Proper if bytes.is_ascii() => {
            let mut out = crate::value::alloc_elements(1, bytes.len())?;
            let mut after_letter = false;
            out.extend(bytes.iter().map(|b| {
                let cased = if after_letter {
                    b.to_ascii_lowercase()
                } else {
                    b.to_ascii_uppercase()
                };
                after_letter = b.is_ascii_alphabetic();
                cased
            }));
            Ok(out)
        }
        UnicodeTransform::Proper => {
            let mut total = 0usize;
            let mut prev_alpha = false;
            for chunk in bytes.utf8_chunks() {
                for ch in chunk.valid().chars() {
                    if ch.is_alphabetic() {
                        if prev_alpha {
                            for l in ch.to_lowercase() {
                                total = checked_add_bytes(total, l.len_utf8(), what)?;
                            }
                        } else {
                            for u in ch.to_uppercase() {
                                total = checked_add_bytes(total, u.len_utf8(), what)?;
                            }
                        }
                        prev_alpha = true;
                    } else {
                        total = checked_add_bytes(total, ch.len_utf8(), what)?;
                        prev_alpha = false;
                    }
                }
                if !chunk.invalid().is_empty() {
                    total = checked_add_bytes(total, repl_len, what)?;
                    prev_alpha = false;
                }
            }
            let mut out = crate::value::alloc_elements(1, total)?;
            let mut prev_alpha = false;
            for chunk in bytes.utf8_chunks() {
                for ch in chunk.valid().chars() {
                    if ch.is_alphabetic() {
                        if prev_alpha {
                            for l in ch.to_lowercase() {
                                out.extend_from_slice(l.encode_utf8(&mut char_buf).as_bytes());
                            }
                        } else {
                            for u in ch.to_uppercase() {
                                out.extend_from_slice(u.encode_utf8(&mut char_buf).as_bytes());
                            }
                        }
                        prev_alpha = true;
                    } else {
                        out.extend_from_slice(ch.encode_utf8(&mut char_buf).as_bytes());
                        prev_alpha = false;
                    }
                }
                if !chunk.invalid().is_empty() {
                    out.extend_from_slice(repl_bytes);
                    prev_alpha = false;
                }
            }
            Ok(out)
        }
        UnicodeTransform::Reverse => {
            let mut total = 0usize;
            for chunk in bytes.utf8_chunks() {
                total = checked_add_bytes(total, chunk.valid().len(), what)?;
                if !chunk.invalid().is_empty() {
                    total = checked_add_bytes(total, repl_len, what)?;
                }
            }
            let mut out = crate::value::alloc_filled(1, total, 0u8)?;
            let mut cursor = total;
            for chunk in bytes.utf8_chunks() {
                for ch in chunk.valid().chars() {
                    let encoded = ch.encode_utf8(&mut char_buf).as_bytes();
                    cursor -= encoded.len();
                    out[cursor..cursor + encoded.len()].copy_from_slice(encoded);
                }
                if !chunk.invalid().is_empty() {
                    cursor -= repl_bytes.len();
                    out[cursor..cursor + repl_bytes.len()].copy_from_slice(repl_bytes);
                }
            }
            debug_assert_eq!(cursor, 0);
            Ok(out)
        }
    }
}

/// Fallible Unicode text transform applied to each element (`ustrupper()`, `ustrlower()`,
/// `strproper()`, `ustrtitle()`, `ustrreverse()`); invalid UTF-8 decodes as U+FFFD.
fn unicode_map(c: &mut Call<'_>, kind: UnicodeTransform) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    let what = c.what();
    Ok(MataValue::StringMatrix(c.string(0)?.try_map_result(
        |s| {
            Ok(MataString::from_bytes(try_unicode_transform(
                s.as_bytes(),
                kind,
                &what,
            )?))
        },
    )?))
}

/// `s` without leading (`start`) and/or trailing (`end`) blanks.
fn trim_spaces(s: &[u8], start: bool, end: bool) -> &[u8] {
    let mut a = 0;
    let mut b = s.len();
    if start {
        while a < b && s[a] == b' ' {
            a += 1;
        }
    }
    if end {
        while b > a && s[b - 1] == b' ' {
            b -= 1;
        }
    }
    &s[a..b]
}

/// Byte offset of the first occurrence of `needle` in `hay` (an empty needle matches at 0 in a
/// nonempty haystack and fails in an empty haystack, matching Stata 19.5 `strpos()`).
fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return (!hay.is_empty()).then_some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Byte offset of the last occurrence of `needle` in `hay` (an empty needle matches at 0 in a
/// nonempty haystack and fails in an empty haystack, matching Stata 19.5 `strrpos()`).
fn rfind_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return (!hay.is_empty()).then_some(0);
    }
    hay.windows(needle.len()).rposition(|w| w == needle)
}

/// Replace the first `count` non-overlapping occurrences of `old` (nonempty) with `new`,
/// checking output byte length and allocating fallibly (`r(3900)` on overflow or OOM).
fn try_replace_bytes(hay: &[u8], old: &[u8], new: &[u8], count: usize) -> MataResult<Vec<u8>> {
    let mut matches = 0usize;
    let mut rest = hay;
    while matches < count {
        let Some(p) = find_bytes(rest, old) else {
            break;
        };
        matches += 1;
        rest = &rest[p + old.len()..];
    }
    if matches == 0 {
        return try_copy_bytes(hay);
    }
    let kept = hay.len() - matches * old.len();
    let added = matches
        .checked_mul(new.len())
        .ok_or_else(|| MataError::runtime(3900, "subinstr(): out of memory"))?;
    let total = kept
        .checked_add(added)
        .ok_or_else(|| MataError::runtime(3900, "subinstr(): out of memory"))?;
    let mut out = crate::value::alloc_elements(1, total)?;
    let mut rest = hay;
    for _ in 0..matches {
        let p = find_bytes(rest, old).expect("match counted above");
        out.extend_from_slice(&rest[..p]);
        out.extend_from_slice(new);
        rest = &rest[p + old.len()..];
    }
    out.extend_from_slice(rest);
    Ok(out)
}

/// The bytes before the first zero byte, where dates and `regexm()` and `regexr()` end.
fn before_nul(bytes: &[u8]) -> &[u8] {
    bytes.split(|b| *b == 0).next().unwrap_or_default()
}

/// Replace up to `count` space-bounded occurrences of `old` (which may itself contain multiple
/// space-separated words, e.g., `subinword("new york new york", "new york", "NY", 1)`) with `new`,
/// checking output byte length and allocating fallibly (`r(3900)` on overflow or OOM).
fn try_subinword_bytes(hay: &[u8], old: &[u8], new: &[u8], count: usize) -> MataResult<Vec<u8>> {
    if old.is_empty() || count == 0 || old.len() > hay.len() {
        return try_copy_bytes(hay);
    }
    let is_match_at = |pos: usize| -> bool {
        let left_ok = pos == 0 || hay[pos - 1] == b' ';
        let end = pos + old.len();
        let right_ok = end == hay.len() || matches!(hay[end], b' ' | 0);
        left_ok && right_ok && &hay[pos..end] == old
    };
    let mut matches = 0usize;
    let mut pos = 0usize;
    while pos + old.len() <= hay.len() && matches < count {
        if is_match_at(pos) {
            matches += 1;
            // The blank behind a match is not looked at.
            pos += old.len() + 1;
        } else {
            pos += 1;
        }
    }
    if matches == 0 {
        return try_copy_bytes(hay);
    }
    let total = if new.len() >= old.len() {
        (new.len() - old.len())
            .checked_mul(matches)
            .and_then(|d| hay.len().checked_add(d))
    } else {
        Some(hay.len() - (old.len() - new.len()) * matches)
    }
    .ok_or_else(|| MataError::runtime(3900, "subinword(): out of memory"))?;
    let mut out = crate::value::alloc_elements(1, total)?;
    let mut emitted = 0usize;
    let mut i = 0usize;
    while i < hay.len() {
        if emitted < matches && i + old.len() <= hay.len() && is_match_at(i) {
            out.extend_from_slice(new);
            i += old.len();
            out.extend(hay.get(i));
            i += 1;
            emitted += 1;
        } else {
            out.push(hay[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn try_itrim(s: &[u8]) -> MataResult<Vec<u8>> {
    let lead = s.len() - trim_spaces(s, true, false).len();
    let trail = s.len() - trim_spaces(s, false, true).len();
    if lead == s.len() {
        return try_copy_bytes(s);
    }
    let core = &s[lead..s.len() - trail];
    // Measure exact trimmed length before allocating so `Arc<Vec<u8>>` never retains input-sized
    // slack capacity when long runs of internal spaces collapse to a single byte.
    let mut core_len = 0usize;
    let mut prev_space = false;
    for &b in core {
        if b == b' ' {
            if !prev_space {
                core_len += 1;
            }
            prev_space = true;
        } else {
            core_len += 1;
            prev_space = false;
        }
    }
    let out_len = lead + core_len + trail;
    let mut out = crate::value::alloc_elements(1, out_len)?;
    out.extend_from_slice(&s[..lead]);
    prev_space = false;
    for &b in core {
        if b == b' ' {
            if !prev_space {
                out.push(b);
            }
            prev_space = true;
        } else {
            out.push(b);
            prev_space = false;
        }
    }
    out.extend_from_slice(&s[s.len() - trail..]);
    debug_assert_eq!(out.len(), out_len);
    Ok(out)
}

fn substr_bounds(n: usize, b: MataReal, l: MataReal) -> Option<(usize, usize)> {
    let n_i64 = i64::try_from(n).unwrap_or(i64::MAX);
    let bv = b.value()?;
    let mut start = bv.trunc() as i64;
    if start == 0 || (start > 0 && start > n_i64) {
        return None;
    }
    if start < 0 {
        start = n_i64.saturating_add(start).saturating_add(1);
        if start < 1 {
            return None;
        }
    }
    let avail = n_i64 - start + 1;
    let len = match l.value() {
        None => avail,
        Some(v) if v < 0.0 => return None,
        Some(v) => (v.trunc() as i64).min(avail),
    };
    if len <= 0 {
        return None;
    }
    let from = (start - 1) as usize;
    let to = from.saturating_add(len as usize).min(n);
    Some((from, to))
}

/// Multi-argument elementwise broadcast shape matching Stata 19.5 Mata built-ins
/// (`date()`, `mdy()`, `substr()`, `strpos()`, `strrpos()`, `indexnot()`, `strmatch()`,
/// `subinstr()`, `subinword()`):
///
/// Each axis (`rows` and `cols`) is resolved independently:
/// - If any operand has size `0` on an axis, every operand must have size `0` on that axis
///   (mixing `0` with `1` or `n > 0` fails with `r(3200)`).
/// - Otherwise, every operand must have size `1` or the same `n > 0`, supporting outer-product
///   broadcasting such as `(2 x 1)` with `(1 x 2)` -> `(2 x 2)`.
pub(super) fn fn_broadcast_shape(shapes: &[(usize, usize)]) -> MataResult<(usize, usize)> {
    let mut out_r: Option<usize> = None;
    let mut out_c: Option<usize> = None;
    for &(r, c) in shapes {
        out_r = match (out_r, r) {
            (None, x) => Some(x),
            (Some(0), 0) => Some(0),
            (Some(0), _) | (Some(_), 0) => {
                return Err(conformability("nonconformable arguments"));
            }
            (Some(1), x) => Some(x),
            (Some(x), 1) => Some(x),
            (Some(a), b) if a == b => Some(a),
            _ => return Err(conformability("nonconformable arguments")),
        };
        out_c = match (out_c, c) {
            (None, x) => Some(x),
            (Some(0), 0) => Some(0),
            (Some(0), _) | (Some(_), 0) => {
                return Err(conformability("nonconformable arguments"));
            }
            (Some(1), x) => Some(x),
            (Some(x), 1) => Some(x),
            (Some(a), b) if a == b => Some(a),
            _ => return Err(conformability("nonconformable arguments")),
        };
    }
    Ok((out_r.unwrap_or(0), out_c.unwrap_or(0)))
}

/// Broadcast shape for Stata Unicode string built-ins (`usubstr()`, `udsubstr()`, `usubinstr()`):
/// output shape is `first`, and every remaining argument must have shape `(1, 1)` or `== first`.
pub(super) fn first_arg_broadcast_shape(
    first: (usize, usize),
    rest: &[(usize, usize)],
) -> MataResult<(usize, usize)> {
    for &shape in rest {
        if shape != first && shape != (1, 1) {
            return Err(conformability("nonconformable arguments"));
        }
    }
    Ok(first)
}

fn validate_vlname(what: &str, name: &str) -> MataResult<()> {
    let mut chars = name.chars();
    let ok = match chars.next() {
        Some(first) if first == '_' || first.is_alphabetic() => {
            let mut count = 1usize;
            let mut valid = true;
            for ch in chars {
                count += 1;
                if count > 32 || !(ch == '_' || ch.is_alphanumeric()) {
                    valid = false;
                    break;
                }
            }
            valid
        }
        _ => false,
    };
    if !ok {
        return Err(range_error(what));
    }
    Ok(())
}

/// Replacement count for byte functions (`subinstr()`, `subinword()`): Stata truncates to a signed
/// 32-bit int, so `>= 2^31` (`2147483648`) overflows negative and performs 0 replacements.
#[inline]
fn decode_replace_count_i32(val: Option<MataReal>) -> usize {
    let Some(r) = val else {
        return usize::MAX;
    };
    match r.value() {
        None => usize::MAX,
        Some(x) if x <= 0.0 || x.trunc() > f64::from(i32::MAX) => 0,
        Some(x) => x.trunc() as usize,
    }
}

/// Replacement count for `usubinstr()`: accepts large positive counts (e.g., `2147483648`).
#[inline]
fn decode_replace_count_unicode(val: Option<MataReal>) -> usize {
    let Some(r) = val else {
        return usize::MAX;
    };
    match r.value() {
        None => usize::MAX,
        Some(x) if x <= 0.0 => 0,
        Some(x) if x >= usize::MAX as f64 => usize::MAX,
        Some(x) => x.trunc() as usize,
    }
}

fn subinstr_builtin(c: &mut Call<'_>, unicode: bool) -> MataResult<MataValue> {
    if unicode {
        c.builtin_arity(4, 4)?;
    } else {
        c.builtin_arity(3, 4)?;
    }
    let s = c.string(0)?;
    let old = c.string(1)?;
    let new = c.string(2)?;
    let cnt = if c.has(3) { Some(c.real(3)?) } else { None };
    let shape = if unicode {
        let cnt_m = cnt.as_ref().expect("4-arg arity checked");
        first_arg_broadcast_shape(s.shape(), &[old.shape(), new.shape(), cnt_m.shape()])?
    } else if let Some(ref cnt_m) = cnt {
        fn_broadcast_shape(&[s.shape(), old.shape(), new.shape(), cnt_m.shape()])?
    } else {
        fn_broadcast_shape(&[s.shape(), old.shape(), new.shape()])?
    };
    if shape.0 == 0 || shape.1 == 0 {
        return Ok(MataValue::StringMatrix(Matrix::empty(shape.0, shape.1)?));
    }
    let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
    for i in 0..shape.0 {
        for j in 0..shape.1 {
            let x = bcast(&s, i, j);
            let o = bcast(&old, i, j);
            let n = bcast(&new, i, j);
            let cnt_val = cnt.as_ref().map(|m| *bcast(m, i, j));
            if unicode {
                let limit = decode_replace_count_unicode(cnt_val);
                // Stata's `usubinstr()` normalizes invalid UTF-8 bytes to U+FFFD even when
                // `old == ""` or `n == 0`.
                let x_utf8 = x.to_str_lossy();
                if o.is_empty() || limit == 0 {
                    out.push(MataString::from_bytes(try_copy_bytes(x_utf8.as_bytes())?));
                } else {
                    let o_utf8 = o.to_str_lossy();
                    let n_utf8 = n.to_str_lossy();
                    out.push(MataString::from_bytes(try_replace_bytes(
                        x_utf8.as_bytes(),
                        o_utf8.as_bytes(),
                        n_utf8.as_bytes(),
                        limit,
                    )?));
                }
            } else {
                let limit = decode_replace_count_i32(cnt_val);
                if o.is_empty() || limit == 0 {
                    out.push(x.clone());
                } else {
                    out.push(MataString::from_bytes(try_replace_bytes(
                        x.as_bytes(),
                        o.as_bytes(),
                        n.as_bytes(),
                        limit,
                    )?));
                }
            }
        }
    }
    Ok(MataValue::StringMatrix(Matrix::from_vec(
        shape.0, shape.1, out,
    )?))
}

fn ustrpos_builtin(c: &mut Call<'_>, reverse: bool) -> MataResult<MataValue> {
    c.builtin_arity(2, 3)?;
    let hay = c.string(0)?;
    let needle = c.str_bytes(1)?;
    let start_arg = c.opt_scalar(2)?;
    let needle_utf8 = needle.to_str_lossy();
    let needle_str = needle_utf8.as_ref();
    Ok(rv(hay.try_map(|s| {
        if needle_str.is_empty() {
            return MataReal::ZERO;
        }
        let hay_utf8 = s.to_str_lossy();
        let hay_str = hay_utf8.as_ref();
        if !reverse {
            let start_0 = match start_arg {
                None => 0usize,
                Some(r) => {
                    let Some(v) = r.value() else {
                        return MataReal::ZERO;
                    };
                    let t = v.trunc();
                    if t <= 1.0 {
                        0
                    } else if t > usize::MAX as f64 {
                        return MataReal::ZERO;
                    } else {
                        (t as usize) - 1
                    }
                }
            };
            let start_byte = if start_0 == 0 {
                0
            } else {
                let Some((b, _)) = hay_str.char_indices().nth(start_0) else {
                    return MataReal::ZERO;
                };
                b
            };
            let Some(rel_byte) = hay_str[start_byte..].find(needle_str) else {
                return MataReal::ZERO;
            };
            let char_pos = start_0 + hay_str[start_byte..start_byte + rel_byte].chars().count() + 1;
            MataReal::new(char_pos as f64)
        } else {
            let end_byte = match start_arg {
                None => hay_str.len(),
                Some(r) => match r.value() {
                    None => hay_str.len(),
                    Some(v) => {
                        let t = v.trunc();
                        if t <= 0.0 {
                            return MataReal::ZERO;
                        }
                        if t >= hay_str.len() as f64 {
                            hay_str.len()
                        } else {
                            let n_chars = t as usize;
                            hay_str
                                .char_indices()
                                .nth(n_chars)
                                .map_or(hay_str.len(), |(b, _)| b)
                        }
                    }
                },
            };
            let Some(match_byte) = hay_str[..end_byte].rfind(needle_str) else {
                return MataReal::ZERO;
            };
            let char_pos = hay_str[..match_byte].chars().count() + 1;
            MataReal::new(char_pos as f64)
        }
    })?))
}

/// Step one UTF-8 character or one raw invalid byte from `bytes` (must be non-empty).
#[inline]
fn next_utf8_unit(bytes: &[u8]) -> (usize, Option<char>) {
    debug_assert!(!bytes.is_empty());
    let b0 = bytes[0];
    if b0 < 0x80 {
        return (1, Some(char::from(b0)));
    }
    let expected = if b0 & 0xE0 == 0xC0 {
        2
    } else if b0 & 0xF0 == 0xE0 {
        3
    } else if b0 & 0xF8 == 0xF0 {
        4
    } else {
        return (1, None);
    };
    if bytes.len() >= expected
        && let Ok(s) = std::str::from_utf8(&bytes[..expected])
        && let Some(ch) = s.chars().next()
    {
        return (expected, Some(ch));
    }
    (1, None)
}

/// Display-column width of one Unicode scalar or invalid UTF-8 byte in StataNow/SE 19.5
/// (`udstrlen()`, `udsubstr()`, `sprintf("%uds")`), verified by exhaustive BMP + upper-plane sweep.
#[inline]
const fn stata_display_width(ch: Option<char>) -> usize {
    match ch {
        Some(c) if (c as u32) >= 0x2E80 && (c as u32) != 0xFFFD => 2,
        _ => 1,
    }
}

fn count_utf8_units(bytes: &[u8]) -> usize {
    let mut n = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let (len, _) = next_utf8_unit(&bytes[i..]);
        i += len;
        n += 1;
    }
    n
}

/// The columns that `text` takes on the screen.
pub(crate) fn display_columns(text: &str) -> usize {
    count_display_cols(text.as_bytes())
}

fn count_display_cols(bytes: &[u8]) -> usize {
    let mut cols = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let (len, ch) = next_utf8_unit(&bytes[i..]);
        i += len;
        cols += stata_display_width(ch);
    }
    cols
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubstrMode {
    Bytes,
    UnicodeChars,
    UnicodeDisplay,
}

fn substr_one(bytes: &[u8], b: MataReal, l: MataReal, mode: SubstrMode) -> MataResult<MataString> {
    match mode {
        SubstrMode::Bytes => {
            let Some((from, to)) = substr_bounds(bytes.len(), b, l) else {
                return Ok(MataString::new());
            };
            let slice = &bytes[from..to];
            let mut out = crate::value::alloc_elements(1, slice.len())?;
            out.extend_from_slice(slice);
            Ok(MataString::from_bytes(out))
        }
        SubstrMode::UnicodeChars => {
            // Byte-preserving Unicode slicing: valid UTF-8 chars count as 1 unit and each invalid
            // byte also counts as 1 unit and is copied verbatim (matching Stata 19.5 `usubstr()`).
            let n = count_utf8_units(bytes);
            let Some((from, to)) = substr_bounds(n, b, l) else {
                return Ok(MataString::new());
            };
            let mut byte_from = bytes.len();
            let mut byte_to = bytes.len();
            let mut i = 0usize;
            let mut idx = 0usize;
            while i < bytes.len() {
                if idx == from {
                    byte_from = i;
                }
                if idx == to {
                    byte_to = i;
                    break;
                }
                let (len, _) = next_utf8_unit(&bytes[i..]);
                i += len;
                idx += 1;
            }
            let slice = &bytes[byte_from..byte_to];
            let mut out = crate::value::alloc_elements(1, slice.len())?;
            out.extend_from_slice(slice);
            Ok(MataString::from_bytes(out))
        }
        SubstrMode::UnicodeDisplay => {
            // `udsubstr(s, b, n)`: `b` indexes Unicode character units (1-based or negative from
            // end), while `n` bounds the cumulative Stata display-column width.
            let n_units = count_utf8_units(bytes);
            let n_i64 = i64::try_from(n_units).unwrap_or(i64::MAX);
            let Some(bv) = b.value() else {
                return Ok(MataString::new());
            };
            let mut start = bv.trunc() as i64;
            if start == 0 || (start > 0 && start > n_i64) {
                return Ok(MataString::new());
            }
            if start < 0 {
                start = n_i64.saturating_add(start).saturating_add(1);
                if start < 1 {
                    return Ok(MataString::new());
                }
            }
            let max_cols: Option<usize> = match l.value() {
                None => None,
                Some(v) if v <= 0.0 => return Ok(MataString::new()),
                Some(v) if v >= usize::MAX as f64 => None,
                Some(v) => Some(v.trunc() as usize),
            };
            let start_idx = (start - 1) as usize;
            let mut i = 0usize;
            let mut idx = 0usize;
            while i < bytes.len() && idx < start_idx {
                let (len, _) = next_utf8_unit(&bytes[i..]);
                i += len;
                idx += 1;
            }
            let byte_from = i;
            let mut byte_to = byte_from;
            let mut cols = 0usize;
            while i < bytes.len() {
                let (len, ch) = next_utf8_unit(&bytes[i..]);
                let w = stata_display_width(ch);
                if let Some(limit) = max_cols
                    && cols.saturating_add(w) > limit
                {
                    break;
                }
                cols = cols.saturating_add(w);
                i += len;
                byte_to = i;
            }
            let slice = &bytes[byte_from..byte_to];
            let mut out = crate::value::alloc_elements(1, slice.len())?;
            out.extend_from_slice(slice);
            Ok(MataString::from_bytes(out))
        }
    }
}

fn substr(c: &mut Call<'_>, mode: SubstrMode) -> MataResult<MataValue> {
    let unicode = mode != SubstrMode::Bytes;
    if unicode {
        c.builtin_arity(3, 3)?;
    } else {
        c.builtin_arity(2, 3)?;
    }
    let s = c.string(0)?;
    let b = c.real(1)?;
    let l = if c.has(2) { Some(c.real(2)?) } else { None };
    let shape = if unicode {
        let lm = l.as_ref().expect("3-arg arity checked");
        first_arg_broadcast_shape(s.shape(), &[b.shape(), lm.shape()])?
    } else if let Some(ref lm) = l {
        fn_broadcast_shape(&[s.shape(), b.shape(), lm.shape()])?
    } else {
        fn_broadcast_shape(&[s.shape(), b.shape()])?
    };
    if shape.0 == 0 || shape.1 == 0 {
        return Ok(MataValue::StringMatrix(Matrix::empty(shape.0, shape.1)?));
    }
    let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
    for i in 0..shape.0 {
        for j in 0..shape.1 {
            let bytes = bcast(&s, i, j).as_bytes();
            let bv = *bcast(&b, i, j);
            let lv = l.as_ref().map_or(MataReal::MISSING, |lm| *bcast(lm, i, j));
            out.push(substr_one(bytes, bv, lv, mode)?);
        }
    }
    Ok(MataValue::StringMatrix(Matrix::from_vec(
        shape.0, shape.1, out,
    )?))
}

/// Iterative Unicode-character glob matcher for `strmatch()`: `?` matches one UTF-8 character (or
/// one raw invalid byte) and `*` matches zero or more units.
fn glob_match(p: &[u8], s: &[u8]) -> bool {
    let mut pi = 0usize;
    let mut si = 0usize;
    let mut star_pi: Option<usize> = None;
    let mut star_si = 0usize;
    while si < s.len() {
        if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_si = si;
        } else if pi < p.len() && p[pi] == b'?' {
            let (slen, _) = next_utf8_unit(&s[si..]);
            pi += 1;
            si += slen;
        } else if pi < p.len() {
            let (plen, _) = next_utf8_unit(&p[pi..]);
            let (slen, _) = next_utf8_unit(&s[si..]);
            if plen == slen && p[pi..pi + plen] == s[si..si + slen] {
                pi += plen;
                si += slen;
            } else if let Some(sp) = star_pi {
                let (adv, _) = next_utf8_unit(&s[star_si..]);
                star_si += adv;
                si = star_si;
                pi = sp + 1;
            } else {
                return false;
            }
        } else if let Some(sp) = star_pi {
            let (adv, _) = next_utf8_unit(&s[star_si..]);
            star_si += adv;
            si = star_si;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

/// Parse a Stata numeric literal (or missing literal) with optional blanks, returning
/// `(value, ok)` where `ok` is `true` for valid numbers (including overflowing literals like
/// `"1e309"` that yield `.`) and valid missing literals (`"."`, `".a"`–`".z"`), and `false` for
/// empty/unparseable strings.
fn parse_real_checked(s: &str) -> (MataReal, bool) {
    let s = s.split('\0').next().unwrap_or("");
    let t = s.trim_matches(' ');
    if let Some(tag) = MissingTag::parse(t) {
        return (MataReal::missing(tag), true);
    }
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    let ok = !body.is_empty()
        && body.bytes().all(|b| {
            b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'd' | b'D' | b'+' | b'-')
        })
        && body
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_digit() || b == b'.');
    if !ok {
        return (MataReal::MISSING, false);
    }
    let normalized: Cow<'_, str> = if t.contains(['d', 'D']) {
        Cow::Owned(t.replace(['d', 'D'], "e"))
    } else {
        Cow::Borrowed(t)
    };
    match normalized.parse::<f64>() {
        Ok(v) => (MataReal::new(v), true),
        Err(_) => (MataReal::MISSING, false),
    }
}

/// `strtoreal()`: a Stata numeric literal (or missing literal) with optional blanks; anything
/// else is `.`.
pub(crate) fn parse_real(s: &str) -> MataReal {
    parse_real_checked(s).0
}

/// Milliseconds since Stata's epoch `01 Jan 1960 00:00:00` in the host's local timezone (`now()`).
fn now_stata_ms(c: &mut Call<'_>) -> MataResult<f64> {
    #[cfg(not(target_arch = "wasm32"))]
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    #[cfg(target_arch = "wasm32")]
    let dur = web_time::SystemTime::now()
        .duration_since(web_time::UNIX_EPOCH)
        .unwrap_or_default();
    let utc_secs = dur.as_secs() as i64;
    let sub_ms = i64::from(dur.subsec_millis());
    // 1960-01-01 to 1970-01-01 is 3,653 days (10 years including 1960, 1964, 1968 leap years).
    const STATA_TO_UNIX_SECS: i64 = 315_619_200;
    let tz_offset_secs = host_local_tz_offset_secs(c, utc_secs)?;
    let stata_ms = (utc_secs + tz_offset_secs + STATA_TO_UNIX_SECS) * 1000 + sub_ms;
    Ok(stata_ms as f64)
}

fn host_local_tz_offset_secs(c: &mut Call<'_>, utc_secs: i64) -> MataResult<i64> {
    let date_val = match c.host_mut().c_value("current_date") {
        Ok(v) => v,
        Err(MataError::NotImplemented(_)) => return Ok(0),
        Err(e) => return Err(e),
    };
    let time_val = match c.host_mut().c_value("current_time") {
        Ok(v) => v,
        Err(MataError::NotImplemented(_)) => return Ok(0),
        Err(e) => return Err(e),
    };
    let (Some(date_s), Some(time_s)) = (date_val.as_string_scalar(), time_val.as_string_scalar())
    else {
        return Ok(0);
    };
    let Some(local_secs) =
        parse_stata_date_time_unix_secs(&date_s.to_str_lossy(), &time_s.to_str_lossy())
    else {
        return Ok(0);
    };
    // Snap `local - utc` to the nearest minute to eliminate 1-second boundary skew between
    // `SystemTime::now()` and `c(current_time)`.
    let diff = local_secs - utc_secs;
    let rounded = if diff >= 0 {
        ((diff + 30) / 60) * 60
    } else {
        ((diff - 30) / 60) * 60
    };
    Ok(rounded)
}

fn parse_stata_date_time_unix_secs(date_s: &str, time_s: &str) -> Option<i64> {
    let mut dp = date_s.split_whitespace();
    let day: i64 = dp.next()?.parse().ok()?;
    let mon: i64 = match dp.next()?.to_ascii_lowercase().as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    };
    let year: i64 = dp.next()?.parse().ok()?;
    let mut tp = time_s.trim().split(':');
    let hh: i64 = tp.next()?.parse().ok()?;
    let mm: i64 = tp.next()?.parse().ok()?;
    let ss: i64 = tp.next()?.parse().ok()?;
    // Hinnant's civil-to-days algorithm (days since 1970-01-01).
    let y = year - i64::from(mon <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = mon + if mon > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + hh * 3_600 + mm * 60 + ss)
}

/// Black-box StataNow/SE 19.5 `tokens(s [, parsechars])`:
/// byte-oriented tokenizer (stopping at the first NUL byte in `s` and `parse`) that skips
/// leading ASCII spaces before each token, recognizes `"..."` and nested `` `"..."' `` only
/// at token start, emits single-byte delimiter tokens for every non-space byte in `parse`,
/// and splits ordinary tokens on ASCII space only when `parse` contains `' '`.
fn tokens_bytes(raw_s: &[u8], raw_parse: &[u8]) -> Vec<MataString> {
    let s = raw_s.split(|&b| b == 0).next().unwrap_or(&[]);
    let parse = raw_parse.split(|&b| b == 0).next().unwrap_or(&[]);
    let split_space = parse.contains(&b' ');
    let mut is_parse = [false; 256];
    for &b in parse {
        if b != b' ' {
            is_parse[b as usize] = true;
        }
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        while i < s.len() && s[i] == b' ' {
            i += 1;
        }
        if i >= s.len() {
            break;
        }
        if s[i] == b'"' {
            let start = i + 1;
            let mut j = start;
            while j < s.len() && s[j] != b'"' {
                j += 1;
            }
            out.push(MataString::from_bytes(s[start..j].to_vec()));
            i = if j < s.len() { j + 1 } else { j };
        } else if s[i] == b'`' && s.get(i + 1) == Some(&b'"') {
            let mut depth = 1usize;
            let mut j = i + 2;
            let mut tok = Vec::new();
            while j < s.len() {
                if s[j] == b'`' && s.get(j + 1) == Some(&b'"') {
                    depth += 1;
                    tok.extend_from_slice(b"`\"");
                    j += 2;
                } else if s[j] == b'"' && s.get(j + 1) == Some(&b'\'') {
                    depth -= 1;
                    if depth == 0 {
                        j += 2;
                        break;
                    }
                    tok.extend_from_slice(b"\"'");
                    j += 2;
                } else {
                    tok.push(s[j]);
                    j += 1;
                }
            }
            out.push(MataString::from_bytes(tok));
            i = j;
        } else if is_parse[s[i] as usize] {
            out.push(MataString::from_bytes(vec![s[i]]));
            i += 1;
        } else {
            let start = i;
            while i < s.len() && !(split_space && s[i] == b' ') && !is_parse[s[i] as usize] {
                i += 1;
            }
            out.push(MataString::from_bytes(s[start..i].to_vec()));
        }
    }
    out
}

const BASE62_ALPHABET: &[u8; 62] =
    b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";

fn parse_base_arg(cell: MataReal) -> Option<u32> {
    let b = cell.value()?;
    if !b.is_finite() || b.fract() != 0.0 || !(2.0..=62.0).contains(&b) {
        return None;
    }
    Some(b as u32)
}

fn parse_inbase_fdigits(cell: MataReal) -> Option<usize> {
    let Some(fd) = cell.value() else {
        return Some(8);
    };
    if !fd.is_finite() || fd.fract() != 0.0 || !(1.0..=1000.0).contains(&fd) {
        return None;
    }
    Some(fd as usize)
}

fn frombase_bytes(base: u32, raw: &[u8]) -> MataReal {
    let mut start = 0usize;
    let mut end = raw.len();
    while start < end && raw[start] == b' ' {
        start += 1;
    }
    while end > start && raw[end - 1] == b' ' {
        end -= 1;
    }
    let bytes = &raw[start..end];
    if bytes.is_empty() {
        return MataReal::MISSING;
    }
    let (neg, bytes) = match bytes[0] {
        b'-' => (true, &bytes[1..]),
        b'+' => (false, &bytes[1..]),
        _ => (false, bytes),
    };
    let bf = f64::from(base);
    let mut int_val = 0.0_f64;
    let mut frac_val = 0.0_f64;
    let mut frac_pow = 1.0_f64;
    let mut seen_dot = false;
    let mut seen_digit = false;
    for &b in bytes {
        if b == b'.' {
            if seen_dot {
                return MataReal::MISSING;
            }
            seen_dot = true;
            continue;
        }
        let d = match b {
            b'0'..=b'9' => u32::from(b - b'0'),
            b'a'..=b'z' => 10 + u32::from(b - b'a'),
            b'A'..=b'Z' => {
                if base <= 36 {
                    10 + u32::from(b - b'A')
                } else {
                    36 + u32::from(b - b'A')
                }
            }
            _ => return MataReal::MISSING,
        };
        if d >= base {
            return MataReal::MISSING;
        }
        seen_digit = true;
        if !seen_dot {
            int_val = int_val * bf + f64::from(d);
        } else {
            frac_pow /= bf;
            frac_val += f64::from(d) * frac_pow;
        }
    }
    if !seen_digit {
        return MataReal::MISSING;
    }
    let total = int_val + frac_val;
    let signed = if neg { -total } else { total };
    MataReal::new(signed)
}

fn inbase_scalar(base: u32, v: f64, fdigits: usize) -> (String, f64) {
    let bf = f64::from(base);
    let neg = v < 0.0;
    let ax = v.abs();
    let ip = ax.floor();
    let fp = ax - ip;

    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if ip == 0.0 {
        out.push('0');
    } else {
        let mut p = 1.0_f64;
        let mut k = 0usize;
        while p <= ip / bf {
            p *= bf;
            k += 1;
        }
        let mut rem = ip;
        for _ in 0..=k {
            let d = (rem / p).floor().clamp(0.0, bf - 1.0) as usize;
            rem -= (d as f64) * p;
            out.push(char::from(BASE62_ALPHABET[d]));
            p /= bf;
        }
    }

    let mut f = fp;
    let mut p = 1.0_f64;
    let mut fdigs: Vec<u8> = Vec::new();
    for _ in 0..fdigits {
        if f == 0.0 {
            break;
        }
        p /= bf;
        if p == 0.0 {
            break;
        }
        let d = (f / p).floor().clamp(0.0, bf - 1.0) as usize;
        f -= (d as f64) * p;
        fdigs.push(BASE62_ALPHABET[d]);
    }
    while fdigs.last() == Some(&b'0') {
        fdigs.pop();
    }
    if !fdigs.is_empty() {
        out.push('.');
        for b in fdigs {
            out.push(char::from(b));
        }
    }
    let err = if f > 0.0 { f } else { 0.0 };
    (out, err)
}

/// The byte that `strtoname()` writes for `b`: `_` for blanks and marks. Black-box Stata 19.5, every
/// character: letters, digits, the backquote, control characters and all that is not ASCII stay.
#[must_use]
pub fn name_byte(b: u8) -> u8 {
    match b {
        b' '..=b'/' | b':'..=b'@' | b'['..=b'^' | b'{'..=b'~' => b'_',
        _ => b,
    }
}

/// `strtoname(s, p)`: at most 32 bytes, with a `_` before a digit in front if `prefix`.
fn strtoname(s: &[u8], prefix: bool) -> Vec<u8> {
    let first = (prefix && s.first().is_some_and(u8::is_ascii_digit)).then_some(b'_');
    let name = s.iter().take_while(|&&b| b != 0).map(|&b| name_byte(b));
    first.into_iter().chain(name).take(32).collect()
}

fn is_stata_name(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 32
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

/// Black-box StataNow/SE 19.5 `st_islmname(s)`:
/// - `""` returns 0.
/// - Scans up to the first NUL byte (`0x00`), allowing at most 31 Unicode characters.
/// - Rejects ASCII space (`0x20`) and ASCII punctuation other than `_` and `` ` `` (ASCII 96);
///   accepts digits (including leading digits), letters, `_`, `` ` ``, ASCII control chars, and
///   non-ASCII Unicode characters.
fn is_stata_local_macro_name(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let head = match bytes.iter().position(|&b| b == 0) {
        Some(pos) => &bytes[..pos],
        None => bytes,
    };
    let text = String::from_utf8_lossy(head);
    let mut count = 0usize;
    for ch in text.chars() {
        count += 1;
        if count > 31 {
            return false;
        }
        if ch.is_ascii() {
            let b = ch as u8;
            if b == b' ' || (b.is_ascii_punctuation() && b != b'_' && b != b'`') {
                return false;
            }
        }
    }
    true
}

/// Non-backtracking case-sensitive glob matcher for `direxternal()` (`*` = 0+ chars, `?` = 1 char).
fn glob_match_chars(pat: &[char], text: &str) -> bool {
    let s: Vec<char> = text.chars().collect();
    let (mut pi, mut si) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_si = 0usize;
    while si < s.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_si = si;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_si += 1;
            si = star_si;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

/// `hash1(X [, n [, case]])`: Bob Jenkins one-at-a-time 32-bit hash over `X`'s row-major bytes,
/// matching StataNow/SE 19.5 bit-for-bit on reals, missings (`.`, `.a`–`.z`), complex numbers,
/// strings, and views. `case = 1` hashes doubles big-endian, `case = 2` (default) little-endian.
fn b_hash1(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.builtin_arity(1, 3)?;
    let x = c.value(0)?;
    match x.as_ref() {
        MataValue::RealMatrix(_)
        | MataValue::ComplexMatrix(_)
        | MataValue::StringMatrix(_)
        | MataValue::Pointer(_)
        | MataValue::Void => {}
        other => {
            return Err(MataError::type_mismatch(format!(
                "{}: invalid type {}",
                c.what(),
                other.type_name()
            )));
        }
    }
    let n: Option<u64> = if c.has(1) {
        match c.real_scalar(1)?.value() {
            None => None,
            Some(v) => {
                if !(1.0..=2_147_483_647.0).contains(&v) {
                    return Err(range_error(&c.what()));
                }
                Some(v.trunc() as u64)
            }
        }
    } else {
        None
    };
    let case: u8 = if c.has(2) {
        match c.real_scalar(2)?.value() {
            None => 2,
            Some(1.0) => 1,
            Some(2.0) => 2,
            Some(_) => return Err(range_error(&c.what())),
        }
    } else {
        2
    };

    #[inline]
    fn joaat_feed(h: &mut u32, bytes: &[u8]) {
        for &b in bytes {
            *h = h.wrapping_add(u32::from(b));
            *h = h.wrapping_add(*h << 10);
            *h ^= *h >> 6;
        }
    }

    let big_endian = case == 1;
    let mut h: u32 = 0;
    match x.as_ref() {
        MataValue::RealMatrix(m) => {
            for &cell in m.as_slice() {
                let bits = cell.to_stata_double().to_bits();
                let bytes = if big_endian {
                    bits.to_be_bytes()
                } else {
                    bits.to_le_bytes()
                };
                joaat_feed(&mut h, &bytes);
            }
        }
        MataValue::ComplexMatrix(m) => {
            for z in m.as_slice() {
                for cell in [z.re, z.im] {
                    let bits = cell.to_stata_double().to_bits();
                    let bytes = if big_endian {
                        bits.to_be_bytes()
                    } else {
                        bits.to_le_bytes()
                    };
                    joaat_feed(&mut h, &bytes);
                }
            }
        }
        MataValue::StringMatrix(m) => {
            for s in m.as_slice() {
                joaat_feed(&mut h, s.as_bytes());
            }
        }
        MataValue::Pointer(m) => {
            for p in m.as_slice() {
                match p {
                    MataPointer::Null => joaat_feed(&mut h, &[0u8; 8]),
                    MataPointer::Slot(id) => {
                        // Synthesize a deterministic non-zero 64-bit address and swap byte order
                        // for `case = 1` vs `case = 2`, matching Stata's pointer-byte hashing.
                        let addr =
                            ((u64::from(id.generation()) | 1) << 32) | (u64::from(id.index()) + 1);
                        let bytes = if big_endian {
                            addr.to_be_bytes()
                        } else {
                            addr.to_le_bytes()
                        };
                        joaat_feed(&mut h, &bytes);
                    }
                    MataPointer::Function(name) => {
                        let mut tag: u32 = 0x9E37_79B9;
                        joaat_feed(&mut tag, name.as_bytes());
                        let addr = (2u64 << 32) | u64::from(tag | 1);
                        let bytes = if big_endian {
                            addr.to_be_bytes()
                        } else {
                            addr.to_le_bytes()
                        };
                        joaat_feed(&mut h, &bytes);
                    }
                    MataPointer::Path(path) => {
                        let mut tag: u32 = 0x85EB_CA6B;
                        joaat_feed(&mut tag, &path.epoch.to_le_bytes());
                        for step in &path.path {
                            match step {
                                crate::value::PathStep::Field(f) => {
                                    joaat_feed(&mut tag, b"F");
                                    joaat_feed(&mut tag, f.as_bytes());
                                }
                                crate::value::PathStep::Elem(idx) => {
                                    joaat_feed(&mut tag, b"E");
                                    joaat_feed(&mut tag, &(*idx as u64).to_le_bytes());
                                }
                            }
                        }
                        let addr = ((u64::from(path.slot.index()) + 3) << 32) | u64::from(tag | 1);
                        let bytes = if big_endian {
                            addr.to_be_bytes()
                        } else {
                            addr.to_le_bytes()
                        };
                        joaat_feed(&mut h, &bytes);
                    }
                }
            }
        }
        MataValue::Void => {}
        _ => unreachable!("validated above"),
    }

    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h = h.wrapping_add(h << 15);

    match n {
        None => Ok(rs(f64::from(h) + 1.0)),
        Some(k) => {
            let bucket = ((f64::from(h) / f64::from(u32::MAX)) * (k as f64))
                .floor()
                .min((k - 1) as f64)
                + 1.0;
            Ok(rs(bucket))
        }
    }
}

/// Format `x` with a Stata display format, through the host's formatter when available.
fn format_with(host: &dyn MataHost, x: MataReal, fmt: &str) -> String {
    if let Some(tag) = x.missing_tag() {
        return tag.as_str().to_string();
    }
    host.format_real(x, fmt)
        .unwrap_or_else(|| format_real_plain(x))
}

/// A parsed `%` conversion.
struct Spec {
    left: bool,
    center: bool,
    zero: bool,
    plus: bool,
    width: Option<usize>,
    precision: Option<usize>,
    comma: bool,
    conv: char,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnicodeFmt {
    None,
    Chars,
    Display,
}

fn push_bytes_fallible(dst: &mut Vec<u8>, src: &[u8]) -> MataResult<()> {
    let needed = dst
        .len()
        .checked_add(src.len())
        .ok_or_else(|| MataError::runtime(3900, "sprintf(): out of memory"))?;
    if needed > dst.capacity() {
        let mut grown = crate::value::alloc_elements::<u8>(1, needed)?;
        grown.extend_from_slice(dst);
        *dst = grown;
    }
    dst.extend_from_slice(src);
    Ok(())
}

fn pad_bytes(
    bytes: &[u8],
    measured_len: usize,
    spec: &Spec,
    unicode_center: bool,
    allow_zero: bool,
) -> MataResult<Vec<u8>> {
    let Some(w) = spec.width else {
        return try_copy_bytes(bytes);
    };
    if measured_len >= w {
        return try_copy_bytes(bytes);
    }
    let fill = w - measured_len;
    let total = bytes
        .len()
        .checked_add(fill)
        .ok_or_else(|| MataError::runtime(3900, "sprintf(): out of memory"))?;
    let mut out = crate::value::alloc_elements::<u8>(1, total)?;
    if spec.left {
        out.extend_from_slice(bytes);
        out.resize(total, b' ');
    } else if spec.center {
        let l = if unicode_center {
            fill.div_ceil(2)
        } else {
            fill / 2
        };
        out.resize(l, b' ');
        out.extend_from_slice(bytes);
        out.resize(total, b' ');
    } else if allow_zero
        && spec.zero
        && bytes
            .first()
            .is_some_and(|b| b.is_ascii_digit() || *b == b'-' || *b == b'+')
    {
        if matches!(bytes.first(), Some(b'-' | b'+')) {
            out.push(bytes[0]);
            out.resize(1 + fill, b'0');
            out.extend_from_slice(&bytes[1..]);
        } else {
            out.resize(fill, b'0');
            out.extend_from_slice(bytes);
        }
    } else {
        out.resize(fill, b' ');
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

fn sprintf(c: &mut Call<'_>) -> MataResult<Vec<u8>> {
    if c.n() == 0 {
        return Err(MataError::runtime(
            RC_ARGS,
            format!("{}: format required", c.what()),
        ));
    }
    // The format and the texts it shows end at a zero byte.
    let fmt = c.str_bytes(0)?;
    let fb = before_nul(fmt.as_bytes());
    let mut out = Vec::new();
    let mut next = 1;
    let mut i = 0;
    while i < fb.len() {
        let b = fb[i];
        if b == b'\\' && i + 1 < fb.len() {
            match fb[i + 1] {
                b'n' => push_bytes_fallible(&mut out, b"\n")?,
                b't' => push_bytes_fallible(&mut out, b"\t")?,
                b'r' => push_bytes_fallible(&mut out, b"\r")?,
                b'\\' => push_bytes_fallible(&mut out, b"\\")?,
                other => push_bytes_fallible(&mut out, &[b'\\', other])?,
            }
            i += 2;
            continue;
        }
        if b != b'%' {
            push_bytes_fallible(&mut out, &[b])?;
            i += 1;
            continue;
        }
        if fb.get(i + 1) == Some(&b'%') {
            push_bytes_fallible(&mut out, b"%")?;
            i += 2;
            continue;
        }
        // %[flags][width][.precision]conv[c]
        let mut j = i + 1;
        let mut spec = Spec {
            left: false,
            center: false,
            zero: false,
            plus: false,
            width: None,
            precision: None,
            comma: false,
            conv: ' ',
        };
        while j < fb.len() && matches!(fb[j], b'-' | b'~' | b'0' | b'+') {
            match fb[j] {
                b'-' => spec.left = true,
                b'~' => spec.center = true,
                b'0' => spec.zero = true,
                _ => spec.plus = true,
            }
            j += 1;
        }
        let w_start = j;
        while j < fb.len() && fb[j].is_ascii_digit() {
            j += 1;
        }
        if j > w_start {
            let w_str = std::str::from_utf8(&fb[w_start..j]).expect("ascii digits");
            spec.width = Some(
                w_str
                    .parse::<usize>()
                    .map_err(|_| MataError::runtime(3900, "sprintf(): out of memory"))?,
            );
        }
        if j < fb.len() && fb[j] == b'.' {
            j += 1;
            let p_start = j;
            while j < fb.len() && fb[j].is_ascii_digit() {
                j += 1;
            }
            let p_str = std::str::from_utf8(&fb[p_start..j]).expect("ascii digits");
            spec.precision = Some(p_str.parse().unwrap_or(0));
        }
        let Some(&conv_b) = fb.get(j) else {
            return Err(MataError::runtime(
                3300,
                format!("{}: invalid format", c.what()),
            ));
        };
        let conv = char::from(conv_b);
        spec.conv = conv;
        j += 1;
        let ufmt = if conv == 'u' && spec.precision.is_none() && !spec.plus {
            if fb.get(j) == Some(&b's') {
                j += 1;
                UnicodeFmt::Chars
            } else if fb.get(j) == Some(&b'd') && fb.get(j + 1) == Some(&b's') {
                j += 2;
                UnicodeFmt::Display
            } else {
                UnicodeFmt::None
            }
        } else {
            UnicodeFmt::None
        };
        if matches!(conv, 'f' | 'g') && fb.get(j) == Some(&b'c') {
            spec.comma = true;
            j += 1;
        }
        let chunk: Vec<u8> = match conv {
            's' => {
                let arg = next;
                next += 1;
                let s = match &*c.value(arg)? {
                    MataValue::StringMatrix(m) if m.is_scalar() => m.as_slice()[0].clone(),
                    MataValue::StringMatrix(_) => return Err(scalar_required(&c.what())),
                    _ => return Err(string_required(&c.what())),
                };
                let raw = before_nul(s.as_bytes());
                let sliced = match spec.precision {
                    Some(p) if p < raw.len() => &raw[..p],
                    _ => raw,
                };
                pad_bytes(sliced, sliced.len(), &spec, false, false)?
            }
            'u' if ufmt != UnicodeFmt::None => {
                let arg = next;
                next += 1;
                let s = match &*c.value(arg)? {
                    MataValue::StringMatrix(m) if m.is_scalar() => m.as_slice()[0].clone(),
                    MataValue::StringMatrix(_) => return Err(scalar_required(&c.what())),
                    _ => return Err(string_required(&c.what())),
                };
                let raw = before_nul(s.as_bytes());
                let measured = match ufmt {
                    UnicodeFmt::Chars => count_utf8_units(raw),
                    UnicodeFmt::Display => count_display_cols(raw),
                    UnicodeFmt::None => unreachable!(),
                };
                pad_bytes(raw, measured, &spec, true, false)?
            }
            'f' | 'g' | 'e' => {
                let arg = next;
                next += 1;
                let x = match &*c.value(arg)? {
                    MataValue::RealMatrix(m) if m.is_scalar() => m.as_slice()[0],
                    MataValue::RealMatrix(_) => return Err(scalar_required(&c.what())),
                    _ => return Err(real_required(&c.what())),
                };
                let num = format_number(&**c.host.borrow(), x, &spec);
                let raw = num.as_bytes();
                pad_bytes(raw, raw.len(), &spec, false, true)?
            }
            _ => {
                return Err(MataError::runtime(
                    3302,
                    format!("{}: invalid %{conv} format", c.what()),
                ));
            }
        };
        push_bytes_fallible(&mut out, &chunk)?;
        i = j;
    }
    if next < c.n() {
        let message = format!("{}: more arguments than the format shows", c.what());
        return Err(MataError::runtime(RC_ARGS, message));
    }
    Ok(out)
}

fn format_number(host: &dyn MataHost, x: MataReal, spec: &Spec) -> String {
    if let Some(tag) = x.missing_tag() {
        return tag.as_str().to_string();
    }
    // Without the sign of a zero.
    let v = x.to_stata_double() + 0.0;
    let comma = if spec.comma { "c" } else { "" };
    let text = match (spec.conv, spec.precision) {
        ('f', Some(p)) if !spec.comma => format!("{v:.p$}"),
        ('f' | 'g', None) => format_with(host, x, &format!("%11.0g{comma}")),
        ('e', None) => format_with(host, x, "%10.4e"),
        (conv, p) => {
            let w = spec.width.unwrap_or(0).max(1);
            format_with(host, x, &format!("%{w}.{}{conv}{comma}", p.unwrap_or(0)))
        }
    };
    if spec.plus && v >= 0.0 {
        format!("+{text}")
    } else {
        text
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers: associative arrays
// ---------------------------------------------------------------------------------------------

fn assoc_ref(v: &MataValue) -> MataResult<&AssocArray> {
    v.as_assoc_array().ok_or_else(|| {
        MataError::type_mismatch(format!("{} found where asarray required", v.type_name()))
    })
}

fn assoc_mut(v: &mut MataValue) -> MataResult<&mut AssocArray> {
    match v {
        MataValue::AssocArray(a) => Ok(a),
        other => Err(MataError::type_mismatch(format!(
            "{} found where asarray required",
            other.type_name()
        ))),
    }
}

fn assoc_key(c: &Call<'_>) -> MataResult<AssocKey> {
    let key_type = assoc_ref(c.raw(0)?)?.key_type();
    let v = c.value(1)?;
    let atoms: Vec<AssocKeyAtom> = match (&*v, key_type) {
        (MataValue::StringMatrix(m), AssocKeyType::String) => m
            .as_slice()
            .iter()
            .map(|s| AssocKeyAtom::String(s.clone()))
            .collect(),
        (MataValue::RealMatrix(m), AssocKeyType::Real) => m
            .as_slice()
            .iter()
            .map(|x| AssocKeyAtom::Real(*x))
            .collect(),
        (MataValue::ComplexMatrix(m), AssocKeyType::Complex) => m
            .as_slice()
            .iter()
            .map(|x| AssocKeyAtom::Complex(*x))
            .collect(),
        (MataValue::RealMatrix(m), AssocKeyType::Complex) => m
            .as_slice()
            .iter()
            .map(|x| AssocKeyAtom::Complex(MataComplex::from_real(*x)))
            .collect(),
        (MataValue::Pointer(m), AssocKeyType::Pointer) => m
            .as_slice()
            .iter()
            .map(|p| AssocKeyAtom::Pointer(p.clone()))
            .collect(),
        _ => {
            return Err(MataError::type_mismatch(
                "asarray(): key has the wrong type",
            ));
        }
    };
    Ok(AssocKey::new(atoms))
}

fn assoc_keys(a: &AssocArray) -> MataResult<MataValue> {
    let keys = a.keys();
    let dim = a.key_dim();
    let n = keys.len();
    Ok(match a.key_type() {
        AssocKeyType::String => {
            let mut data = Vec::with_capacity(n * dim);
            for k in keys {
                for atom in k.atoms() {
                    data.push(match atom {
                        AssocKeyAtom::String(s) => s.clone(),
                        _ => MataString::new(),
                    });
                }
            }
            MataValue::StringMatrix(Matrix::from_vec(n, dim, data)?)
        }
        AssocKeyType::Real => {
            let mut data = Vec::with_capacity(n * dim);
            for k in keys {
                for atom in k.atoms() {
                    data.push(match atom {
                        AssocKeyAtom::Real(x) => *x,
                        _ => MataReal::MISSING,
                    });
                }
            }
            rv(Matrix::from_vec(n, dim, data)?)
        }
        AssocKeyType::Complex => {
            let mut data = Vec::with_capacity(n * dim);
            for k in keys {
                for atom in k.atoms() {
                    data.push(match atom {
                        AssocKeyAtom::Complex(x) => *x,
                        _ => MataComplex::MISSING,
                    });
                }
            }
            MataValue::ComplexMatrix(Matrix::from_vec(n, dim, data)?)
        }
        AssocKeyType::Pointer => {
            let mut data = Vec::with_capacity(n * dim);
            for k in keys {
                for atom in k.atoms() {
                    data.push(match atom {
                        AssocKeyAtom::Pointer(p) => p.clone(),
                        _ => MataPointer::Null,
                    });
                }
            }
            MataValue::Pointer(Matrix::from_vec(n, dim, data)?)
        }
    })
}

// ---------------------------------------------------------------------------------------------
// Helpers: linear algebra wrappers
// ---------------------------------------------------------------------------------------------

/// A numerical rank as a Mata value (`.` when the input had missing values).
fn rank_value(r: Option<usize>) -> MataValue {
    rs(r.map_or(f64::NAN, |r| r as f64))
}

/// `f(A [, tol])`.
fn unary_linalg(
    c: &mut Call<'_>,
    f: fn(&RealMatrix, Option<f64>) -> MataResult<RealMatrix>,
) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let tol = c.opt_f64(1)?;
    Ok(rv(f(&*c.real(0)?, tol)?))
}

/// `_f(A [, tol])`: `A` is replaced by the result.
fn inplace_linalg(
    c: &mut Call<'_>,
    f: fn(&RealMatrix, Option<f64>) -> MataResult<RealMatrix>,
) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let tol = c.opt_f64(1)?;
    let m = f(&*c.real(0)?, tol)?;
    c.set(0, rv(m))?;
    Ok(MataValue::Void)
}

/// `f(A, B [, tol])`.
fn binary_linalg(
    c: &mut Call<'_>,
    f: fn(&RealMatrix, &RealMatrix, Option<f64>) -> MataResult<RealMatrix>,
) -> MataResult<MataValue> {
    c.arity(2, 3)?;
    let tol = c.opt_f64(2)?;
    Ok(rv(f(&*c.real(0)?, &*c.real(1)?, tol)?))
}

/// `_f(A, B [, tol])`: `B` is replaced by the solution and `A` is destroyed (`0 x 0`, as in
/// Stata 19.5's `_lusolve()` and `_cholsolve()`).
fn inplace_binary_linalg(
    c: &mut Call<'_>,
    f: fn(&RealMatrix, &RealMatrix, Option<f64>) -> MataResult<RealMatrix>,
) -> MataResult<MataValue> {
    c.arity(2, 3)?;
    let tol = c.opt_f64(2)?;
    let x = f(&*c.real(0)?, &*c.real(1)?, tol)?;
    c.set(1, rv(x))?;
    c.set(0, rv(Matrix::default()))?;
    Ok(MataValue::Void)
}

/// `f(A, B, tol)` returning the solution and its rank (`None` = missing).
type RankedSolver =
    fn(&RealMatrix, &RealMatrix, Option<f64>) -> MataResult<(RealMatrix, Option<usize>)>;

/// A solver with a rank output: `f(A, B [, rank [, tol]])`.
fn ranked_solve(c: &mut Call<'_>, f: RankedSolver) -> MataResult<MataValue> {
    c.arity(2, 4)?;
    let tol = c.opt_f64(3)?;
    let (x, r) = f(&*c.real(0)?, &*c.real(1)?, tol)?;
    if c.has(2) {
        c.set(2, rank_value(r))?;
    }
    Ok(rv(x))
}

/// Thin-SVD outputs `(U, s, Vt)`; all missing (`m x k`, `k x 1`, `k x n`) with missing input.
fn thin_svd_outputs(
    a: &RealMatrix,
    what: &str,
) -> MataResult<(RealMatrix, RealMatrix, RealMatrix)> {
    let (m, n) = a.shape();
    if m < n {
        return Err(MataError::Conformability(format!(
            "{what}: rows(A) < cols(A) ({m} x {n})"
        )));
    }
    let k = m.min(n);
    Ok(match linalg::svd_thin(a)? {
        Some((u, s, v)) => (
            linalg::from_faer(u.as_ref())?,
            Matrix::col_vector(s.into_iter().map(MataReal::new).collect()),
            linalg::from_faer(v.as_ref())?.try_transpose()?,
        ),
        None => (
            linalg::missing_matrix(m, k)?,
            linalg::missing_matrix(k, 1)?,
            linalg::missing_matrix(k, n)?,
        ),
    })
}

/// Full-SVD outputs `(U, s, Vt)`; all missing (`m x m`, `k x 1`, `n x n`) with missing input.
fn full_svd_outputs(a: &RealMatrix) -> MataResult<(RealMatrix, RealMatrix, RealMatrix)> {
    let (m, n) = a.shape();
    let k = m.min(n);
    Ok(match linalg::svd_full(a)? {
        Some((u, s, v)) => (
            linalg::from_faer(u.as_ref())?,
            Matrix::col_vector(s.into_iter().map(MataReal::new).collect()),
            linalg::from_faer(v.as_ref())?.try_transpose()?,
        ),
        None => (
            linalg::missing_matrix(m, m)?,
            linalg::missing_matrix(k, 1)?,
            linalg::missing_matrix(n, n)?,
        ),
    })
}

/// `trace(A)`, `trace(A, B)` (`trace(AB)`), `trace(A, B, t)` (`t != 0`: `trace(A'B)`).
fn b_trace(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(1, 3)?;
    let complex_arg = |v: &MataValue| matches!(v, MataValue::ComplexMatrix(_));
    // The transpose flag must be real (Stata 19.5: `r(3253)`).
    if c.has(2) && complex_arg(&*c.value(2)?) {
        return Err(real_required("trace()"));
    }
    if complex_arg(&*c.value(0)?) || (c.has(1) && complex_arg(&*c.value(1)?)) {
        return trace_complex(c);
    }
    let a = c.real(0)?.into_owned();
    let mut acc = MataReal::ZERO;
    let add = |acc: MataReal, x: MataReal, y: MataReal| {
        arith(acc, arith(x, y, |p, q| p * q), |p, q| p + q)
    };
    if !c.has(1) {
        if a.rows() != a.cols() {
            return Err(conformability("trace()"));
        }
        let n = a.rows();
        for i in 0..n {
            acc = arith(acc, a.as_slice()[i * n + i], |p, q| p + q);
        }
        return Ok(rv(Matrix::scalar(acc)));
    }
    let b = c.real(1)?.into_owned();
    let transposed = c.flag(2, false)?;
    let (m, n) = a.shape();
    if transposed {
        // trace(A'B) = sum_ij A[i,j] B[i,j]
        if a.shape() != b.shape() {
            return Err(conformability("trace()"));
        }
        for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
            acc = add(acc, *x, *y);
        }
    } else {
        // trace(AB) = sum_ij A[i,j] B[j,i]
        if b.rows() != n || b.cols() != m {
            return Err(conformability("trace()"));
        }
        for i in 0..m {
            for j in 0..n {
                acc = add(acc, a.as_slice()[i * n + j], b.as_slice()[j * m + i]);
            }
        }
    }
    Ok(rv(Matrix::scalar(acc)))
}

/// [`b_trace`] when `A` or `B` is complex (a real operand is promoted). Stata 19.5 returns a
/// complex scalar, `A'` in `trace(A, B, 1)` is the conjugate transpose, and a trace over no
/// elements is the real `0`.
fn trace_complex(c: &mut Call<'_>) -> MataResult<MataValue> {
    use crate::vm::{c_add, c_mul, try_complex_of};
    let complex = |c: &Call<'_>, i: usize| -> MataResult<ComplexMatrix> {
        let v = c.value(i)?;
        try_complex_of(&v)?
            .map(Cow::into_owned)
            .ok_or_else(|| MataError::type_mismatch(format!("trace(): {} found", v.type_name())))
    };
    let a = complex(c, 0)?;
    let mut acc = MataComplex::from_real(MataReal::ZERO);
    let terms;
    if !c.has(1) {
        if a.rows() != a.cols() {
            return Err(conformability("trace()"));
        }
        let n = a.rows();
        for i in 0..n {
            acc = c_add(acc, a.as_slice()[i * n + i]);
        }
        terms = n;
    } else {
        let b = complex(c, 1)?;
        let transposed = c.flag(2, false)?;
        let (m, n) = a.shape();
        if transposed {
            // trace(A'B) = sum_ij conj(A[i,j]) B[i,j]
            if a.shape() != b.shape() {
                return Err(conformability("trace()"));
            }
            for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                let conj =
                    MataComplex::from_parts(x.re, x.im.value().map_or(x.im, |v| MataReal::new(-v)));
                acc = c_add(acc, c_mul(conj, *y));
            }
        } else {
            // trace(AB) = sum_ij A[i,j] B[j,i]
            if b.rows() != n || b.cols() != m {
                return Err(conformability("trace()"));
            }
            for i in 0..m {
                for j in 0..n {
                    acc = c_add(acc, c_mul(a.as_slice()[i * n + j], b.as_slice()[j * m + i]));
                }
            }
        }
        terms = m * n;
    }
    if terms == 0 {
        return Ok(rv(Matrix::scalar(MataReal::ZERO)));
    }
    Ok(MataValue::ComplexMatrix(Matrix::scalar(acc)))
}

// ---------------------------------------------------------------------------------------------
// Helpers: Stata interface
// ---------------------------------------------------------------------------------------------

/// Decode Mata's observation argument `i` against `nobs` observations:
///
/// - `.` is every observation; any other scalar `k` is the one-observation range `(k, k)`;
/// - a column vector lists observations (a `.` element lists all of them);
/// - a `k x 2` matrix holds inclusive `(first, last)` ranges, where `.` at either end is the
///   last observation, `(a, a - 1)` selects nothing and a more reversed range is `r(3300)`;
/// - any other shape (a row vector longer than 2, `0 x 0`, `1 x 0`) is `r(3203)`.
///
/// Numbers are truncated; ones outside `1..=nobs` are rejected (`r(3300)`) by the host.
fn obs_spec(v: &MataValue, nobs: usize) -> MataResult<ObsSpec> {
    let MataValue::RealMatrix(m) = v else {
        return Err(real_required("observation subscript"));
    };
    // Negative and fractional numbers truncate toward zero; zero is out of range.
    let num = |x: MataReal| -> usize { x.value().map_or(0, |f| f.trunc().max(0.0) as usize) };
    if m.is_scalar() {
        let x = m.as_slice()[0];
        if x.is_missing() {
            return Ok(ObsSpec::All);
        }
        let k = num(x);
        return Ok(ObsSpec::Ranges(vec![(k, k)]));
    }
    match m.cols() {
        1 => {
            let mut list = Vec::with_capacity(m.rows());
            for &x in m.as_slice() {
                if x.is_missing() {
                    list.extend(1..=nobs);
                } else {
                    list.push(num(x));
                }
            }
            Ok(ObsSpec::List(list))
        }
        2 => {
            let end = |x: MataReal| if x.is_missing() { nobs } else { num(x) };
            Ok(ObsSpec::Ranges(
                (0..m.rows())
                    .map(|r| (end(m.as_slice()[r * 2]), end(m.as_slice()[r * 2 + 1])))
                    .collect(),
            ))
        }
        _ => Err(MataError::runtime(
            crate::vm::RC_COLVECTOR_REQUIRED,
            "observation subscript must be a column vector or k x 2 matrix",
        )),
    }
}

fn var_spec(v: &MataValue, nvar: usize) -> MataResult<VarSpec> {
    match v {
        MataValue::StringMatrix(m) => Ok(VarSpec::Names(
            m.as_slice()
                .iter()
                .map(|s| s.to_str_lossy().into_owned())
                .collect(),
        )),
        MataValue::RealMatrix(m) => {
            if m.is_scalar() && m.as_slice()[0].is_missing() {
                return Ok(VarSpec::Indices((1..=nvar).collect()));
            }
            Ok(VarSpec::Indices(
                m.as_slice()
                    .iter()
                    .map(|x| match x.value() {
                        Some(f) if f >= 1.0 => Ok(f.trunc() as usize),
                        _ => Err(MataError::IndexOutOfBounds(format!("variable {x:?}"))),
                    })
                    .collect::<MataResult<_>>()?,
            ))
        }
        _ => Err(MataError::type_mismatch(
            "variable subscript must be real or string",
        )),
    }
}

/// Decode `selectvar`. A real is a variable number (truncated); `.` selects every
/// observation and `0` drops observations with missing values, except in `st_store` /
/// `st_sstore` (`store`), where `0` is not a variable number. Negative numbers, `0` in a
/// store, and numbers beyond the last variable are `r(3300)`, rejected before any data are
/// read or written.
fn select_spec(v: &MataValue, store: bool, nvar: usize) -> MataResult<Option<SelectVar>> {
    match v {
        MataValue::StringMatrix(m) if m.is_scalar() => {
            let text = m.as_slice()[0].to_str_lossy();
            let s = text.trim();
            Ok(if s.is_empty() {
                None
            } else {
                Some(SelectVar::Name(s.to_string()))
            })
        }
        MataValue::RealMatrix(m) if m.is_scalar() => {
            let Some(x) = m.as_slice()[0].value() else {
                return Ok(None);
            };
            if x < 0.0 {
                return Err(range_error("selectvar"));
            }
            let k = x.trunc();
            if k == 0.0 {
                if store {
                    return Err(range_error("selectvar"));
                }
                return Ok(Some(SelectVar::ExcludeMissing));
            }
            if k > nvar as f64 {
                return Err(range_error("selectvar"));
            }
            Ok(Some(SelectVar::Index(k as usize)))
        }
        _ => Err(scalar_required("selectvar")),
    }
}

/// `(i, j [, selectvar])` starting at argument `first`.
fn data_specs(c: &Call<'_>, first: usize) -> MataResult<(ObsSpec, VarSpec, Option<SelectVar>)> {
    let nvar = c.host.borrow().st_nvar();
    let nobs = c.host.borrow().st_nobs();
    let obs = obs_spec(&*c.value(first)?, nobs)?;
    let vars = var_spec(&*c.value(first + 1)?, nvar)?;
    let sel = if c.has(first + 2) {
        select_spec(&*c.value(first + 2)?, false, nvar)?
    } else {
        None
    };
    Ok((obs, vars, sel))
}

/// The observation and the variable of `st_data(i, j)` and the like where they mean one cell: whole
/// numbers in the data, or the name of a variable, which holds strings if `is_string`. None leaves
/// the call, and every error in it, to the general way.
fn one_cell(c: &Call<'_>, is_string: bool) -> Option<(MataReal, MataReal)> {
    let host = c.host.borrow();
    let is_within = |x: MataReal, n: usize| {
        let x = x.value();
        x.is_some_and(|x| (1.0..=n as f64).contains(&x) && x.fract() == 0.0)
    };
    let MataValue::RealMatrix(obs) = c.raw(0).ok()? else {
        return None;
    };
    let obs = obs.as_scalar_copy()?;
    if !is_within(obs, host.st_nobs()) {
        return None;
    }
    let var = match c.raw(1).ok()? {
        MataValue::RealMatrix(var) => var.as_scalar_copy()?.value()? as usize,
        MataValue::StringMatrix(name) if name.is_scalar() => {
            let name = name.as_slice()[0].to_str_lossy();
            host.st_varindex(&name, false).ok()??
        }
        _ => return None,
    };
    let number = MataReal::new(var as f64);
    if !is_within(number, host.st_nvar()) {
        return None;
    }
    let var = VarRef::Index(var);
    let has_kind = if is_string {
        host.st_isstrvar(&var)
    } else {
        host.st_isnumvar(&var)
    };
    has_kind.ok()?.then_some((obs, number))
}

/// `(i, j, [selectvar,] X)`.
fn store_specs(c: &Call<'_>) -> MataResult<(ObsSpec, VarSpec, Option<SelectVar>)> {
    let nvar = c.host.borrow().st_nvar();
    let nobs = c.host.borrow().st_nobs();
    let obs = obs_spec(&*c.value(0)?, nobs)?;
    let vars = var_spec(&*c.value(1)?, nvar)?;
    let sel = if c.n() == 4 {
        select_spec(&*c.value(2)?, true, nvar)?
    } else {
        None
    };
    Ok((obs, vars, sel))
}

/// StataNow/SE 19.5 argument validation precedence for `_st_data`/`_st_sdata`/`_st_store`/
/// `_st_sstore`: reject views across all arguments first (`r(3103)`), then non-scalar shapes
/// across all arguments (`r(3204)`), then element type mismatches left-to-right (`r(3253)` real
/// required or `r(3254)` string required).
#[cold]
fn underscore_st_arg_error(c: &Call<'_>, expect_real: &[bool]) -> MataError {
    for idx in 0..expect_real.len() {
        match c.raw(idx) {
            Ok(MataValue::View(_)) => {
                return MataError::runtime(
                    3103,
                    format!("{}: view found where array required", c.what()),
                );
            }
            Err(e) => return e,
            Ok(_) => {}
        }
    }
    for idx in 0..expect_real.len() {
        match c.raw(idx) {
            Ok(v) if v.shape() != (1, 1) => return scalar_required(&c.what()),
            Err(e) => return e,
            Ok(_) => {}
        }
    }
    for (idx, &want_real) in expect_real.iter().enumerate() {
        match c.raw(idx) {
            Ok(MataValue::RealMatrix(_)) if want_real => {}
            Ok(MataValue::StringMatrix(_)) if !want_real => {}
            Ok(_) => {
                return if want_real {
                    real_required(&c.what())
                } else {
                    string_required(&c.what())
                };
            }
            Err(e) => return e,
        }
    }
    unreachable!("underscore_st_arg_error called when all scalar arguments matched")
}

/// Decode an `st_subview()` row (`rows`) or column selector against `dim` view rows/columns:
/// `.` keeps all; a scalar or one range keeps a contiguous run; rows take a column-vector
/// list or `k x 2` ranges, columns a row-vector list or `2 x k` ranges (`.` at a range end
/// is the last row/column; a reversed range selects nothing). The flag marks a contiguous
/// row selector (a scalar or a single range). Out-of-range indices are `r(3301)`.
fn subview_selector(
    v: &MataValue,
    dim: usize,
    rows: bool,
) -> MataResult<(Option<Vec<usize>>, bool)> {
    let MataValue::RealMatrix(m) = v else {
        return Err(real_required("st_subview()"));
    };
    let index = |x: MataReal| -> MataResult<usize> {
        let k = x.value().map_or(dim as f64, f64::trunc);
        if k < 1.0 || k > dim as f64 {
            return Err(MataError::IndexOutOfBounds(format!("{k} of {dim}")));
        }
        Ok(k as usize - 1)
    };
    if m.is_scalar() {
        if m.as_slice()[0].is_missing() {
            return Ok((None, true));
        }
        return Ok((Some(vec![index(m.as_slice()[0])?]), true));
    }
    let (list_shape, range_count) = if rows {
        (m.cols() == 1, (m.cols() == 2).then_some(m.rows()))
    } else {
        (m.rows() == 1, (m.rows() == 2).then_some(m.cols()))
    };
    if list_shape {
        let mut out = Vec::with_capacity(m.len());
        for &x in m.as_slice() {
            if x.is_missing() {
                out.extend(0..dim);
            } else {
                out.push(index(x)?);
            }
        }
        return Ok((Some(out), false));
    }
    let Some(count) = range_count else {
        return Err(MataError::runtime(
            if rows {
                crate::vm::RC_COLVECTOR_REQUIRED
            } else {
                crate::vm::RC_ROWVECTOR_REQUIRED
            },
            "st_subview(): invalid selector",
        ));
    };
    let mut out = Vec::new();
    for k in 0..count {
        let (a, b) = if rows {
            (m.as_slice()[k * 2], m.as_slice()[k * 2 + 1])
        } else {
            (m.as_slice()[k], m.as_slice()[count + k])
        };
        let (a, b) = (index(a)?, index(b)?);
        if a <= b {
            out.extend(a..=b);
        }
    }
    Ok((Some(out), count == 1))
}

fn view_arg(v: &MataValue) -> MataResult<&ViewHandle> {
    v.as_view().ok_or_else(|| {
        MataError::type_mismatch(format!("{} found where view required", v.type_name()))
    })
}

fn var_ref(c: &Call<'_>, i: usize) -> MataResult<VarRef> {
    match &*c.value(i)? {
        MataValue::StringMatrix(m) if m.is_scalar() => {
            Ok(VarRef::Name(m.as_slice()[0].to_str_lossy().into_owned()))
        }
        MataValue::RealMatrix(m) if m.is_scalar() => match m.as_slice()[0].value() {
            Some(k) if k >= 1.0 => Ok(VarRef::Index(k.trunc() as usize)),
            _ => Err(range_error(&c.what())),
        },
        _ => Err(scalar_required(&c.what())),
    }
}

fn varindex(c: &mut Call<'_>, strict: bool) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let names = c.string(0)?.into_owned();
    let abbrev = c.flag(1, false)?;
    let mut out = Vec::with_capacity(names.len());
    for name in names.as_slice() {
        match c.host_mut().st_varindex(&name.to_str_lossy(), abbrev)? {
            Some(k) => out.push(MataReal::new(k as f64)),
            None if strict => {
                return Err(MataError::runtime(
                    RC_NO_VARIABLE,
                    format!("variable {name} not found"),
                ));
            }
            None => out.push(MataReal::MISSING),
        }
    }
    Ok(rv(Matrix::from_vec(names.rows(), names.cols(), out)?))
}

fn stripe(c: &mut Call<'_>, rows: bool) -> MataResult<MataValue> {
    c.arity(1, 2)?;
    let name = c.str_scalar(0)?;
    if c.has(1) {
        let s = c.string(1)?.into_owned();
        let pairs: Option<Vec<(String, String)>> = if s.is_empty() {
            None
        } else {
            if s.cols() != 2 {
                return Err(conformability("stripe must be k x 2"));
            }
            Some(
                (0..s.rows())
                    .map(|r| {
                        (
                            s.as_slice()[r * 2].to_str_lossy().into_owned(),
                            s.as_slice()[r * 2 + 1].to_str_lossy().into_owned(),
                        )
                    })
                    .collect(),
            )
        };
        if rows {
            c.host_mut()
                .st_matrixrowstripe_set(&name, pairs.as_deref())?;
        } else {
            c.host_mut()
                .st_matrixcolstripe_set(&name, pairs.as_deref())?;
        }
        return Ok(MataValue::Void);
    }
    let got = if rows {
        c.host_mut().st_matrixrowstripe(&name)?
    } else {
        c.host_mut().st_matrixcolstripe(&name)?
    };
    let pairs = got.unwrap_or_default();
    let mut data = Vec::with_capacity(pairs.len() * 2);
    for (eq, nm) in &pairs {
        data.push(MataString::from(eq));
        data.push(MataString::from(nm));
    }
    Ok(MataValue::StringMatrix(Matrix::from_vec(
        pairs.len(),
        2,
        data,
    )?))
}

/// `collate(X, p)`: return a copy of matrix `X` with rows selected by real colvector `p`
/// (equivalent to `X[p, .]` with `real colvector` enforcement on `p`; missing entries in `p`
/// expand to all rows `1..=rows(X)`, fractional values truncate, views allowed).
fn b_collate(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(2, 2)?;
    let p_val = c.value(1)?;
    if p_val.shape().1 != 1 {
        return Err(MataError::TypeMismatch {
            rc: 3203,
            message: "collate(): colvector required".into(),
        });
    }
    let MataValue::RealMatrix(p) = p_val.as_ref() else {
        return Err(MataError::TypeMismatch {
            rc: 3253,
            message: "collate(): real colvector required".into(),
        });
    };
    if p.is_empty() {
        return Err(MataError::runtime(3301, "collate(): subscript invalid"));
    }
    let x = c.value(0)?.into_owned();
    let n_rows = x.shape().0;
    let mut indices = Vec::with_capacity(p.rows());
    for cell in p.as_slice() {
        match cell.value() {
            None => indices.extend(0..n_rows),
            Some(v) if v >= 1.0 && v <= n_rows as f64 => {
                indices.push((v.trunc() as usize) - 1);
            }
            Some(_) => {
                return Err(MataError::runtime(3301, "collate(): subscript invalid"));
            }
        }
    }
    if matches!(x, MataValue::AssocArray(_)) && indices.len() == 1 {
        return Ok(x);
    }
    crate::vm::select_value(&x, Some(&indices), None)
}

/// `_collate(X, p)`: permute rows of non-view matrix `X` in place according to real colvector
/// permutation `p` (bijection on `1..=rows(X)` after truncation). Black-box StataNow/SE 19.5
/// error precedence:
/// 1. View on either argument -> `r(3103)`
/// 2. Non-real `p` -> `r(3253)`
/// 3. Non-colvector `p` (`cols(p) != 1`) -> `r(3203)`
/// 4. Conformability (`rows(p) != rows(X)`) -> `r(3200)`
/// 5. Missing or out-of-range (after truncation) element of `p` -> `r(3300)`
/// 6. Duplicate element in `p` -> `r(3303)` (`X` left unmodified on any error)
pub(super) fn b_collate_in_place(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(2, 2)?;
    if matches!(c.raw(0)?, MataValue::View(_)) || matches!(c.raw(1)?, MataValue::View(_)) {
        return Err(MataError::runtime(
            3103,
            "_collate(): view found where array required",
        ));
    }
    let MataValue::RealMatrix(p) = c.raw(1)? else {
        return Err(MataError::TypeMismatch {
            rc: 3253,
            message: "_collate(): real colvector required".into(),
        });
    };
    if p.cols() != 1 {
        return Err(MataError::TypeMismatch {
            rc: 3203,
            message: "_collate(): colvector required".into(),
        });
    }
    let x = c.raw(0)?.clone();
    let n_rows = x.shape().0;
    if p.rows() != n_rows {
        return Err(MataError::Conformability(
            "_collate(): conformability error".into(),
        ));
    }
    let mut perm = Vec::with_capacity(n_rows);
    for cell in p.as_slice() {
        match cell.value() {
            Some(v) if v >= 1.0 && v <= n_rows as f64 => {
                perm.push((v.trunc() as usize) - 1);
            }
            _ => {
                return Err(MataError::runtime(
                    3300,
                    "_collate(): argument out of range",
                ));
            }
        }
    }
    let mut seen = vec![false; n_rows];
    for &idx in &perm {
        if seen[idx] {
            return Err(MataError::runtime(
                3303,
                "_collate(): permutation vector invalid",
            ));
        }
        seen[idx] = true;
    }
    if matches!(x, MataValue::AssocArray(_)) {
        return Ok(MataValue::Void);
    }
    let permuted = crate::vm::select_value(&x, Some(&perm), None)?;
    c.set(0, permuted)?;
    Ok(MataValue::Void)
}

#[cfg(test)]
mod tests {
    use super::{
        Arg, Arguments, MataReal, MataValue, QuadSum, RealMatrix, all_builtins, call_builtin_entry,
        running_sums, rv,
    };
    use crate::vm::MataVm;
    use crate::vm::tests::{TestHost, run, scalar};

    /// Numbers that need no matrix give the bits that the built-in function gives for matrices.
    #[test]
    fn functions_of_real_scalars_are_the_built_in_functions() {
        let numbers = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            0.25,
            2.5,
            -2.5,
            3.0,
            7.3,
            1e-320,
            1e300,
            -1e300,
            1e17,
            4503599627370497.5,
            40.0,
            -40.0,
            710.0,
            -750.0,
            8.9e307,
        ];
        let missing = [".", ".a", ".z"].map(|name| {
            let mut vm = MataVm::new();
            let mut host = TestHost::default();
            let text = format!("st_matrix(\"m\", {name})");
            run(&mut vm, &mut host, &text).unwrap();
            let m = crate::MataHost::st_matrix(&host, "m").unwrap().unwrap();
            m.as_slice()[0]
        });
        let numbers: Vec<_> = (numbers.into_iter().map(MataReal::new))
            .chain(missing)
            .collect();
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let mut functions = 0;
        for entry in all_builtins() {
            use Arguments as A;
            for arguments in [A::One, A::Two, A::Joined, A::None] {
                let Some(function) = entry.of_reals[arguments as usize] else {
                    continue;
                };
                functions += 1;
                for &x in &numbers {
                    for &y in &numbers {
                        let scalar = |x| Arg::Temp(rv(RealMatrix::scalar(x)));
                        let (args, y) = match arguments {
                            Arguments::One => (vec![scalar(x)], None),
                            Arguments::Two => (vec![scalar(x), scalar(y)], Some(y)),
                            Arguments::None => (Vec::new(), None),
                            Arguments::Joined => {
                                let both = RealMatrix::from_vec(1, 2, vec![x, y]).unwrap();
                                (vec![Arg::Temp(rv(both))], Some(y))
                            }
                        };
                        let value = call_builtin_entry(&mut vm, &mut host, entry, &args).unwrap();
                        let MataValue::RealMatrix(value) = value else {
                            panic!("{}: no real matrix", entry.name);
                        };
                        let bits = |x: MataReal| x.to_stata_double().to_bits();
                        assert_eq!(
                            bits(function.call(x, y)),
                            bits(value.as_slice()[0]),
                            "{} of {x:?} and {y:?}, {arguments:?}",
                            entry.name
                        );
                    }
                }
            }
        }
        assert!(functions > 65, "{functions}");
    }

    fn eval(src: &str) -> f64 {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(&mut vm, &mut host, &format!("st_numscalar(\"r\", {src})"))
            .unwrap_or_else(|e| panic!("{src}: {e}"));
        scalar(&host, "r")
    }

    fn close(src: &str, want: f64) {
        let got = eval(src);
        assert!(
            (got - want).abs() <= 1e-12 * want.abs().max(1.0),
            "{src}: {got} vs {want}"
        );
    }

    #[test]
    fn strproper_of_plain_letters_is_the_one_of_all_letters() {
        use super::{UnicodeTransform::Proper, try_unicode_transform};
        let proper = |s: &[u8]| try_unicode_transform(s, Proper, "strproper()").unwrap();
        // Every plain character after every other one, and with `é` behind it the general way
        let mut s: Vec<u8> = (0..128)
            .flat_map(|a| (0..128).flat_map(move |b| [a, b]))
            .collect();
        let plain = proper(&s);
        s.extend("é".bytes());
        let general = proper(&s);
        assert_eq!(plain, general[..general.len() - 2]);
        assert_eq!(
            proper(b"mR. joHn o'neil-SMITH 2nd"),
            b"Mr. John O'Neil-Smith 2Nd"
        );
        assert_eq!(proper(b""), b"");
    }

    #[test]
    fn makesymmetric_takes_the_lower_triangle() {
        for n in [0usize, 1, 2, 7, 8, 9, 17, 40] {
            let cells = (0..n * n).map(|k| MataReal::new(k as f64)).collect();
            let m = RealMatrix::from_vec(n, n, cells).unwrap();
            let s = super::make_symmetric(&m).unwrap();
            for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
                let want = m.as_slice()[i.max(j) * n + i.min(j)];
                assert_eq!(s.as_slice()[i * n + j], want);
            }
        }
        let wide = RealMatrix::from_vec(1, 2, vec![MataReal::ONE; 2]).unwrap();
        assert_eq!(super::make_symmetric(&wide).unwrap_err().stata_rc(), 3205);
    }

    #[test]
    fn running_sums_match_the_textbook_loop() {
        let mut seed = 279_u64;
        let mut next = |bound: u64| {
            seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            (seed >> 33) % bound
        };
        let special = [
            MataReal::MISSING,
            MataReal::missing(crate::value::MissingTag::A),
            MataReal::new(8e307),
            MataReal::new(-8e307),
            MataReal::new(-0.0),
            MataReal::new(1e16),
        ];
        for n in [0_usize, 1, 2, 3, 7, 8, 9, 64, 1351] {
            for missing_share in [0, 1, 6] {
                let cells: Vec<MataReal> = (0..n)
                    .map(|_| {
                        if next(20) < missing_share {
                            special[next(6) as usize]
                        } else {
                            MataReal::new(next(1 << 30) as f64 / 7e7 - 7.0)
                        }
                    })
                    .collect();
                let m = RealMatrix::from_vec(n, 1, cells.clone()).unwrap();
                for (strict, quad) in [(false, false), (false, true), (true, false), (true, true)] {
                    let (mut sum, mut comp, mut stuck) = (0.0_f64, 0.0_f64, false);
                    let mut want = Vec::new();
                    for x in &cells {
                        if let Some(v) = x.value() {
                            let t = sum + v;
                            if quad {
                                comp += if sum.abs() >= v.abs() {
                                    (sum - t) + v
                                } else {
                                    (v - t) + sum
                                };
                            }
                            sum = t;
                        } else {
                            stuck |= strict;
                        }
                        let total = if quad { sum + comp } else { sum };
                        want.push(if stuck {
                            MataReal::MISSING
                        } else {
                            MataReal::new(total)
                        });
                    }
                    let mut got = vec![MataReal::ONE; n];
                    let missing = if quad {
                        let add = |mut acc: QuadSum, v| {
                            acc.add(v);
                            acc
                        };
                        running_sums(&m, &mut got, strict, add, QuadSum::value)
                    } else {
                        running_sums(&m, &mut got, strict, |acc: f64, v| acc + v, |acc| acc)
                    };
                    let bits = |v: &[MataReal]| -> Vec<u64> {
                        v.iter().map(|x| x.to_stata_double().to_bits()).collect()
                    };
                    assert_eq!(bits(&got), bits(&want), "n={n} strict={strict} quad={quad}");
                    assert_eq!(missing, want.iter().any(|x| x.is_missing()));
                }
            }
        }
    }

    #[test]
    fn reductions_and_missing_rules() {
        close("sum((1, ., 3 \\ .a, 5, 6))", 15.0);
        close("sum(J(0, 0, .))", 0.0);
        close("quadsum((1e16, 1, -1e16))", 1.0);
        close("max((1, ., 3))", 3.0);
        close("rows(colsum(J(0, 3, .)))", 1.0);
        close("missing((1, ., .a))", 2.0);
        close("mean((1 \\ 2 \\ .))", 1.5);
        close("variance((1 \\ 2 \\ 3))", 1.0);
    }

    #[test]
    fn distributions_match_stata_probes() {
        close("normal(1.96)", 0.975_002_104_851_779_6);
        close("invnormal(.975)", 1.959_963_984_540_053_6);
        close("ttail(10, 2)", 0.036_694_017_385_370_196);
        close("invttail(10, .05)", 1.812_461_122_811_677_4);
        close("Ftail(2, 10, 3)", 0.095_367_431_640_624_97);
        close("chi2tail(3, 7.8)", 0.050_331_097_859_853_25);
        close("normalden(.5)", 0.352_065_326_764_299_47);
        close("lnfactorial(5)", 4.787_491_742_782_046);
        close("round(-2.5)", -2.0);
        close("mod(-7, 3)", 2.0);
        close("comb(10, 3)", 120.0);
    }

    #[test]
    fn sorting_selection_and_panels() {
        close("order((3 \\ 1 \\ 2), 1)[1]", 2.0);
        close("sort((3, 1 \\ 1, 2 \\ 2, 3), -1)[1, 2]", 1.0);
        close("rows(uniqrows((1 \\ 2 \\ 1 \\ 3)))", 3.0);
        close("uniqrows((1 \\ 2 \\ 1), 1)[1, 2]", 2.0);
        close("rows(select((1 \\ 2 \\ 3), (1 \\ 0 \\ 1)))", 2.0);
        close("panelsetup((1 \\ 1 \\ 2 \\ 3 \\ 3), 1)[3, 1]", 4.0);
        close("panelstats(panelsetup((1 \\ 1 \\ 2 \\ 3 \\ 3), 1))[4]", 2.0);
        close("invorder((3, 1, 2))[1]", 2.0);
    }

    #[test]
    fn strings_and_formatting() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(
            &mut vm,
            &mut host,
            r#"
t = tokens(`"a "b c" d+e"', " +")
st_numscalar("nt", cols(t))
st_strscalar("t2", t[2])
t_nosp = tokens(`"a "b c" d+e"', "+")
st_numscalar("nt_nosp", cols(t_nosp))
st_strscalar("t_nosp1", t_nosp[1])
st_strscalar("sub", substr("abcdef", -2, .))
st_strscalar("sp", sprintf("%4.0f|%-4s|%~5s|%5.2f", 2.5, "ab", "x", 3.14159))
st_strscalar("nm", strtoname("1 a-b"))
st_numscalar("sr", strtoreal(" 12.5 "))
st_numscalar("bad", strtoreal("abc"))
A = asarray_create()
asarray(A, "k", 42)
st_numscalar("aa", asarray(A, "k"))
st_numscalar("ac", asarray_contains(A, "zz"))
"#,
        )
        .unwrap();
        assert_eq!(scalar(&host, "nt"), 5.0);
        assert_eq!(host.strscalars["t2"], "b c");
        assert_eq!(scalar(&host, "nt_nosp"), 3.0);
        assert_eq!(host.strscalars["t_nosp1"], "a \"b c\" d");
        assert_eq!(host.strscalars["sub"], "ef");
        assert_eq!(host.strscalars["sp"], "   2|ab  |  x  | 3.14");
        assert_eq!(host.strscalars["nm"], "_1_a_b");
        assert_eq!(scalar(&host, "sr"), 12.5);
        assert!(host.scalars["bad"].is_missing());
        assert_eq!(scalar(&host, "aa"), 42.0);
        assert_eq!(scalar(&host, "ac"), 0.0);
    }

    #[test]
    fn output_arguments_write_into_caller_slots() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(
            &mut vm,
            &mut host,
            r#"
A = (4, 2 \ 2, 3)
X = .
L = .
symeigensystem(A, X, L)
st_numscalar("l1", L[1])
st_numscalar("rec", mreldif(X * diag(L) * X', A))
U = .; s = .; Vt = .
svd(A, U, s, Vt)
st_numscalar("srec", mreldif(U * diag(s) * Vt, A))
B = (3 \ 1 \ 2)
_sort(B, 1)
st_numscalar("b1", B[1])
"#,
        )
        .unwrap();
        assert!(scalar(&host, "l1") > 4.0);
        assert!(scalar(&host, "rec") < 1e-12);
        assert!(scalar(&host, "srec") < 1e-12);
        assert_eq!(scalar(&host, "b1"), 1.0);
    }

    /// Regressions (#1, #2, #4, #5, #6), each value probe-verified against Stata
    /// 19.5.
    #[test]
    fn review3_qr_basis_rank_zero_solves_panel_shapes_complex_missing_and_byte_literals() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(
            &mut vm,
            &mut host,
            r#"
t = 1::9
a = mod(t, 5)
b = mod(t, 7)
B = qrsolve((a, b, a + b), t)
st_numscalar("q1", B[1]); st_numscalar("q2", B[2]); st_numscalar("q3", B[3])
r = .
X = svsolve(J(2, 2, 0), (1, . \ .a, 2), r)
st_numscalar("sv", rows(X) * 100 + cols(X) * 10 + sum(X :!= 0) + missing(X))
st_numscalar("svr", r)
Z = (1, . \ .a, 2 \ 3, 4)
st_numscalar("_svr", _svsolve(J(3, 2, 0), Z))
st_numscalar("_sv", rows(Z) * 100 + cols(Z) * 10 + sum(Z :!= 0) + missing(Z))
P = panelsetup(J(2, 0, .), .)
st_numscalar("ps1", rows(P) * 1000 + cols(P) * 100 + P[1, 1] * 10 + P[1, 2])
P = panelsetup(J(0, 3, .), 1)
st_numscalar("ps2", rows(P))
A = (1i, 0 \ 0, .)
st_numscalar("t1", missing(Re(trace(A))) + missing(Im(trace(A))))
st_numscalar("t2", missing(Re(trace(A, I(2)))) + missing(Im(trace(A, I(2)))))
st_numscalar("t3", missing(Re(trace(A, I(2), 1))) + missing(Im(trace(A, I(2), 1))))
st_numscalar("c1", Im(C(.a, 1)) == .a)
st_numscalar("c2", Re(C(1, .b)) == .b)
st_numscalar("c3", missing(Im(1i + .)))
st_numscalar("c4", missing(Im(C(0, 1) * .)))
"#,
        )
        .unwrap();
        // #1 Stata's basis keeps columns 1 and 3 (the reviewer's design).
        assert!((scalar(&host, "q1") - 0.904_252_323_289_214_6).abs() < 1e-12);
        assert_eq!(scalar(&host, "q2"), 0.0);
        assert!((scalar(&host, "q3") - 0.520_980_005_632_216_1).abs() < 1e-12);
        // #2 rank 0: J(cols(A), cols(B), 0) even where B holds missing values.
        assert_eq!(scalar(&host, "sv"), 220.0);
        assert_eq!(scalar(&host, "svr"), 0.0);
        assert_eq!(scalar(&host, "_svr"), 0.0);
        assert_eq!(scalar(&host, "_sv"), 220.0);
        // #4 zero-column and zero-row panel data.
        assert_eq!(scalar(&host, "ps1"), 1212.0);
        assert_eq!(scalar(&host, "ps2"), 0.0);
        let mut vm = MataVm::new();
        let rc = run(
            &mut vm,
            &mut TestHost::default(),
            "panelsetup(J(2, 0, .), 1)",
        )
        .map_or_else(|e| e.stata_rc(), |()| 0);
        assert_eq!(rc, 3301);
        // #5 a complex value with a missing part is missing in both parts.
        for name in ["t1", "t2", "t3"] {
            assert_eq!(scalar(&host, name), 2.0, "{name}");
        }
        for name in ["c1", "c2", "c3", "c4"] {
            assert_eq!(scalar(&host, name), 1.0, "{name}");
        }
        // #6 string literals are byte strings: a lone 0xC3 is one byte, and a genuine U+10FF41
        // is its own four UTF-8 bytes.
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let mut src = b"st_numscalar(\"n1\", strlen(\"".to_vec();
        src.push(0xC3);
        src.extend_from_slice(b"\")); st_numscalar(\"a1\", ascii(`\"");
        src.push(0xC3);
        src.extend_from_slice(b"\"'))\n");
        src.extend_from_slice("st_numscalar(\"n2\", strlen(\"\u{10FF41}\"))\n".as_bytes());
        src.extend_from_slice("st_numscalar(\"e2\", \"\u{10FF41}\" == \"A\")\n".as_bytes());
        vm.run(&mut host, &src, &crate::vm::RunOptions::abort())
            .unwrap();
        assert_eq!(scalar(&host, "n1"), 1.0);
        assert_eq!(scalar(&host, "a1"), 195.0);
        assert_eq!(scalar(&host, "n2"), 4.0);
        assert_eq!(scalar(&host, "e2"), 0.0);
    }

    #[test]
    fn checked_utf8_byte_accumulation_and_unicode_transform_parity() {
        use super::{UnicodeTransform, checked_add_bytes, try_unicode_transform};
        // Checked byte-length accumulation returns r(3900) on usize overflow.
        let err = checked_add_bytes(usize::MAX - 2, 3, "usubstr()").unwrap_err();
        assert_eq!(err.stata_rc(), 3900);
        assert_eq!(
            checked_add_bytes(usize::MAX - 3, 3, "usubstr()").unwrap(),
            usize::MAX
        );

        // Streaming Unicode transforms match stdlib `to_str_lossy()` + `to_uppercase` /
        // `to_lowercase` (including Greek final sigma) / `proper` / `chars().rev()` byte-for-byte.
        let samples: &[&[u8]] = &[
            b"",
            b"hello WORLD 123",
            "ΟΣ ΣΟ ὈΔΥΣΣΕΎΣ café ß İ".as_bytes(),
            "ΑΣ\u{2019}Α".as_bytes(),
            "ΑΣ\u{00AD}Α".as_bytes(),
            "ΑΣ^Α".as_bytes(),
            "ΑΣ\u{00B7}Α".as_bytes(),
            "ΑΣ\u{200D}Α".as_bytes(),
            "ΑΣ\u{02B0}".as_bytes(),
            "Α\u{2019}Σ".as_bytes(),
            "Α\u{00AD}Σ".as_bytes(),
            "Α\u{00B7}Σ".as_bytes(),
            b"\xffabc\xfe\xce\xa3\xff",
            b"a\xce\xa3\xff",
            b"a\xff\xce\xa3",
            b"\xce\xa3",
        ];
        for &raw in samples {
            let lossy = String::from_utf8_lossy(raw);
            let up = try_unicode_transform(raw, UnicodeTransform::Upper, "ustrupper()").unwrap();
            assert_eq!(up, lossy.to_uppercase().as_bytes(), "upper {raw:?}");
            let lo = try_unicode_transform(raw, UnicodeTransform::Lower, "ustrlower()").unwrap();
            assert_eq!(lo, lossy.to_lowercase().as_bytes(), "lower {raw:?}");
            let rev =
                try_unicode_transform(raw, UnicodeTransform::Reverse, "ustrreverse()").unwrap();
            let expected_rev: String = lossy.chars().rev().collect();
            assert_eq!(rev, expected_rev.as_bytes(), "reverse {raw:?}");
            let prop = try_unicode_transform(raw, UnicodeTransform::Proper, "strproper()").unwrap();
            let mut expected_prop = String::new();
            let mut prev_alpha = false;
            for ch in lossy.chars() {
                if ch.is_alphabetic() {
                    if prev_alpha {
                        expected_prop.extend(ch.to_lowercase());
                    } else {
                        expected_prop.extend(ch.to_uppercase());
                    }
                    prev_alpha = true;
                } else {
                    expected_prop.push(ch);
                    prev_alpha = false;
                }
            }
            assert_eq!(prop, expected_prop.as_bytes(), "proper {raw:?}");
        }

        // Exhaustive Unicode Final_Sigma check over all BMP + astral scalar values (0..=0x10FFFF):
        // verify `try_unicode_transform(..., Lower)` matches Rust's `str::to_lowercase()`
        // byte-for-byte around `'Σ'` for every `Case_Ignorable` and `Cased` code point.
        let mut s_before = String::with_capacity(12);
        let mut s_after = String::with_capacity(12);
        for cp in 0u32..=0x10_FFFF {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            // Check every BMP scalar + every astral non-ASCII/special block; step by 1 across all
            // non-CJK-ideograph ranges (CJK unified ideographs are uniform non-cased letters).
            if (0x4E00..=0x9FFF).contains(&cp)
                || (0xAC00..=0xD7A3).contains(&cp)
                || (0x20000..=0x323AF).contains(&cp)
                || (0xF0000..=0x10FFFD).contains(&cp)
            {
                continue;
            }
            s_before.clear();
            s_before.push('Α');
            s_before.push(ch);
            s_before.push('Σ');
            let got_b =
                try_unicode_transform(s_before.as_bytes(), UnicodeTransform::Lower, "ustrlower()")
                    .unwrap();
            assert_eq!(
                got_b,
                s_before.to_lowercase().as_bytes(),
                "before-sigma mismatch at U+{cp:04X}"
            );

            s_after.clear();
            s_after.push('Α');
            s_after.push('Σ');
            s_after.push(ch);
            s_after.push('Α');
            let got_a =
                try_unicode_transform(s_after.as_bytes(), UnicodeTransform::Lower, "ustrlower()")
                    .unwrap();
            assert_eq!(
                got_a,
                s_after.to_lowercase().as_bytes(),
                "after-sigma mismatch at U+{cp:04X}"
            );
        }
    }
}

#[cfg(test)]
mod t03a_effects_tests {
    use std::collections::{HashMap, HashSet};

    use crate::effects::{ArgModeSpec, BuiltinArgMode, BuiltinEffects, BuiltinMeta};
    use crate::error::MataError;
    use crate::stdlib::{Builtin, all_builtins, call_builtin_entry, lookup_builtin};
    use crate::value::{MataReal, MataString, MataValue, Matrix};
    use crate::vm::tests::TestHost;
    use crate::vm::{Arg, MataVm};

    #[test]
    fn release_enforced_readonly_ref_rejects_set_arg_and_arg_mut() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let val = MataValue::RealMatrix(Matrix::scalar(MataReal::new(42.0)));

        // 1. `Arg::ReadOnlyRef` MUST fail with `MataError::Internal` (`rc=3498`) in BOTH debug
        //    AND release builds on BOTH `set_arg` and `arg_mut`.
        for fleeting in [false, true] {
            let arg = Arg::ReadOnlyRef {
                value: &val,
                fleeting,
            };
            let set_err = vm
                .set_arg(
                    &arg,
                    MataValue::RealMatrix(Matrix::scalar(MataReal::new(7.0))),
                )
                .expect_err("set_arg on ReadOnlyRef must return Err(Internal)");
            assert!(
                matches!(set_err, MataError::Internal(_)),
                "expected MataError::Internal, got {set_err:?}"
            );
            assert_eq!(set_err.stata_rc(), 3498);

            let mut_err = vm
                .arg_mut(&arg)
                .expect_err("arg_mut on ReadOnlyRef must return Err(Internal)");
            assert!(
                matches!(mut_err, MataError::Internal(_)),
                "expected MataError::Internal, got {mut_err:?}"
            );
            assert_eq!(mut_err.stata_rc(), 3498);

            // `isfleeting()` respects `Arg::ReadOnlyRef::fleeting` without slot promotion!
            let isf = lookup_builtin("isfleeting").expect("isfleeting registered");
            let out = call_builtin_entry(&mut vm, &mut host, isf, &[arg]).unwrap();
            let got = out.as_real().unwrap().as_slice()[0].value().unwrap();
            assert_eq!(got, if fleeting { 1.0 } else { 0.0 });
        }

        // 2. Contrast: `Arg::Temp` keeps Mata's ignore-writeback on `set_arg` and `r(3011)` on `arg_mut`.
        let temp = Arg::Temp(val.clone());
        vm.set_arg(
            &temp,
            MataValue::RealMatrix(Matrix::scalar(MataReal::new(9.0))),
        )
        .expect("Arg::Temp ignores set_arg");
        let temp_mut_err = vm
            .arg_mut(&temp)
            .expect_err("Arg::Temp rejects arg_mut with r(3011)");
        assert_eq!(temp_mut_err.stata_rc(), 3011);
    }

    #[test]
    fn live_registry_audit_all_explicit_and_sentinel_defaults_conservative() {
        // 1. Unannotated sentinel defaults to CONSERVATIVE_DEFAULT (promote-to-slot + all effects).
        let mut map = HashMap::new();
        let mut next_id = 0u16;
        register_builtins!(map, &mut next_id,
            "unannotated_sentinel" => |_c| Ok(MataValue::Void),
        );
        let sentinel = map["unannotated_sentinel"];
        assert_eq!(sentinel.meta, BuiltinMeta::CONSERVATIVE_DEFAULT);
        assert!(!sentinel.meta.explicit);
        assert!(
            !sentinel
                .meta
                .arg_mode
                .mode_for_arity(0)
                .allows_readonly_ref()
        );
        assert!(
            !sentinel
                .meta
                .arg_mode
                .mode_for_arity(1)
                .allows_readonly_ref()
        );
        assert!(sentinel.meta.arg_mode.mode_for_arity(1).allows_set(0));
        assert!(sentinel.meta.arg_mode.mode_for_arity(1).allows_arg_mut(0));
        assert_eq!(sentinel.meta.effects, BuiltinEffects::ALL);

        // 2. Every live registered builtin MUST be explicitly annotated.
        let all: Vec<_> = all_builtins().collect();
        assert!(
            all.len() >= 450,
            "expected >= 450 registered builtins, got {}",
            all.len()
        );
        for entry in &all {
            assert!(
                entry.meta.explicit,
                "builtin `{}` is missing explicit BuiltinMeta annotation",
                entry.name
            );
        }

        // 3. Exact contract verification for `isfleeting`, `ViewTarget`, `MutateRefRequired`,
        //    and key representative side-effect bitflags.
        assert_eq!(
            lookup_builtin("isfleeting").unwrap().meta.arg_mode,
            ArgModeSpec::Fixed(BuiltinArgMode::InspectsLvalue)
        );
        for vname in [
            "st_view",
            "st_sview",
            "st_subview",
            "st_select",
            "panelsubview",
        ] {
            assert_eq!(
                lookup_builtin(vname).unwrap().meta.arg_mode,
                ArgModeSpec::Fixed(BuiltinArgMode::ViewTarget),
                "{vname} must be ViewTarget"
            );
        }
        assert!(lookup_builtin("sum").unwrap().meta.effects.is_pure());
        assert!(lookup_builtin("cross").unwrap().meta.effects.is_pure());
        assert!(lookup_builtin("plural").unwrap().meta.effects.is_pure());
        assert!(
            lookup_builtin("stata")
                .unwrap()
                .meta
                .effects
                .contains(BuiltinEffects::REENTERS_STATA)
        );
        assert!(
            lookup_builtin("optimize")
                .unwrap()
                .meta
                .effects
                .contains(BuiltinEffects::INVOKES_CALLBACK)
        );
        assert!(
            lookup_builtin("runiform")
                .unwrap()
                .meta
                .effects
                .contains(BuiltinEffects::DRAWS_RNG)
        );
        assert!(
            lookup_builtin("printf")
                .unwrap()
                .meta
                .effects
                .contains(BuiltinEffects::WRITES_HOST)
        );
        assert!(
            lookup_builtin("st_local")
                .unwrap()
                .meta
                .effects
                .contains(BuiltinEffects::READS_HOST)
        );
        assert!(
            lookup_builtin("st_local")
                .unwrap()
                .meta
                .effects
                .contains(BuiltinEffects::WRITES_HOST)
        );
        assert!(
            lookup_builtin("regexm")
                .unwrap()
                .meta
                .effects
                .contains(BuiltinEffects::STATEFUL_RUNTIME)
        );

        assert_eq!(
            lookup_builtin("asarray")
                .unwrap()
                .meta
                .arg_mode
                .mode_for_arity(2),
            BuiltinArgMode::ReadOnly
        );
        assert_eq!(
            lookup_builtin("asarray")
                .unwrap()
                .meta
                .arg_mode
                .mode_for_arity(3),
            BuiltinArgMode::MutateRefRequired(1 << 0)
        );
        assert_eq!(
            lookup_builtin("asarray_remove")
                .unwrap()
                .meta
                .arg_mode
                .mode_for_arity(2),
            BuiltinArgMode::MutateRefRequired(1 << 0)
        );
        assert_eq!(
            lookup_builtin("asarray_notfound")
                .unwrap()
                .meta
                .arg_mode
                .mode_for_arity(1),
            BuiltinArgMode::ReadOnly
        );
        assert_eq!(
            lookup_builtin("asarray_notfound")
                .unwrap()
                .meta
                .arg_mode
                .mode_for_arity(2),
            BuiltinArgMode::MutateRefRequired(1 << 0)
        );

        // Exact set of ALL mutating builtins across all 6 files (covering every c.set/c.arg_mut site).
        let expected_mutating: HashSet<&str> = [
            "_diag",
            "_makesymmetric",
            "_transpose",
            "_transposeonly",
            "swap",
            "_editmissing",
            "_editvalue",
            "_edittozero",
            "_edittozerotol",
            "_edittoint",
            "_edittointtol",
            "_corr",
            "_sort",
            "_collate",
            "panelsubview",
            "asarray",
            "asarray_remove",
            "asarray_notfound",
            "_invsym",
            "_luinv",
            "_cholinv",
            "qrinv",
            "_qrinv",
            "_cholesky",
            "pinv",
            "_pinv",
            "_lusolve",
            "_cholsolve",
            "qrsolve",
            "_qrsolve",
            "svsolve",
            "_svsolve",
            "symeigensystem",
            "_symeigensystem",
            "_symeigenvalues",
            "eigensystemselecti",
            "svd",
            "_svd",
            "fullsvd",
            "_fullsvd",
            "lud",
            "qrd",
            "st_view",
            "st_sview",
            "st_subview",
            "st_select",
            "eigensystem",
            "lefteigensystem",
            "_eigensystem",
            "_lefteigensystem",
            "eigenvalues",
            "_eigenvalues",
            "_eigen_la",
            "solvelower",
            "solveupper",
            "_solvelower",
            "_solveupper",
            "_matpowersym",
            "_jumble",
            "minindex",
            "maxindex",
            "optimize",
            "_optimize",
            "optimize_init_evaluator",
            "optimize_init_evaluatortype",
            "optimize_init_which",
            "optimize_init_technique",
            "optimize_init_params",
            "optimize_init_nmsimplexdeltas",
            "optimize_init_conv_maxiter",
            "optimize_init_conv_ptol",
            "optimize_init_conv_vtol",
            "optimize_init_conv_nrtol",
            "optimize_init_conv_ignorenrtol",
            "optimize_init_conv_warning",
            "optimize_init_tracelevel",
            "optimize_init_valueid",
            "optimize_init_iterid",
            "optimize_init_narguments",
            "optimize_init_argument",
            "deriv",
            "_deriv",
            "deriv_init_params",
            "deriv_init_argument",
            "tokenset",
            "tokenget",
            "tokengetall",
            "tokenoffset",
            "tokenwchars",
            "tokenpchars",
            "tokenqchars",
            "tokenallownum",
            "tokenallowhex",
        ]
        .into_iter()
        .collect();

        for &name in &expected_mutating {
            let entry = lookup_builtin(name).unwrap_or_else(|| panic!("missing builtin {name}"));
            let mutates_any =
                (0..=5).any(|argc| entry.meta.arg_mode.mode_for_arity(argc).mutated_mask() != 0);
            assert!(
                mutates_any,
                "mutating builtin `{name}` must declare a non-zero mutated_mask"
            );
        }
    }

    #[test]
    fn every_readonly_builtin_never_writes_with_readonly_ref() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let m2x2 = MataValue::RealMatrix(
            Matrix::from_vec(
                2,
                2,
                vec![
                    MataReal::new(4.0),
                    MataReal::new(1.0),
                    MataReal::new(1.0),
                    MataReal::new(3.0),
                ],
            )
            .unwrap(),
        );
        let s1 = MataValue::string(MataString::from_bytes(b"abc".to_vec()));
        let aa = MataValue::AssocArray(Box::new(
            crate::value::AssocArray::new(crate::value::AssocKeyType::String, 1).unwrap(),
        ));
        let tok_init = call_builtin_entry(
            &mut vm,
            &mut host,
            lookup_builtin("tokeninit").unwrap(),
            &[],
        )
        .unwrap();
        let opt_init = call_builtin_entry(
            &mut vm,
            &mut host,
            lookup_builtin("optimize_init").unwrap(),
            &[],
        )
        .unwrap();

        let probes = [&m2x2, &s1, &aa, &tok_init, &opt_init];
        for entry in all_builtins() {
            if matches!(
                entry.name,
                "exit"
                    | "stata"
                    | "_stata"
                    | "unlink"
                    | "_unlink"
                    | "fopen"
                    | "_fopen"
                    | "mkdir"
                    | "_mkdir"
                    | "rmdir"
                    | "_rmdir"
                    | "chdir"
                    | "_chdir"
                    | "rmexternal"
            ) {
                continue;
            }
            for argc in 0..=4 {
                if !entry
                    .meta
                    .arg_mode
                    .mode_for_arity(argc)
                    .allows_readonly_ref()
                {
                    continue;
                }
                for &probe_val in &probes {
                    let args: Vec<Arg<'_>> = (0..argc)
                        .map(|_| Arg::ReadOnlyRef {
                            value: probe_val,
                            fleeting: false,
                        })
                        .collect();
                    if let Err(MataError::Internal(msg)) =
                        call_builtin_entry(&mut vm, &mut host, entry, &args)
                    {
                        panic!(
                            "ReadOnly builtin `{}` (argc={argc}) attempted mutation via ReadOnlyRef: {msg}",
                            entry.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_non_readonly_builtin_arity_contract_is_consistent_and_never_internal_errors() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let mut non_ro_count = 0usize;
        for entry in all_builtins() {
            let has_non_ro =
                (0..=5).any(|a| !entry.meta.arg_mode.mode_for_arity(a).allows_readonly_ref());
            if !has_non_ro {
                continue;
            }
            non_ro_count += 1;
            if matches!(entry.name, "optimize" | "_optimize") {
                continue;
            }
            for argc in 0..=4 {
                let mode = entry.meta.arg_mode.mode_for_arity(argc);
                if mode.allows_readonly_ref() {
                    continue;
                }
                let arg0_val = if entry.name.starts_with("asarray") {
                    MataValue::AssocArray(Box::new(
                        crate::value::AssocArray::new(crate::value::AssocKeyType::String, 1)
                            .unwrap(),
                    ))
                } else if entry.name.starts_with("token") {
                    call_builtin_entry(
                        &mut vm,
                        &mut host,
                        lookup_builtin("tokeninit").unwrap(),
                        &[],
                    )
                    .unwrap()
                } else if let Some((family @ ("optimize" | "deriv"), _)) =
                    entry.name.split_once('_')
                {
                    let init = lookup_builtin(&format!("{family}_init")).unwrap();
                    call_builtin_entry(&mut vm, &mut host, init, &[]).unwrap()
                } else {
                    MataValue::RealMatrix(
                        Matrix::from_vec(
                            2,
                            2,
                            vec![
                                MataReal::new(4.0),
                                MataReal::new(1.0),
                                MataReal::new(1.0),
                                MataReal::new(3.0),
                            ],
                        )
                        .unwrap(),
                    )
                };
                let mut slots = Vec::with_capacity(argc);
                for pos in 0..argc {
                    let v = if pos == 0 {
                        arg0_val.clone()
                    } else if entry.name.starts_with("asarray") || entry.name.starts_with("token") {
                        MataValue::string(MataString::from_bytes(b"k".to_vec()))
                    } else {
                        MataValue::RealMatrix(
                            Matrix::from_vec(
                                2,
                                2,
                                vec![
                                    MataReal::new(4.0),
                                    MataReal::new(1.0),
                                    MataReal::new(1.0),
                                    MataReal::new(3.0),
                                ],
                            )
                            .unwrap(),
                        )
                    };
                    slots.push(vm.alloc_test_slot(v));
                }
                let args: Vec<Arg<'_>> = slots.iter().map(|&id| Arg::Slot(id)).collect();
                if let Err(MataError::Internal(msg)) =
                    call_builtin_entry(&mut vm, &mut host, entry, &args)
                {
                    panic!(
                        "Non-ReadOnly builtin `{}` (argc={argc}, mode={mode:?}) tripped Internal contract error: {msg}",
                        entry.name
                    );
                }
                for id in slots {
                    let _ = vm.free_test_slot(id);
                }
            }
        }
        assert!(
            non_ro_count >= 75,
            "expected >= 75 non-ReadOnly mutating builtins, found {non_ro_count}"
        );
    }

    #[test]
    fn aie199_fallible_alloc_for_sprintf_and_pathlist() {
        let mut vm = MataVm::new();
        let mut host = crate::vm::tests::TestHost::default();
        // Width overflowing `usize` returns recoverable `r(3900)` instead of silently discarding.
        let err = crate::vm::tests::run(
            &mut vm,
            &mut host,
            r#"x = sprintf("%99999999999999999999999999us", "a")"#,
        )
        .unwrap_err();
        assert_eq!(err.stata_rc(), 3900);

        // Under an explicit element allocation cap, large widths in `%us`, `%uds`, `%s`, `%f`,
        // and large `pathlist()` results all fail cleanly with `r(3900)` instead of aborting.
        let _guard = crate::value::TestAllocLimitGuard::new(64);
        for src in [
            r#"x = sprintf("%200us", "a")"#,
            r#"x = sprintf("%200uds", "中")"#,
            r#"x = sprintf("%200s", "a")"#,
            r#"x = sprintf("%200.0f", 1)"#,
            r#"x = sprintf("%3000000000us", "a")"#,
        ] {
            let err = crate::vm::tests::run(&mut vm, &mut host, src).unwrap_err();
            assert_eq!(err.stata_rc(), 3900, "expected r(3900) for {src}");
        }
        let many = format!(r#"x = pathlist("{}")"#, "a;".repeat(80));
        let err = crate::vm::tests::run(&mut vm, &mut host, &many).unwrap_err();
        assert_eq!(err.stata_rc(), 3900);
    }
}
