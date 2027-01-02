//! Mata evaluator.
//!
//! Executes parsed Mata ([`crate::ast`]) against a [`MataHost`]:
//!
//! - variables live in a [`SlotStore`] and are passed by slot, so `f(x, x)` aliases,
//!   expression arguments are temporaries, and output arguments (`st_view`, `svd`,
//!   `symeigensystem`) write into the caller's slot;
//! - `V[., .] = X` on a view writes through [`MataHost::view_write`], `V = X` rebinds the slot,
//!   and `Y = V` copies through [`MataHost::view_read`];
//! - [`MataHost::is_interrupted`] is polled on every loop back-edge (`for`, `while`,
//!   `do`/`while`, backward `goto`) and every function entry (user-defined, and built-in
//!   before the built-in has any side effect), unwinding with
//!   [`MataError::Interrupted`] (`_rc = 1`);
//! - calls to unknown functions fail with [`MataError::UnresolvedFunction`] (`_rc = 3499`), and
//!   `mata mlib ...` with [`MataError::UnsupportedBinaryMlib`] (`_rc = 199`).
//!
//! # Persistent state and re-entrancy
//!
//! A [`MataVm`] owns everything that outlives one `mata` command: global (interactive)
//! variables, user functions, and struct definitions, all over one [`SlotStore`]. Function
//! bodies are shared through [`Arc`], so the code a frame is executing never borrows the VM.
//! A `stata("...")` call hands the whole VM to the host for the duration of the call
//! ([`MataHost::exec_stata_with_vm`]), so a nested `mata` command run by that Stata code works
//! on the same globals and functions; [`MataVm::run`] saves and restores the active call stack,
//! so nested code always starts at the interactive top level.
//!
//! # Semantics established by black-box probes of StataNow/SE 19.5
//!
//! - Statements of a `mata:` block run one at a time, so earlier statements take effect before
//!   a later error aborts the block. In `mata` (no colon) blocks an error is reported and the
//!   block continues.
//! - Arithmetic with any missing operand yields system missing `.` (`1 + .a` is `.`, `-.c` is
//!   `.`); `1/0` is `.`; comparisons order `finite < . < .a < ... < .z`; missing is "true".
//! - `+` and `-` need identically shaped operands (`1 + (1, 2)` is `r(3200)`); `*` accepts a
//!   scalar on either side; `/`, `^`, `&`, and `|` need scalar right (or both) operands
//!   (`r(3204)`). Colon operators are c-conformable: equal shapes, a scalar, or a row
//!   (column) vector against a matrix with as many columns (rows); a column vector against a
//!   row vector is `r(3200)`.
//! - `A == B` is 1 only for equal shapes and elements (no error on shape mismatch); `<`,
//!   `<=`, `>`, `>=` hold when they hold elementwise.
//! - Matrix products propagate any missing term as `.` (`(1, .a) * (0 \ 0)` is `.`).
//! - Joins are strict: `J(0, 0, .), (1, 2)` is `r(3200)` while `J(1, 0, .), (1, 2)` is fine.
//! - Literal type clashes (`1 + "a"`, `-"a"`, `(1, "a")`) are compile errors (`r(3000)`);
//!   the same clash through variables is `r(3250)`.
//! - Subscripts truncate (`A[1.7, 1]` is `A[1, 1]`), must be in range (`r(3301)`), and a
//!   single subscript needs a vector (`r(3201)`). Subscripted assignment needs a right-hand
//!   side of exactly the selected shape (`r(3200)`; no scalar expansion) and the target's
//!   element type (`r(3253)`).
//! - Declared variables and struct members start as `.` (`real scalar`), `""` (`string
//!   scalar`), `NULL` (`pointer scalar`), `1×0` (row vectors), `0×1` (column vectors), or
//!   `0×0` (matrices and `transmorphic`).
//! - At the interactive level an undefined variable, including one passed as an output
//!   argument (`st_view(V, ...)`), is `r(3499)`; inside functions variables are implicitly
//!   declared.
//! - A function called with too few or too many arguments is `r(3001)`; a `real` parameter
//!   given a string is `r(3253)`; a `scalar` function that returns nothing is `r(3204)`.
//! - Mata functions defined in an `.ado` file are private to that file's programs; Mata
//!   globals are not.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::{Arc, Weak};

use crate::ast::{
    Access, BinaryOp, Block, ClassDef, Directive, ElType, Expr, ExprKind, FunctionDef, IncDecOp,
    Item, ItemKind, Lvalue, LvalueKind, MemberModifier, OrgType, Program, Stmt, StmtKind,
    StructDef, Subscript, TypeSpec, UnaryOp,
};
use crate::error::{MataError, MataResult};
use crate::fast_ir::{
    DimSel, preflight_struct_subassign, select_value_dimsel, single_element_dimsel,
    view_read_dimsel, view_write_dimsel,
};
use crate::host::{ExecStataOptions, MataHost};
use crate::parser::parse_program_recovering;
use crate::stdlib::BuiltinEntry;
use crate::value::{
    ClassChainLink, ComplexMatrix, MataComplex, MataPointer, MataReal, MataString, MataStruct,
    MataValue, Matrix, PathStep, PointerPath, RealMatrix, SlotHash, SlotStore, StructLayout,
    VarSlotId, ViewKind,
};

#[forbid(unsafe_code)]
#[path = "vm_bc.rs"]
mod bc_exec;
pub(crate) use bc_exec::BcExecScratch;
pub(crate) use bc_exec::BcReg;
#[forbid(unsafe_code)]
#[path = "vm_calls.rs"]
mod calls;
pub(crate) use calls::first_value;
#[path = "vm_numbers.rs"]
mod numbers;
#[path = "vm_outer.rs"]
mod outer;

/// Maximum per-function trace hits forwarded to `MataHost::record_mata_fn_trace`.
/// Preserves exact call-count assertions in small tests (1..8 calls) while preventing
/// tight Mata loops (e.g., 16M+ calls in `sdid`) from growing `execution_trace` unboundedly.
const MAX_USER_FN_TRACE_HITS: u8 = 8;

/// Deepest Mata function call nesting before `r(3003)`.
const MAX_CALL_DEPTH: usize = 200;
/// Deepest struct/class instance nesting before `r(3003)` (indirect struct cycles return `r(3304)`).
const MAX_CONSTRUCT_DEPTH: usize = 64;
/// Remaining native stack below which a Mata function call switches to a fresh segment.
#[cfg(not(target_arch = "wasm32"))]
const STACK_RED_ZONE: usize = 256 * 1024;
/// Size of each native stack segment allocated for deep Mata recursion.
#[cfg(not(target_arch = "wasm32"))]
const STACK_GROWTH: usize = 4 * 1024 * 1024;

/// `_rc` for a wrong number of arguments.
pub(crate) const RC_ARGS: i32 = 3001;
/// `_rc` for "matrix found where scalar required".
pub(crate) const RC_SCALAR_REQUIRED: i32 = 3204;
/// `_rc` for "vector required".
pub(crate) const RC_VECTOR_REQUIRED: i32 = 3201;
/// `_rc` for "rowvector required".
pub(crate) const RC_ROWVECTOR_REQUIRED: i32 = 3202;
/// `_rc` for "colvector required".
pub(crate) const RC_COLVECTOR_REQUIRED: i32 = 3203;
/// `_rc` for a non-real argument where a library function (or a subscript, `!`, `++`, an
/// elementwise comparison) requires a real.
pub(crate) const RC_REAL_REQUIRED: i32 = 3253;
/// `_rc` for a non-real operand of a native arithmetic operator or elementwise math function
/// ("nonreal found where real required").
pub(crate) const RC_NONREAL: i32 = 3251;
/// `_rc` for "nonstring found where string required".
pub(crate) const RC_STRING_REQUIRED: i32 = 3254;
/// `_rc` for "nonpointer found where pointer required".
pub(crate) const RC_POINTER_REQUIRED: i32 = 3257;
/// `_rc` for a missing variable or function.
pub(crate) const RC_NOT_FOUND: i32 = 3499;

// ---------------------------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------------------------

/// Execution engine selected for Mata user-defined free functions.
///
/// Controlled via `RUSTATA_MATA_ENGINE=ast|bytecode` (native targets) or
/// [`MataVm::set_engine_mode`]. Defaults to [`Self::Bytecode`] while keeping
/// [`Self::Ast`] available as an independent tree-walking equivalence oracle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MataEngineMode {
    /// Original AST tree-walking evaluator (`exec_function_body`).
    Ast,
    /// Flat register bytecode evaluator (`vm_bc.rs`, default).
    #[default]
    Bytecode,
}

impl MataEngineMode {
    /// Parse `"ast"` or `"bytecode"` (case-insensitive).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ast" => Some(Self::Ast),
            "bytecode" | "bc" => Some(Self::Bytecode),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ast => "ast",
            Self::Bytecode => "bytecode",
        }
    }

    /// Read `RUSTATA_MATA_ENGINE` on native targets; defaults to [`Self::Bytecode`].
    #[must_use]
    pub fn from_env() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Ok(raw) = std::env::var("RUSTATA_MATA_ENGINE")
                && let Some(mode) = Self::parse(&raw)
            {
                return mode;
            }
        }
        Self::default()
    }
}

/// Opt-in execution-path counters recorded on [`MataVm`] when enabled via
/// [`MataVm::set_collect_counters`] or `RUSTATA_MATA_COUNTERS=1`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MataExecCounters {
    /// User-function invocations executed by the AST evaluator.
    pub ast_calls: u64,
    /// User-function invocations executed by the bytecode evaluator (`vm_bc.rs`).
    pub bytecode_calls: u64,
    /// Optimized quick-win kernel invocations (`T00b`).
    pub quick_win_ops: u64,
    /// Optimized `pulp` SIMD kernel invocations (`T02`).
    pub simd_ops: u64,
    /// Dense matrix elementwise ops that reused uniquely-owned storage in place (zero alloc).
    pub cow_in_place_ops: u64,
    /// Dense matrix elementwise ops that allocated a fresh output buffer (CoW clone or broadcast).
    pub cow_alloc_ops: u64,
    /// Fused superinstruction executions (`T05`: ternary elementwise, `colsum(X:*Y)`, tile compare, `select` compare).
    pub fused_ops: u64,
    /// Expression-level lazy-transpose executions (`T05`: `A'*B`, `A*B'`, `A'*B'`, `rowsum`/`colsum`/`mean(A')`, `A' :<op> B`).
    pub lazy_transpose_ops: u64,
    /// Auto-parallel Mata `for` loops dispatched to the multi-core worker pool.
    pub parallel_loops: u64,
    /// Total loop iterations executed across auto-parallel Mata `for` loops.
    pub parallel_loop_iters: u64,
}

/// One function-scoped variable declaration hoisted to function entry.
#[derive(Debug, Clone)]
pub(crate) struct HoistedDecl {
    pub(crate) name: String,
    pub(crate) external: bool,
    pub(crate) ty: Option<TypeSpec>,
}

/// Collect all function-scoped variable declarations (`VarDecl` / `external`) across `def.body`,
/// matching StataNow/SE 19.5's function-entry hoisting semantics:
/// - Declarations inside `if`/`else`/`for`/`while`/`do` blocks run ONCE at function entry
///   (never skipped on untaken branches and never re-initialized on subsequent loop iterations).
/// - Formal parameter names win over `external` declarations of the same name (neither creating
///   nor type-checking a global).
/// - Multiple `external` declarations for the same name collapse to one entry using the LAST
///   declared type; an earlier local declaration keeps local storage (never touching globals)
///   even if followed by `external`, taking the later declaration's type.
/// - Duplicate non-external local declarations for the same name keep the first entry so a local
///   (including a `class` local) is initialized at most once per call.
/// - All `external` bindings precede non-external local initializations so an `external` type
///   mismatch aborts before any local `class` constructors run.
pub(crate) fn collect_hoisted_decls(def: &FunctionDef) -> Vec<HoistedDecl> {
    let params: HashSet<&str> = def.params.iter().map(|p| p.name.name.as_str()).collect();
    let mut entries: Vec<HoistedDecl> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();

    fn visit_block(
        block: &Block,
        params: &HashSet<&str>,
        entries: &mut Vec<HoistedDecl>,
        index: &mut HashMap<String, usize>,
    ) {
        for stmt in &block.stmts {
            visit_stmt(stmt, params, entries, index);
        }
    }

    fn visit_stmt(
        stmt: &Stmt,
        params: &HashSet<&str>,
        entries: &mut Vec<HoistedDecl>,
        index: &mut HashMap<String, usize>,
    ) {
        match &stmt.kind {
            StmtKind::Decl(decl) => {
                for ident in &decl.names {
                    let name = ident.name.as_str();
                    if params.contains(name) {
                        continue;
                    }
                    if let Some(&pos) = index.get(name) {
                        if decl.external {
                            entries[pos].ty = decl.ty.clone();
                        }
                    } else {
                        let pos = entries.len();
                        index.insert(ident.name.clone(), pos);
                        entries.push(HoistedDecl {
                            name: ident.name.clone(),
                            external: decl.external,
                            ty: decl.ty.clone(),
                        });
                    }
                }
            }
            StmtKind::Block(b) => visit_block(b, params, entries, index),
            StmtKind::If {
                then_branch,
                else_branch,
                ..
            } => {
                visit_stmt(then_branch, params, entries, index);
                if let Some(el) = else_branch {
                    visit_stmt(el, params, entries, index);
                }
            }
            StmtKind::For { body, .. }
            | StmtKind::While { body, .. }
            | StmtKind::DoWhile { body, .. } => {
                visit_stmt(body, params, entries, index);
            }
            StmtKind::Expr(_)
            | StmtKind::Return(_)
            | StmtKind::Break
            | StmtKind::Continue
            | StmtKind::Goto(_)
            | StmtKind::Label(_)
            | StmtKind::Pragma { .. }
            | StmtKind::Version(_)
            | StmtKind::Empty => {}
        }
    }

    visit_block(&def.body, &params, &mut entries, &mut index);
    // Run `external` bindings before non-external local initializations (and class constructors).
    let (mut externals, locals): (Vec<HoistedDecl>, Vec<HoistedDecl>) =
        entries.into_iter().partition(|d| d.external);
    externals.extend(locals);
    externals
}

/// A user-defined Mata function: its definition plus where it came from.
#[derive(Debug)]
pub struct UserFunction {
    pub def: FunctionDef,
    /// `Some(file key)` for a function defined in an `.ado` file: callable only from code of
    /// that file (Stata keeps `.ado`-file Mata functions private to the file).
    pub scope: Option<String>,
    /// Shared `Arc<str>` mirror of `scope` for zero-allocation dynamic scope propagation.
    pub(crate) scope_arc: Option<Arc<str>>,
    /// Lowercase hex SHA-256 of the `.ado` / `.mata` source that defined the function.
    pub source_sha256: Option<String>,
    /// Monotonic VM-local function ID (used for O(1) trace dedup and call-site caching).
    pub(crate) id: u32,
    /// Interned ID for `source_sha256` inside the defining [`MataVm`].
    pub(crate) source_sha_id: Option<u32>,
    /// Whether any expression statement in `def.body` triggers a compile-time literal type clash.
    pub(crate) has_static_type_err: bool,
    /// Whether any formal parameter declares a type requiring entry-time checking.
    pub(crate) has_param_type_checks: bool,
    /// Function-scoped `VarDecl`s hoisted to function entry (`external`s first, then locals).
    pub(crate) hoisted_decls: Vec<HoistedDecl>,
    /// Flat register bytecode for free functions.
    pub(crate) bytecode: Option<Arc<crate::bytecode::BytecodeFunc>>,
    /// Native method implementation for built-in classes (e.g. `class AssociativeArray`).
    pub(crate) native_method: Option<crate::assoc_class::NativeMethodFn>,
}

/// How [`MataVm::run`] executes a block of Mata source.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunOptions {
    /// `mata:` semantics: stop at the first error and return it. Without it (`mata` without a
    /// colon) errors are reported through [`MataHost::write_error`] and execution continues
    /// with the next statement.
    pub abort_on_error: bool,
    /// The `.ado` file whose private functions are visible (and that owns functions defined
    /// by this source).
    pub scope: Option<String>,
    /// SHA-256 tag for functions defined by this source (`.ado` / `.mata` files).
    pub source_sha256: Option<String>,
}

impl RunOptions {
    /// `mata:` semantics with no `.ado` scope.
    #[must_use]
    pub fn abort() -> Self {
        Self {
            abort_on_error: true,
            ..Self::default()
        }
    }
}

/// A function argument as seen by a callee: the caller's variable slot (passed by reference),
/// a temporary value, or a borrowed read-only reference for verified read-only built-ins.
#[derive(Debug, Clone)]
pub enum Arg<'a> {
    Slot(VarSlotId),
    /// A struct or class member passed by reference (`f(s.n)`, `f(ss[1].n)`, or a member
    /// variable named inside a method): the variable in `slot`, then `path`.
    Member {
        slot: VarSlotId,
        path: Vec<PathStep>,
    },
    Temp(MataValue),
    /// Borrowed read-only argument passed directly from a register or stack temporary to a
    /// built-in whose [`crate::effects::BuiltinArgMode`] permits read-only borrowing.
    ///
    /// `fleeting` records the exact syntactic temporary/rvalue status (`true` for expressions,
    /// `false` for named variables) so `isfleeting()` preserves 100% Stata semantics.
    /// Any attempt to mutate a `ReadOnlyRef` via `c.set()` or `c.arg_mut()` returns
    /// `Err(MataError::Internal(_))` (`_rc = 3498`) in both debug and release builds.
    ReadOnlyRef {
        value: &'a MataValue,
        fleeting: bool,
    },
}

/// A storage location: a variable slot, then a path of struct or class members and struct
/// elements (`s.in.M`, `arr[3]`, the `this` of a method).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Loc {
    slot: VarSlotId,
    path: Vec<PathStep>,
}

impl Loc {
    const fn slot(slot: VarSlotId) -> Self {
        Self {
            slot,
            path: Vec::new(),
        }
    }

    /// Whether this place is a part of `whole`, and not `whole` itself.
    fn is_inside(&self, whole: &Self) -> bool {
        self.slot == whole.slot
            && self.path.len() > whole.path.len()
            && self.path.starts_with(&whole.path)
    }

    fn child(mut self, step: PathStep) -> Self {
        self.path.push(step);
        self
    }

    fn arg(self) -> Arg<'static> {
        if self.path.is_empty() {
            Arg::Slot(self.slot)
        } else {
            Arg::Member {
                slot: self.slot,
                path: self.path,
            }
        }
    }
}

/// Indexed lookup strategy for `detach_member_args_matching` so unrelated writes never scan
/// tracked `MataPointer::Path` handles.
enum PathPtrLookup<'a> {
    StrictPrefix(&'a Loc),
    SlotAndDescendants(VarSlotId),
    ElemPrefixes(&'a [Loc]),
}

/// `(owner_scope, class_name)`: `Some(ado_scope)` for an `.ado`-private class, `None` for global.
type ScopedClassName = (Option<Arc<str>>, Arc<str>);

/// Cached inheritance chain (most derived first) paired with each class's defining scope.
type CachedClassChain = Arc<[ClassChainLink]>;

/// Visible member-variable lookup table for one class (`field -> entry`).
type ClassFieldTable = Arc<HashMap<String, ClassFieldEntry>>;

/// Per-class map of defined method bodies (`class -> method -> function`).
type ClassMethodTable = HashMap<String, HashMap<String, Arc<UserFunction>>>;

/// Per-class cached method dispatch table (`class -> method -> entry`).
type ClassMethodCacheTable = HashMap<String, HashMap<String, Option<ClassMethodEntry>>>;

/// Per-class static member slot table (`class -> member -> slot`).
type ClassStaticTable = HashMap<String, HashMap<String, VarSlotId>>;

/// The object a class method runs on and the class whose method body runs (the starting
/// point for member and method lookup inside it).
#[derive(Debug, Clone)]
struct ThisCtx {
    loc: Loc,
    class: Arc<str>,
    scope: Option<Arc<str>>,
}

/// A borrowed node reached along a [`Loc`] path: an ordinary value, or one element of a
/// struct or class matrix.
#[derive(Clone, Copy)]
enum Node<'a> {
    Value(&'a MataValue),
    Elem(&'a MataStruct),
}

impl<'a> Node<'a> {
    /// The single struct or class instance at this node, if it is one.
    fn instance(&self) -> Option<&MataStruct> {
        self.into_instance()
    }

    #[inline]
    fn into_instance(self) -> Option<&'a MataStruct> {
        match self {
            Node::Value(MataValue::Struct(m)) if m.is_scalar() => Some(&m.as_slice()[0]),
            Node::Value(_) => None,
            Node::Elem(s) => Some(s),
        }
    }

    fn is_struct(&self) -> bool {
        matches!(self, Node::Elem(_) | Node::Value(MataValue::Struct(_)))
    }

    fn shape(&self) -> (usize, usize) {
        match self {
            Node::Value(v) => v.shape(),
            Node::Elem(_) => (1, 1),
        }
    }
}

enum NodeMut<'a> {
    Value(&'a mut MataValue),
    Elem(&'a mut MataStruct),
}

fn no_member(type_name: &str, field: &str) -> MataError {
    MataError::runtime(3000, format!("{type_name} has no member {field}"))
}

fn walk_node<'a>(mut node: Node<'a>, path: &[PathStep]) -> MataResult<Node<'a>> {
    for step in path {
        node = match (node, step) {
            (Node::Value(v), PathStep::Field(f)) => Node::Value(struct_field_ref(v, f)?),
            (Node::Elem(s), PathStep::Field(f)) => {
                Node::Value(s.field(f).ok_or_else(|| no_member(s.type_name(), f))?)
            }
            (Node::Value(MataValue::Struct(m)), PathStep::Elem(idx)) => {
                let Some(el) = m.as_slice().get(*idx) else {
                    return Err(MataError::IndexOutOfBounds(format!(
                        "struct element {} of {} elements",
                        idx + 1,
                        m.len(),
                    )));
                };
                Node::Elem(el)
            }
            (Node::Elem(s), PathStep::Elem(0)) => Node::Elem(s),
            (Node::Value(MataValue::Void), PathStep::Elem(_)) => {
                let text =
                    "an element of deriv() handles that `D = f(E)` replaced is not supported";
                return Err(MataError::runtime(3499, text));
            }
            (_, PathStep::Elem(_)) => {
                return Err(MataError::type_mismatch("element of a non-struct"));
            }
        };
    }
    Ok(node)
}

fn walk_mut_node<'a>(mut node: NodeMut<'a>, path: &[PathStep]) -> MataResult<NodeMut<'a>> {
    for step in path {
        node = match (node, step) {
            (NodeMut::Value(v), PathStep::Field(f)) => NodeMut::Value(struct_field_mut(v, f)?),
            (NodeMut::Elem(s), PathStep::Field(f)) => {
                let tn = s.type_name().to_string();
                NodeMut::Value(s.try_field_mut(f)?.ok_or_else(|| no_member(&tn, f))?)
            }
            (NodeMut::Value(MataValue::Struct(m)), PathStep::Elem(idx)) => {
                let len = m.len();
                if *idx >= len {
                    return Err(MataError::IndexOutOfBounds(format!(
                        "struct element {} of {len} elements",
                        idx + 1,
                    )));
                }
                NodeMut::Elem(&mut m.try_make_mut()?[*idx])
            }
            (NodeMut::Elem(s), PathStep::Elem(0)) => NodeMut::Elem(s),
            (_, PathStep::Elem(_)) => {
                return Err(MataError::type_mismatch("element of a non-struct"));
            }
        };
    }
    Ok(node)
}

/// Search active and suspended frames for an attached `MemberArg` bound to placeholder slot `id`.
#[inline]
fn find_attached_member<'a>(
    frames: &'a [Box<Frame>],
    suspended: &'a [Frames],
    id: VarSlotId,
) -> Option<&'a Loc> {
    for frame in frames.iter().rev() {
        if let Some(m) = frame
            .member_args
            .iter()
            .find(|m| !m.detached && m.slot == id)
        {
            return Some(&m.loc);
        }
    }
    for stack in suspended.iter().rev() {
        for frame in stack.iter().rev() {
            if let Some(m) = frame
                .member_args
                .iter()
                .find(|m| !m.detached && m.slot == id)
            {
                return Some(&m.loc);
            }
        }
    }
    None
}

/// Canonicalize `path` against the live value at `root` so every `PathStep::Field` applied to a
/// `MataValue::Struct` is preceded by `PathStep::Elem(0)`. Returns `(canon_path,
/// ends_at_elem)`, where `canon_path` is `None` if `path` is canonical already.
///
/// Under canonical paths, `b.x`, `b[1,1].x`, and `b[1].x` share the exact same `Loc`, and any
/// member path rooted inside `o.b` (`o.b.x`, `o.b[1,1].x`) is a strict prefix descendant of `o.b`.
fn canonicalize_path(
    root: &MataValue,
    path: &[PathStep],
) -> MataResult<(Option<Vec<PathStep>>, bool)> {
    let mut changed: Option<Vec<PathStep>> = None;
    let mut node = Node::Value(root);
    for (at, step) in path.iter().enumerate() {
        let before = || {
            let mut out = Vec::with_capacity(path.len() * 2);
            out.extend_from_slice(&path[..at]);
            out
        };
        node = match (node, step) {
            (Node::Value(v), PathStep::Field(f)) => {
                let fv = struct_field_ref(v, f)?;
                changed
                    .get_or_insert_with(before)
                    .extend([PathStep::Elem(0), step.clone()]);
                Node::Value(fv)
            }
            (Node::Elem(s), PathStep::Field(f)) => {
                let fv = s.field(f).ok_or_else(|| no_member(s.type_name(), f))?;
                if let Some(out) = &mut changed {
                    out.push(step.clone());
                }
                Node::Value(fv)
            }
            (Node::Value(MataValue::Struct(m)), PathStep::Elem(idx)) => {
                let Some(el) = m.as_slice().get(*idx) else {
                    return Err(MataError::IndexOutOfBounds(format!(
                        "struct element {} of {} elements",
                        idx + 1,
                        m.len(),
                    )));
                };
                if let Some(out) = &mut changed {
                    out.push(step.clone());
                }
                Node::Elem(el)
            }
            // `x[1]`, where the parameter `x` stands for an element
            (Node::Elem(s), PathStep::Elem(0)) => {
                changed.get_or_insert_with(before);
                Node::Elem(s)
            }
            (_, PathStep::Elem(_)) => {
                return Err(MataError::type_mismatch("element of a non-struct"));
            }
        };
    }
    Ok((changed, matches!(node, Node::Elem(_))))
}

/// The access of a class member: its own modifier, else its section, else public.
fn member_access(m: &crate::ast::ClassMember) -> Access {
    for modifier in &m.modifiers {
        match modifier {
            MemberModifier::Public => return Access::Public,
            MemberModifier::Protected => return Access::Protected,
            MemberModifier::Private => return Access::Private,
            _ => {}
        }
    }
    m.access.unwrap_or(Access::Public)
}

/// Whether member `m` is `static`.
fn is_static_member(m: &crate::ast::ClassMember) -> bool {
    m.modifiers.contains(&MemberModifier::Static)
}

/// Instance fields `(owner class, name, value)`, root ancestor first, keyed for storage: a
/// member variable a descendant redeclares keeps separate storage (black-box Stata 19.5: the
/// ancestor's methods see the ancestor's copy, everything else the descendant's), so the
/// shadowed copy is stored as `Owner::name`. A name declared twice by one class stays
/// duplicated for [`MataStruct::new_class`] to reject.
fn qualify_shadowed(fields: Vec<(String, String, MataValue)>) -> Vec<(String, MataValue)> {
    let keys: Vec<(String, String)> = fields
        .iter()
        .map(|(owner, name, _)| (owner.clone(), name.clone()))
        .collect();
    fields
        .into_iter()
        .enumerate()
        .map(|(i, (owner, name, v))| {
            let shadowed = keys[i + 1..].iter().any(|(o, n)| *n == name && *o != owner);
            if shadowed {
                (format!("{owner}::{name}"), v)
            } else {
                (name, v)
            }
        })
        .collect()
}

/// Nominal container kind for a statically typed local, parameter, field, or expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NominalKind {
    Class,
    Struct,
}

/// Unscoped static nominal type extracted from a [`TypeSpec`] with pointer indirection depth:
/// `class T` -> `(Class, "T", 0)`, `pointer(class T)` -> `(Class, "T", 1)`,
/// `pointer(pointer(class T))` -> `(Class, "T", 2)`, `struct S` -> `(Struct, "S", 0)`, etc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DeclaredNominal {
    pub(crate) kind: NominalKind,
    pub(crate) name: Arc<str>,
    pub(crate) ptr_depth: u8,
}

/// Extract the declared nominal type (`class T`, `struct S`, or nested `pointer(...)` to one).
/// Function pointers (`pointer(... function)`) return `None`.
pub(crate) fn declared_nominal(ty: &TypeSpec) -> Option<DeclaredNominal> {
    let mut cur = ty;
    let mut ptr_depth: u8 = 0;
    loop {
        match &cur.eltype {
            Some(ElType::Class(name)) => {
                return Some(DeclaredNominal {
                    kind: NominalKind::Class,
                    name: Arc::from(name.name.as_str()),
                    ptr_depth,
                });
            }
            Some(ElType::Struct(name)) => {
                return Some(DeclaredNominal {
                    kind: NominalKind::Struct,
                    name: Arc::from(name.name.as_str()),
                    ptr_depth,
                });
            }
            Some(ElType::Pointer(Some(target))) if !target.function => {
                let inner = target.ty.as_ref()?;
                ptr_depth = ptr_depth.checked_add(1)?;
                cur = inner;
            }
            _ => return None,
        }
    }
}

/// Resolved static nominal type of an expression or lvalue, including its defining `.ado` scope
/// (`None` for global) and pointer indirection depth.
#[derive(Debug, Clone, PartialEq, Eq)]
struct StaticNominal {
    kind: NominalKind,
    scope: Option<Arc<str>>,
    name: Arc<str>,
    ptr_depth: u8,
}

/// Live-attached reference binding for a struct/class member argument (`f(s.x)`, `f(a[2,1].x)`).
///
/// While `detached == false`, all reads, writes, `&param`, and nested by-reference calls resolve
/// directly through canonical `loc` (matching Stata 19.5 true by-reference member semantics with
/// zero copy-in/copy-out clobbering). If an enclosing container along `loc` is overwritten,
/// reshaped, or freed, the pre-overwrite detach hook snapshots the live value into `slot` (or
/// re-roots onto a shallower detached ancestor) and sets `detached = true`.
#[derive(Debug, Clone)]
struct MemberArg {
    slot: VarSlotId,
    loc: Loc,
    detached: bool,
}

/// Dense local-slot indexing mode for a [`Frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocalSlotLayout {
    Map,
    Bytecode,
}

/// Boxed, so that a call moves a pointer and not the frame.
#[allow(clippy::vec_box)]
type Frames = Vec<Box<Frame>>;

/// One call frame.
#[derive(Debug, Clone)]
struct Frame {
    function: Arc<UserFunction>,
    /// Active compiled bytecode for this frame (`f.bytecode` for free functions, or lazily
    /// compiled method bytecode from `bc_method_cache` for class methods).
    active_bytecode: Option<Arc<crate::bytecode::BytecodeFunc>>,
    /// Which local-slot indexing table (`local_slots` vs `locals`) this frame was opened with.
    slot_layout: LocalSlotLayout,
    /// Dense local slots indexed by the active engine's local numbering when `slot_layout != Map`.
    local_slots: Vec<Option<VarSlotId>>,
    /// Name-keyed locals (used for uncompiled functions or `MataEngineMode::Ast`).
    locals: HashMap<String, VarSlotId>,
    /// Slots this frame allocated (locals and temporaries), freed on exit unless a pointer
    /// refers to them.
    owned: Vec<VarSlotId>,
    nargs: usize,
    /// The object of a class method.
    this: Option<ThisCtx>,
    /// Declared nominal types of local variables and parameters (`class T`, `struct S`, or
    /// pointers to them): drives static method dispatch and slicing. Empty in a compiled function,
    /// whose bytecode lists them: read through [`Self::nominal_type`].
    nominal_types: HashMap<String, DeclaredNominal>,
    /// Parameters bound to a deduplicated copy of a struct/class member passed by reference
    /// (written back on return iff mutated and still attached), with `&param` addressing `loc`.
    member_args: Vec<MemberArg>,
}

impl Frame {
    /// A frame without any variables.
    fn new(function: Arc<UserFunction>) -> Self {
        Self {
            function,
            active_bytecode: None,
            slot_layout: LocalSlotLayout::Map,
            local_slots: Vec::new(),
            locals: HashMap::new(),
            owned: Vec::new(),
            nargs: 0,
            this: None,
            nominal_types: HashMap::new(),
            member_args: Vec::new(),
        }
    }

    #[inline]
    fn lookup_local(&self, name: &str) -> Option<VarSlotId> {
        match self.slot_layout {
            LocalSlotLayout::Bytecode => self
                .active_bytecode
                .as_ref()
                .and_then(|bf| bf.local_index(name))
                .and_then(|idx| self.local_slots.get(idx as usize).copied().flatten()),
            LocalSlotLayout::Map => self.locals.get(name).copied(),
        }
    }

    fn nominal_type(&self, name: &str) -> Option<&DeclaredNominal> {
        self.nominal_types.get(name).or_else(|| {
            let declared = &self.active_bytecode.as_ref()?.declared_nominals;
            let (_, nominal) = declared.iter().rev().find(|(n, _)| &**n == name)?;
            Some(nominal)
        })
    }

    fn bind_local(&mut self, name: &str, id: VarSlotId) {
        match self.slot_layout {
            LocalSlotLayout::Bytecode => {
                if let Some(bf) = &self.active_bytecode
                    && let Some(idx) = bf.local_index(name)
                {
                    self.local_slots[idx as usize] = Some(id);
                    return;
                }
            }
            LocalSlotLayout::Map => {}
        }
        self.locals.insert(name.to_string(), id);
    }
}

/// Arguments currently being evaluated left-to-right for an in-flight call (plus an optional
/// method receiver for `obj.m(...)`). Tracking them on the VM ensures that if a later argument
/// or an earlier builtin output write overwrites or reshapes an enclosing container, any pending
/// `Arg::Member` detaches cleanly (preserving shared aliases in `owned`) instead of silently
/// writing into or dispatching against the replacement container.
#[derive(Debug, Clone, Default)]
struct PendingArgFrame {
    args: Vec<Arg<'static>>,
    receiver: Option<Arg<'static>>,
    owned: Vec<VarSlotId>,
}

/// Result of single-pass expression-or-location resolution: either an addressable [`Loc`] or an
/// already-evaluated [`MataValue`] (preventing double evaluation of effectful subscripts).
pub(super) enum ExprOrLoc {
    Loc(Loc),
    Val(MataValue),
}

/// Pooled bytecode execution scratch frames (`Clone` starts empty so forked VMs never retain
/// scratch capacity).
#[derive(Default)]
// Boxed so that a call moves a pointer in and out of the pool, not ten vectors.
#[allow(clippy::vec_box)]
struct BcScratchPool(Vec<Box<bc_exec::BcExecScratch>>);

impl BcScratchPool {
    #[inline]
    fn pop(&mut self) -> Option<Box<bc_exec::BcExecScratch>> {
        self.0.pop()
    }

    #[inline]
    fn push(&mut self, scratch: Box<bc_exec::BcExecScratch>) {
        self.0.push(scratch);
    }

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn clear(&mut self) {
        self.0.clear();
    }
}

impl Clone for BcScratchPool {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for BcScratchPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("BcScratchPool").field(&self.0.len()).finish()
    }
}

/// Resolved direct call target cached per `(UserFunction::id, callee_idx)` and invalidated
/// whenever any function/struct/class/method definition changes.
#[derive(Clone)]
enum CachedCallee {
    User(Arc<UserFunction>),
    Builtin(BuiltinEntry),
    /// Bare call inside a class method that resolved to a virtual or scoped-shadowable method.
    ThisMethod,
    /// Bare call inside a class method that resolved to a concrete non-virtual method.
    ThisNonVirtualMethod {
        ctx_scope: Option<Arc<str>>,
        ctx_class: Arc<str>,
        target: MethodTarget,
        decl_scoped: bool,
    },
    /// The name of a structure without objects, with what a new one is.
    NewStruct(MataStruct),
}

/// Where the method call at `pc` of a compiled function went last, with all that decides it apart
/// from the code and the definitions: the object's class, the running `.ado` and the calling method.
#[derive(Debug, Clone)]
struct MethodSite {
    pc: u32,
    layout: Arc<StructLayout>,
    active_scope: Option<Arc<str>>,
    caller: Option<ScopedClassName>,
    target: MethodTarget,
}

type MethodTarget = (ScopedClassName, Arc<UserFunction>);

impl std::fmt::Debug for CachedCallee {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::User(u) => f.debug_tuple("User").field(&u.def.name.name).finish(),
            Self::Builtin(b) => f.debug_tuple("Builtin").field(&b.name).finish(),
            Self::ThisMethod => f.write_str("ThisMethod"),
            Self::NewStruct(first) => f.debug_tuple("NewStruct").field(first).finish(),
            Self::ThisNonVirtualMethod { target, .. } => f
                .debug_tuple("ThisNonVirtualMethod")
                .field(&target.0.1)
                .field(&target.1.def.name.name)
                .finish(),
        }
    }
}

/// Cached lazily-compiled bytecode for a class method `fn_id` against `(ctx.scope, ctx.class)`.
type MethodBcCacheEntry = (
    Option<Arc<str>>,
    Arc<str>,
    Option<Arc<crate::bytecode::BytecodeFunc>>,
);

/// Statement outcome.
#[derive(Debug)]
enum Flow {
    Normal,
    Break,
    Continue,
    Return(MataValue),
    Goto(String),
}

fn qualify_shadowed_names(keys: &[(String, String)]) -> Vec<String> {
    keys.iter()
        .enumerate()
        .map(|(i, (owner, name))| {
            let shadowed = keys[i + 1..].iter().any(|(o, n)| n == name && o != owner);
            if shadowed {
                format!("{owner}::{name}")
            } else {
                name.clone()
            }
        })
        .collect()
}

/// Stored struct definition paired with its pre-validated shared [`StructLayout`] (when field
/// names are unique; duplicate-field definitions keep `None` so instantiation reports `r(3000)`).
#[derive(Debug, Clone)]
struct StoredStruct {
    def: Arc<StructDef>,
    layout: Option<Arc<StructLayout>>,
}

impl StoredStruct {
    fn new(def: Arc<StructDef>) -> Self {
        let mut field_names = Vec::new();
        for field in &def.fields {
            for n in &field.names {
                field_names.push(n.name.clone());
            }
        }
        let layout = StructLayout::new(def.name.name.clone(), field_names, false).ok();
        Self { def, layout }
    }
}

/// Cached member-variable visibility for one field of a class (including inherited ancestors).
#[derive(Debug, Clone)]
struct ClassFieldEntry {
    /// True if the class or a visible ancestor declares a non-static member variable of this name.
    has_instance: bool,
    /// True if the class or a visible ancestor declares a static member variable of this name.
    has_static: bool,
    /// Access level of the nearest member variable declarator (for O(1) `member_loc` checks).
    access: Access,
    /// `(owner_scope, declaring_class)` of the nearest member variable declarator.
    declaring: ScopedClassName,
    /// Qualified `Owner::name` for the nearest non-static declarator in `class_chain_in`.
    shadow_qualified: Option<Arc<str>>,
    /// `(owner_scope, declaring_class)` for the nearest static declarator in `class_chain_in`.
    static_owner: Option<ScopedClassName>,
}

/// Resolved binding of a class method for one accessibility mode (external caller vs in-class).
#[derive(Debug, Clone)]
struct ResolvedMethod {
    /// `(owner_scope, declaring_class)` of the binding class (non-virtual owner, or most-derived
    /// virtual declaration at or above `start`).
    decl_owner: ScopedClassName,
    /// True if bound to a virtual slot (dispatched dynamically on the runtime `class_chain`
    /// unless called via `super.`).
    is_virtual: bool,
    /// Resolved method body on `decl_owner` (`None` when declared without a body -> `r(3499)`).
    body: Option<(ScopedClassName, Arc<UserFunction>)>,
}

/// Cached method declaration, access, and body metadata for `(eval_scope, start_class, method)`
/// across both external (`this_ctx().is_none()`) and in-class (`this_ctx().is_some()`) callers.
#[derive(Debug, Clone)]
struct ClassMethodEntry {
    /// Binding when called from outside any class method (`Access::Public` members only).
    external: Option<ResolvedMethod>,
    /// Binding when called from inside a class method (`start`'s own members + non-private
    /// ancestors; matches Stata's `c_eff = start` accessibility model).
    internal: Option<ResolvedMethod>,
    /// Access modifier of the most-derived declaration (for access-denied diagnostics).
    denied_access: Access,
    /// Declaring class name used in access-denied diagnostics.
    denied_declaring: Arc<str>,
}

/// Precomputed class construction and destruction plan for `(eval_scope, class_name)`,
/// cleared whenever definitions change (`invalidate_call_cache`).
#[derive(Debug, Clone)]
struct ClassCtorPlan {
    chain: CachedClassChain,
    layout: Arc<StructLayout>,
    /// Non-static member types in layout order (root ancestor first).
    member_tys: Arc<[TypeSpec]>,
    /// Constructors (`new()`) in root-ancestor-first order.
    news: Arc<[(ScopedClassName, Arc<UserFunction>)]>,
    /// Destructors (`destroy()`) in most-derived-first order.
    destroys: Arc<[(ScopedClassName, Arc<UserFunction>)]>,
    /// True if this class or any embedded scalar class member has a `new()` constructor.
    has_constructor: bool,
    /// Structural lower bound on bytes for one default instance (`min_instance_bytes`).
    min_bytes: usize,
}

/// The Mata virtual machine: persistent Mata state plus the evaluator.
#[derive(Debug, Clone)]
pub struct MataVm {
    slots: SlotStore,
    globals: BTreeMap<String, VarSlotId>,
    functions: BTreeMap<String, Arc<UserFunction>>,
    scoped_functions: BTreeMap<String, BTreeMap<String, Arc<UserFunction>>>,
    structs: BTreeMap<String, StoredStruct>,
    /// Structs defined by an `.ado` file's load-time `mata` blocks, private to the file like
    /// its functions (they survive `clear mata` and go with [`MataVm::drop_scope`]).
    scoped_structs: BTreeMap<String, BTreeMap<String, StoredStruct>>,
    /// Slots some pointer refers to: never freed when their frame exits.
    pinned: HashSet<VarSlotId, SlotHash>,
    frames: Frames,
    /// Outer call stacks suspended across re-entrant `stata("mata: ...")` invocations, kept on the
    /// VM so container overwrites inside re-entrant Mata still detach outer live `MemberArg`s.
    suspended_frames: Vec<Frames>,
    /// Number of currently attached (`!detached`) `MemberArg`s across `frames` and
    /// `suspended_frames`. Zero in the common numeric fast path (single branch skip).
    active_member_args: usize,
    /// In-flight call argument lists tracked while evaluating later arguments left-to-right.
    pending_args: Vec<PendingArgFrame>,
    /// Number of `Arg::Member` entries across `pending_args` (zero on the fast path).
    pending_member_args: usize,
    /// Monotonic lifetime epoch for newly created [`MataPointer::Path`] values so pointers
    /// detached before a container replacement compare unequal (`!=`) to fresh pointers taken on
    /// the replacement container.
    next_ptr_epoch: u64,
    /// O(1) exact live-location index of tracked [`MataPointer::Path`] handles (reused by
    /// `pointer_for_loc`).
    live_path_ptr_by_loc: HashMap<Loc, Weak<PointerPath>>,
    /// Detached empty-path [`MataPointer::Path`] handles indexed by their detached slot (`O(1)`
    /// lookup in `free_raw_slot`).
    live_detached_ptrs_by_slot: HashMap<VarSlotId, HashMap<u64, Weak<PointerPath>>, SlotHash>,
    /// O(1) strict-ancestor-prefix index of tracked [`MataPointer::Path`] handles: maps each
    /// strict ancestor `Loc` (`prefix.path.len() < ptr_loc.path.len()`) to
    /// `{ epoch -> Weak<PointerPath> }` so unrelated writes, non-struct field writes, and
    /// sibling-element overwrites never scan unrelated pointers.
    live_path_ptrs_by_prefix: HashMap<Loc, HashMap<u64, Weak<PointerPath>>>,
    /// Root slots that currently have at least one strict-descendant entry in
    /// `live_path_ptrs_by_prefix` (O(1) `u32` fast-path filter for scalar/local slot writes).
    live_path_ptr_roots: HashSet<VarSlotId, SlotHash>,
    /// Maximum path depth among currently tracked `PathPtr`s (bounds nested struct-shell detaching).
    max_path_ptr_depth: usize,
    /// Current live target [`Loc`] for each tracked [`PointerPath`] keyed by its unique `epoch`
    /// (updated when container replacement, reshaping, or slot teardown detaches or re-roots it).
    path_ptr_targets: HashMap<u64, (Weak<PointerPath>, Loc)>,
    /// Subset of tracked `PathPtr` epochs whose live target has moved away from its creation-time
    /// `(path.slot, path.path)`. Empty on normal dereference paths so `pointer_path_target` pays
    /// a single empty-check branch instead of hashing on every `*p`.
    moved_path_ptrs: HashMap<u64, Loc>,
    /// Detached storage slots allocated exclusively for detached [`MataPointer::Path`] targets,
    /// reclaimed lazily once unreachable from all pointers, frames, pending args, and globals.
    detached_ptr_slots: Vec<VarSlotId>,
    /// Next `detached_ptr_slots.len()` watermark that triggers amortized-O(1) slot reclamation.
    next_ptr_gc_threshold: usize,
    /// Next `path_ptr_targets.len()` watermark that triggers expired-`Weak` map pruning.
    next_ptr_map_gc_threshold: usize,
    /// `.ado` scope of the code running at the interactive level.
    scope: Option<String>,
    /// Shared `Arc<str>` mirror of `scope` for zero-allocation dynamic scope propagation.
    scope_arc: Option<Arc<str>>,
    /// SHA-256 tag for functions defined by the source being run.
    source_sha256: Option<String>,
    /// Interned ID of `source_sha256` for O(1) builtin trace dedup.
    source_sha_id: Option<u32>,
    /// Number of [`MataVm::run`] calls in progress (nested through `stata()`).
    nesting: usize,
    /// Monotonic ID generator for [`UserFunction::id`].
    next_fn_id: u32,
    /// Intern table mapping source SHA-256 hex strings to dense `u32` IDs.
    sha_ids: HashMap<String, u32>,
    /// Per-`UserFunction::id` trace hit counter (capped at [`MAX_USER_FN_TRACE_HITS`]).
    traced_user_fn_counts: Vec<u8>,
    /// Bitset `[sha_id][builtin_id / 64]` of `(built-in, source SHA-256)` pairs already traced.
    traced_builtin_bits: Vec<Vec<u64>>,
    /// Per-`(fn_id, callee_idx)` direct-call cache; cleared whenever definitions change.
    resolved_callees: Vec<Vec<Option<CachedCallee>>>,
    /// The memory of [`crate::number_loops`].
    loop_memory: crate::number_loops::Memory,
    view_copies: numbers::ViewCopies,
    outer_loops: outer::OuterLoops,
    /// Method calls by function id, sorted by `pc`; cleared with `resolved_callees`.
    method_sites: Vec<Vec<MethodSite>>,
    /// Cached inheritance chains for global classes (`eval_scope == None`);
    /// cleared in [`Self::invalidate_call_cache`].
    global_class_chains: HashMap<String, CachedClassChain>,
    /// Cached inheritance chains for `.ado`-scoped evaluations (`eval_scope == Some(scope)`);
    /// cleared in [`Self::invalidate_call_cache`].
    scoped_class_chains: HashMap<Arc<str>, HashMap<String, CachedClassChain>>,
    /// Cached visible member-variable metadata for global classes (keyed by class name);
    /// cleared in [`Self::invalidate_call_cache`].
    global_class_fields: HashMap<String, ClassFieldTable>,
    /// Cached visible member-variable metadata for `.ado`-scoped evaluations (keyed by scope then
    /// class name); cleared in [`Self::invalidate_call_cache`].
    scoped_class_fields: HashMap<Arc<str>, HashMap<String, ClassFieldTable>>,
    /// Cached method dispatch metadata for global evaluations (`eval_scope == None`);
    /// cleared in [`Self::invalidate_call_cache`].
    global_class_methods: ClassMethodCacheTable,
    /// Cached method dispatch metadata for `.ado`-scoped evaluations (`eval_scope == Some(scope)`);
    /// cleared in [`Self::invalidate_call_cache`].
    scoped_class_methods: HashMap<Arc<str>, ClassMethodCacheTable>,
    /// Cached construction/destruction plans for global evaluations (`eval_scope == None`);
    /// cleared in [`Self::invalidate_call_cache`].
    global_class_ctors: HashMap<String, Arc<ClassCtorPlan>>,
    /// Cached construction/destruction plans for `.ado`-scoped evaluations (`eval_scope == Some(scope)`);
    /// cleared in [`Self::invalidate_call_cache`].
    scoped_class_ctors: HashMap<Arc<str>, HashMap<String, Arc<ClassCtorPlan>>>,
    /// Frames of calls that ended, empty but for the function, for the next calls of `call_user`.
    frame_pool: Frames,
    /// What calls of compiled functions use again.
    call_kits: calls::CallKits,
    /// Reusable `Vec<Arg<'static>>` buffers pooled across calls.
    arg_buf_pool: Vec<Vec<Arg<'static>>>,
    /// Reusable flat bytecode execution scratch frames pooled across calls (empty on `Clone`).
    bc_scratch_pool: BcScratchPool,
    /// VM-wide bounded scratch buffer pool for `RealMatrix` temporaries (`<= 32 MiB`, `<= 32` bufs;
    /// empty on `Clone` and cleared on `mata clear`).
    pub(crate) scratch_pool: crate::scratch_pool::ScratchPool,
    /// Per-`(fn_id, ic_idx)` `Arc<StructLayout>` field inline caches; cleared on definition change.
    bc_field_ics: Vec<Vec<bc_exec::FieldIc>>,
    /// Per-`fn_id` lazily-compiled class-method bytecode keyed by `(ctx.scope, ctx.class)`;
    /// cleared in [`Self::invalidate_call_cache`] whenever class/function definitions change.
    bc_method_cache: Vec<Option<MethodBcCacheEntry>>,
    /// Global class definitions.
    classes: HashMap<String, Arc<ClassDef>>,
    /// Classes private to an `.ado` file (like its structs), keyed by interned `Arc<str>` scope.
    scoped_classes: HashMap<Arc<str>, HashMap<String, Arc<ClassDef>>>,
    /// Global method bodies by `class -> method`, defined independently of the class definition.
    methods: ClassMethodTable,
    /// Method bodies private to an `.ado` file, by `scope -> class -> method`.
    scoped_methods: HashMap<Arc<str>, ClassMethodTable>,
    /// Storage of global static member variables by `declaring_class -> member`.
    global_statics: ClassStaticTable,
    /// Storage of `.ado`-private static member variables by `owner_scope -> declaring_class -> member`.
    scoped_statics: HashMap<Arc<str>, ClassStaticTable>,
    /// Nesting of class instance construction (a class holding itself never ends).
    constructing: usize,
    /// State of stateful built-ins (regex captures, open files, timers).
    pub(crate) runtime: crate::stdlib::Runtime,
    /// Execution engine selected for compiled free functions (`RUSTATA_MATA_ENGINE`).
    engine_mode: MataEngineMode,
    /// Opt-in toggle for execution-path counters (`RUSTATA_MATA_COUNTERS`).
    collect_counters: bool,
    /// Recorded execution-path counts when `collect_counters` is enabled.
    exec_counters: MataExecCounters,
    /// True inside a parallel `for`-loop worker VM (disables nested `TryParallelFor` dispatch).
    pub(crate) in_parallel_worker: bool,
    /// True during a serial pilot of an outer candidate parallel loop (suppresses inner
    /// `TryParallelFor` dispatch while keeping normal parent serial semantics & scratch budget).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) suppress_parallel_dispatch: bool,
    /// Test-only hook to bypass the serial pilot & back-off in targeted engine-mechanics tests.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) parallel_force_dispatch: bool,
    /// Enclosing parent call-stack depth inherited by a parallel worker VM so `MAX_CALL_DEPTH`
    /// (`r(3003)`) matches serial execution identically.
    base_call_depth: usize,
    /// Per-VM scratch-pool byte ceiling (`usize::MAX` on main VM -> uses pool's 32 MiB cap;
    /// `MAX_SCRATCH_BYTES / n_workers` on parallel workers so total retained scratch <= 32 MiB).
    pub(crate) scratch_budget_bytes: usize,
    /// Structured trace events captured by parallel workers and replayed in ascending iteration
    /// order through the parent VM's dedup tables (`None` on serial/WASM VMs).
    #[cfg(not(target_arch = "wasm32"))]
    worker_trace_events: Option<Vec<WorkerTraceEvent>>,
    /// Per-`(fn_id, plan_idx, scope)` cache of transitive loop purity / symbolic RNG schedules,
    /// invalidated whenever function/struct/class definitions change (`invalidate_call_cache`).
    #[cfg(not(target_arch = "wasm32"))]
    parallel_purity_cache: HashMap<ParallelPurityKey, ParallelPurityResult>,
    /// Per-`(fn_id, plan_idx)` adaptive dispatch back-off (`PilotCheap` vs `BatchSlow`).
    #[cfg(not(target_arch = "wasm32"))]
    parallel_site_backoff: HashMap<(u32, u16), ParallelSiteBackoff>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum ParallelSiteBackoff {
    /// Previous entry was rejected by the serial pilot (and optional 75% dry-run) as too cheap;
    /// subsequent entries run a near-free 1-iteration pilot probe (and skip the 75% dry-run unless
    /// `total_trips > last_trips * 2`) so heavier calls at the same site immediately wake up.
    PilotCheap {
        last_trips: usize,
        prev_slow_level: u32,
    },
    /// Previous entry passed the pilot yet its first full parallel batch was slower than summed
    /// worker CPU time; skips dispatch for `skip_remaining` entries unless trips or 1-iter cost
    /// grows by more than 2x.
    BatchSlow {
        skip_remaining: u32,
        level: u32,
        last_trips: usize,
        last_iter_ns: u128,
    },
}

#[cfg(not(target_arch = "wasm32"))]
type ParallelPurityKey = (u32, u16, Option<String>);
#[cfg(not(target_arch = "wasm32"))]
type ParallelPurityResult =
    Result<Arc<crate::parallel::ResolvedLoopPurity>, crate::parallel::ParallelRejectReason>;

/// Structured trace event emitted inside a parallel worker VM and replayed deterministically
/// through the parent VM's exact `traced_user_fn_counts` / `traced_builtin_bits` dedup tables.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub(crate) enum WorkerTraceEvent {
    Builtin {
        sha_idx: usize,
        word: usize,
        mask: u64,
        name: String,
        sha: String,
    },
    UserFn {
        fn_id: u32,
        name: String,
        sha: String,
    },
}

impl Default for MataVm {
    fn default() -> Self {
        let engine_mode = MataEngineMode::from_env();
        #[cfg(not(target_arch = "wasm32"))]
        let collect_counters = std::env::var("RUSTATA_MATA_COUNTERS")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        #[cfg(target_arch = "wasm32")]
        let collect_counters = false;
        Self {
            slots: SlotStore::default(),
            globals: BTreeMap::default(),
            functions: BTreeMap::default(),
            scoped_functions: BTreeMap::default(),
            structs: BTreeMap::default(),
            scoped_structs: BTreeMap::default(),
            pinned: HashSet::default(),
            frames: Vec::default(),
            suspended_frames: Vec::default(),
            active_member_args: 0,
            pending_args: Vec::default(),
            pending_member_args: 0,
            next_ptr_epoch: 1,
            live_path_ptr_by_loc: HashMap::default(),
            live_detached_ptrs_by_slot: HashMap::default(),
            live_path_ptrs_by_prefix: HashMap::default(),
            live_path_ptr_roots: HashSet::default(),
            max_path_ptr_depth: 0,
            path_ptr_targets: HashMap::default(),
            moved_path_ptrs: HashMap::default(),
            detached_ptr_slots: Vec::default(),
            next_ptr_gc_threshold: 64,
            next_ptr_map_gc_threshold: 4096,
            scope: None,
            scope_arc: None,
            source_sha256: None,
            source_sha_id: None,
            nesting: 0,
            next_fn_id: 0,
            sha_ids: HashMap::default(),
            traced_user_fn_counts: Vec::default(),
            traced_builtin_bits: Vec::default(),
            resolved_callees: Vec::default(),
            loop_memory: crate::number_loops::Memory::default(),
            view_copies: numbers::ViewCopies::default(),
            outer_loops: outer::OuterLoops::default(),
            method_sites: Vec::default(),
            global_class_chains: HashMap::default(),
            scoped_class_chains: HashMap::default(),
            global_class_fields: HashMap::default(),
            scoped_class_fields: HashMap::default(),
            global_class_methods: HashMap::default(),
            scoped_class_methods: HashMap::default(),
            global_class_ctors: HashMap::default(),
            scoped_class_ctors: HashMap::default(),
            frame_pool: Vec::default(),
            call_kits: calls::CallKits::default(),
            arg_buf_pool: Vec::default(),
            bc_scratch_pool: BcScratchPool::default(),
            scratch_pool: crate::scratch_pool::ScratchPool::default(),
            bc_field_ics: Vec::default(),
            bc_method_cache: Vec::default(),
            classes: HashMap::default(),
            scoped_classes: HashMap::default(),
            methods: HashMap::default(),
            scoped_methods: HashMap::default(),
            global_statics: HashMap::default(),
            scoped_statics: HashMap::default(),
            constructing: 0,
            runtime: crate::stdlib::Runtime::default(),
            engine_mode,
            collect_counters,
            exec_counters: MataExecCounters::default(),
            in_parallel_worker: false,
            #[cfg(not(target_arch = "wasm32"))]
            suppress_parallel_dispatch: false,
            #[cfg(all(test, not(target_arch = "wasm32")))]
            parallel_force_dispatch: false,
            base_call_depth: 0,
            scratch_budget_bytes: usize::MAX,
            #[cfg(not(target_arch = "wasm32"))]
            worker_trace_events: None,
            #[cfg(not(target_arch = "wasm32"))]
            parallel_purity_cache: HashMap::default(),
            #[cfg(not(target_arch = "wasm32"))]
            parallel_site_backoff: HashMap::default(),
        }
    }
}

/// Definitions captured by [`MataVm::definitions_snapshot`] for one `.ado` file scope.
#[derive(Debug, Clone)]
pub struct DefinitionsSnapshot {
    scope: String,
    functions: BTreeMap<String, Arc<UserFunction>>,
    structs: BTreeMap<String, StoredStruct>,
    scoped_functions: Option<BTreeMap<String, Arc<UserFunction>>>,
    scoped_structs: Option<BTreeMap<String, StoredStruct>>,
    classes: HashMap<String, Arc<ClassDef>>,
    scoped_classes: Option<HashMap<String, Arc<ClassDef>>>,
    methods: ClassMethodTable,
    scoped_methods: Option<ClassMethodTable>,
}

// ---------------------------------------------------------------------------------------------
// Small value helpers shared with the standard library
// ---------------------------------------------------------------------------------------------

pub(crate) fn real_scalar_value(x: f64) -> MataValue {
    MataValue::RealMatrix(Matrix::scalar(MataReal::new(x)))
}

pub(crate) fn bool_value(b: bool) -> MataValue {
    real_scalar_value(if b { 1.0 } else { 0.0 })
}

pub(crate) fn conformability(message: impl Into<String>) -> MataError {
    MataError::Conformability(message.into())
}

pub(crate) fn not_found(name: &str) -> MataError {
    MataError::runtime(RC_NOT_FOUND, format!("{name} not found"))
}

pub(crate) fn scalar_required(what: &str) -> MataError {
    MataError::runtime(
        RC_SCALAR_REQUIRED,
        format!("{what}: matrix found where scalar required"),
    )
}

pub(crate) fn real_required(what: &str) -> MataError {
    MataError::TypeMismatch {
        rc: RC_REAL_REQUIRED,
        message: format!("{what}: nonreal found where real required"),
    }
}

pub(crate) fn nonreal(what: &str) -> MataError {
    MataError::TypeMismatch {
        rc: RC_NONREAL,
        message: format!("{what}: nonreal found where real required"),
    }
}

pub(crate) fn string_required(what: &str) -> MataError {
    MataError::TypeMismatch {
        rc: RC_STRING_REQUIRED,
        message: format!("{what}: nonstring found where string required"),
    }
}

/// Elementwise arithmetic on two reals: any missing operand gives `.`.
#[inline]
pub(crate) fn arith(a: MataReal, b: MataReal, f: impl Fn(f64, f64) -> f64) -> MataReal {
    match (a.value(), b.value()) {
        (Some(x), Some(y)) => MataReal::new(f(x, y)),
        _ => MataReal::MISSING,
    }
}

#[inline]
pub(crate) fn unary_real(a: MataReal, f: impl Fn(f64) -> f64) -> MataReal {
    a.value().map_or(MataReal::MISSING, |x| MataReal::new(f(x)))
}

/// Mata truth: nonzero (missing included) is true.
#[inline]
pub(crate) fn truth(a: MataReal) -> bool {
    a.is_missing() || a.to_stata_double() != 0.0
}

#[inline]
pub(crate) fn real_bool(b: bool) -> MataReal {
    if b { MataReal::ONE } else { MataReal::ZERO }
}

/// Mata's `eltype()` of a value.
pub(crate) fn eltype_name(v: &MataValue) -> &'static str {
    match v {
        MataValue::RealMatrix(_) => "real",
        MataValue::StringMatrix(_) => "string",
        MataValue::ComplexMatrix(_) => "complex",
        MataValue::Pointer(_) => "pointer",
        MataValue::Struct(m) if m.as_slice().iter().any(MataStruct::is_class) => "class",
        MataValue::Struct(_) => "struct",
        MataValue::AssocArray(_) => "struct",
        MataValue::View(v) => match v.kind() {
            ViewKind::Numeric => "real",
            ViewKind::String => "string",
        },
        MataValue::Void => "void",
    }
}

/// Mata's `orgtype()` of a shape.
pub(crate) fn orgtype_name(shape: (usize, usize)) -> &'static str {
    match shape {
        (1, 1) => "scalar",
        (1, _) => "rowvector",
        (_, 1) => "colvector",
        _ => "matrix",
    }
}

/// Default value of a declared variable or struct member of type `ty`.
fn default_for_org(org: Option<OrgType>) -> (usize, usize) {
    match org {
        Some(OrgType::Scalar) => (1, 1),
        Some(OrgType::RowVector | OrgType::Vector) => (1, 0),
        Some(OrgType::ColVector) => (0, 1),
        Some(OrgType::Matrix) | None => (0, 0),
    }
}

/// A matrix of one element type, used by the generic shape operations.
macro_rules! map_matrix {
    ($value:expr, $m:ident => $body:expr, $other:expr) => {
        match $value {
            MataValue::RealMatrix($m) => MataValue::RealMatrix($body),
            MataValue::StringMatrix($m) => MataValue::StringMatrix($body),
            MataValue::ComplexMatrix($m) => MataValue::ComplexMatrix($body),
            MataValue::Pointer($m) => MataValue::Pointer($body),
            MataValue::Struct($m) => MataValue::Struct($body),
            _ => $other,
        }
    };
}
pub(crate) use map_matrix;

/// Select rows and columns (0-based; `None` = all) of any matrix value.
pub(crate) fn select_value(
    v: &MataValue,
    rows: Option<&[usize]>,
    cols: Option<&[usize]>,
) -> MataResult<MataValue> {
    Ok(map_matrix!(v, m => m.select(rows, cols)?, {
        return Err(MataError::type_mismatch(format!(
            "{} cannot be subscripted",
            v.type_name()
        )));
    }))
}

/// Transpose any matrix value (complex values are conjugated).
pub(crate) fn transpose_value_tracked(v: &MataValue) -> MataResult<(MataValue, bool)> {
    match v {
        MataValue::ComplexMatrix(m) => {
            let (t, used_opt) = m.try_transpose_tracked()?;
            Ok((
                MataValue::ComplexMatrix(
                    t.try_map_owned(|c| MataComplex::from_parts(c.re, unary_real(c.im, |x| -x)))?,
                ),
                used_opt,
            ))
        }
        MataValue::RealMatrix(m) => {
            let (t, used_opt) = m.try_transpose_tracked()?;
            Ok((MataValue::RealMatrix(t), used_opt))
        }
        MataValue::StringMatrix(m) => {
            let (t, used_opt) = m.try_transpose_tracked()?;
            Ok((MataValue::StringMatrix(t), used_opt))
        }
        MataValue::Pointer(m) => {
            let (t, used_opt) = m.try_transpose_tracked()?;
            Ok((MataValue::Pointer(t), used_opt))
        }
        MataValue::Struct(m) => {
            let (t, used_opt) = m.try_transpose_tracked()?;
            Ok((MataValue::Struct(t), used_opt))
        }
        other => Err(MataError::type_mismatch(format!(
            "{} cannot be transposed",
            other.type_name()
        ))),
    }
}

pub(crate) fn transpose_value_with_scratch(
    v: &MataValue,
    scratch: Option<&mut crate::scratch_pool::ScratchPool>,
) -> MataResult<(MataValue, bool)> {
    match v {
        MataValue::RealMatrix(m) => {
            let (t, used_opt) = m.try_transpose_with_scratch(scratch)?;
            Ok((MataValue::RealMatrix(t), used_opt))
        }
        _ => transpose_value_tracked(v),
    }
}

/// `a , b` (`horizontal`) or `a \ b` of two real matrices. Below [`MIN_GROWN`] elements a pooled buffer
/// is cheaper than one that grows ([`Matrix::try_append`]).
fn join_reals(
    mut a: RealMatrix,
    b: RealMatrix,
    horizontal: bool,
    mut scratch: Option<&mut crate::scratch_pool::ScratchPool>,
    scratch_budget: usize,
) -> MataResult<RealMatrix> {
    use crate::value::MissingState as M;
    let ((ar, ac), (br, bc)) = (a.shape(), b.shape());
    let (conform, joined, sign) = if horizontal {
        (ar == br, ac.checked_add(bc), ",")
    } else {
        (ac == bc, ar.checked_add(br), "\\")
    };
    if !conform {
        return Err(conformability(format!("{ar} x {ac} {sign} {br} x {bc}")));
    }
    let joined = joined.ok_or_else(|| MataError::runtime(3900, "join: out of memory"))?;
    let (rows, cols) = if horizontal {
        (ar, joined)
    } else {
        (joined, ac)
    };
    if rows == 0 || cols == 0 {
        return Matrix::empty(rows, cols);
    }
    if b.is_empty() {
        return Ok(a);
    }
    if a.is_empty() {
        return Ok(b);
    }
    let missing = joined_missing(&a, &b);
    let in_order = !horizontal || ar == 1;
    if in_order && a.len() >= MIN_GROWN && a.try_append(b.as_slice(), (rows, cols), missing)? {
        if let Some(pool) = scratch {
            recycle_real_matrix_within_budget(pool, scratch_budget, b);
        }
        return Ok(a);
    }
    let mut data = match scratch.as_deref_mut() {
        Some(pool) => pool.take_reals(rows, cols)?.0,
        None => crate::value::alloc_elements(rows, cols)?,
    };
    let (x, y) = (a.as_slice(), b.as_slice());
    if in_order {
        data.extend_from_slice(x);
        data.extend_from_slice(y);
    } else {
        let mut put = |part: &[MataReal]| match part {
            [one] => data.push(*one),
            many => data.extend_from_slice(many),
        };
        for r in 0..rows {
            put(&x[r * ac..(r + 1) * ac]);
            put(&y[r * bc..(r + 1) * bc]);
        }
    }
    if let Some(pool) = scratch {
        recycle_real_matrix_within_budget(pool, scratch_budget, a);
        recycle_real_matrix_within_budget(pool, scratch_budget, b);
    }
    match missing {
        M::Unknown => Matrix::from_vec(rows, cols, data),
        known => RealMatrix::from_certified_vec(rows, cols, data, known == M::Any),
    }
}

/// Smallest matrix that grows in place in `x = x \ y`.
const MIN_GROWN: usize = 64;

/// What is known about missing values in `a , b` and `a \ b`.
fn joined_missing(a: &RealMatrix, b: &RealMatrix) -> crate::value::MissingState {
    use crate::value::MissingState as M;
    match (a.missing_state(), b.missing_state()) {
        (M::None, M::None) => M::None,
        (M::Any, _) | (_, M::Any) => M::Any,
        _ => M::Unknown,
    }
}

/// The shape of `a , b` (`horizontal`) or `a \ b`, if that is all elements of `a` and then those of `b`,
/// and of the type of `a`.
fn appended_shape(a: &MataValue, b: &MataValue, horizontal: bool) -> Option<(usize, usize)> {
    use MataValue as V;
    if !matches!(
        (a, b),
        (V::RealMatrix(_), V::RealMatrix(_))
            | (V::StringMatrix(_), V::StringMatrix(_))
            | (V::ComplexMatrix(_), V::ComplexMatrix(_) | V::RealMatrix(_))
            | (V::Pointer(_), V::Pointer(_))
            | (V::Struct(_), V::Struct(_))
    ) {
        return None;
    }
    match (a.shape(), b.shape()) {
        ((1, ac), (1, bc)) if horizontal => Some((1, ac.checked_add(bc)?)),
        ((ar, ac), (br, bc)) if !horizontal && ac == bc => Some((ar.checked_add(br)?, ac)),
        _ => None,
    }
}

/// Make `a` the value of `a , b` or `a \ b` in the buffer that it has. `false`: that does not go. Then,
/// and after an error, `a` is as it was.
fn try_append_value(a: &mut MataValue, b: &MataValue, horizontal: bool) -> MataResult<bool> {
    use crate::value::MissingState::Unknown;
    use MataValue as V;
    let Some(shape) = appended_shape(a, b, horizontal) else {
        return Ok(false);
    };
    match (a, b) {
        (V::RealMatrix(x), V::RealMatrix(y)) => {
            let missing = joined_missing(x, y);
            x.try_append(y.as_slice(), shape, missing)
        }
        (V::StringMatrix(x), V::StringMatrix(y)) => x.try_append(y.as_slice(), shape, Unknown),
        (V::ComplexMatrix(x), V::ComplexMatrix(y)) => x.try_append(y.as_slice(), shape, Unknown),
        (V::ComplexMatrix(x), V::RealMatrix(y)) if x.is_unique_dense() => {
            let y = y.try_map(|r| MataComplex::from_real(*r))?;
            x.try_append(y.as_slice(), shape, Unknown)
        }
        (V::Pointer(x), V::Pointer(y)) => x.try_append(y.as_slice(), shape, Unknown),
        (V::Struct(x), V::Struct(y)) => x.try_append(y.as_slice(), shape, Unknown),
        _ => Ok(false),
    }
}

/// Whether `a` in `x = a \ b` could grow in place if the one other holder of its buffer, which would
/// have to be `x`, let go of it.
fn could_grow_at_target(a: &MataValue, b: &MataValue, horizontal: bool) -> bool {
    let (len, holders) = match a {
        MataValue::RealMatrix(m) => (m.len(), m.holders()),
        MataValue::StringMatrix(m) => (m.len(), m.holders()),
        MataValue::ComplexMatrix(m) => (m.len(), m.holders()),
        MataValue::Pointer(m) => (m.len(), m.holders()),
        MataValue::Struct(m) => (m.len(), m.holders()),
        _ => (0, 0),
    };
    len >= MIN_GROWN && holders == 2 && appended_shape(a, b, horizontal).is_some()
}

/// The value that `path` leads to from `root`, if nobody else holds it or anything around it, so that
/// what is done to it is seen there only.
fn unshared_value<'a>(root: &'a mut MataValue, path: &[PathStep]) -> Option<&'a mut MataValue> {
    match unshared_node(root, path)? {
        NodeMut::Value(v) => Some(v),
        NodeMut::Elem(_) => None,
    }
}

/// Like [`unshared_value`], also for an element of a vector of instances.
fn unshared_node<'a>(root: &'a mut MataValue, path: &[PathStep]) -> Option<NodeMut<'a>> {
    let mut node = NodeMut::Value(root);
    for step in path {
        node = match (node, step) {
            (NodeMut::Value(MataValue::Struct(m)), PathStep::Elem(i)) => {
                NodeMut::Elem(m.unshared_mut()?.get_mut(*i)?)
            }
            // A member of a struct vector is one of its first element, as for every other write
            (NodeMut::Value(MataValue::Struct(m)), PathStep::Field(name)) => {
                NodeMut::Value(m.unshared_mut()?.first_mut()?.unshared_field_mut(name)?)
            }
            (NodeMut::Elem(s), PathStep::Field(name)) => {
                NodeMut::Value(s.unshared_field_mut(name)?)
            }
            (NodeMut::Elem(s), PathStep::Elem(0)) => NodeMut::Elem(s),
            _ => return None,
        };
    }
    Some(node)
}

/// `x = a , b` (`horizontal`) or `x = a \ b` in the buffer of `x`, if that is the one of `a` and nobody
/// else holds it. If not, `a` and `b` come back. Then, and after an error, `x` is as it was.
fn grow_target(
    x: &mut MataValue,
    a: MataValue,
    b: MataValue,
    horizontal: bool,
) -> MataResult<Result<(), (MataValue, MataValue)>> {
    let same = match (&*x, &a) {
        (MataValue::RealMatrix(x), MataValue::RealMatrix(a)) => x.shares_buffer(a),
        (MataValue::StringMatrix(x), MataValue::StringMatrix(a)) => x.shares_buffer(a),
        (MataValue::ComplexMatrix(x), MataValue::ComplexMatrix(a)) => x.shares_buffer(a),
        (MataValue::Pointer(x), MataValue::Pointer(a)) => x.shares_buffer(a),
        (MataValue::Struct(x), MataValue::Struct(a)) => x.shares_buffer(a),
        _ => false,
    };
    if !same {
        return Ok(Err((a, b)));
    }
    drop(a); // `x` holds the same
    if try_append_value(x, &b, horizontal)? {
        Ok(Ok(()))
    } else {
        Ok(Err((x.clone(), b)))
    }
}

fn hjoin<T: Clone>(a: &Matrix<T>, b: &Matrix<T>) -> MataResult<Matrix<T>> {
    if a.rows() != b.rows() {
        return Err(conformability(format!(
            "{} x {} , {} x {}",
            a.rows(),
            a.cols(),
            b.rows(),
            b.cols()
        )));
    }
    let cols = a
        .cols()
        .checked_add(b.cols())
        .ok_or_else(|| MataError::runtime(3900, "horizontal join: out of memory"))?;
    let mut data = crate::value::alloc_elements(a.rows(), cols)?;
    for r in 0..a.rows() {
        data.extend_from_slice(a.row(r).unwrap_or(&[]));
        data.extend_from_slice(b.row(r).unwrap_or(&[]));
    }
    Matrix::from_vec(a.rows(), cols, data)
}

fn vjoin<T: Clone>(a: &Matrix<T>, b: &Matrix<T>) -> MataResult<Matrix<T>> {
    if a.cols() != b.cols() {
        return Err(conformability(format!(
            "{} x {} \\ {} x {}",
            a.rows(),
            a.cols(),
            b.rows(),
            b.cols()
        )));
    }
    let rows = a
        .rows()
        .checked_add(b.rows())
        .ok_or_else(|| MataError::runtime(3900, "vertical join: out of memory"))?;
    let mut data = crate::value::alloc_elements(rows, a.cols())?;
    data.extend_from_slice(a.as_slice());
    data.extend_from_slice(b.as_slice());
    Matrix::from_vec(rows, a.cols(), data)
}

/// `a , b` (`horizontal`) or `a \ b`.
pub(crate) fn join_values(a: &MataValue, b: &MataValue, horizontal: bool) -> MataResult<MataValue> {
    macro_rules! join {
        ($x:expr, $y:expr) => {
            if horizontal {
                hjoin($x, $y)?
            } else {
                vjoin($x, $y)?
            }
        };
    }
    Ok(match (a, b) {
        (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => MataValue::RealMatrix(join!(x, y)),
        (MataValue::StringMatrix(x), MataValue::StringMatrix(y)) => {
            MataValue::StringMatrix(join!(x, y))
        }
        (MataValue::ComplexMatrix(x), MataValue::ComplexMatrix(y)) => {
            MataValue::ComplexMatrix(join!(x, y))
        }
        (MataValue::RealMatrix(x), MataValue::ComplexMatrix(y)) => {
            MataValue::ComplexMatrix(join!(&x.try_map(|r| MataComplex::from_real(*r))?, y))
        }
        (MataValue::ComplexMatrix(x), MataValue::RealMatrix(y)) => {
            MataValue::ComplexMatrix(join!(x, &y.try_map(|r| MataComplex::from_real(*r))?))
        }
        (MataValue::Pointer(x), MataValue::Pointer(y)) => MataValue::Pointer(join!(x, y)),
        (MataValue::Struct(x), MataValue::Struct(y)) => MataValue::Struct(join!(x, y)),
        _ => {
            return Err(MataError::type_mismatch(format!(
                "cannot join {} with {}",
                a.type_name(),
                b.type_name()
            )));
        }
    })
}

/// The shape of a c-conformable colon operation, or `r(3200)`.
pub(crate) fn colon_shape(a: (usize, usize), b: (usize, usize)) -> MataResult<(usize, usize)> {
    if a == b {
        return Ok(a);
    }
    if a == (1, 1) {
        return Ok(b);
    }
    if b == (1, 1) {
        return Ok(a);
    }
    if a.0 == 1 && a.1 == b.1 {
        return Ok(b);
    }
    if b.0 == 1 && a.1 == b.1 {
        return Ok(a);
    }
    if a.1 == 1 && a.0 == b.0 {
        return Ok(b);
    }
    if b.1 == 1 && a.0 == b.0 {
        return Ok(a);
    }
    Err(conformability(format!(
        "{} x {} and {} x {} are not c-conformable",
        a.0, a.1, b.0, b.1
    )))
}

/// Element of a broadcast operand at result position `(i, j)`.
#[inline]
pub(crate) fn bcast<T>(m: &Matrix<T>, i: usize, j: usize) -> &T {
    let (r, c) = m.shape();
    let ii = if r == 1 { 0 } else { i };
    let jj = if c == 1 { 0 } else { j };
    &m.as_slice()[ii * c + jj]
}

/// Elementwise colon operation over two matrices of possibly different element types.
/// Specializes same-shape, scalar-broadcast, row-broadcast, and column-broadcast layouts
/// to eliminate per-element `bcast` branches and support zero-alloc `1×1` scalar results.
pub(crate) fn colon_map<A, B, C>(
    a: &Matrix<A>,
    b: &Matrix<B>,
    mut f: impl FnMut(&A, &B) -> C,
) -> MataResult<Matrix<C>> {
    let sa = a.shape();
    let sb = b.shape();
    let (rows, cols) = colon_shape(sa, sb)?;
    if rows == 0 || cols == 0 {
        return Matrix::empty(rows, cols);
    }
    let a_s = a.as_slice();
    let b_s = b.as_slice();
    if rows == 1 && cols == 1 {
        return Ok(Matrix::scalar(f(&a_s[0], &b_s[0])));
    }
    let mut data = crate::value::alloc_elements(rows, cols)?;
    if sa == sb {
        for (x, y) in a_s.iter().zip(b_s) {
            data.push(f(x, y));
        }
    } else if sa == (1, 1) {
        let x = &a_s[0];
        for y in b_s {
            data.push(f(x, y));
        }
    } else if sb == (1, 1) {
        let y = &b_s[0];
        for x in a_s {
            data.push(f(x, y));
        }
    } else if sa.0 == 1 {
        // Row broadcast of `a` across rows of `b`.
        for row_b in b_s.chunks_exact(cols) {
            for (x, y) in a_s.iter().zip(row_b) {
                data.push(f(x, y));
            }
        }
    } else if sb.0 == 1 {
        // Row broadcast of `b` across rows of `a`.
        for row_a in a_s.chunks_exact(cols) {
            for (x, y) in row_a.iter().zip(b_s) {
                data.push(f(x, y));
            }
        }
    } else if sa.1 == 1 {
        // Column broadcast of `a` across columns of `b`.
        for (x, row_b) in a_s.iter().zip(b_s.chunks_exact(cols)) {
            for y in row_b {
                data.push(f(x, y));
            }
        }
    } else {
        // Column broadcast of `b` across columns of `a`.
        for (row_a, y) in a_s.chunks_exact(cols).zip(b_s) {
            for x in row_a {
                data.push(f(x, y));
            }
        }
    }
    Matrix::from_vec(rows, cols, data)
}

/// Fallible elementwise colon operation for closures that can fail (e.g. recoverable OOM).
pub(crate) fn try_colon_map<A, B, C>(
    a: &Matrix<A>,
    b: &Matrix<B>,
    mut f: impl FnMut(&A, &B) -> MataResult<C>,
) -> MataResult<Matrix<C>> {
    let sa = a.shape();
    let sb = b.shape();
    let (rows, cols) = colon_shape(sa, sb)?;
    if rows == 0 || cols == 0 {
        return Matrix::empty(rows, cols);
    }
    let a_s = a.as_slice();
    let b_s = b.as_slice();
    if rows == 1 && cols == 1 {
        return Ok(Matrix::scalar(f(&a_s[0], &b_s[0])?));
    }
    let mut data = crate::value::alloc_elements(rows, cols)?;
    for i in 0..rows {
        for j in 0..cols {
            data.push(f(bcast(a, i, j), bcast(b, i, j))?);
        }
    }
    Matrix::from_vec(rows, cols, data)
}

/// Elementwise operation over two equally shaped matrices (`+`, `-` on matrices), or with a
/// scalar on either side when `allow_scalar`.
fn same_shape_map<A, B, C>(
    a: &Matrix<A>,
    b: &Matrix<B>,
    allow_scalar: bool,
    op: &str,
    mut f: impl FnMut(&A, &B) -> C,
) -> MataResult<Matrix<C>> {
    if a.shape() != b.shape() && !(allow_scalar && (a.is_scalar() || b.is_scalar())) {
        return Err(conformability(format!(
            "{} x {} {op} {} x {}",
            a.rows(),
            a.cols(),
            b.rows(),
            b.cols()
        )));
    }
    colon_map(a, b, |x, y| f(x, y))
}

fn try_same_shape_map<A, B, C>(
    a: &Matrix<A>,
    b: &Matrix<B>,
    allow_scalar: bool,
    op: &str,
    f: impl FnMut(&A, &B) -> MataResult<C>,
) -> MataResult<Matrix<C>> {
    if a.shape() != b.shape() && !(allow_scalar && (a.is_scalar() || b.is_scalar())) {
        return Err(conformability(format!(
            "{} x {} {op} {} x {}",
            a.rows(),
            a.cols(),
            b.rows(),
            b.cols()
        )));
    }
    try_colon_map(a, b, f)
}

pub(crate) fn try_complex_of(v: &MataValue) -> MataResult<Option<Cow<'_, ComplexMatrix>>> {
    match v {
        MataValue::ComplexMatrix(m) => Ok(Some(Cow::Borrowed(m))),
        MataValue::RealMatrix(m) => {
            Ok(Some(Cow::Owned(m.try_map(|r| MataComplex::from_real(*r))?)))
        }
        _ => Ok(None),
    }
}

pub(crate) fn c_add(a: MataComplex, b: MataComplex) -> MataComplex {
    MataComplex::from_parts(
        arith(a.re, b.re, |x, y| x + y),
        arith(a.im, b.im, |x, y| x + y),
    )
}

pub(crate) fn c_sub(a: MataComplex, b: MataComplex) -> MataComplex {
    MataComplex::from_parts(
        arith(a.re, b.re, |x, y| x - y),
        arith(a.im, b.im, |x, y| x - y),
    )
}

pub(crate) fn c_mul(a: MataComplex, b: MataComplex) -> MataComplex {
    match (a.re.value(), a.im.value(), b.re.value(), b.im.value()) {
        (Some(ar), Some(ai), Some(br), Some(bi)) => {
            MataComplex::new(ar * br - ai * bi, ar * bi + ai * br)
        }
        _ => MataComplex::MISSING,
    }
}

fn c_div(a: MataComplex, b: MataComplex) -> MataComplex {
    match (a.re.value(), a.im.value(), b.re.value(), b.im.value()) {
        (Some(ar), Some(ai), Some(br), Some(bi)) => {
            let d = br * br + bi * bi;
            if d == 0.0 {
                MataComplex::MISSING
            } else {
                MataComplex::new((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
            }
        }
        _ => MataComplex::MISSING,
    }
}

/// Collapse a complex matrix with all-zero imaginary parts? Mata keeps complex results
/// complex, so this is the identity; kept as a seam.
fn complex_value(m: ComplexMatrix) -> MataValue {
    MataValue::ComplexMatrix(m)
}

/// Matrix multiplication with Mata's missing rule (any missing term makes the element `.`),
/// returning `(result, used_quick_win, used_simd)`. Specializes scalar, tiny (`n*k*m <= 64`),
/// dot-product (`1×k * k×1`), matvec (`n×k * k×1`), rowvec-mat (`1×k * k×m`), and general
/// missing-free `i-p-j` `pulp` SIMD paths while preserving exact `p = 0..k` left-to-right sum order.
pub(crate) fn matmul_tracked(
    a: &RealMatrix,
    b: &RealMatrix,
) -> MataResult<(RealMatrix, bool, bool)> {
    matmul_with_scratch(a, b, None)
}

#[cfg(test)]
pub(crate) fn matmul_scalar_ref(a: &RealMatrix, b: &RealMatrix) -> MataResult<RealMatrix> {
    matmul_inner(a, b, false, None).map(|(m, _, _)| m)
}

pub(crate) fn matmul_with_scratch(
    a: &RealMatrix,
    b: &RealMatrix,
    scratch: Option<&mut crate::scratch_pool::ScratchPool>,
) -> MataResult<(RealMatrix, bool, bool)> {
    matmul_inner(a, b, true, scratch)
}

fn matmul_inner(
    a: &RealMatrix,
    b: &RealMatrix,
    use_opt: bool,
    scratch: Option<&mut crate::scratch_pool::ScratchPool>,
) -> MataResult<(RealMatrix, bool, bool)> {
    if let (Some(x), Some(y)) = (a.as_scalar_copy(), b.as_scalar_copy()) {
        return Ok((Matrix::scalar(arith(x, y, |p, q| p * q)), false, false));
    }
    if a.is_scalar() || b.is_scalar() {
        if use_opt && !a.has_missing() && !b.has_missing() {
            let (res, used_simd) = crate::simd_kernels::elementwise_binop_ref_with_scratch(
                a,
                b,
                crate::simd_kernels::SimdBinOp::Mul,
                scratch,
            )?;
            return Ok((res, false, used_simd));
        }
        return Ok((
            colon_map(a, b, |x, y| arith(*x, *y, |p, q| p * q))?,
            false,
            false,
        ));
    }
    if a.cols() != b.rows() {
        return Err(conformability(format!(
            "{} x {} * {} x {}",
            a.rows(),
            a.cols(),
            b.rows(),
            b.cols()
        )));
    }
    let (n, k, m) = (a.rows(), a.cols(), b.cols());
    if n == 0 || m == 0 {
        return Ok((Matrix::empty(n, m)?, false, false));
    }
    if k == 0 {
        return Ok((Matrix::filled(n, m, MataReal::ZERO)?, false, false));
    }
    if use_opt && n <= 64 && k <= 64 && m <= 64 && n * k * m <= 64 {
        return Ok((crate::tiny_linalg::matmul_tiny(a, b)?, true, false));
    }
    if use_opt && !a.has_missing() && !b.has_missing() {
        let (res, used_simd) = crate::simd_kernels::matmul_finite_simd_with_scratch(a, b, scratch)?;
        return Ok((res, false, used_simd));
    }
    let av = a.as_slice();
    let bv = b.as_slice();

    // Dot product `1 × k * k × 1`: zero heap allocations, exact L->R order.
    if n == 1 && m == 1 {
        let mut acc = 0.0f64;
        for (&x, &y) in av.iter().zip(bv) {
            if x.is_missing() || y.is_missing() {
                return Ok((Matrix::scalar(MataReal::MISSING), false, false));
            }
            acc += x.to_stata_double() * y.to_stata_double();
        }
        return Ok((Matrix::scalar(MataReal::new(acc)), false, false));
    }

    // Matrix × Column vector (`n × k * k × 1`): single output allocation, exact L->R dot per row.
    if m == 1 {
        let b_has_missing = bv.iter().any(|v| v.is_missing());
        let mut data = crate::value::alloc_elements(n, 1)?;
        if b_has_missing {
            data.resize(n, MataReal::MISSING);
        } else {
            for row in av.chunks_exact(k) {
                let mut acc = 0.0f64;
                let mut miss = false;
                for (&x, &y) in row.iter().zip(bv) {
                    if x.is_missing() {
                        miss = true;
                        break;
                    }
                    acc += x.to_stata_double() * y.to_stata_double();
                }
                data.push(if miss {
                    MataReal::MISSING
                } else {
                    MataReal::new(acc)
                });
            }
        }
        return Ok((Matrix::from_vec(n, 1, data)?, false, false));
    }

    if use_opt {
        let res = crate::simd_kernels::matmul_missing_simd(a, b, scratch)?;
        return Ok((res, false, true));
    }
    let any_missing = av.iter().any(|v| v.is_missing()) || bv.iter().any(|v| v.is_missing());
    if !any_missing {
        // Row vector × Matrix (`1 × k * k × m`) with stack accumulator when `m <= 64`.
        if n == 1 && m <= 64 {
            let mut acc = [0.0f64; 64];
            let acc_slice = &mut acc[..m];
            for (p, &x) in av.iter().enumerate() {
                let xv = x.to_stata_double();
                let b_row = &bv[p * m..(p + 1) * m];
                for (o, &y) in acc_slice.iter_mut().zip(b_row) {
                    *o += xv * y.to_stata_double();
                }
            }
            let data = acc_slice.iter().map(|&v| MataReal::new(v)).collect();
            return Ok((Matrix::from_vec(1, m, data)?, false, false));
        }
        let mut builder = crate::value::RealMatrixBuilder::new(n, m)?;
        const TILE: usize = 256;
        let mut acc = [0.0f64; TILE];
        for i in 0..n {
            let a_row = &av[i * k..(i + 1) * k];
            let mut j0 = 0;
            while j0 < m {
                let len = (m - j0).min(TILE);
                let tile = &mut acc[..len];
                tile.fill(0.0);
                for (p, &x) in a_row.iter().enumerate() {
                    let xv = x.to_stata_double();
                    let b_tile = &bv[p * m + j0..p * m + j0 + len];
                    for (o, &y) in tile.iter_mut().zip(b_tile) {
                        *o += xv * y.to_stata_double();
                    }
                }
                for &v in tile.iter() {
                    builder.push(MataReal::new(v));
                }
                j0 += len;
            }
        }
        return Ok((builder.finish()?, false, false));
    }

    let mut builder = crate::value::RealMatrixBuilder::new(n, m)?;
    const TILE: usize = 256;
    let mut acc = [0.0f64; TILE];
    let mut miss = [false; TILE];
    for i in 0..n {
        let a_row = &av[i * k..(i + 1) * k];
        let mut j0 = 0;
        while j0 < m {
            let len = (m - j0).min(TILE);
            let tile = &mut acc[..len];
            let miss_tile = &mut miss[..len];
            tile.fill(0.0);
            miss_tile.fill(false);
            for (p, &x) in a_row.iter().enumerate() {
                let xm = x.is_missing();
                let xv = x.to_stata_double();
                let b_tile = &bv[p * m + j0..p * m + j0 + len];
                for j in 0..len {
                    let y = b_tile[j];
                    if xm || y.is_missing() {
                        miss_tile[j] = true;
                    } else {
                        tile[j] += xv * y.to_stata_double();
                    }
                }
            }
            for j in 0..len {
                builder.push(if miss_tile[j] {
                    MataReal::MISSING
                } else {
                    MataReal::new(tile[j])
                });
            }
            j0 += len;
        }
    }
    Ok((builder.finish()?, false, false))
}

fn kron<T: Clone>(a: &Matrix<T>, b: &Matrix<T>, f: impl Fn(&T, &T) -> T) -> MataResult<Matrix<T>> {
    let (ar, ac) = a.shape();
    let (br, bc) = b.shape();
    let rows = ar
        .checked_mul(br)
        .ok_or_else(|| MataError::runtime(3900, "kronecker product: out of memory"))?;
    let cols = ac
        .checked_mul(bc)
        .ok_or_else(|| MataError::runtime(3900, "kronecker product: out of memory"))?;
    let mut data = crate::value::alloc_elements(rows, cols)?;
    for i in 0..rows {
        for j in 0..cols {
            let x = &a.as_slice()[(i / br) * ac + j / bc];
            let y = &b.as_slice()[(i % br) * bc + j % bc];
            data.push(f(x, y));
        }
    }
    Matrix::from_vec(rows, cols, data)
}

/// Repeat a string `n` times (`"ab" * 3`), returning `r(3900)` on overflow or OOM.
/// Empty strings short-circuit in O(1) without looping or rejecting huge counts.
fn try_repeat_string(s: &MataString, n: MataReal) -> MataResult<MataString> {
    match n.value() {
        Some(k) if k >= 1.0 => {
            let bytes = s.as_bytes();
            if bytes.is_empty() {
                return Ok(MataString::new());
            }
            let count = crate::value::f64_to_count_usize(k, "string repeat")?;
            let total = bytes
                .len()
                .checked_mul(count)
                .ok_or_else(|| MataError::runtime(3900, "string repeat: out of memory"))?;
            let mut out = crate::value::alloc_elements(1, total)?;
            for _ in 0..count {
                out.extend_from_slice(bytes);
            }
            Ok(MataString::from_bytes(out))
        }
        _ => Ok(MataString::new()),
    }
}

/// Element-type class used by the compile-time literal type check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StaticKind {
    Real,
    String,
}

fn static_kind(e: &Expr) -> Option<StaticKind> {
    match &e.kind {
        ExprKind::Real(_) | ExprKind::Missing(_) => Some(StaticKind::Real),
        ExprKind::String { .. } => Some(StaticKind::String),
        ExprKind::Unary {
            op: UnaryOp::Neg | UnaryOp::Not,
            operand,
        } => static_kind(operand).map(|_| StaticKind::Real),
        ExprKind::Unary {
            op: UnaryOp::Transpose,
            operand,
        } => static_kind(operand),
        ExprKind::Binary { op, lhs, rhs } => match op {
            BinaryOp::ColJoin | BinaryOp::RowJoin | BinaryOp::Add | BinaryOp::ColonAdd => {
                let (l, r) = (static_kind(lhs)?, static_kind(rhs)?);
                (l == r).then_some(l)
            }
            BinaryOp::Mul | BinaryOp::ColonMul => match (static_kind(lhs)?, static_kind(rhs)?) {
                (StaticKind::Real, StaticKind::Real) => Some(StaticKind::Real),
                _ => Some(StaticKind::String),
            },
            _ => Some(StaticKind::Real),
        },
        _ => None,
    }
}

/// Compile-time type clashes between literals (`r(3000)`).
fn check_static_types(e: &Expr) -> MataResult<()> {
    let clash = |what: &str| -> MataResult<()> {
        Err(MataError::Syntax(format!("type mismatch in {what}")))
    };
    match &e.kind {
        ExprKind::Unary {
            op: UnaryOp::Neg | UnaryOp::Not,
            operand,
        } if static_kind(operand) == Some(StaticKind::String) => clash("unary operator"),
        ExprKind::Binary { op, lhs, rhs } => {
            if let (Some(l), Some(r)) = (static_kind(lhs), static_kind(rhs)) {
                let ok = match op {
                    BinaryOp::Mul | BinaryOp::ColonMul | BinaryOp::Eq | BinaryOp::Ne => true,
                    BinaryOp::Add
                    | BinaryOp::ColonAdd
                    | BinaryOp::ColJoin
                    | BinaryOp::RowJoin
                    | BinaryOp::ColonEq
                    | BinaryOp::ColonNe
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::ColonLt
                    | BinaryOp::ColonLe
                    | BinaryOp::ColonGt
                    | BinaryOp::ColonGe => l == r,
                    _ => l == StaticKind::Real && r == StaticKind::Real,
                };
                if !ok {
                    return clash(op.symbol());
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// A resolved assignment target: a location plus a final subscript.
/// Deliberately non-`Clone` so `DimSel::List(Vec<usize>)` can never be copied infallibly.
#[derive(Debug)]
pub(super) struct Place {
    pub(super) loc: Loc,
    pub(super) index: Option<Selection>,
}

/// Selected rows and columns (0-based; uses [`DimSel`] for zero-alloc `.`, `[i]`, `a..b`).
type Selection = (DimSel, DimSel);

// ---------------------------------------------------------------------------------------------
// The VM
// ---------------------------------------------------------------------------------------------

impl MataVm {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Currently active user-function execution engine mode.
    #[must_use]
    pub const fn engine_mode(&self) -> MataEngineMode {
        self.engine_mode
    }

    /// Programmatically override the user-function execution engine mode.
    pub fn set_engine_mode(&mut self, mode: MataEngineMode) {
        if self.engine_mode != mode {
            self.engine_mode = mode;
            self.resolved_callees.clear();
        }
    }

    /// Whether opt-in execution-path counters are being recorded.
    #[must_use]
    pub const fn collect_counters(&self) -> bool {
        self.collect_counters
    }

    /// Enable or disable opt-in execution-path counters.
    pub fn set_collect_counters(&mut self, enabled: bool) {
        self.collect_counters = enabled;
    }

    /// Read the recorded execution-path counters.
    #[must_use]
    pub const fn exec_counters(&self) -> &MataExecCounters {
        &self.exec_counters
    }

    /// Zero all execution-path counters.
    pub fn reset_exec_counters(&mut self) {
        self.exec_counters = MataExecCounters::default();
    }

    #[inline]
    pub(crate) fn record_quick_win_op(&mut self) {
        if self.collect_counters {
            self.exec_counters.quick_win_ops += 1;
        }
    }

    #[inline]
    pub(crate) fn record_simd_op(&mut self) {
        if self.collect_counters {
            self.exec_counters.simd_ops += 1;
        }
    }

    #[inline]
    pub(crate) fn record_cow_outcome(&mut self, cow_reused: Option<bool>) {
        if self.collect_counters
            && let Some(reused) = cow_reused
        {
            if reused {
                self.exec_counters.cow_in_place_ops += 1;
            } else {
                self.exec_counters.cow_alloc_ops += 1;
            }
        }
    }

    #[inline]
    pub(crate) fn record_fused_op(&mut self) {
        if self.collect_counters {
            self.exec_counters.fused_ops += 1;
        }
    }

    #[inline]
    pub(crate) fn record_lazy_transpose_op(&mut self) {
        if self.collect_counters {
            self.exec_counters.lazy_transpose_ops += 1;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn record_parallel_loop(&mut self, iters: usize) {
        if self.collect_counters {
            self.exec_counters.parallel_loops += 1;
            self.exec_counters.parallel_loop_iters += iters as u64;
        }
    }

    /// Merge counters recorded by a parallel worker VM back into the parent VM.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn merge_worker_counters(&mut self, other: &MataExecCounters) {
        if !self.collect_counters {
            return;
        }
        self.exec_counters.ast_calls += other.ast_calls;
        self.exec_counters.bytecode_calls += other.bytecode_calls;
        self.exec_counters.quick_win_ops += other.quick_win_ops;
        self.exec_counters.simd_ops += other.simd_ops;
        self.exec_counters.cow_in_place_ops += other.cow_in_place_ops;
        self.exec_counters.cow_alloc_ops += other.cow_alloc_ops;
        self.exec_counters.fused_ops += other.fused_ops;
        self.exec_counters.lazy_transpose_ops += other.lazy_transpose_ops;
    }

    /// Spawn a lightweight, isolated worker [`MataVm`] for one parallel worker thread.
    ///
    /// Shares read-only `Arc`-backed function/struct/class tables, mirrors the parent frame's
    /// `.ado` scope, `source_sha256`, `MAX_CALL_DEPTH`, and trace dedup tables, disables nested
    /// `TryParallelFor`, and caps `scratch_pool` retention to `scratch_budget_bytes`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn spawn_parallel_worker(
        &self,
        scratch_budget_bytes: usize,
        num_locals: usize,
    ) -> Self {
        let mut worker = Self {
            slots: SlotStore::default(),
            globals: BTreeMap::default(),
            functions: self.functions.clone(),
            scoped_functions: self.scoped_functions.clone(),
            structs: self.structs.clone(),
            scoped_structs: self.scoped_structs.clone(),
            pinned: HashSet::default(),
            frames: Vec::with_capacity(8),
            suspended_frames: Vec::default(),
            active_member_args: 0,
            pending_args: Vec::default(),
            pending_member_args: 0,
            next_ptr_epoch: 1,
            live_path_ptr_by_loc: HashMap::default(),
            live_detached_ptrs_by_slot: HashMap::default(),
            live_path_ptrs_by_prefix: HashMap::default(),
            live_path_ptr_roots: HashSet::default(),
            max_path_ptr_depth: 0,
            path_ptr_targets: HashMap::default(),
            moved_path_ptrs: HashMap::default(),
            detached_ptr_slots: Vec::default(),
            next_ptr_gc_threshold: 64,
            next_ptr_map_gc_threshold: 4096,
            scope: self.scope.clone(),
            scope_arc: self.scope_arc.clone(),
            source_sha256: self.source_sha256.clone(),
            source_sha_id: self.source_sha_id,
            nesting: self.nesting,
            next_fn_id: self.next_fn_id,
            sha_ids: self.sha_ids.clone(),
            traced_user_fn_counts: self.traced_user_fn_counts.clone(),
            traced_builtin_bits: self.traced_builtin_bits.clone(),
            resolved_callees: Vec::default(),
            loop_memory: crate::number_loops::Memory::default(),
            view_copies: numbers::ViewCopies::default(),
            outer_loops: outer::OuterLoops::default(),
            method_sites: Vec::default(),
            global_class_chains: HashMap::default(),
            scoped_class_chains: HashMap::default(),
            global_class_fields: HashMap::default(),
            scoped_class_fields: HashMap::default(),
            global_class_methods: HashMap::default(),
            scoped_class_methods: HashMap::default(),
            global_class_ctors: HashMap::default(),
            scoped_class_ctors: HashMap::default(),
            frame_pool: Vec::default(),
            call_kits: self.call_kits.clone(),
            arg_buf_pool: Vec::default(),
            bc_scratch_pool: BcScratchPool::default(),
            scratch_pool: crate::scratch_pool::ScratchPool::default(),
            bc_field_ics: Vec::default(),
            bc_method_cache: Vec::default(),
            classes: self.classes.clone(),
            scoped_classes: self.scoped_classes.clone(),
            methods: HashMap::default(),
            scoped_methods: HashMap::default(),
            global_statics: HashMap::default(),
            scoped_statics: HashMap::default(),
            constructing: 0,
            runtime: crate::stdlib::Runtime::default(),
            engine_mode: self.engine_mode,
            collect_counters: self.collect_counters,
            exec_counters: MataExecCounters::default(),
            in_parallel_worker: true,
            suppress_parallel_dispatch: true,
            #[cfg(test)]
            parallel_force_dispatch: false,
            base_call_depth: self.frames.len().saturating_sub(1),
            scratch_budget_bytes,
            worker_trace_events: Some(Vec::new()),
            parallel_purity_cache: HashMap::default(),
            parallel_site_backoff: HashMap::default(),
        };
        if let Some(parent_frame) = self.frames.last() {
            worker.frames.push(Box::new(Frame {
                function: Arc::clone(&parent_frame.function),
                active_bytecode: parent_frame.active_bytecode.clone(),
                slot_layout: LocalSlotLayout::Bytecode,
                local_slots: vec![None; num_locals],
                locals: HashMap::new(),
                owned: Vec::new(),
                nargs: parent_frame.nargs,
                this: None,
                nominal_types: HashMap::new(),
                member_args: Vec::new(),
            }));
        }
        worker
    }

    /// Take and reset this worker VM's recorded `MataExecCounters` delta for one iteration.
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn take_exec_counters(&mut self) -> MataExecCounters {
        std::mem::take(&mut self.exec_counters)
    }

    /// Take all structured trace events captured during the last parallel worker iteration.
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn take_worker_trace_events(&mut self) -> Vec<WorkerTraceEvent> {
        self.worker_trace_events
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Replay a worker trace event through the parent VM's exact dedup tables so `execution_trace`
    /// is 100% invariant across thread counts (`1T`, `2T`, `4T`, `8T`, `32T`).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn replay_worker_trace_event(
        &mut self,
        host: &mut dyn MataHost,
        ev: WorkerTraceEvent,
    ) {
        match ev {
            WorkerTraceEvent::Builtin {
                sha_idx,
                word,
                mask,
                name,
                sha,
            } => {
                if self.traced_builtin_bits.len() <= sha_idx {
                    self.traced_builtin_bits.resize_with(sha_idx + 1, Vec::new);
                }
                let words = &mut self.traced_builtin_bits[sha_idx];
                if words.len() <= word {
                    words.resize(word + 1, 0);
                }
                if (words[word] & mask) == 0 {
                    words[word] |= mask;
                    host.record_mata_fn_trace(&name, &sha);
                }
            }
            WorkerTraceEvent::UserFn { fn_id, name, sha } => {
                let fn_idx = fn_id as usize;
                if self.traced_user_fn_counts.len() <= fn_idx {
                    self.traced_user_fn_counts.resize(fn_idx + 1, 0);
                }
                let count = &mut self.traced_user_fn_counts[fn_idx];
                if *count < MAX_USER_FN_TRACE_HITS {
                    *count += 1;
                    host.record_mata_fn_trace(&name, &sha);
                }
            }
        }
    }

    /// Look up or populate cached transitive purity resolution for `(fn_id, plan_idx, scope)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn cached_parallel_purity(
        &mut self,
        fn_id: u32,
        plan_idx: u16,
        bf: &crate::bytecode::BytecodeFunc,
        plan: &crate::parallel::ParallelLoopPlan,
    ) -> Result<Arc<crate::parallel::ResolvedLoopPurity>, crate::parallel::ParallelRejectReason>
    {
        let scope = self.current_scope().map(str::to_string);
        let key = (fn_id, plan_idx, scope.clone());
        if let Some(hit) = self.parallel_purity_cache.get(&key) {
            return hit.clone();
        }
        let computed =
            crate::parallel::resolve_loop_purity(self, bf, plan, scope.as_deref()).map(Arc::new);
        if self.parallel_purity_cache.len() < 4096 {
            self.parallel_purity_cache.insert(key, computed.clone());
        }
        computed
    }

    /// Test-only switch to force parallel dispatch (bypassing pilot/back-off) when testing
    /// parallel engine mechanics on small synthetic loops.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn set_parallel_force_dispatch(&mut self, force: bool) {
        self.parallel_force_dispatch = force;
    }

    /// Inspect current per-site adaptive back-off state for `(fn_id, plan_idx)`.
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn parallel_site_backoff_state(
        &self,
        fn_id: u32,
        plan_idx: u16,
    ) -> Option<ParallelSiteBackoff> {
        self.parallel_site_backoff.get(&(fn_id, plan_idx)).copied()
    }

    /// Decrement remaining `BatchSlow` skip count for `(fn_id, plan_idx)`.
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn parallel_site_consume_slow_skip(&mut self, fn_id: u32, plan_idx: u16) {
        if let Some(ParallelSiteBackoff::BatchSlow { skip_remaining, .. }) =
            self.parallel_site_backoff.get_mut(&(fn_id, plan_idx))
            && *skip_remaining > 0
        {
            *skip_remaining -= 1;
        }
    }

    /// Mark `(fn_id, plan_idx)` as `PilotCheap` (future calls run a fast 1-iteration probe and
    /// preserve any prior `BatchSlow` escalation level).
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn parallel_site_mark_pilot_cheap(
        &mut self,
        fn_id: u32,
        plan_idx: u16,
        trips: usize,
    ) {
        let (prev_trips, prev_slow_level) = match self.parallel_site_backoff.get(&(fn_id, plan_idx))
        {
            Some(ParallelSiteBackoff::PilotCheap {
                last_trips,
                prev_slow_level,
            }) => (*last_trips, *prev_slow_level),
            Some(ParallelSiteBackoff::BatchSlow { level, .. }) => (0, *level),
            None => (0, 0),
        };
        self.parallel_site_backoff.insert(
            (fn_id, plan_idx),
            ParallelSiteBackoff::PilotCheap {
                last_trips: prev_trips.max(trips),
                prev_slow_level,
            },
        );
    }

    /// Record whether a full parallel batch at `(fn_id, plan_idx)` beat summed worker CPU time.
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn parallel_site_record_batch_outcome(
        &mut self,
        fn_id: u32,
        plan_idx: u16,
        slow_info: Option<(usize, u128)>,
    ) {
        if let Some((trips, iter_ns)) = slow_info {
            let prev_level = match self.parallel_site_backoff.get(&(fn_id, plan_idx)) {
                Some(ParallelSiteBackoff::BatchSlow { level, .. }) => *level,
                Some(ParallelSiteBackoff::PilotCheap {
                    prev_slow_level, ..
                }) => *prev_slow_level,
                None => 0,
            };
            let next_level = if prev_level == 0 {
                8
            } else {
                prev_level.saturating_mul(2).min(256)
            };
            self.parallel_site_backoff.insert(
                (fn_id, plan_idx),
                ParallelSiteBackoff::BatchSlow {
                    skip_remaining: next_level,
                    level: next_level,
                    last_trips: trips,
                    last_iter_ns: iter_ns,
                },
            );
        } else {
            self.parallel_site_backoff.remove(&(fn_id, plan_idx));
        }
    }

    /// Reclaim every local slot allocated during one parallel worker iteration so worker memory
    /// stays strictly O(1) across arbitrarily many iterations.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reclaim_parallel_worker_slots(&mut self) {
        if let Some(frame) = self.frames.last_mut() {
            frame.local_slots.fill(None);
            let owned = std::mem::take(&mut frame.owned);
            for id in owned {
                let _ = self.free_raw_slot(id);
            }
        }
        self.enforce_scratch_budget();
    }

    /// Enforce this VM's `scratch_budget_bytes` ceiling (`32 MiB` serial, `32 MiB / W` per worker).
    #[inline]
    pub(crate) fn enforce_scratch_budget(&mut self) {
        if self.scratch_pool.retained_bytes() > self.scratch_budget_bytes {
            self.scratch_pool.clear();
        }
    }

    /// Recycle a uniquely-owned `RealMatrix` buffer only if its exact backing capacity fits within
    /// `scratch_budget_bytes` (prevents transient capacity overshoots on parallel worker VMs).
    #[inline]
    pub(crate) fn recycle_real_matrix_bounded(&mut self, m: RealMatrix) {
        recycle_real_matrix_within_budget(&mut self.scratch_pool, self.scratch_budget_bytes, m);
    }

    #[inline]
    pub(crate) fn eval_binary_op(
        &mut self,
        op: BinaryOp,
        a: MataValue,
        b: MataValue,
    ) -> MataResult<MataValue> {
        let budget = if self.in_parallel_worker {
            self.scratch_budget_bytes
        } else {
            usize::MAX
        };
        let (res, used_quick_win, used_simd, cow_reused) =
            match binary_op_detailed_with_scratch_budget(
                op,
                a,
                b,
                Some(&mut self.scratch_pool),
                budget,
            ) {
                Ok(out) => out,
                Err(e) => {
                    if e.stata_rc() == 3900 {
                        self.scratch_pool.clear();
                    }
                    return Err(e);
                }
            };
        if self.in_parallel_worker {
            self.enforce_scratch_budget();
        }
        if used_quick_win {
            self.record_quick_win_op();
        }
        if used_simd {
            self.record_simd_op();
        }
        self.record_cow_outcome(cow_reused);
        Ok(res)
    }

    /// [`Self::eval_binary_op`] for `,` and `\`.
    pub(crate) fn eval_join(
        &mut self,
        op: BinaryOp,
        a: MataValue,
        b: MataValue,
    ) -> MataResult<MataValue> {
        match (a, b) {
            (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) if !self.in_parallel_worker => {
                let pool = Some(&mut self.scratch_pool);
                let joined = join_reals(x, y, op == BinaryOp::ColJoin, pool, usize::MAX);
                if matches!(&joined, Err(e) if e.stata_rc() == 3900) {
                    self.scratch_pool.clear();
                }
                joined.map(MataValue::RealMatrix)
            }
            (a, b) => self.eval_binary_op(op, a, b),
        }
    }

    /// `X = a , b` or `X = a \ b`, where `loc` is `X`, and `a` was read from it a moment ago:
    /// [`grow_target`]. The old value stays there until nothing can fail any more, because other
    /// names, pointers and the caller see it after an error.
    pub(super) fn grow_at(
        &mut self,
        loc: &Loc,
        op: BinaryOp,
        a: MataValue,
        b: MataValue,
    ) -> MataResult<Result<(), (MataValue, MataValue)>> {
        // What stands for an element of the old structs needs them ([`Self::write_raw_slot`]).
        if matches!(a, MataValue::Struct(_)) && self.has_live_member_refs() {
            return Ok(Err((a, b)));
        }
        let live = self.resolve_live_loc(loc);
        let root = self.slots.get_mut(live.slot).ok();
        match root.and_then(|root| unshared_value(root, &live.path)) {
            Some(x) => grow_target(x, a, b, op == BinaryOp::ColJoin),
            None => Ok(Err((a, b))),
        }
    }

    #[inline]
    pub(crate) fn eval_neg_real(&mut self, m: RealMatrix) -> MataResult<RealMatrix> {
        if !m.is_scalar() && !m.has_missing() {
            let (out, used_simd, cow_reused) = crate::simd_kernels::unary_simd_owned_tracked(
                m,
                crate::simd_kernels::SimdUnaryOp::Neg,
            )?;
            if used_simd {
                self.record_simd_op();
            }
            self.record_cow_outcome(cow_reused);
            return Ok(out);
        }
        let cow_reused = if !m.is_scalar() && !m.is_empty() {
            Some(m.is_unique_dense())
        } else {
            None
        };
        let out = m.try_map_owned(|x| unary_real(x, |y| -y))?;
        self.record_cow_outcome(cow_reused);
        Ok(out)
    }

    #[inline]
    pub(crate) fn eval_transpose_value(&mut self, v: &MataValue) -> MataResult<MataValue> {
        let scratch = Some(&mut self.scratch_pool);
        let (res, used_quick_win) = match transpose_value_with_scratch(v, scratch) {
            Ok(out) => out,
            Err(e) => {
                if e.stata_rc() == 3900 {
                    self.scratch_pool.clear();
                }
                return Err(e);
            }
        };
        if used_quick_win {
            self.record_quick_win_op();
        }
        self.new_matrix(res)
    }

    /// `v`, which is a new matrix in Stata (`s'`, `rowshape(s, 1)`), without a buffer that it shares with
    /// a variable: `s = rowshape(s, 1)` is not `s = s`.
    pub(crate) fn new_matrix(&self, mut v: MataValue) -> MataResult<MataValue> {
        if self.has_live_member_refs()
            && let MataValue::Struct(m) = &mut v
        {
            m.try_make_mut()?;
        }
        Ok(v)
    }

    // ----- Introspection ----------------------------------------------------------------

    /// The value of global (interactive) variable `name`.
    #[must_use]
    pub fn global(&self, name: &str) -> Option<&MataValue> {
        self.globals
            .get(name)
            .and_then(|id| self.slots.get(*id).ok())
    }

    /// Set global (interactive) variable `name` to `value`, creating it when absent (the
    /// host-side `putmata`).
    ///
    /// # Errors
    /// When the slot store is exhausted.
    pub fn set_global(&mut self, name: &str, value: MataValue) -> MataResult<()> {
        if let Some(id) = self.globals.get(name).copied()
            && self.slots.is_live(id)
        {
            self.write_raw_slot(id, value)?;
            return Ok(());
        }
        let id = self.slots.alloc(value)?;
        self.globals.insert(name.to_string(), id);
        Ok(())
    }

    /// Names of the global variables.
    pub fn global_names(&self) -> impl Iterator<Item = &str> {
        self.globals.keys().map(String::as_str)
    }

    /// Names of live global variables (for `direxternal()`).
    pub(crate) fn live_global_names(&self) -> impl Iterator<Item = &str> {
        self.globals
            .iter()
            .filter(|(_, id)| self.slots.is_live(**id))
            .map(|(name, _)| name.as_str())
    }

    /// Slot ID of global variable `name` (for canonical pointer-identity inspection in tests).
    #[must_use]
    pub fn global_slot_id(&self, name: &str) -> Option<VarSlotId> {
        self.globals.get(name).copied()
    }

    /// Borrow the live value stored in slot `id` (for canonical anonymous-pointer inspection).
    #[must_use]
    pub fn slot_value(&self, id: VarSlotId) -> Option<&MataValue> {
        self.slots.get(id).ok()
    }

    /// Names of the user functions visible at the interactive level (global scope).
    pub fn function_names(&self) -> impl Iterator<Item = &str> {
        self.functions.keys().map(String::as_str)
    }

    /// Whether a user function `name` is visible from `scope`.
    #[must_use]
    pub fn has_function(&self, name: &str, scope: Option<&str>) -> bool {
        self.lookup_function_in(name, scope).is_some()
    }

    /// Names of the global structs.
    pub fn struct_names(&self) -> impl Iterator<Item = &str> {
        self.structs.keys().map(String::as_str)
    }

    /// Whether struct `name` is visible from `scope` (an `.ado` file's own structs first).
    #[must_use]
    pub fn has_struct(&self, name: &str, scope: Option<&str>) -> bool {
        self.lookup_struct_in(name, scope).is_some()
    }

    /// The function and struct definitions an `.ado` file `scope` can change while loading:
    /// the global ones and the file's own. [`MataVm::restore_definitions`] puts them back
    /// exactly when the load fails.
    #[must_use]
    pub fn definitions_snapshot(&self, scope: &str) -> DefinitionsSnapshot {
        DefinitionsSnapshot {
            scope: scope.to_string(),
            functions: self.functions.clone(),
            structs: self.structs.clone(),
            scoped_functions: self.scoped_functions.get(scope).cloned(),
            scoped_structs: self.scoped_structs.get(scope).cloned(),
            classes: self.classes.clone(),
            scoped_classes: self.scoped_classes.get(scope).cloned(),
            methods: self.methods.clone(),
            scoped_methods: self.scoped_methods.get(scope).cloned(),
        }
    }

    /// Reinstate the definitions captured by [`MataVm::definitions_snapshot`]: definitions
    /// added since are dropped and replaced ones regain their earlier body.
    pub fn restore_definitions(&mut self, snapshot: DefinitionsSnapshot) {
        let DefinitionsSnapshot {
            scope,
            functions,
            structs,
            scoped_functions,
            scoped_structs,
            classes,
            scoped_classes,
            methods,
            scoped_methods,
        } = snapshot;
        self.functions = functions;
        self.structs = structs;
        self.classes = classes;
        self.methods = methods;
        let scope_arc: Arc<str> = Arc::from(scope.as_str());
        match scoped_methods {
            Some(defs) => self.scoped_methods.insert(Arc::clone(&scope_arc), defs),
            None => self.scoped_methods.remove(scope.as_str()),
        };
        match scoped_classes {
            Some(defs) => self.scoped_classes.insert(scope_arc, defs),
            None => self.scoped_classes.remove(scope.as_str()),
        };
        match scoped_functions {
            Some(defs) => self.scoped_functions.insert(scope.clone(), defs),
            None => self.scoped_functions.remove(&scope),
        };
        match scoped_structs {
            Some(defs) => self.scoped_structs.insert(scope, defs),
            None => self.scoped_structs.remove(&scope),
        };
        self.bc_scratch_pool.clear();
        self.invalidate_call_cache();
    }

    #[inline]
    fn invalidate_call_cache(&mut self) {
        self.outer_loops.forget_functions();
        self.call_kits.clear();
        self.frame_pool.clear();
        self.resolved_callees.clear();
        self.method_sites.clear();
        self.global_class_chains.clear();
        self.scoped_class_chains.clear();
        self.global_class_fields.clear();
        self.scoped_class_fields.clear();
        self.global_class_methods.clear();
        self.scoped_class_methods.clear();
        self.global_class_ctors.clear();
        self.scoped_class_ctors.clear();
        self.bc_field_ics.clear();
        self.bc_method_cache.clear();
        #[cfg(not(target_arch = "wasm32"))]
        self.parallel_purity_cache.clear();
    }

    fn cache_callee(
        &mut self,
        fn_i: usize,
        total_callees: usize,
        c_i: usize,
        target: CachedCallee,
    ) {
        if self.resolved_callees.len() <= fn_i {
            self.resolved_callees.resize_with(fn_i + 1, Vec::new);
        }
        let table = &mut self.resolved_callees[fn_i];
        if table.len() < total_callees {
            table.resize(total_callees, None);
        }
        table[c_i] = Some(target);
    }

    fn intern_sha(&mut self, sha: &str) -> u32 {
        if let Some(&id) = self.sha_ids.get(sha) {
            return id;
        }
        let id = self.sha_ids.len() as u32;
        self.sha_ids.insert(sha.to_string(), id);
        id
    }

    /// Clear trace deduplication caches (called when the host resets its execution trace).
    pub fn clear_trace_cache(&mut self) {
        self.traced_user_fn_counts.fill(0);
        for bits in &mut self.traced_builtin_bits {
            bits.fill(0);
        }
    }

    /// Number of live variable slots (globals, live frames, temporaries, pointer targets).
    #[must_use]
    pub fn live_slots(&self) -> usize {
        self.slots.len()
    }

    /// Bytes currently retained in the VM-wide bounded scratch buffer pool (`<= 32 MiB`).
    #[must_use]
    pub fn scratch_pool_retained_bytes(&self) -> usize {
        self.scratch_pool.retained_bytes()
    }

    /// Number of buffers currently retained in the VM-wide bounded scratch buffer pool (`<= 32`).
    #[must_use]
    pub fn scratch_pool_retained_buffers(&self) -> usize {
        self.scratch_pool.retained_buffers()
    }

    /// Cumulative `(hits, recycles)` observed by the VM-wide bounded scratch buffer pool.
    #[must_use]
    pub fn scratch_pool_stats(&self) -> (u64, u64) {
        self.scratch_pool.stats()
    }

    /// `mata describe`: one line per global variable, function, and struct.
    #[must_use]
    pub fn describe(&self) -> String {
        let mut out = String::new();
        for (name, stored) in &self.structs {
            let _ = writeln!(
                out,
                "      struct {name} (with {} members)",
                stored.def.fields.len()
            );
        }
        for (name, f) in &self.functions {
            let ret = f
                .def
                .return_type
                .as_ref()
                .map_or_else(|| "transmorphic matrix".to_string(), type_text);
            let _ = writeln!(out, "      {ret} {name}()");
        }
        for (name, id) in &self.globals {
            if let Ok(v) = self.slots.get(*id) {
                let (r, c) = v.shape();
                let _ = writeln!(
                    out,
                    "      {} {} {name}[{r},{c}]",
                    eltype_name(v),
                    orgtype_name((r, c))
                );
            }
        }
        out
    }

    /// `mata clear` / `clear mata`: drop every global variable, global function, and struct.
    /// Functions and structs private to an `.ado` file survive (Stata keeps them with the
    /// file's cached programs, which do not reload); [`MataVm::drop_scope`] drops them with the
    /// programs.
    pub fn clear(&mut self) {
        let ids: Vec<VarSlotId> = self.globals.values().copied().collect();
        self.globals.clear();
        for id in ids {
            self.pinned.remove(&id);
            let _ = self.free_raw_slot(id);
        }
        self.functions.clear();
        self.structs.clear();
        self.classes.clear();
        self.methods.clear();
        for members in std::mem::take(&mut self.global_statics).into_values() {
            for id in members.into_values() {
                self.pinned.remove(&id);
                let _ = self.free_raw_slot(id);
            }
        }
        for classes in std::mem::take(&mut self.scoped_statics).into_values() {
            for members in classes.into_values() {
                for id in members.into_values() {
                    self.pinned.remove(&id);
                    let _ = self.free_raw_slot(id);
                }
            }
        }
        if self.frames.is_empty()
            && self.suspended_frames.iter().all(Vec::is_empty)
            && self.pending_args.is_empty()
            && self.nesting <= 1
        {
            // No running function refers to anything else: reclaim pointer targets too.
            self.slots = SlotStore::new();
            self.pinned.clear();
            self.live_path_ptr_by_loc.clear();
            self.live_detached_ptrs_by_slot.clear();
            self.live_path_ptrs_by_prefix.clear();
            self.live_path_ptr_roots.clear();
            self.max_path_ptr_depth = 0;
            self.path_ptr_targets.clear();
            self.moved_path_ptrs.clear();
            self.detached_ptr_slots.clear();
            self.next_ptr_gc_threshold = 64;
            self.next_ptr_map_gc_threshold = 4096;
        }
        self.bc_scratch_pool.clear();
        self.scratch_pool.clear();
        #[cfg(not(target_arch = "wasm32"))]
        self.parallel_site_backoff.clear();
        self.invalidate_call_cache();
    }

    /// Drop the user functions, structs, classes, methods, and static slots defined in `.ado` file
    /// `scope` (`discard` or `program drop`).
    pub fn drop_scope(&mut self, scope: &str) {
        self.scoped_functions.remove(scope);
        self.scoped_structs.remove(scope);
        self.scoped_classes.remove(scope);
        self.scoped_methods.remove(scope);
        if let Some(classes) = self.scoped_statics.remove(scope) {
            for members in classes.into_values() {
                for id in members.into_values() {
                    self.pinned.remove(&id);
                    let _ = self.free_raw_slot(id);
                }
            }
        }
        self.bc_scratch_pool.clear();
        self.invalidate_call_cache();
    }

    /// `mata drop name ...`: `f()` drops a function, `name` a global variable. Unknown names
    /// are `r(111)`.
    pub fn drop_names(&mut self, names: &str) -> MataResult<()> {
        let unknown = |name: &str| MataError::runtime(111, format!("{name} not found"));
        for raw in names.split_whitespace() {
            if let Some(func) = raw.strip_suffix("()") {
                if self.functions.remove(func).is_none() {
                    return Err(unknown(raw));
                }
                self.bc_scratch_pool.clear();
                self.invalidate_call_cache();
            } else if let Some(id) = self.globals.remove(raw) {
                self.pinned.remove(&id);
                let _ = self.free_raw_slot(id);
            } else {
                return Err(unknown(raw));
            }
        }
        Ok(())
    }

    // ----- Entry points -----------------------------------------------------------------

    /// Parse and run Mata source (the body of a `mata` block, a one-line statement, or a
    /// `mata` directive such as `mata clear`).
    ///
    /// Items run one at a time. With [`RunOptions::abort_on_error`] the first error (including
    /// a syntax error, which is reported when execution reaches it) is returned; otherwise every
    /// error is reported through [`MataHost::write_error`] and execution continues.
    pub fn run(
        &mut self,
        host: &mut dyn MataHost,
        src: impl AsRef<[u8]>,
        opts: &RunOptions,
    ) -> MataResult<()> {
        let parsed = parse_program_recovering(src);
        let mut errors = parsed.errors.into_iter().peekable();
        self.nesting += 1;
        self.view_copies.clear();
        crate::stdlib::others_ran();
        let saved_frames = std::mem::take(&mut self.frames);
        self.suspended_frames.push(saved_frames);
        let saved_scope = std::mem::replace(&mut self.scope, opts.scope.clone());
        let saved_scope_arc =
            std::mem::replace(&mut self.scope_arc, opts.scope.as_deref().map(Arc::from));
        let saved_sha = std::mem::replace(&mut self.source_sha256, opts.source_sha256.clone());
        let new_sha_id = opts.source_sha256.as_deref().map(|s| self.intern_sha(s));
        let saved_sha_id = std::mem::replace(&mut self.source_sha_id, new_sha_id);
        let saved_break_intr = self.runtime.break_intr_disabled;
        let mut result = Ok(());
        for item in &parsed.program.items {
            // A syntax error before this item stops (or is reported) when reached.
            while let Some(err) = errors.next_if(|e| e.span.start.offset <= item.span.start.offset)
            {
                let err = MataError::from(err);
                if opts.abort_on_error {
                    result = Err(err);
                    break;
                }
                report_error(host, &err);
            }
            if result.is_err() {
                break;
            }
            match self.run_item(host, item) {
                Ok(()) => {}
                Err(err) => {
                    if opts.abort_on_error
                        || matches!(err, MataError::Interrupted | MataError::Exit(_))
                    {
                        result = Err(err);
                        break;
                    }
                    report_error(host, &err);
                }
            }
        }
        if result.is_ok() {
            for err in errors {
                let err = MataError::from(err);
                if opts.abort_on_error {
                    result = Err(err);
                    break;
                }
                report_error(host, &err);
            }
        }
        self.frames = self.suspended_frames.pop().unwrap_or_default();
        self.scope = saved_scope;
        self.scope_arc = saved_scope_arc;
        self.source_sha256 = saved_sha;
        self.source_sha_id = saved_sha_id;
        self.runtime.break_intr_disabled = saved_break_intr;
        self.nesting -= 1;
        self.view_copies.clear();
        result
    }

    /// Run an already parsed program with [`RunOptions`] semantics (no syntax errors).
    pub fn run_program(
        &mut self,
        host: &mut dyn MataHost,
        program: &Program,
        opts: &RunOptions,
    ) -> MataResult<()> {
        self.nesting += 1;
        self.view_copies.clear();
        crate::stdlib::others_ran();
        let saved_frames = std::mem::take(&mut self.frames);
        self.suspended_frames.push(saved_frames);
        let saved_scope = std::mem::replace(&mut self.scope, opts.scope.clone());
        let saved_scope_arc =
            std::mem::replace(&mut self.scope_arc, opts.scope.as_deref().map(Arc::from));
        let saved_sha = std::mem::replace(&mut self.source_sha256, opts.source_sha256.clone());
        let new_sha_id = opts.source_sha256.as_deref().map(|s| self.intern_sha(s));
        let saved_sha_id = std::mem::replace(&mut self.source_sha_id, new_sha_id);
        let saved_break_intr = self.runtime.break_intr_disabled;
        let mut result = Ok(());
        for item in &program.items {
            if let Err(err) = self.run_item(host, item) {
                if opts.abort_on_error || matches!(err, MataError::Interrupted | MataError::Exit(_))
                {
                    result = Err(err);
                    break;
                }
                report_error(host, &err);
            }
        }
        self.frames = self.suspended_frames.pop().unwrap_or_default();
        self.scope = saved_scope;
        self.scope_arc = saved_scope_arc;
        self.source_sha256 = saved_sha;
        self.source_sha_id = saved_sha_id;
        self.runtime.break_intr_disabled = saved_break_intr;
        self.nesting -= 1;
        self.view_copies.clear();
        result
    }

    /// Call function `name` (user-defined or built in) with argument values, as from the
    /// interactive level.
    pub fn call_function(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        args: Vec<MataValue>,
    ) -> MataResult<MataValue> {
        crate::stdlib::others_ran();
        let args: Vec<Arg<'static>> = args.into_iter().map(Arg::Temp).collect();
        self.call_named(host, name, args)
    }

    /// Call function `name` (user-defined or built-in) with `args` bound to fresh variables
    /// passed by reference, returning the result and every argument's final value (an
    /// evaluator's output arguments).
    pub(crate) fn call_with_values(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        args: Vec<MataValue>,
    ) -> MataResult<(MataValue, Vec<MataValue>)> {
        let mut ids = Vec::with_capacity(args.len());
        for v in args {
            match self.slots.alloc(v) {
                Ok(id) => ids.push(id),
                Err(e) => {
                    for id in ids {
                        let _ = self.free_raw_slot(id);
                    }
                    return Err(e);
                }
            }
        }
        let result = self.call_named(host, name, ids.iter().map(|&id| Arg::Slot(id)).collect());
        let mut outs = Vec::with_capacity(ids.len());
        for id in ids {
            outs.push(self.free_raw_slot(id).unwrap_or_default());
        }
        Ok((result?, outs))
    }

    /// Register every function and struct of `program` without running its statements.
    pub fn define(&mut self, program: &Program, opts: &RunOptions) -> MataResult<()> {
        for item in &program.items {
            match &item.kind {
                ItemKind::Function(def) => {
                    self.define_function(def, opts.scope.clone(), opts.source_sha256.clone())
                }
                ItemKind::Struct(def) => self.define_struct(def, opts.scope.clone()),
                ItemKind::Class(def) => self.define_class(def, opts.scope.clone()),
                _ => {}
            }
        }
        Ok(())
    }

    /// Define struct `def`: private to `.ado` file `scope` when given, else global.
    fn define_struct(&mut self, def: &StructDef, scope: Option<String>) {
        let name = def.name.name.clone();
        let stored = StoredStruct::new(Arc::new(def.clone()));
        match scope {
            Some(scope) => {
                self.scoped_structs
                    .entry(scope)
                    .or_default()
                    .insert(name, stored);
            }
            None => {
                self.structs.insert(name, stored);
            }
        }
        self.bc_scratch_pool.clear();
        self.invalidate_call_cache();
    }

    /// Define class `def`: private to `.ado` file `scope` when given, else global.
    fn define_class(&mut self, def: &ClassDef, scope: Option<String>) {
        let (name, def) = (def.name.name.clone(), Arc::new(def.clone()));
        match scope {
            Some(scope) => {
                self.scoped_classes
                    .entry(Arc::from(scope))
                    .or_default()
                    .insert(name, def);
            }
            None => {
                self.classes.insert(name, def);
            }
        }
        self.bc_scratch_pool.clear();
        self.invalidate_call_cache();
    }

    fn define_function(&mut self, def: &FunctionDef, scope: Option<String>, sha: Option<String>) {
        let name = def.name.name.clone();
        let id = self.next_fn_id;
        self.next_fn_id = self.next_fn_id.wrapping_add(1);
        let source_sha_id = sha.as_deref().map(|s| self.intern_sha(s));
        let has_param_type_checks = def.params.iter().any(|p| p.ty.is_some());
        let has_static_type_err = block_has_static_type_err(&def.body);
        let hoisted_decls = collect_hoisted_decls(def);
        let bytecode = crate::bytecode::compile_bytecode(def).map(Arc::new);
        let scope_arc: Option<Arc<str>> = scope.as_deref().map(Arc::from);
        let f = Arc::new(UserFunction {
            def: def.clone(),
            scope: scope.clone(),
            scope_arc: scope_arc.clone(),
            source_sha256: sha,
            id,
            source_sha_id,
            has_static_type_err,
            has_param_type_checks,
            hoisted_decls,
            bytecode,
            native_method: None,
        });
        self.bc_scratch_pool.clear();
        self.invalidate_call_cache();
        if let Some(class) = &def.class {
            match scope_arc {
                Some(scope_arc) => {
                    self.scoped_methods
                        .entry(scope_arc)
                        .or_default()
                        .entry(class.name.clone())
                        .or_default()
                        .insert(name, f);
                }
                None => {
                    self.methods
                        .entry(class.name.clone())
                        .or_default()
                        .insert(name, f);
                }
            }
            return;
        }
        match scope {
            Some(scope) => {
                self.scoped_functions
                    .entry(scope)
                    .or_default()
                    .insert(name, f);
            }
            None => {
                self.functions.insert(name, f);
            }
        }
    }

    fn run_item(&mut self, host: &mut dyn MataHost, item: &Item) -> MataResult<()> {
        match &item.kind {
            ItemKind::Function(def) => {
                self.define_function(def, self.scope.clone(), self.source_sha256.clone());
                Ok(())
            }
            ItemKind::Struct(def) => {
                self.define_struct(def, self.scope.clone());
                Ok(())
            }
            ItemKind::Class(def) => {
                self.define_class(def, self.scope.clone());
                Ok(())
            }
            ItemKind::Directive(d) => self.directive(host, d),
            ItemKind::Stmt(stmt) => {
                self.outer_loops = outer::OuterLoops::default();
                let res = (|| -> MataResult<()> {
                    // Interactive expression statements display their value.
                    if let StmtKind::Expr(e) = &stmt.kind {
                        check_static_types_deep(e)?;
                        if matches!(e.kind, ExprKind::Assign { .. } | ExprKind::IncDec { .. }) {
                            return self.eval_discard(host, e);
                        }
                        let v = self.eval(host, e)?;
                        return crate::display::display(host, &v);
                    }
                    match self.exec_stmt(host, stmt)? {
                        Flow::Normal | Flow::Return(_) => Ok(()),
                        Flow::Break | Flow::Continue => {
                            Err(MataError::Syntax("break or continue outside a loop".into()))
                        }
                        Flow::Goto(label) => {
                            Err(MataError::Syntax(format!("label {label} not found")))
                        }
                    }
                })();
                self.outer_loops = outer::OuterLoops::default();
                if self.nesting <= 1 {
                    self.runtime.break_intr_disabled = false;
                }
                res
            }
        }
    }

    fn directive(&mut self, host: &mut dyn MataHost, d: &Directive) -> MataResult<()> {
        let text = d.text.trim();
        let rest = text.strip_prefix(d.command.as_str()).unwrap_or("").trim();
        match d.command.as_str() {
            "clear" => {
                self.clear();
                Ok(())
            }
            "drop" => self.drop_names(rest),
            "d" | "de" | "des" | "desc" | "descr" | "descri" | "describ" | "describe" => {
                let text = self.describe();
                host.write_output(&text);
                Ok(())
            }
            "mlib" | "mosave" | "matsave" | "matuse" => Err(MataError::UnsupportedBinaryMlib(
                format!("`mata {}`", d.text),
            )),
            "set" => self.exec_mata_set(host, rest),
            // The rest is a Stata command, whose return code ends the Mata code.
            "stata" => match self.exec_stata(host, rest.as_bytes(), ExecStataOptions::default())? {
                0 => Ok(()),
                rc => Err(MataError::host(rc, format!("mata {text}: r({rc})"))),
            },
            "query" | "memory" | "help" | "which" => Ok(()),
            other => Err(MataError::NotImplemented(format!("mata {other}"))),
        }
    }

    fn exec_mata_set(&self, host: &mut dyn MataHost, rest: &str) -> MataResult<()> {
        let (main, opts) = split_mata_set_options(rest);
        if let Some(opts) = opts {
            for tok in opts.split_whitespace() {
                // Black-box Stata 19.5: `, perm[anently]` is lowercase-only (`PERM` / `per` -> r(198)).
                if !(tok.len() >= 4 && "permanently".starts_with(tok)) {
                    return Err(MataError::runtime(198, format!("option {tok} not allowed")));
                }
            }
        }
        let main = main.trim();
        let Some(setting) = main.split_whitespace().next() else {
            return Err(MataError::runtime(198, "mata set: setting required"));
        };
        let value = main[setting.len()..].trim();

        let single_token = |label: &str, missing_rc: i32| -> MataResult<&str> {
            let mut parts = value.split_whitespace();
            let Some(first) = parts.next() else {
                return Err(MataError::runtime(
                    missing_rc,
                    format!("mata set {label}: value required"),
                ));
            };
            if parts.next().is_some() {
                return Err(MataError::runtime(
                    101,
                    format!("mata set {label}: too many arguments"),
                ));
            }
            Ok(first)
        };

        // Black-box Stata 19.5: setting names and keywords are case-sensitive lowercase; only
        // `matafavor` (`mataf`..`matafavor`) and `matacache` (`mata`..`matacache`) abbreviate.
        let forward_cmd: Option<String> = if setting.len() >= 5 && "matafavor".starts_with(setting)
        {
            let val = single_token("matafavor", 198)?;
            if !matches!(val, "space" | "speed") {
                return Err(MataError::runtime(
                    198,
                    format!("mata set matafavor: {val} invalid; specify space or speed"),
                ));
            }
            Some(format!("set matafavor {val}"))
        } else if setting.len() >= 4 && "matacache".starts_with(setting) {
            let val = single_token("matacache", 198)?;
            if !val.parse::<u64>().is_ok_and(|n| (10..=5000).contains(&n)) {
                return Err(MataError::runtime(
                    198,
                    format!("mata set matacache: {val} invalid"),
                ));
            }
            Some(format!("set matacache {val}"))
        } else {
            match setting {
                "matastrict" | "matadebug" | "mataoptimize" | "matalnum" | "matamofirst" => {
                    let val = single_token(setting, 100)?;
                    if !matches!(val, "on" | "off") {
                        return Err(MataError::runtime(
                            198,
                            format!("mata set {setting}: {val} invalid; specify on or off"),
                        ));
                    }
                    Some(format!("set {setting} {val}"))
                }
                "matalibs" => {
                    if !is_single_stata_quoted_string(value) {
                        return Err(MataError::runtime(
                            198,
                            format!("mata set matalibs: {value} invalid"),
                        ));
                    }
                    None
                }
                "matasolvetol" => {
                    let val = single_token("matasolvetol", 198)?;
                    let is_missing = val == "."
                        || (val.len() == 2
                            && val.starts_with('.')
                            && val.as_bytes()[1].is_ascii_lowercase());
                    let is_num = val.parse::<f64>().is_ok_and(f64::is_finite);
                    if !is_missing && !is_num {
                        return Err(MataError::runtime(
                            198,
                            format!("mata set matasolvetol: {val} invalid"),
                        ));
                    }
                    None
                }
                _ => {
                    let rc = if setting.starts_with("mata") {
                        199
                    } else {
                        198
                    };
                    return Err(MataError::runtime(
                        rc,
                        format!("mata set {setting}: unknown setting"),
                    ));
                }
            }
        };

        if let Some(cmd) = forward_cmd {
            match host.exec_stata(
                &cmd,
                ExecStataOptions {
                    nooutput: true,
                    nomacrolocal: true,
                },
            ) {
                Ok(0) | Err(MataError::NotImplemented(_)) => {}
                Ok(rc) => {
                    return Err(MataError::runtime(
                        rc,
                        format!("mata set {rest} failed (r({rc}))"),
                    ));
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    // ----- Variables --------------------------------------------------------------------

    fn lookup_var(&self, name: &str) -> Option<VarSlotId> {
        match self.frames.last() {
            Some(frame) => frame.lookup_local(name),
            None => self.globals.get(name).copied(),
        }
    }

    /// Bind `name` to a new variable holding `value` in the current frame (or as a global).
    fn create_var(&mut self, name: &str, mut value: MataValue) -> MataResult<VarSlotId> {
        self.prepare_struct_copy(&mut value)?;
        let id = self.slots.alloc(value)?;
        match self.frames.last_mut() {
            Some(frame) => {
                frame.bind_local(name, id);
                frame.owned.push(id);
            }
            None => {
                self.globals.insert(name.to_string(), id);
            }
        }
        Ok(id)
    }

    fn var_slot_or_create(&mut self, name: &str) -> MataResult<VarSlotId> {
        match self.lookup_var(name) {
            Some(id) => Ok(id),
            None => self.create_var(name, MataValue::default()),
        }
    }

    /// The value a view-holding or ordinary value stands for: views are read through the host.
    pub(crate) fn materialize<'a>(
        host: &mut dyn MataHost,
        v: &'a MataValue,
    ) -> MataResult<Cow<'a, MataValue>> {
        match v {
            MataValue::View(view) => Ok(Cow::Owned(host.view_read_mut(view, None, None)?)),
            other => Ok(Cow::Borrowed(other)),
        }
    }

    fn count_active_member_args(&self) -> usize {
        self.suspended_frames
            .iter()
            .flat_map(|s| s.iter())
            .chain(self.frames.iter())
            .flat_map(|f| f.member_args.iter())
            .filter(|m| !m.detached)
            .count()
    }

    #[cfg(debug_assertions)]
    fn count_pending_member_args(&self) -> usize {
        self.pending_args
            .iter()
            .flat_map(|f| f.args.iter().chain(f.receiver.iter()))
            .filter(|a| matches!(a, Arg::Member { .. }))
            .count()
    }

    #[inline]
    pub(super) fn has_live_member_refs(&self) -> bool {
        self.active_member_args > 0
            || self.pending_member_args > 0
            || !self.live_path_ptr_roots.is_empty()
    }

    #[inline]
    pub(super) fn has_live_member_refs_for_slot(&self, slot: VarSlotId) -> bool {
        self.active_member_args > 0
            || self.pending_member_args > 0
            || (!self.live_path_ptr_roots.is_empty() && self.live_path_ptr_roots.contains(&slot))
    }

    /// Detach shared `MataStruct` / `MatrixData` shells along strict ancestors of `canon` before
    /// taking a member pointer or binding a `MemberArg` so an earlier copy (`c = b; p = &(b.x);
    /// b = c`) never aliases `b`'s object identity while leaving the leaf target untouched (so
    /// `P[i] = &(nodes[i])` preserves struct-array prototype sharing).
    fn ensure_unique_struct_ancestors(&mut self, canon: &Loc) -> MataResult<()> {
        let mut cur = NodeMut::Value(self.slots.get_mut(canon.slot)?);
        if let NodeMut::Value(MataValue::Struct(m)) = &mut cur {
            m.try_detach_struct_shell(0)?;
        }
        let strict_len = canon.path.len().saturating_sub(1);
        for step in &canon.path[..strict_len] {
            cur = match (cur, step) {
                (NodeMut::Value(MataValue::Struct(m)), PathStep::Elem(idx)) => {
                    let elems = m.try_make_mut()?;
                    let Some(s) = elems.get_mut(*idx) else {
                        return Ok(());
                    };
                    s.try_detach_shell()?;
                    NodeMut::Elem(s)
                }
                (NodeMut::Elem(s), PathStep::Field(f)) => {
                    let Some(v) = s.try_field_mut(f)? else {
                        return Ok(());
                    };
                    if let MataValue::Struct(m) = v {
                        m.try_detach_struct_shell(0)?;
                    }
                    NodeMut::Value(v)
                }
                (NodeMut::Value(MataValue::Struct(m)), PathStep::Field(f)) => {
                    let elems = m.try_make_mut()?;
                    let Some(s) = elems.first_mut() else {
                        return Ok(());
                    };
                    let Some(v) = s.try_field_mut(f)? else {
                        return Ok(());
                    };
                    if let MataValue::Struct(im) = v {
                        im.try_detach_struct_shell(0)?;
                    }
                    NodeMut::Value(v)
                }
                _ => return Ok(()),
            };
        }
        Ok(())
    }

    /// When member pointers or member arguments are live and a struct value is copied into a
    /// distinct variable/field (`c = b` or `t = s`), give the copy a fresh outer struct shell so
    /// reassigning the original (`b = c` / `b = copyf(b)`) detaches pointers just like Stata.
    #[inline]
    pub(crate) fn prepare_struct_copy(&self, value: &mut MataValue) -> MataResult<()> {
        if self.has_live_member_refs()
            && let MataValue::Struct(m) = value
        {
            let depth = self.max_path_ptr_depth.max(
                if self.active_member_args > 0 || self.pending_member_args > 0 {
                    2
                } else {
                    0
                },
            );
            m.try_detach_struct_shell(depth)?;
        }
        Ok(())
    }

    fn register_path_ptr_indices(&mut self, epoch: u64, loc: &Loc, weak: &Weak<PointerPath>) {
        self.live_path_ptr_by_loc.insert(loc.clone(), weak.clone());
        if loc.path.is_empty() {
            self.live_detached_ptrs_by_slot
                .entry(loc.slot)
                .or_default()
                .insert(epoch, weak.clone());
        } else {
            self.live_path_ptr_roots.insert(loc.slot);
            self.max_path_ptr_depth = self.max_path_ptr_depth.max(loc.path.len());
            for prefix_len in 0..loc.path.len() {
                let prefix = Loc {
                    slot: loc.slot,
                    path: loc.path[..prefix_len].to_vec(),
                };
                self.live_path_ptrs_by_prefix
                    .entry(prefix)
                    .or_default()
                    .insert(epoch, weak.clone());
            }
        }
    }

    fn unregister_path_ptr_indices(&mut self, epoch: u64, old_loc: &Loc, weak: &Weak<PointerPath>) {
        if let Some(existing) = self.live_path_ptr_by_loc.get(old_loc)
            && (Weak::ptr_eq(existing, weak) || existing.upgrade().is_none())
        {
            self.live_path_ptr_by_loc.remove(old_loc);
        }
        if old_loc.path.is_empty() {
            if let Some(map) = self.live_detached_ptrs_by_slot.get_mut(&old_loc.slot) {
                map.remove(&epoch);
                if map.is_empty() {
                    self.live_detached_ptrs_by_slot.remove(&old_loc.slot);
                }
            }
        } else {
            for prefix_len in 0..old_loc.path.len() {
                let prefix = Loc {
                    slot: old_loc.slot,
                    path: old_loc.path[..prefix_len].to_vec(),
                };
                if let Some(map) = self.live_path_ptrs_by_prefix.get_mut(&prefix) {
                    map.remove(&epoch);
                    if map.is_empty() {
                        self.live_path_ptrs_by_prefix.remove(&prefix);
                        if prefix_len == 0 {
                            self.live_path_ptr_roots.remove(&old_loc.slot);
                        }
                    }
                }
            }
        }
    }

    fn move_path_ptr(&mut self, epoch: u64, weak: Weak<PointerPath>, old_loc: &Loc, new_loc: Loc) {
        self.unregister_path_ptr_indices(epoch, old_loc, &weak);
        self.register_path_ptr_indices(epoch, &new_loc, &weak);
        self.moved_path_ptrs.insert(epoch, new_loc.clone());
        self.path_ptr_targets.insert(epoch, (weak, new_loc));
    }

    /// Resolve a [`PointerPath`] to its live target `(slot, path_steps)` (following any
    /// detachment or ancestor re-rooting performed on container replacement).
    #[inline]
    #[must_use]
    pub fn pointer_path_target<'a>(&'a self, path: &'a PointerPath) -> (VarSlotId, &'a [PathStep]) {
        if !self.moved_path_ptrs.is_empty()
            && let Some(loc) = self.moved_path_ptrs.get(&path.epoch)
        {
            return (loc.slot, &loc.path);
        }
        (path.slot, &path.path)
    }

    /// If `id` is an attached `MemberArg` placeholder slot in any active or suspended frame,
    /// return its live canonical target `Loc`. Zero overhead (`active_member_args == 0` fast
    /// check) in normal numeric code.
    #[inline]
    pub(super) fn attached_member_loc(&self, id: VarSlotId) -> Option<&Loc> {
        if self.active_member_args == 0 {
            return None;
        }
        find_attached_member(&self.frames, &self.suspended_frames, id)
    }

    /// Resolve `loc` through at most one attached `MemberArg` indirection to a concrete
    /// (non-attached) root slot and combined path.
    pub(super) fn resolve_live_loc(&self, loc: &Loc) -> Loc {
        self.live_loc(loc.clone())
    }

    fn live_loc(&self, loc: Loc) -> Loc {
        if self.active_member_args == 0 {
            return loc;
        }
        let Some(target) = self.attached_member_loc(loc.slot) else {
            return loc;
        };
        debug_assert!(self.attached_member_loc(target.slot).is_none());
        let mut path = Vec::with_capacity(target.path.len() + loc.path.len());
        path.extend_from_slice(&target.path);
        path.extend(loc.path);
        Loc {
            slot: target.slot,
            path,
        }
    }

    /// Build a canonicalized Mata pointer for `loc` in O(1) so `&param`, `&(s.x)`, `&(s[1,1].x)`,
    /// and `&(p->x)` always compare and hash identically while attached, and detach cleanly when
    /// an enclosing container is replaced, reshaped, or freed.
    pub(super) fn pointer_for_loc(&mut self, loc: &Loc) -> MataResult<MataValue> {
        let live = self.resolve_live_loc(loc);
        let is_element = |l: &Loc| matches!(l.path.last(), Some(PathStep::Elem(_)));
        // Black-box Stata 19.5: where the parameter `x` stands for an element, `&(x[1])` is not `&x`, and
        // stays after `x = S()`: it points to another variable for the same element
        if loc.path[..] == [PathStep::Elem(0)]
            && let Some(target) = self.attached_member_loc(loc.slot).filter(|l| is_element(l))
        {
            let target = target.clone();
            let slot = self.slots.alloc(MataValue::Void)?;
            self.detached_ptr_slots.push(slot);
            // The variable lives as long as `x`, also for `&((*p)[1])` with `p = &x` in another function
            let frames = self.suspended_frames.iter_mut().flatten();
            let of_x = |f: &&mut Box<Frame>| f.member_args.iter().any(|m| m.slot == loc.slot);
            if let Some(frame) = frames.chain(&mut self.frames).find(of_x) {
                frame.member_args.push(MemberArg {
                    slot,
                    loc: target,
                    detached: false,
                });
                self.active_member_args += 1;
            }
            return self.pointer_for_loc(&Loc::slot(slot));
        }
        // `&x` points to the parameter `x`, not to the element it stands for
        let param = loc.path.is_empty() && is_element(&live);
        let canon = if param {
            loc.clone()
        } else if live.path.is_empty() {
            live
        } else {
            let (path, _) = self.canonicalize_loc(&live)?;
            path
        };

        // O(1) reuse of any already-live tracked `PathPtr` whose current target equals `canon`
        // (preserving `p == q` and `p == &(parent->x)` both before and after detachment).
        if let Some(w) = self.live_path_ptr_by_loc.get(&canon) {
            if let Some(arc) = w.upgrade() {
                return Ok(MataValue::Pointer(Matrix::scalar(MataPointer::Path(arc))));
            }
            self.live_path_ptr_by_loc.remove(&canon);
        }

        if canon.path.is_empty() && !param {
            self.pinned.insert(canon.slot);
            return Ok(MataValue::Pointer(Matrix::scalar(MataPointer::Slot(
                canon.slot,
            ))));
        }

        self.ensure_unique_struct_ancestors(&canon)?;
        if self.detached_ptr_slots.len() >= self.next_ptr_gc_threshold
            || self.path_ptr_targets.len() >= self.next_ptr_map_gc_threshold
        {
            self.gc_detached_ptr_slots();
        }
        let epoch = self.next_ptr_epoch;
        self.next_ptr_epoch = self.next_ptr_epoch.wrapping_add(1);
        let arc = Arc::new(PointerPath {
            slot: canon.slot,
            path: canon.path.clone(),
            epoch,
        });
        let weak = Arc::downgrade(&arc);
        self.register_path_ptr_indices(epoch, &canon, &weak);
        self.path_ptr_targets.insert(epoch, (weak, canon));
        Ok(MataValue::Pointer(Matrix::scalar(MataPointer::Path(arc))))
    }

    /// Reclaim detached path-pointer storage slots and expired map entries that are no longer
    /// reachable from any live `Arc<PointerPath>`, active/suspended frame, pending call argument,
    /// global, static, or `pinned` slot.
    fn gc_detached_ptr_slots(&mut self) {
        self.path_ptr_targets
            .retain(|_, (w, _)| w.upgrade().is_some());
        self.moved_path_ptrs
            .retain(|epoch, _| self.path_ptr_targets.contains_key(epoch));
        self.live_path_ptr_by_loc
            .retain(|_, w| w.upgrade().is_some());
        self.live_detached_ptrs_by_slot.retain(|_, map| {
            map.retain(|_, w| w.upgrade().is_some());
            !map.is_empty()
        });
        self.live_path_ptrs_by_prefix.retain(|_, map| {
            map.retain(|_, w| w.upgrade().is_some());
            !map.is_empty()
        });
        self.live_path_ptr_roots.clear();
        self.max_path_ptr_depth = 0;
        for (_, loc) in self.path_ptr_targets.values() {
            if !loc.path.is_empty() {
                self.live_path_ptr_roots.insert(loc.slot);
                self.max_path_ptr_depth = self.max_path_ptr_depth.max(loc.path.len());
            }
        }
        self.next_ptr_map_gc_threshold = (self.path_ptr_targets.len() * 2).max(4096);
        if self.detached_ptr_slots.is_empty() {
            self.next_ptr_gc_threshold = 64;
            return;
        }
        let mut referenced: HashSet<VarSlotId, SlotHash> = HashSet::default();
        referenced.extend(self.globals.values().copied());
        for members in self.global_statics.values() {
            referenced.extend(members.values().copied());
        }
        for classes in self.scoped_statics.values() {
            for members in classes.values() {
                referenced.extend(members.values().copied());
            }
        }
        referenced.extend(self.pinned.iter().copied());
        for (_, loc) in self.path_ptr_targets.values() {
            referenced.insert(loc.slot);
        }
        for stack in self
            .suspended_frames
            .iter()
            .chain(std::iter::once(&self.frames))
        {
            for frame in stack {
                referenced.extend(frame.owned.iter().copied());
                referenced.extend(frame.locals.values().copied());
                referenced.extend(frame.local_slots.iter().flatten().copied());
                if let Some(this) = &frame.this {
                    referenced.insert(this.loc.slot);
                }
                for m in &frame.member_args {
                    referenced.insert(m.slot);
                    referenced.insert(m.loc.slot);
                }
            }
        }
        for pf in &self.pending_args {
            referenced.extend(pf.owned.iter().copied());
            for arg in pf.receiver.iter().chain(pf.args.iter()) {
                match arg {
                    Arg::Slot(id) | Arg::Member { slot: id, .. } => {
                        referenced.insert(*id);
                    }
                    Arg::Temp(_) | Arg::ReadOnlyRef { .. } => {}
                }
            }
        }
        let candidates = std::mem::take(&mut self.detached_ptr_slots);
        let mut kept = Vec::new();
        for id in candidates {
            if referenced.contains(&id) {
                kept.push(id);
            } else {
                let _ = self.slots.free(id);
            }
        }
        self.detached_ptr_slots = kept;
        self.next_ptr_gc_threshold = (self.detached_ptr_slots.len() * 2).max(64);
    }

    fn canonicalize_loc(&self, loc: &Loc) -> MataResult<(Loc, bool)> {
        self.canonical_loc(loc.clone())
    }

    fn canonical_loc(&self, loc: Loc) -> MataResult<(Loc, bool)> {
        let mut live = self.live_loc(loc);
        let root = self.slots.get(live.slot)?;
        let (changed, is_elem) = canonicalize_path(root, &live.path)?;
        if let Some(path) = changed {
            live.path = path;
        }
        Ok((live, is_elem))
    }

    #[inline]
    fn frame_mut(&mut self, stack_idx: usize, frame_idx: usize) -> &mut Frame {
        if stack_idx < self.suspended_frames.len() {
            &mut self.suspended_frames[stack_idx][frame_idx]
        } else {
            &mut self.frames[frame_idx]
        }
    }

    /// What a reference to `loc` holds on to when its container is replaced.
    pub(super) fn detached_copy(&self, loc: &Loc) -> MataValue {
        match self.loc_node(loc) {
            Ok(Node::Value(v)) => v.clone(),
            Ok(Node::Elem(s)) => MataValue::structure(s.clone()),
            Err(_) => MataValue::Void,
        }
    }

    /// Snapshot and detach (or re-root onto a shallower detached ancestor) every currently
    /// attached `MemberArg`, in-flight call argument (`Pending`), and live escaped
    /// `MataPointer::Path` matching `pred(&loc)` (looked up in O(1) via `ptr_lookup`).
    ///
    /// Processes frames, pending arguments, and path pointers in ONE unified ancestor-first pass
    /// (ordered by canonical path length) so shallower ancestors (`o.b`) always detach before
    /// deeper children (`o.b.x`), preserving pointer/member aliasing and preventing replacement
    /// containers from mutating or leaking through escaped pointers.
    fn detach_member_args_matching(
        &mut self,
        ptr_lookup: PathPtrLookup<'_>,
        pred: impl Fn(&Loc) -> bool,
    ) -> MataResult<()> {
        let has_slot_detached = matches!(
            ptr_lookup,
            PathPtrLookup::SlotAndDescendants(slot)
                if self.live_detached_ptrs_by_slot.contains_key(&slot)
        );
        if !self.has_live_member_refs() && !has_slot_detached {
            return Ok(());
        }
        #[derive(Clone, Copy)]
        enum PendingSlot {
            Receiver,
            Arg(usize),
        }
        enum DetachTarget {
            Frame {
                stack_idx: usize,
                frame_idx: usize,
                member_idx: usize,
                orig_slot: VarSlotId,
            },
            Pending {
                p_frame_idx: usize,
                slot: PendingSlot,
            },
            PathPtr {
                epoch: u64,
                weak: Weak<PointerPath>,
            },
        }
        struct DetachEntry {
            target: DetachTarget,
            loc: Loc,
        }

        let mut entries: Vec<DetachEntry> = Vec::new();
        if self.active_member_args > 0 {
            let cur_stack = self.suspended_frames.len();
            for (s_idx, stack) in self.suspended_frames.iter().enumerate() {
                for (f_idx, frame) in stack.iter().enumerate() {
                    for (m_idx, m) in frame.member_args.iter().enumerate() {
                        if !m.detached && pred(&m.loc) {
                            entries.push(DetachEntry {
                                target: DetachTarget::Frame {
                                    stack_idx: s_idx,
                                    frame_idx: f_idx,
                                    member_idx: m_idx,
                                    orig_slot: m.slot,
                                },
                                loc: m.loc.clone(),
                            });
                        }
                    }
                }
            }
            for (f_idx, frame) in self.frames.iter().enumerate() {
                for (m_idx, m) in frame.member_args.iter().enumerate() {
                    if !m.detached && pred(&m.loc) {
                        entries.push(DetachEntry {
                            target: DetachTarget::Frame {
                                stack_idx: cur_stack,
                                frame_idx: f_idx,
                                member_idx: m_idx,
                                orig_slot: m.slot,
                            },
                            loc: m.loc.clone(),
                        });
                    }
                }
            }
        }
        if self.pending_member_args > 0 {
            for (p_idx, pf) in self.pending_args.iter().enumerate() {
                if let Some(Arg::Member { slot, path }) = &pf.receiver {
                    let loc = Loc {
                        slot: *slot,
                        path: path.clone(),
                    };
                    if pred(&loc) {
                        entries.push(DetachEntry {
                            target: DetachTarget::Pending {
                                p_frame_idx: p_idx,
                                slot: PendingSlot::Receiver,
                            },
                            loc,
                        });
                    }
                }
                for (a_idx, arg) in pf.args.iter().enumerate() {
                    if let Arg::Member { slot, path } = arg {
                        let loc = Loc {
                            slot: *slot,
                            path: path.clone(),
                        };
                        if pred(&loc) {
                            entries.push(DetachEntry {
                                target: DetachTarget::Pending {
                                    p_frame_idx: p_idx,
                                    slot: PendingSlot::Arg(a_idx),
                                },
                                loc,
                            });
                        }
                    }
                }
            }
        }
        if !self.path_ptr_targets.is_empty() {
            let mut dead_epochs: Vec<u64> = Vec::new();
            let collect_bucket = |bucket: &mut HashMap<u64, Weak<PointerPath>>,
                                  path_ptr_targets: &HashMap<u64, (Weak<PointerPath>, Loc)>,
                                  entries: &mut Vec<DetachEntry>,
                                  dead_epochs: &mut Vec<u64>| {
                bucket.retain(|&epoch, w| match w.upgrade() {
                    Some(_) => {
                        if let Some((_, loc)) = path_ptr_targets.get(&epoch)
                            && pred(loc)
                        {
                            entries.push(DetachEntry {
                                target: DetachTarget::PathPtr {
                                    epoch,
                                    weak: w.clone(),
                                },
                                loc: loc.clone(),
                            });
                        }
                        true
                    }
                    None => {
                        dead_epochs.push(epoch);
                        false
                    }
                });
            };
            match ptr_lookup {
                PathPtrLookup::StrictPrefix(prefix) => {
                    if let Some(bucket) = self.live_path_ptrs_by_prefix.get_mut(prefix) {
                        collect_bucket(
                            bucket,
                            &self.path_ptr_targets,
                            &mut entries,
                            &mut dead_epochs,
                        );
                        if bucket.is_empty() {
                            self.live_path_ptrs_by_prefix.remove(prefix);
                            if prefix.path.is_empty() {
                                self.live_path_ptr_roots.remove(&prefix.slot);
                            }
                        }
                    }
                }
                PathPtrLookup::SlotAndDescendants(slot) => {
                    if let Some(bucket) = self.live_detached_ptrs_by_slot.get_mut(&slot) {
                        collect_bucket(
                            bucket,
                            &self.path_ptr_targets,
                            &mut entries,
                            &mut dead_epochs,
                        );
                        if bucket.is_empty() {
                            self.live_detached_ptrs_by_slot.remove(&slot);
                        }
                    }
                    let root_prefix = Loc::slot(slot);
                    if let Some(bucket) = self.live_path_ptrs_by_prefix.get_mut(&root_prefix) {
                        collect_bucket(
                            bucket,
                            &self.path_ptr_targets,
                            &mut entries,
                            &mut dead_epochs,
                        );
                        if bucket.is_empty() {
                            self.live_path_ptrs_by_prefix.remove(&root_prefix);
                            self.live_path_ptr_roots.remove(&slot);
                        }
                    }
                }
                PathPtrLookup::ElemPrefixes(prefixes) => {
                    for prefix in prefixes {
                        if let Some(bucket) = self.live_path_ptrs_by_prefix.get_mut(prefix) {
                            collect_bucket(
                                bucket,
                                &self.path_ptr_targets,
                                &mut entries,
                                &mut dead_epochs,
                            );
                            if bucket.is_empty() {
                                self.live_path_ptrs_by_prefix.remove(prefix);
                            }
                        }
                    }
                }
            }
            for epoch in dead_epochs {
                if let Some((w, old_loc)) = self.path_ptr_targets.remove(&epoch) {
                    self.moved_path_ptrs.remove(&epoch);
                    self.unregister_path_ptr_indices(epoch, &old_loc, &w);
                }
            }
        }
        if entries.is_empty() {
            return Ok(());
        }
        entries.sort_by(|a, b| {
            let kind_rank = |t: &DetachTarget| -> u8 {
                match t {
                    DetachTarget::Pending { .. } => 0,
                    DetachTarget::Frame { .. } => 1,
                    DetachTarget::PathPtr { .. } => 2,
                }
            };
            a.loc
                .path
                .len()
                .cmp(&b.loc.path.len())
                .then_with(|| kind_rank(&a.target).cmp(&kind_rank(&b.target)))
                .then_with(|| match (&a.target, &b.target) {
                    (
                        DetachTarget::Pending {
                            p_frame_idx: pa,
                            slot: sa,
                        },
                        DetachTarget::Pending {
                            p_frame_idx: pb,
                            slot: sb,
                        },
                    ) => {
                        let ra = match sa {
                            PendingSlot::Receiver => (0usize, 0usize),
                            PendingSlot::Arg(i) => (1, *i),
                        };
                        let rb = match sb {
                            PendingSlot::Receiver => (0usize, 0usize),
                            PendingSlot::Arg(i) => (1, *i),
                        };
                        pa.cmp(pb).then(ra.cmp(&rb))
                    }
                    (
                        DetachTarget::Frame {
                            stack_idx: sa,
                            frame_idx: fa,
                            member_idx: ma,
                            ..
                        },
                        DetachTarget::Frame {
                            stack_idx: sb,
                            frame_idx: fb,
                            member_idx: mb,
                            ..
                        },
                    ) => sa.cmp(sb).then(fa.cmp(fb)).then(ma.cmp(mb)),
                    (
                        DetachTarget::PathPtr { epoch: ea, .. },
                        DetachTarget::PathPtr { epoch: eb, .. },
                    ) => ea.cmp(eb),
                    _ => std::cmp::Ordering::Equal,
                })
        });

        let set_pending = |pending_args: &mut [PendingArgFrame],
                           p_frame_idx: usize,
                           slot: PendingSlot,
                           val: Arg<'static>| match slot {
            PendingSlot::Receiver => pending_args[p_frame_idx].receiver = Some(val),
            PendingSlot::Arg(i) => pending_args[p_frame_idx].args[i] = val,
        };

        // `canonical_loc -> (detached_concrete_slot, owning_pending_frame_if_any)` for O(1) exact
        // and O(depth) longest-strict-ancestor lookup when detaching many sibling pointers at once.
        let mut detached_by_loc: HashMap<Loc, (VarSlotId, Option<usize>)> = HashMap::new();
        // The detached variable of `loc` or of its closest container.
        let find_detached = |map: &HashMap<Loc, (VarSlotId, Option<usize>)>,
                             loc: &Loc|
         -> Option<(usize, VarSlotId)> {
            if map.is_empty() {
                return None;
            }
            let mut probe = loc.clone();
            loop {
                if let Some(&(slot, _)) = map.get(&probe) {
                    return Some((probe.path.len(), slot));
                }
                probe.path.pop()?;
            }
        };
        // Re-root a canonical path onto the detached variable of its first `prefix_len` steps. Where
        // those end at an element (an indexed receiver `w.c[1]`, an argument `arr[2]`), the variable
        // holds a 1x1 `MataValue::Struct` and the path goes on from its element 0.
        let reroot = |slot: VarSlotId, prefix_len: usize, full_path: &[PathStep]| -> Loc {
            let (prefix, tail) = full_path.split_at(prefix_len);
            let mut path = Vec::with_capacity(tail.len() + 1);
            if matches!(prefix.last(), Some(PathStep::Elem(_))) {
                path.push(PathStep::Elem(0));
            }
            path.extend_from_slice(tail);
            Loc { slot, path }
        };
        for entry in entries {
            // Black-box Stata 19.5: parameters and pointers that stand for `s[2]` still share the old
            // element after `s = S(5)`, and `x = S()` moves only `x`. So the element gets a hidden
            // variable, unless pointers alone refer to it.
            if matches!(entry.loc.path.last(), Some(PathStep::Elem(_)))
                && !matches!(entry.target, DetachTarget::PathPtr { .. })
                && find_detached(&detached_by_loc, &entry.loc).is_none()
            {
                let id = self.slots.alloc(self.detached_copy(&entry.loc))?;
                self.detached_ptr_slots.push(id);
                detached_by_loc.insert(entry.loc.clone(), (id, None));
            }
            let moved = find_detached(&detached_by_loc, &entry.loc)
                .map(|(len, slot)| reroot(slot, len, &entry.loc.path));
            #[cfg(debug_assertions)]
            if let Some(new_loc) = &moved
                && let Ok((canon, _)) = self.canonicalize_loc(new_loc)
            {
                debug_assert_eq!(*new_loc, canon);
            }
            match entry.target {
                DetachTarget::Frame {
                    stack_idx,
                    frame_idx,
                    member_idx,
                    orig_slot,
                } => {
                    if let Some(new_loc) = moved {
                        let frame = self.frame_mut(stack_idx, frame_idx);
                        frame.member_args[member_idx].loc = new_loc;
                        continue;
                    }
                    let _ = self.slots.set(orig_slot, self.detached_copy(&entry.loc));
                    let frame = self.frame_mut(stack_idx, frame_idx);
                    frame.member_args[member_idx].detached = true;
                    self.active_member_args -= 1;
                    detached_by_loc.insert(entry.loc, (orig_slot, None));
                }
                DetachTarget::Pending { p_frame_idx, slot } => {
                    let owner = detached_by_loc.get(&entry.loc).and_then(|&(_, o)| o);
                    let arg = match moved {
                        // Owned by this exact pending frame: safe to convert to `Arg::Slot`.
                        Some(new_loc) if owner == Some(p_frame_idx) => Arg::Slot(new_loc.slot),
                        // Owned by a different frame (or callee): keep as `Arg::Member`, also with an
                        // empty path, so `free_raw_slot(slot)` rescues it before freeing.
                        Some(Loc { slot, path }) => Arg::Member { slot, path },
                        None => {
                            let snapshot = self.detached_copy(&entry.loc);
                            match self.slots.alloc(snapshot.clone()) {
                                Ok(det_slot) => {
                                    self.pending_args[p_frame_idx].owned.push(det_slot);
                                    detached_by_loc
                                        .insert(entry.loc, (det_slot, Some(p_frame_idx)));
                                    Arg::Slot(det_slot)
                                }
                                Err(_) => Arg::Temp(snapshot),
                            }
                        }
                    };
                    if !matches!(arg, Arg::Member { .. }) {
                        self.pending_member_args -= 1;
                    }
                    set_pending(&mut self.pending_args, p_frame_idx, slot, arg);
                }
                DetachTarget::PathPtr { epoch, weak } => {
                    if weak.upgrade().is_none() {
                        continue;
                    }
                    let new_loc = match moved {
                        Some(new_loc) => new_loc,
                        None => {
                            let det_slot = self.slots.alloc(self.detached_copy(&entry.loc))?;
                            self.detached_ptr_slots.push(det_slot);
                            detached_by_loc.insert(entry.loc.clone(), (det_slot, None));
                            Loc::slot(det_slot)
                        }
                    };
                    self.move_path_ptr(epoch, weak, &entry.loc, new_loc);
                }
            }
        }
        if self.detached_ptr_slots.len() >= self.next_ptr_gc_threshold {
            self.gc_detached_ptr_slots();
        }
        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(self.active_member_args, self.count_active_member_args());
            debug_assert_eq!(self.pending_member_args, self.count_pending_member_args());
        }
        Ok(())
    }

    /// Detach member references and path pointers strictly inside `slot` before overwriting
    /// `slot`'s value. Whole-slot aliases (`l.path.is_empty()`) intentionally remain attached to
    /// `slot` so aliases continue sharing writes.
    #[inline]
    pub(super) fn detach_member_args_for_slot_write(&mut self, slot: VarSlotId) -> MataResult<()> {
        if self.has_live_member_refs_for_slot(slot) {
            let prefix = Loc::slot(slot);
            self.detach_member_args_matching(PathPtrLookup::StrictPrefix(&prefix), |l| {
                l.slot == slot && !l.path.is_empty()
            })?;
        }
        Ok(())
    }

    /// Detach ALL references (including whole-slot aliases and path pointers) rooted at `slot`
    /// before freeing `slot`.
    #[inline]
    pub(super) fn detach_member_args_for_slot_free(&mut self, slot: VarSlotId) -> MataResult<()> {
        if self.active_member_args > 0
            || self.pending_member_args > 0
            || self.live_path_ptr_roots.contains(&slot)
            || self.live_detached_ptrs_by_slot.contains_key(&slot)
        {
            self.detach_member_args_matching(PathPtrLookup::SlotAndDescendants(slot), |l| {
                l.slot == slot
            })?;
        }
        Ok(())
    }

    #[inline]
    fn detach_member_args_for_loc(&mut self, canon_loc: &Loc) -> MataResult<()> {
        if self.active_member_args > 0
            || self.pending_member_args > 0
            || self.live_path_ptrs_by_prefix.contains_key(canon_loc)
        {
            self.detach_member_args_matching(PathPtrLookup::StrictPrefix(canon_loc), |l| {
                l.is_inside(canon_loc)
            })?;
        }
        Ok(())
    }

    /// Detach any active `MemberArg`, pending `Arg::Member`, or live `MataPointer::Path` rooted
    /// strictly inside a struct element overwritten by a validated, preflighted subscripted
    /// assignment `loc[rows, cols] = value`.
    pub(super) fn detach_member_args_for_struct_subassign(
        &mut self,
        loc: &Loc,
        rows: &DimSel,
        cols: &DimSel,
        value: &MataValue,
    ) -> MataResult<()> {
        if !self.has_live_member_refs() {
            return Ok(());
        }
        let MataValue::Struct(_) = value else {
            return Ok(());
        };
        let live = self.resolve_live_loc(loc);
        if !self.has_live_member_refs_for_slot(live.slot) {
            return Ok(());
        }
        let (tr, tc, is_elem) = match self.loc_node(&live) {
            Ok(Node::Value(MataValue::Struct(m))) => {
                let (r, c) = m.shape();
                (r, c, false)
            }
            Ok(Node::Elem(_)) => (1, 1, true),
            _ => return Ok(()),
        };
        if crate::fast_ir::validate_dimsel_bounds(rows, tr, "row").is_err()
            || crate::fast_ir::validate_dimsel_bounds(cols, tc, "column").is_err()
        {
            return Ok(());
        }
        let (nr, nc) = (rows.len(tr), cols.len(tc));
        if value.shape() != (nr, nc) || nr == 0 || nc == 0 {
            return Ok(());
        }
        let Ok((canon, _)) = self.canonicalize_loc(&live) else {
            return Ok(());
        };
        if is_elem {
            if rows.contains(0, 1) && cols.contains(0, 1) {
                self.detach_member_args_for_loc(&canon)?;
            }
            return Ok(());
        }
        if nr.saturating_mul(nc) <= 64 {
            let mut elem_locs: Vec<Loc> = Vec::with_capacity(nr * nc);
            let mut seen: Vec<usize> = Vec::with_capacity(nr * nc);
            for r in rows.iter(tr) {
                for c in cols.iter(tc) {
                    let idx = r * tc + c;
                    if !seen.contains(&idx) {
                        seen.push(idx);
                        elem_locs.push(canon.clone().child(PathStep::Elem(idx)));
                    }
                }
            }
            return self.detach_member_args_matching(
                PathPtrLookup::ElemPrefixes(&elem_locs),
                |l| {
                    l.slot == canon.slot
                        && l.path.len() > canon.path.len() + 1
                        && l.path.starts_with(&canon.path)
                        && matches!(
                            l.path[canon.path.len()],
                            PathStep::Elem(idx)
                                if idx < tr * tc && rows.contains(idx / tc, tr) && cols.contains(idx % tc, tc)
                        )
                },
            );
        }
        self.detach_member_args_matching(PathPtrLookup::StrictPrefix(&canon), |l| {
            l.slot == canon.slot
                && l.path.len() > canon.path.len() + 1
                && l.path.starts_with(&canon.path)
                && matches!(
                    l.path[canon.path.len()],
                    PathStep::Elem(idx)
                        if idx < tr * tc && rows.contains(idx / tc, tr) && cols.contains(idx % tc, tc)
                )
        })
    }

    #[inline]
    pub(super) fn write_raw_slot(&mut self, id: VarSlotId, mut value: MataValue) -> MataResult<()> {
        debug_assert!(self.attached_member_loc(id).is_none());
        if let MataValue::Struct(old_m) = self.slots.get(id)? {
            if let MataValue::Struct(new_m) = &value
                && old_m.same_struct_storage(new_m)
            {
                return Ok(());
            }
            self.detach_member_args_for_slot_write(id)?;
        }
        self.prepare_struct_copy(&mut value)?;
        self.slots.set(id, value)?;
        Ok(())
    }

    #[inline]
    pub(super) fn write_local_slot(&mut self, id: VarSlotId, value: MataValue) -> MataResult<()> {
        if self.attached_member_loc(id).is_some() {
            return self.loc_write(&Loc::slot(id), value);
        }
        self.write_raw_slot(id, value)
    }

    /// Writes the value `y` of `x = y`, `b.m = y` or, `by_pointer`, `*r = y` into the struct elements
    /// there, so that parameters and pointers to them stay. Black-box Stata 19.5: if `y` [`is_stored`],
    /// that is the element that the variable stands for (class instances only `by_pointer`), or every
    /// element of a matrix of structs with the same dimensions (`s = t` is `s[., .] = t`).
    pub(super) fn write_stored(
        &mut self,
        loc: &Loc,
        y: &MataValue,
        is_stored: Option<bool>,
        by_pointer: bool,
    ) -> MataResult<bool> {
        let MataValue::Struct(new) = y else {
            return Ok(false);
        };
        if new.is_empty() || is_stored == Some(false) || !self.has_live_member_refs() {
            return Ok(false);
        }
        let first = &new.as_slice()[0];
        let is_same = |old: &MataStruct| old.type_name() == first.type_name();
        match self.loc_node(loc) {
            Ok(Node::Elem(old)) if loc.path.is_empty() && new.is_scalar() && is_same(old) => {
                if is_stored.is_none() || old.is_class() && !by_pointer {
                    return Ok(false);
                }
                self.loc_write(&self.resolve_live_loc(loc), y.clone())?;
            }
            Ok(Node::Value(MataValue::Struct(old)))
                if !new.is_scalar()
                    && !first.is_class()
                    && old.shape() == new.shape()
                    && !old.same_struct_storage(new)
                    && is_same(&old.as_slice()[0]) =>
            {
                if is_stored.is_none() {
                    self.cut_references(loc, y)?;
                    return Ok(false);
                }
                // Can run out of memory, so before any reference changes
                self.loc_node_mut(loc)?;
                let all = &DimSel::All;
                self.detach_member_args_for_struct_subassign(loc, all, all, y)?;
                let mut y = y.clone();
                self.prepare_struct_copy(&mut y)?;
                if let NodeMut::Value(old) = self.loc_node_mut(loc)? {
                    *old = y;
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// `D = f(E)` and `swap(D, f(E))` for `deriv()` handles: where `f()` returns `E` itself, what stands
    /// for `D[2]` stays in Stata, or goes to `E`. Here its use is an error from now on.
    fn cut_references(&mut self, loc: &Loc, y: &MataValue) -> MataResult<()> {
        let is_handle = |s| crate::stdlib::refuse_handle_copy(s).is_err();
        if matches!(y, MataValue::Struct(y) if y.as_slice().iter().any(is_handle)) {
            let (loc, _) = self.canonicalize_loc(loc)?;
            if self.detached_ptr_slots.len() >= self.next_ptr_gc_threshold {
                self.gc_detached_ptr_slots();
            }
            let id = self.slots.alloc(MataValue::Void)?;
            self.detached_ptr_slots.push(id);
            self.move_references(&loc, &Loc::slot(id));
        }
        Ok(())
    }

    /// `swap(a, b)`. Black-box Stata 19.5: parameters and pointers that stand for `a[2]` or `a.x` follow
    /// it to `b`, and the other way round.
    pub(crate) fn swap_values(
        &mut self,
        (a, was_a): (Option<Loc>, MataValue),
        (b, was_b): (Option<Loc>, MataValue),
    ) -> MataResult<()> {
        for (x, y, was_y) in [(&a, &b, &was_b), (&b, &a, &was_a)] {
            if let (Some(x), None) = (x, y) {
                self.cut_references(x, was_y)?;
            }
        }
        // `swap(s, s.next)` writes `s` only
        let (a, b) = match (a, b) {
            (Some(a), Some(b)) if b.is_inside(&a) => (Some(a), None),
            (Some(a), Some(b)) if a.is_inside(&b) => (None, Some(b)),
            places => places,
        };
        let mut parked = Vec::new();
        if self.has_live_member_refs()
            && let (Some(a), Some(b)) = (&a, &b)
        {
            let ids = [
                self.slots.alloc(MataValue::Void)?,
                self.slots.alloc(MataValue::Void)?,
            ];
            for (id, (from, to)) in ids.into_iter().zip([(a, b), (b, a)]) {
                self.move_references(from, &Loc::slot(id));
                parked.push((id, to));
            }
        }
        let mut out = Ok(());
        for (to, value) in [(&a, was_b), (&b, was_a)] {
            if let (Ok(()), Some(to)) = (&out, to) {
                out = self.loc_write(to, value);
            }
        }
        for (id, to) in parked {
            self.move_references(&Loc::slot(id), to);
            self.slots.free(id)?;
        }
        out
    }

    /// Lets every reference to a place inside `from` stand for the same place inside `to`.
    fn move_references(&mut self, from: &Loc, to: &Loc) {
        let moved = |l: &Loc| {
            l.is_inside(from).then(|| Loc {
                slot: to.slot,
                path: [&to.path, &l.path[from.path.len()..]].concat(),
            })
        };
        let frames = self.suspended_frames.iter_mut().flatten();
        for m in frames
            .chain(&mut self.frames)
            .flat_map(|f| &mut f.member_args)
        {
            if let Some(loc) = moved(&m.loc).filter(|_| !m.detached) {
                m.loc = loc;
            }
        }
        for f in &mut self.pending_args {
            for a in f.args.iter_mut().chain(&mut f.receiver) {
                if let Arg::Member { slot, path } = a
                    && let Some(loc) = moved(&Loc {
                        slot: *slot,
                        path: path.clone(),
                    })
                {
                    (*slot, *path) = (loc.slot, loc.path);
                }
            }
        }
        // Only the pointers to places inside `from`: a program can hold very many others
        let inside = self.live_path_ptrs_by_prefix.get(from);
        let epochs: Vec<u64> = inside.map_or_else(Vec::new, |ptrs| ptrs.keys().copied().collect());
        for epoch in epochs {
            let Some((weak, old)) = self.path_ptr_targets.get(&epoch).cloned() else {
                continue;
            };
            if weak.strong_count() == 0 {
                self.path_ptr_targets.remove(&epoch);
                self.moved_path_ptrs.remove(&epoch);
                self.unregister_path_ptr_indices(epoch, &old, &weak);
            } else if let Some(new) = moved(&old) {
                self.move_path_ptr(epoch, weak, &old, new);
            }
        }
    }

    /// The place of an argument that is a variable or a part of one.
    pub(crate) fn arg_loc(&self, a: &Arg<'_>) -> MataResult<Option<Loc>> {
        let (slot, path) = match a {
            Arg::Slot(id) => (*id, Vec::new()),
            Arg::Member { slot, path } => (*slot, path.clone()),
            Arg::Temp(_) | Arg::ReadOnlyRef { .. } => return Ok(None),
        };
        let loc = self.resolve_live_loc(&Loc { slot, path });
        Ok(Some(self.canonicalize_loc(&loc)?.0))
    }

    #[inline]
    pub(super) fn free_raw_slot(&mut self, id: VarSlotId) -> MataResult<MataValue> {
        if self.detach_member_args_for_slot_free(id).is_err() {
            // If detaching a live pointer hit OOM during cleanup, pin the slot rather than freeing
            // it so no live pointer can ever dangle.
            self.pinned.insert(id);
            return Ok(MataValue::Void);
        }
        self.slots.free(id)
    }

    pub(super) fn free_pending_slots(&mut self, owned: Vec<VarSlotId>) {
        if owned.is_empty() {
            return;
        }
        let check_pinned = !self.pinned.is_empty();
        for id in owned {
            if !check_pinned || !self.pinned.contains(&id) {
                let _ = self.free_raw_slot(id);
            }
        }
    }

    pub(super) fn push_pending_arg_frame(&mut self) -> usize {
        let mut args = self.arg_buf_pool.pop().unwrap_or_default();
        args.clear();
        self.pending_args.push(PendingArgFrame {
            args,
            receiver: None,
            owned: Vec::new(),
        });
        self.pending_args.len() - 1
    }

    pub(super) fn pop_pending_arg_frame(
        &mut self,
    ) -> (Vec<Arg<'static>>, Option<Arg<'static>>, Vec<VarSlotId>) {
        let pending = self
            .pending_args
            .pop()
            .expect("balanced pending_args frame");
        if matches!(pending.receiver, Some(Arg::Member { .. })) {
            self.pending_member_args -= 1;
        }
        for a in &pending.args {
            if matches!(a, Arg::Member { .. }) {
                self.pending_member_args -= 1;
            }
        }
        #[cfg(debug_assertions)]
        debug_assert_eq!(self.pending_member_args, self.count_pending_member_args());
        (pending.args, pending.receiver, pending.owned)
    }

    pub(super) fn discard_pending_arg_frame(&mut self) {
        let (mut args, _recv, owned) = self.pop_pending_arg_frame();
        args.clear();
        self.arg_buf_pool.push(args);
        self.free_pending_slots(owned);
    }

    pub(super) fn push_pending_arg(&mut self, arg: Arg<'static>) {
        if matches!(arg, Arg::Member { .. }) {
            self.pending_member_args += 1;
        }
        self.pending_args
            .last_mut()
            .expect("active pending_args frame")
            .args
            .push(arg);
    }

    pub(super) fn set_pending_receiver_loc(&mut self, loc: Loc) -> MataResult<()> {
        let live = self.live_loc(loc);
        let arg = if live.path.is_empty() {
            Arg::Slot(live.slot)
        } else {
            let (canon, _) = self.canonical_loc(live)?;
            self.ensure_unique_struct_ancestors(&canon)?;
            self.pending_member_args += 1;
            canon.arg()
        };
        let slot = &mut self
            .pending_args
            .last_mut()
            .expect("active pending_args frame")
            .receiver;
        debug_assert!(slot.is_none());
        *slot = Some(arg);
        Ok(())
    }

    pub(super) fn finish_pending_receiver_loc(
        &mut self,
        receiver: Option<Arg<'static>>,
        pending_owned: &mut Vec<VarSlotId>,
    ) -> MataResult<Loc> {
        match receiver.expect("pending receiver set before arg eval") {
            Arg::Slot(id) => Ok(Loc::slot(id)),
            Arg::Member { slot, path } => Ok(Loc { slot, path }),
            Arg::Temp(v) => {
                let id = self.slots.alloc(v)?;
                pending_owned.push(id);
                Ok(Loc::slot(id))
            }
            Arg::ReadOnlyRef { .. } => Err(MataError::Internal(
                "unexpected ReadOnlyRef in pending method receiver".into(),
            )),
        }
    }

    #[inline]
    pub(crate) fn pending_args_slice(&self, idx: usize) -> &[Arg<'static>] {
        &self.pending_args[idx].args
    }

    pub(crate) fn set_pending_arg(
        &mut self,
        idx: usize,
        arg_i: usize,
        builtin_name: &str,
        v: MataValue,
    ) -> MataResult<()> {
        let target = match self.pending_args[idx].args.get(arg_i) {
            Some(Arg::Slot(id)) => Some(Loc::slot(*id)),
            Some(Arg::Member { slot, path }) => Some(Loc {
                slot: *slot,
                path: path.clone(),
            }),
            Some(Arg::Temp(_)) => None,
            Some(Arg::ReadOnlyRef { .. }) => {
                return Err(MataError::Internal(format!(
                    "{builtin_name}(): attempted c.set({arg_i}) on ReadOnlyRef argument"
                )));
            }
            None => {
                return Err(MataError::runtime(
                    RC_ARGS,
                    format!("{builtin_name}(): too few arguments"),
                ));
            }
        };
        match target {
            Some(loc) if loc.path.is_empty() => self.write_local_slot(loc.slot, v),
            Some(loc) => self.loc_write(&loc, v),
            None => Ok(()),
        }
    }

    pub(crate) fn pending_arg_mut(
        &mut self,
        idx: usize,
        arg_i: usize,
        builtin_name: &str,
    ) -> MataResult<&mut MataValue> {
        let target = match self.pending_args[idx].args.get(arg_i) {
            Some(Arg::Slot(id)) => Loc::slot(*id),
            Some(Arg::Member { slot, path }) => Loc {
                slot: *slot,
                path: path.clone(),
            },
            Some(Arg::Temp(_)) => {
                return Err(MataError::runtime(
                    3011,
                    "invalid lval: argument must be a variable",
                ));
            }
            Some(Arg::ReadOnlyRef { .. }) => {
                return Err(MataError::Internal(format!(
                    "{builtin_name}(): attempted c.arg_mut({arg_i}) on ReadOnlyRef argument"
                )));
            }
            None => {
                return Err(MataError::runtime(
                    RC_ARGS,
                    format!("{builtin_name}(): too few arguments"),
                ));
            }
        };
        match self.loc_node_mut(&target)? {
            NodeMut::Value(v) => Ok(v),
            NodeMut::Elem(_) => Err(MataError::type_mismatch("struct element argument")),
        }
    }

    pub(super) fn push_pending_loc_arg(&mut self, loc: Loc) -> MataResult<()> {
        if loc.path.is_empty() {
            self.push_pending_arg(Arg::Slot(loc.slot));
            return Ok(());
        }
        let (canon, _) = self.canonical_loc(loc)?;
        self.ensure_unique_struct_ancestors(&canon)?;
        self.push_pending_arg(canon.arg());
        Ok(())
    }

    /// True iff `a` and `b` resolve to the exact same live mutable location (identical slot and
    /// canonical path, NOT an ancestor/descendant pair such as `q.s` and `q`).
    pub(crate) fn args_same_exact_lvalue(&self, a: &Arg<'_>, b: &Arg<'_>) -> bool {
        let loc_of = |arg: &Arg<'_>| -> Option<Loc> {
            match arg {
                Arg::Slot(s) => Some(self.resolve_live_loc(&Loc::slot(*s))),
                Arg::Member { slot, path } => Some(self.resolve_live_loc(&Loc {
                    slot: *slot,
                    path: path.clone(),
                })),
                Arg::Temp(_) | Arg::ReadOnlyRef { .. } => None,
            }
        };
        match (loc_of(a), loc_of(b)) {
            (Some(la), Some(lb)) => la == lb,
            _ => false,
        }
    }

    fn var_value(&mut self, host: &mut dyn MataHost, name: &str) -> MataResult<MataValue> {
        if let Some(id) = self.lookup_var(name) {
            if self.attached_member_loc(id).is_some() {
                return self.loc_value(host, &Loc::slot(id));
            }
            return Ok(Self::materialize(host, self.slots.get(id)?)?.into_owned());
        }
        if let Some(loc) = self.name_loc(name)? {
            return self.loc_value(host, &loc);
        }
        if !self.frames.is_empty() {
            return Ok(MataValue::default());
        }
        Err(not_found(name))
    }

    /// The method context of the running code.
    fn this_ctx(&self) -> Option<&ThisCtx> {
        self.frames.last().and_then(|f| f.this.as_ref())
    }

    fn build_class_field_table(
        &self,
        class: &str,
        scope: Option<&str>,
    ) -> HashMap<String, ClassFieldEntry> {
        let mut table: HashMap<String, ClassFieldEntry> = HashMap::new();
        for (depth, link) in self.class_chain_in(class, scope).iter().enumerate() {
            for m in &link.def.members {
                let is_static = is_static_member(m);
                let access = member_access(m);
                let visible = depth == 0 || access != Access::Private;
                for d in &m.declarators {
                    if d.params.is_some() {
                        continue;
                    }
                    let entry =
                        table
                            .entry(d.name.name.clone())
                            .or_insert_with(|| ClassFieldEntry {
                                has_instance: false,
                                has_static: false,
                                access,
                                declaring: (link.scope.clone(), Arc::clone(&link.name)),
                                shadow_qualified: None,
                                static_owner: None,
                            });
                    if is_static {
                        if entry.static_owner.is_none() {
                            entry.static_owner = Some((link.scope.clone(), Arc::clone(&link.name)));
                        }
                        if visible {
                            entry.has_static = true;
                        }
                    } else {
                        if entry.shadow_qualified.is_none() {
                            entry.shadow_qualified =
                                Some(Arc::from(format!("{}::{}", link.name, d.name.name)));
                        }
                        if visible {
                            entry.has_instance = true;
                        }
                    }
                }
            }
        }
        table
    }

    /// Cached visible member-variable lookup for `(scope, class, name)`.
    /// Cache hits perform zero `class_chain_in` walks or `String` allocations.
    fn cached_class_field_entry(
        &mut self,
        class: &str,
        scope: Option<&str>,
        name: &str,
    ) -> Option<ClassFieldEntry> {
        let hit = match scope {
            None => self
                .global_class_fields
                .get(class)
                .map(|t| t.get(name).cloned()),
            Some(scope) => self
                .scoped_class_fields
                .get(scope)
                .and_then(|m| m.get(class))
                .map(|t| t.get(name).cloned()),
        };
        if let Some(entry) = hit {
            return entry;
        }
        let table = Arc::new(self.build_class_field_table(class, scope));
        let entry = table.get(name).cloned();
        match scope {
            None => {
                self.global_class_fields.insert(class.to_string(), table);
            }
            Some(scope) => {
                self.scoped_class_fields
                    .entry(Arc::from(scope))
                    .or_default()
                    .insert(class.to_string(), table);
            }
        }
        entry
    }

    /// True if `class` (or an ancestor) declares any member variable (instance or static) `name`
    /// visible from methods of `class`.
    fn class_declares_field(&mut self, class: &str, scope: Option<&str>, name: &str) -> bool {
        self.cached_class_field_entry(class, scope, name)
            .is_some_and(|e| e.has_instance || e.has_static)
    }

    /// Resolve a visible static member variable slot on `ctx` (`name_loc` rules, respecting the
    /// instance's creation-time inheritance chain across `.ado` shadowing boundaries).
    fn resolve_this_static_slot(
        &mut self,
        ctx: &ThisCtx,
        name: &str,
    ) -> MataResult<Option<VarSlotId>> {
        let Some(entry) = self.cached_class_field_entry(&ctx.class, ctx.scope.as_deref(), name)
        else {
            return Ok(None);
        };
        if !entry.has_static {
            return Ok(None);
        }
        if let Some((ref entry_scope, ref owner)) = entry.static_owner {
            let recorded = self
                .loc_node(&ctx.loc)?
                .instance()
                .filter(|s| s.is_class())
                .and_then(|s| {
                    s.class_chain()
                        .iter()
                        .find(|l| l.name == *owner)
                        .map(|l| (l.scope.clone(), Arc::clone(&l.def)))
                });
            if let Some((target_scope, target_def)) = recorded {
                if let Some(id) = self.get_static_slot(target_scope.as_deref(), owner, name) {
                    return Ok(Some(id));
                }
                if let Some(id) =
                    self.ensure_exact_static_slot(target_scope.as_ref(), &target_def, name)?
                {
                    return Ok(Some(id));
                }
            }
            if let Some(id) = self.get_static_slot(entry_scope.as_deref(), owner, name) {
                return Ok(Some(id));
            }
        }
        self.static_slot_in(&ctx.class, ctx.scope.as_deref(), name)
    }

    /// Lazily compile and cache class-method bytecode against `(ctx.scope, ctx.class)`'s visible
    /// field table. Invalidated automatically by [`Self::invalidate_call_cache`].
    fn get_or_compile_method_bytecode(
        &mut self,
        f: &Arc<UserFunction>,
        ctx: &ThisCtx,
    ) -> Option<Arc<crate::bytecode::BytecodeFunc>> {
        let fn_i = f.id as usize;
        if let Some(Some((cached_scope, cached_class, cached_bf))) = self.bc_method_cache.get(fn_i)
            && cached_scope == &ctx.scope
            && cached_class == &ctx.class
        {
            return cached_bf.clone();
        }
        // Re-entrant cross-scope/cross-class call sharing the same `fn_id` (e.g., global method
        // body inherited by an `.ado`-scoped class while an outer frame of `f.id` is live): fall
        // back to AST cleanly without clobbering the outer frame's IC/callee/bytecode caches.
        let fn_active = self.frames.iter().any(|fr| fr.function.id == f.id)
            || self
                .suspended_frames
                .iter()
                .any(|stk| stk.iter().any(|fr| fr.function.id == f.id));
        if fn_active {
            return None;
        }
        // Scope/class changed on the same `fn_id` (rare global-vs-scoped shadowing): reset
        // per-`fn_id` IC & callee caches before compiling against the new class table.
        if let Some(ics) = self.bc_field_ics.get_mut(fn_i) {
            ics.clear();
        }
        if let Some(callees) = self.resolved_callees.get_mut(fn_i) {
            callees.clear();
        }
        if let Some(sites) = self.method_sites.get_mut(fn_i) {
            sites.clear();
        }
        let table = match ctx.scope.as_deref() {
            None => {
                if let Some(t) = self.global_class_fields.get(ctx.class.as_ref()) {
                    Arc::clone(t)
                } else {
                    let t = Arc::new(self.build_class_field_table(&ctx.class, None));
                    self.global_class_fields
                        .insert(ctx.class.to_string(), Arc::clone(&t));
                    t
                }
            }
            Some(scope) => {
                if let Some(t) = self
                    .scoped_class_fields
                    .get(scope)
                    .and_then(|m| m.get(ctx.class.as_ref()))
                {
                    Arc::clone(t)
                } else {
                    let t = Arc::new(self.build_class_field_table(&ctx.class, Some(scope)));
                    self.scoped_class_fields
                        .entry(Arc::from(scope))
                        .or_default()
                        .insert(ctx.class.to_string(), Arc::clone(&t));
                    t
                }
            }
        };
        let mut instance_fields = HashMap::new();
        let mut static_fields = HashSet::new();
        for (name, entry) in table.iter() {
            if entry.has_instance {
                instance_fields.insert(name.clone(), entry.shadow_qualified.clone());
            } else if entry.has_static {
                static_fields.insert(name.clone());
            }
        }
        let mut method_names = HashSet::new();
        let chain = self.class_chain_cached(&ctx.class, ctx.scope.as_deref());
        for link in chain.iter() {
            for m in &link.def.members {
                for d in &m.declarators {
                    if d.params.is_some() {
                        method_names.insert(d.name.name.clone());
                    }
                }
            }
            if let Some(ms) = self.methods.get(link.name.as_ref()) {
                method_names.extend(ms.keys().cloned());
            }
            for sm in self.scoped_methods.values() {
                if let Some(ms) = sm.get(link.name.as_ref()) {
                    method_names.extend(ms.keys().cloned());
                }
            }
        }
        let mctx = crate::bytecode::ClassMethodCompileCtx {
            instance_fields,
            static_fields,
            method_names,
        };
        let compiled =
            crate::bytecode::compile_bytecode_with_class(&f.def, Some(&mctx)).map(Arc::new);
        if self.bc_method_cache.len() <= fn_i {
            self.bc_method_cache.resize_with(fn_i + 1, || None);
        }
        self.bc_method_cache[fn_i] =
            Some((ctx.scope.clone(), Arc::clone(&ctx.class), compiled.clone()));
        compiled
    }

    /// Where `name` lives for the running code: a local (a global at the interactive level)
    /// or, inside a class method, `this`, a member variable of `this`, or a static member of
    /// the method's class. Preserves logical `Loc::slot(id)` without eagerly expanding attached
    /// `MemberArg`s so downstream detachments keep `Place` and pending `Arg::Slot` coherent.
    fn name_loc(&mut self, name: &str) -> MataResult<Option<Loc>> {
        if let Some(id) = self.lookup_var(name) {
            return Ok(Some(Loc::slot(id)));
        }
        let Some(ctx) = self.this_ctx().cloned() else {
            return Ok(None);
        };
        if name == "this" {
            return Ok(Some(ctx.loc));
        }
        let Some(entry) = self.cached_class_field_entry(&ctx.class, ctx.scope.as_deref(), name)
        else {
            return Ok(None);
        };
        if entry.has_instance {
            let field = match self.loc_node(&ctx.loc)?.instance() {
                Some(s) => {
                    if let Some(ref qualified) = entry.shadow_qualified
                        && s.field(qualified).is_some()
                    {
                        Some(qualified.to_string())
                    } else if s.field(name).is_some() {
                        Some(name.to_string())
                    } else {
                        None
                    }
                }
                None => None,
            };
            if let Some(field) = field {
                return Ok(Some(ctx.loc.child(PathStep::Field(field.into()))));
            }
        }
        if entry.has_static {
            return Ok(self.resolve_this_static_slot(&ctx, name)?.map(Loc::slot));
        }
        Ok(None)
    }

    /// The instance field holding member variable `name` as seen from methods of `class`: the
    /// copy declared by the nearest class at or above `class`, which is stored as
    /// `Owner::name` when a descendant redeclares it (see [`qualify_shadowed`]).
    fn shadow_field(
        &self,
        inst: &MataStruct,
        class: &str,
        scope: Option<&str>,
        name: &str,
    ) -> String {
        let shadowed = inst.field_names().iter().any(|f| {
            f.strip_suffix(name)
                .is_some_and(|owner| owner.ends_with("::"))
        });
        if !shadowed {
            return name.to_string();
        }
        let chain = self.class_chain_in(class, scope);
        let owner = chain.iter().find(|link| {
            link.def.members.iter().any(|m| {
                !is_static_member(m)
                    && m.declarators
                        .iter()
                        .any(|d| d.params.is_none() && d.name.name == name)
            })
        });
        if let Some(link) = owner {
            let qualified = format!("{}::{name}", link.name);
            if inst.field(&qualified).is_some() {
                return qualified;
            }
        }
        name.to_string()
    }

    #[inline]
    fn loc_node_parts(&self, slot: VarSlotId, path: &[PathStep]) -> MataResult<Node<'_>> {
        if self.active_member_args > 0
            && let Some(target) = find_attached_member(&self.frames, &self.suspended_frames, slot)
        {
            debug_assert!(self.attached_member_loc(target.slot).is_none());
            let base = walk_node(Node::Value(self.slots.get(target.slot)?), &target.path)?;
            return walk_node(base, path);
        }
        walk_node(Node::Value(self.slots.get(slot)?), path)
    }

    #[inline]
    fn loc_node(&self, loc: &Loc) -> MataResult<Node<'_>> {
        self.loc_node_parts(loc.slot, &loc.path)
    }

    #[inline]
    fn loc_node_mut_parts(
        &mut self,
        slot: VarSlotId,
        path: &[PathStep],
    ) -> MataResult<NodeMut<'_>> {
        if self.active_member_args > 0
            && let Some(target) = find_attached_member(&self.frames, &self.suspended_frames, slot)
        {
            let base = walk_mut_node(
                NodeMut::Value(self.slots.get_mut(target.slot)?),
                &target.path,
            )?;
            return walk_mut_node(base, path);
        }
        walk_mut_node(NodeMut::Value(self.slots.get_mut(slot)?), path)
    }

    #[inline]
    fn loc_node_mut(&mut self, loc: &Loc) -> MataResult<NodeMut<'_>> {
        self.loc_node_mut_parts(loc.slot, &loc.path)
    }

    pub(crate) fn loc_instance(&self, loc: &Loc) -> MataResult<&MataStruct> {
        match self.loc_node(loc)? {
            Node::Value(MataValue::Struct(m)) if m.is_scalar() => Ok(&m.as_slice()[0]),
            Node::Elem(s) => Ok(s),
            _ => Err(MataError::type_mismatch("class scalar required")),
        }
    }

    pub(crate) fn loc_instance_mut(&mut self, loc: &Loc) -> MataResult<&mut MataStruct> {
        match self.loc_node_mut(loc)? {
            NodeMut::Value(MataValue::Struct(m)) if m.is_scalar() => Ok(&mut m.try_make_mut()?[0]),
            NodeMut::Elem(s) => Ok(s),
            _ => Err(MataError::type_mismatch("class scalar required")),
        }
    }

    /// The value at `loc` (a view read through the host; a struct element as a `1 x 1`).
    fn loc_value(&self, host: &mut dyn MataHost, loc: &Loc) -> MataResult<MataValue> {
        Self::node_value(host, self.loc_node(loc)?)
    }

    fn node_value(host: &mut dyn MataHost, node: Node<'_>) -> MataResult<MataValue> {
        match node {
            Node::Value(v) => Ok(Self::materialize(host, v)?.into_owned()),
            Node::Elem(s) => {
                crate::stdlib::refuse_handle_copy(s)?;
                Ok(MataValue::structure(s.clone()))
            }
        }
    }

    /// Store `value` at `loc`, detaching any active `MemberArg`, pending `Arg::Member`, or live
    /// `MataPointer::Path` strictly nested beneath `loc` only after fallible CoW path detachment
    /// and type checks succeed.
    fn loc_write(&mut self, loc: &Loc, mut value: MataValue) -> MataResult<()> {
        let live = self.resolve_live_loc(loc);
        if live.path.is_empty() {
            return self.write_raw_slot(live.slot, value);
        }
        // Validate element-assignment type BEFORE touching any container or detaching aliases,
        // treat same-object struct self-assignments (`o.b = o.b`, `a[2] = a[2]`) as no-ops, and
        // bypass canonicalization/detachment completely when overwriting non-struct fields
        // (`*p = *p + 1`, `nodes[i].val = ...`).
        let target_is_struct = match self.loc_node(&live)? {
            // Black-box Stata 19.5: a parameter that stands for `s[i]` and gets a new value (`x = S()`,
            // `x = t[2]`) becomes a variable of its own, and `s[i]` stays as it is. (Not so after
            // `f(*q)` with `q = &s[i]`, where `*q` is the new value.)
            Node::Elem(s) if loc.path.is_empty() => {
                crate::stdlib::refuse_handle_copy(s)?;
                let frames = self.suspended_frames.iter_mut().flatten();
                for frame in frames.chain(&mut self.frames) {
                    frame.member_args.retain(|m| m.slot != loc.slot);
                }
                self.active_member_args = self.count_active_member_args();
                return self.write_raw_slot(loc.slot, value);
            }
            Node::Elem(old_s) => {
                let MataValue::Struct(new_m) = &value else {
                    return Err(MataError::type_mismatch(format!(
                        "{} assigned to a struct element",
                        value.type_name()
                    )));
                };
                if !new_m.is_scalar() {
                    return Err(MataError::type_mismatch(format!(
                        "{} assigned to a struct element",
                        value.type_name()
                    )));
                }
                if old_s.ptr_eq(&new_m.as_slice()[0]) {
                    return Ok(());
                }
                true
            }
            Node::Value(MataValue::Struct(old_m)) => {
                if let MataValue::Struct(new_m) = &value
                    && old_m.same_struct_storage(new_m)
                {
                    return Ok(());
                }
                true
            }
            Node::Value(_) => false,
        };
        if target_is_struct && self.has_live_member_refs_for_slot(live.slot) {
            // Perform fallible CoW path detachment first so OOM (`r(3900)`) leaves all aliases intact.
            let _ = walk_mut_node(NodeMut::Value(self.slots.get_mut(live.slot)?), &live.path)?;
            let (canon, _) = self.canonicalize_loc(&live)?;
            self.detach_member_args_for_loc(&canon)?;
        }
        self.prepare_struct_copy(&mut value)?;
        match walk_mut_node(NodeMut::Value(self.slots.get_mut(live.slot)?), &live.path)? {
            NodeMut::Value(v) => {
                *v = value;
                Ok(())
            }
            NodeMut::Elem(s) => {
                let MataValue::Struct(m) = value else {
                    unreachable!("validated struct scalar above");
                };
                *s = m.as_slice()[0].clone();
                Ok(())
            }
        }
    }

    /// Scope to use when checking member access on an instance of `class` whose defining scope is
    /// `inst_scope`: resolve lexically in `current_scope()`, falling back to `inst_scope` when
    /// `class` is not visible in the current scope (e.g. an `.ado`-private subclass passed into
    /// global code).
    pub(super) fn member_lookup_scope(
        &self,
        class: &str,
        inst_scope: Option<&Arc<str>>,
    ) -> Option<Arc<str>> {
        let lexical = self.current_scope();
        if inst_scope.map(Arc::as_ref) == lexical {
            return inst_scope.cloned();
        }
        if let Some((scope, _)) = self.lookup_class_with_scope(class, lexical) {
            return scope;
        }
        inst_scope.cloned()
    }

    /// Validate member-variable access on class `(class, inst_scope)` using the O(1) cached
    /// [`ClassFieldEntry`] table and, when `is_static_candidate` is true, resolve the static
    /// member slot from the instance's creation-time `inst_chain` (matching StataNow/SE 19.5).
    pub(super) fn resolve_class_member_access(
        &mut self,
        class: &str,
        inst_scope: Option<&Arc<str>>,
        inst_chain: &[ClassChainLink],
        field: &str,
        is_static_candidate: bool,
    ) -> MataResult<Option<VarSlotId>> {
        let lookup_scope = self.member_lookup_scope(class, inst_scope);
        let entry = self.cached_class_field_entry(class, lookup_scope.as_deref(), field);
        if let Some(ref entry) = entry {
            let allowed = match entry.access {
                Access::Public => true,
                Access::Private => self
                    .this_ctx()
                    .is_some_and(|c| c.class == entry.declaring.1 && c.scope == entry.declaring.0),
                Access::Protected => {
                    if let Some(c) = self.this_ctx().cloned() {
                        self.class_chain_in(&c.class, c.scope.as_deref())
                            .iter()
                            .any(|link| {
                                link.name == entry.declaring.1 && link.scope == entry.declaring.0
                            })
                    } else {
                        false
                    }
                }
            };
            if !allowed {
                return Err(MataError::runtime(
                    3000,
                    format!(
                        "{}::{field} is {}",
                        entry.declaring.1,
                        entry.access.keyword()
                    ),
                ));
            }
        }
        if is_static_candidate {
            if !inst_chain.is_empty()
                && let Some(id) = self.static_slot_from_chain(inst_chain, field)?
            {
                return Ok(Some(id));
            }
            if let Some(id) = self.static_slot_in(class, lookup_scope.as_deref(), field)? {
                return Ok(Some(id));
            }
        }
        Ok(None)
    }

    /// Member `field` of the instance at `loc`: a class's static member is its shared slot.
    fn member_loc(&mut self, loc: Loc, field: &str) -> MataResult<Loc> {
        let class = self
            .loc_node(&loc)?
            .instance()
            .filter(|s| s.is_class())
            .map(|s| {
                let is_static = s.field(field).is_none();
                (
                    Arc::clone(s.type_name_arc()),
                    s.class_scope_arc().cloned(),
                    if is_static {
                        Some(Arc::clone(s.class_chain_arc()))
                    } else {
                        None
                    },
                    is_static,
                )
            });
        if let Some((class, inst_scope, inst_chain, is_static)) = class
            && let Some(id) = self.resolve_class_member_access(
                &class,
                inst_scope.as_ref(),
                inst_chain.as_deref().unwrap_or(&[]),
                field,
                is_static,
            )?
        {
            return Ok(Loc::slot(id));
        }
        Ok(loc.child(PathStep::Field(field.into())))
    }

    /// Slice a single derived-class instance down to `declared`, preserving each ancestor's
    /// creation-time static slot across `.ado` shadowing boundaries. Returns `Ok(None)` when
    /// `inst` is not a class, is already `declared`, or is not derived from `declared`.
    fn slice_class_instance(
        &self,
        inst: &MataStruct,
        declared: &Arc<str>,
    ) -> MataResult<Option<MataStruct>> {
        if !inst.is_class() || inst.type_name() == declared.as_ref() {
            return Ok(None);
        }
        // Black-box StataNow/SE 19.5: slicing down to `declared` keeps the suffix of the
        // instance's creation-time `class_chain` starting at `declared`, preserving each
        // ancestor's creation-time static slot across `.ado` shadowing boundaries.
        let inst_chain = inst.class_chain();
        let sliced_chain: CachedClassChain =
            if let Some(pos) = inst_chain.iter().position(|link| link.name == *declared) {
                Arc::from(&inst_chain[pos..])
            } else {
                let chain = self.class_chain_in(declared, self.current_scope());
                let Some(declared_scope) = chain.first().map(|l| &l.scope) else {
                    return Ok(None);
                };
                let is_derived = self
                    .class_chain_in(inst.type_name(), self.active_ado_scope())
                    .iter()
                    .any(|l| l.name == *declared && &l.scope == declared_scope)
                    || self
                        .class_chain_in(inst.type_name(), inst.class_scope())
                        .iter()
                        .any(|l| l.name == *declared && &l.scope == declared_scope);
                if !is_derived {
                    return Ok(None);
                }
                chain
            };
        let mut fields = Vec::new();
        for link in sliced_chain.iter().rev() {
            for m in link.def.members.iter().filter(|m| !is_static_member(m)) {
                for d in m.declarators.iter().filter(|d| d.params.is_none()) {
                    let field =
                        self.shadow_field(inst, &link.name, link.scope.as_deref(), &d.name.name);
                    if let Some(fv) = inst.field(&field) {
                        fields.push((link.name.to_string(), d.name.name.clone(), fv.clone()));
                    }
                }
            }
        }
        let sliced_scope = sliced_chain.first().and_then(|l| l.scope.clone());
        Ok(Some(MataStruct::new_scoped_class(
            declared.as_ref(),
            qualify_shadowed(fields),
            sliced_scope,
            sliced_chain,
        )?))
    }

    /// `x = y` into a variable declared `class T` (scalar, vector, or matrix) from a statically
    /// value-typed `class` expression derived from `T` slices every element down to `T`
    /// (`classname(x[i])` is `T`); constructors, free functions, and untyped sources keep their
    /// dynamic class.
    fn slice_to_declared(
        &self,
        target: &Lvalue,
        rhs: &Expr,
        v: MataValue,
    ) -> MataResult<MataValue> {
        let LvalueKind::Var(name) = &target.kind else {
            return Ok(v);
        };
        let sliceable_rhs = self
            .static_nominal_of(rhs)
            .is_some_and(|n| n.kind == NominalKind::Class && n.ptr_depth == 0);
        if !sliceable_rhs {
            return Ok(v);
        }
        self.slice_to_class_of(name, v)
    }

    /// `v` as the variable `name` holds it, if that is declared as a class.
    pub(super) fn slice_to_class_of(&self, name: &str, v: MataValue) -> MataResult<MataValue> {
        let Some(decl) = self.frames.last().and_then(|f| f.nominal_type(name)) else {
            return Ok(v);
        };
        if decl.kind != NominalKind::Class || decl.ptr_depth != 0 {
            return Ok(v);
        }
        let declared = &decl.name;
        let MataValue::Struct(m) = &v else {
            return Ok(v);
        };
        if m.is_empty()
            || m.as_slice()
                .iter()
                .all(|inst| !inst.is_class() || inst.type_name() == declared.as_ref())
        {
            return Ok(v);
        }
        let mut changed = false;
        let mut elems = Vec::with_capacity(m.len());
        for inst in m.as_slice() {
            if let Some(sliced) = self.slice_class_instance(inst, declared)? {
                elems.push(sliced);
                changed = true;
            } else {
                elems.push(inst.clone());
            }
        }
        if !changed {
            return Ok(v);
        }
        Ok(MataValue::Struct(Matrix::from_vec(
            m.rows(),
            m.cols(),
            elems,
        )?))
    }

    /// Revalidate the live base value, dimensions, and bounds AFTER subscript evaluation
    /// (shared by AST and Fast evaluators). Returns `ExprOrLoc::Loc` for a single-element struct
    /// matrix subscript and `ExprOrLoc::Val` for non-struct, view, or multi-element subscripts so
    /// effectful subscripts like `a[2, resize(a)].x` and `&(a[i++].x[1])` evaluate strictly once.
    pub(super) fn resolve_index_at_loc(
        &self,
        host: &mut dyn MataHost,
        base_loc: Loc,
        rows: &DimSel,
        cols: &DimSel,
    ) -> MataResult<ExprOrLoc> {
        self.resolve_index_at_loc_with_validated_bounds(
            host,
            base_loc,
            rows,
            usize::MAX,
            cols,
            usize::MAX,
        )
    }

    pub(super) fn resolve_index_at_loc_with_validated_bounds(
        &self,
        host: &mut dyn MataHost,
        base_loc: Loc,
        rows: &DimSel,
        rows_validated_dim: usize,
        cols: &DimSel,
        cols_validated_dim: usize,
    ) -> MataResult<ExprOrLoc> {
        // Black-box Stata 19.5: `s[., 1]` is a copy, also if it is `1 x 1`
        let all = matches!(rows, DimSel::All) || matches!(cols, DimSel::All);
        let node = self.loc_node(&base_loc)?;
        if node.is_struct() {
            use crate::fast_ir::validate_dimsel_with_hint;
            let shape = node.shape();
            validate_dimsel_with_hint(rows, shape.0, rows_validated_dim, "row")?;
            validate_dimsel_with_hint(cols, shape.1, cols_validated_dim, "column")?;
            if !all && rows.len(shape.0) == 1 && cols.len(shape.1) == 1 {
                let (row, col) = single_element_dimsel(rows, cols, shape)?;
                return Ok(ExprOrLoc::Loc(match node {
                    Node::Elem(_) if !base_loc.path.is_empty() => base_loc,
                    _ => base_loc.child(PathStep::Elem(row * shape.1 + col)),
                }));
            }
        }
        let of_element;
        let base = match node {
            Node::Value(MataValue::View(view)) => {
                return Ok(ExprOrLoc::Val(view_read_dimsel(host, view, rows, cols)?));
            }
            Node::Value(v) => v,
            Node::Elem(s) => {
                of_element = MataValue::structure(s.clone());
                &of_element
            }
        };
        Ok(ExprOrLoc::Val(
            crate::fast_ir::select_value_dimsel_with_validated_bounds(
                base,
                rows,
                rows_validated_dim,
                cols,
                cols_validated_dim,
                None,
            )?,
        ))
    }

    fn eval_expr_or_loc(&mut self, host: &mut dyn MataHost, e: &Expr) -> MataResult<ExprOrLoc> {
        match &e.kind {
            ExprKind::Ident(name) => match self.name_loc(name)? {
                Some(loc) => Ok(ExprOrLoc::Loc(loc)),
                None if !self.frames.is_empty() => {
                    let id = self.create_var(name, MataValue::default())?;
                    Ok(ExprOrLoc::Loc(Loc::slot(id)))
                }
                None => Err(not_found(name)),
            },
            ExprKind::Member { base, field, arrow } => {
                if *arrow {
                    let p = self.eval(host, base)?;
                    let base_loc = self.pointer_loc(&p)?;
                    return Ok(ExprOrLoc::Loc(self.member_loc(base_loc, &field.name)?));
                }
                match self.eval_expr_or_loc(host, base)? {
                    ExprOrLoc::Loc(loc) => Ok(ExprOrLoc::Loc(self.member_loc(loc, &field.name)?)),
                    ExprOrLoc::Val(v) => Ok(ExprOrLoc::Val(struct_field(&v, &field.name)?)),
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let p = self.eval(host, operand)?;
                if let MataValue::Pointer(m) = &p
                    && m.is_scalar()
                    && let MataPointer::Function(name) = &m.as_slice()[0]
                {
                    return Ok(ExprOrLoc::Val(MataValue::Pointer(Matrix::scalar(
                        MataPointer::Function(name.clone()),
                    ))));
                }
                Ok(ExprOrLoc::Loc(self.pointer_loc(&p)?))
            }
            ExprKind::Index { base, subscript } => match self.eval_expr_or_loc(host, base)? {
                ExprOrLoc::Loc(base_loc) => {
                    let shape = self.loc_node(&base_loc)?.shape();
                    let (rows, cols) = self.subscript_indices(host, subscript, shape)?;
                    self.resolve_index_at_loc(host, base_loc, &rows, &cols)
                }
                ExprOrLoc::Val(b) => {
                    let (rows, cols) = self.subscript_indices(host, subscript, b.shape())?;
                    let v = match &b {
                        MataValue::View(view) => view_read_dimsel(host, view, &rows, &cols)?,
                        other => select_value_dimsel(other, &rows, &cols)?,
                    };
                    Ok(ExprOrLoc::Val(v))
                }
            },
            _ => Ok(ExprOrLoc::Val(self.eval(host, e)?)),
        }
    }

    // ----- Classes ----------------------------------------------------------------------

    #[inline]
    fn class_declares_method(def: &ClassDef, name: &str) -> bool {
        def.members.iter().any(|m| {
            m.declarators
                .iter()
                .any(|d| d.params.is_some() && d.name.name == name)
        })
    }

    fn eltypes_compatible(a: &crate::ast::ElType, b: &crate::ast::ElType) -> bool {
        use crate::ast::ElType;
        match (a, b) {
            (ElType::Transmorphic, ElType::Transmorphic)
            | (ElType::Numeric, ElType::Numeric)
            | (ElType::Real, ElType::Real)
            | (ElType::Complex, ElType::Complex)
            | (ElType::String, ElType::String)
            | (ElType::Void, ElType::Void) => true,
            (ElType::Struct(x), ElType::Struct(y)) | (ElType::Class(x), ElType::Class(y)) => {
                x.name == y.name
            }
            (ElType::Pointer(x), ElType::Pointer(y)) => {
                // Black-box StataNow/SE 19.5: bare `pointer` normalizes to
                // `pointer(transmorphic matrix)` (`function = false`, `ty = None`), and
                // `pointer(function)` normalizes to `pointer(transmorphic matrix function)`
                // (distinct from `pointer(void function)`).
                let (x_fn, x_ty) = match x {
                    None => (false, None),
                    Some(px) => (px.function, px.ty.as_ref()),
                };
                let (y_fn, y_ty) = match y {
                    None => (false, None),
                    Some(py) => (py.function, py.ty.as_ref()),
                };
                x_fn == y_fn && Self::opt_type_specs_compatible(x_ty, y_ty)
            }
            _ => false,
        }
    }

    fn opt_type_specs_compatible(
        a: Option<&crate::ast::TypeSpec>,
        b: Option<&crate::ast::TypeSpec>,
    ) -> bool {
        use crate::ast::{ElType, OrgType};
        // Black-box StataNow/SE 19.5: omitted `eltype` defaults to `transmorphic`; omitted
        // `orgtype` (for non-`void` types) defaults to `matrix`.
        let a_el = a
            .and_then(|t| t.eltype.as_ref())
            .unwrap_or(&ElType::Transmorphic);
        let b_el = b
            .and_then(|t| t.eltype.as_ref())
            .unwrap_or(&ElType::Transmorphic);
        let a_org = if matches!(a_el, ElType::Void) {
            None
        } else {
            Some(a.and_then(|t| t.orgtype).unwrap_or(OrgType::Matrix))
        };
        let b_org = if matches!(b_el, ElType::Void) {
            None
        } else {
            Some(b.and_then(|t| t.orgtype).unwrap_or(OrgType::Matrix))
        };
        a_org == b_org && Self::eltypes_compatible(a_el, b_el)
    }

    fn type_specs_compatible(a: &crate::ast::TypeSpec, b: &crate::ast::TypeSpec) -> bool {
        Self::opt_type_specs_compatible(Some(a), Some(b))
    }

    fn params_compatible(a: &[crate::ast::Param], b: &[crate::ast::Param]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        for (x, y) in a.iter().zip(b.iter()) {
            if x.optional != y.optional
                || !Self::opt_type_specs_compatible(x.ty.as_ref(), y.ty.as_ref())
            {
                return false;
            }
        }
        true
    }

    /// Black-box StataNow/SE 19.5 effective parent-class compatibility rule for virtual dispatch
    /// across scopes: compares the compiled descriptor of `a_chain[0]` against `b_chain[0]`:
    /// 1. Same class name and direct parent class name.
    /// 2. Same complete inherited instance variables (root -> class) in order (matching owning
    ///    class name, access, normalized type, and name) and same own `static` variables in order
    ///    (matching access, normalized type, and name).
    /// 3. Same effective virtual table (root -> class, in slot-introduction order: matching slot
    ///    name, most-derived owning class name, access, normalized return type, and parameter
    ///    signature, ignoring override declaration position and `virtual`/`final` keywords).
    /// 4. Same own directly declared non-virtual functions in order (matching access, `static`,
    ///    `final`, normalized return type, name, and parameter signature).
    fn class_chains_compatible(a_chain: &[ClassChainLink], b_chain: &[ClassChainLink]) -> bool {
        let (Some(a), Some(b)) = (a_chain.first(), b_chain.first()) else {
            return false;
        };
        if a.name != b.name
            || a.def.extends.as_ref().map(|e| e.name.as_str())
                != b.def.extends.as_ref().map(|e| e.name.as_str())
        {
            return false;
        }
        type InstVarEntry<'a> = (&'a str, Access, &'a crate::ast::TypeSpec, &'a str);
        type StaticVarEntry<'a> = (Access, &'a crate::ast::TypeSpec, &'a str);
        type NvFnEntry<'a> = (
            Access,
            bool,
            bool,
            &'a crate::ast::TypeSpec,
            &'a str,
            &'a [crate::ast::Param],
        );
        type VtableEntry<'a> = (
            &'a str,
            &'a str,
            Access,
            &'a crate::ast::TypeSpec,
            &'a [crate::ast::Param],
        );

        fn build_desc<'a>(
            chain: &'a [ClassChainLink],
        ) -> (
            Vec<InstVarEntry<'a>>,
            Vec<StaticVarEntry<'a>>,
            Vec<NvFnEntry<'a>>,
            Vec<VtableEntry<'a>>,
        ) {
            let mut inst_vars: Vec<InstVarEntry<'a>> = Vec::new();
            let mut vtable: Vec<VtableEntry<'a>> = Vec::new();
            for link in chain.iter().rev() {
                for m in &link.def.members {
                    let access = member_access(m);
                    let is_static = m.modifiers.contains(&MemberModifier::Static);
                    let is_virtual = m.modifiers.contains(&MemberModifier::Virtual);
                    for d in &m.declarators {
                        match &d.params {
                            None if !is_static => {
                                inst_vars.push((
                                    link.name.as_ref(),
                                    access,
                                    &m.ty,
                                    d.name.name.as_str(),
                                ));
                            }
                            Some(params) => {
                                if let Some(slot) = vtable
                                    .iter_mut()
                                    .find(|(n, _, _, _, _)| *n == d.name.name.as_str())
                                {
                                    *slot = (
                                        d.name.name.as_str(),
                                        link.name.as_ref(),
                                        access,
                                        &m.ty,
                                        params.as_slice(),
                                    );
                                } else if is_virtual {
                                    vtable.push((
                                        d.name.name.as_str(),
                                        link.name.as_ref(),
                                        access,
                                        &m.ty,
                                        params.as_slice(),
                                    ));
                                }
                            }
                            None => {}
                        }
                    }
                }
            }
            let mut own_static_vars: Vec<StaticVarEntry<'a>> = Vec::new();
            let mut own_nv_fns: Vec<NvFnEntry<'a>> = Vec::new();
            for m in &chain[0].def.members {
                let access = member_access(m);
                let is_static = m.modifiers.contains(&MemberModifier::Static);
                let is_final = m.modifiers.contains(&MemberModifier::Final);
                for d in &m.declarators {
                    match &d.params {
                        None if is_static => {
                            own_static_vars.push((access, &m.ty, d.name.name.as_str()));
                        }
                        Some(params) => {
                            if !vtable
                                .iter()
                                .any(|(n, _, _, _, _)| *n == d.name.name.as_str())
                            {
                                own_nv_fns.push((
                                    access,
                                    is_static,
                                    is_final,
                                    &m.ty,
                                    d.name.name.as_str(),
                                    params.as_slice(),
                                ));
                            }
                        }
                        None => {}
                    }
                }
            }
            (inst_vars, own_static_vars, own_nv_fns, vtable)
        }

        let (iv_a, sv_a, nv_a, vt_a) = build_desc(a_chain);
        let (iv_b, sv_b, nv_b, vt_b) = build_desc(b_chain);
        if iv_a.len() != iv_b.len()
            || sv_a.len() != sv_b.len()
            || nv_a.len() != nv_b.len()
            || vt_a.len() != vt_b.len()
        {
            return false;
        }
        for ((oa, aa, ta, na), (ob, ab, tb, nb)) in iv_a.iter().zip(iv_b.iter()) {
            if oa != ob || aa != ab || na != nb || !Self::type_specs_compatible(ta, tb) {
                return false;
            }
        }
        for ((aa, ta, na), (ab, tb, nb)) in sv_a.iter().zip(sv_b.iter()) {
            if aa != ab || na != nb || !Self::type_specs_compatible(ta, tb) {
                return false;
            }
        }
        for ((aa, sa, fa, ta, na, pa), (ab, sb, fb, tb, nb, pb)) in nv_a.iter().zip(nv_b.iter()) {
            if aa != ab
                || sa != sb
                || fa != fb
                || na != nb
                || !Self::type_specs_compatible(ta, tb)
                || !Self::params_compatible(pa, pb)
            {
                return false;
            }
        }
        for ((na, oa, aa, ta, pa), (nb, ob, ab, tb, pb)) in vt_a.iter().zip(vt_b.iter()) {
            if na != nb
                || oa != ob
                || aa != ab
                || !Self::type_specs_compatible(ta, tb)
                || !Self::params_compatible(pa, pb)
            {
                return false;
            }
        }
        true
    }

    fn lookup_class_with_scope(
        &self,
        name: &str,
        scope: Option<&str>,
    ) -> Option<(Option<Arc<str>>, Arc<ClassDef>)> {
        if let Some(scope) = scope
            && let Some((scope_arc, map)) = self.scoped_classes.get_key_value(scope)
            && let Some(def) = map.get(name)
        {
            return Some((Some(Arc::clone(scope_arc)), Arc::clone(def)));
        }
        self.classes
            .get(name)
            .cloned()
            .or_else(|| crate::assoc_class::lookup_builtin_class(name))
            .map(|def| (None, def))
    }

    fn lookup_class_in(&self, name: &str, scope: Option<&str>) -> Option<Arc<ClassDef>> {
        self.lookup_class_with_scope(name, scope)
            .map(|(_, def)| def)
    }

    fn lookup_class(&self, name: &str) -> Option<Arc<ClassDef>> {
        self.lookup_class_in(name, self.active_ado_scope())
    }

    fn compute_class_chain(&self, name: &str, scope: Option<&str>) -> Vec<ClassChainLink> {
        let mut chain: Vec<ClassChainLink> = Vec::new();
        let mut next: Option<String> = Some(name.to_string());
        while let Some(n) = next {
            if chain.len() > 64 {
                break;
            }
            let Some((found_scope, def)) = self.lookup_class_with_scope(&n, scope) else {
                break;
            };
            if chain
                .iter()
                .any(|l| l.name.as_ref() == def.name.name.as_str() && l.scope == found_scope)
            {
                break;
            }
            next = def.extends.as_ref().map(|p| p.name.clone());
            let name_arc: Arc<str> = Arc::from(def.name.name.as_str());
            chain.push(ClassChainLink {
                scope: found_scope,
                name: name_arc,
                def,
            });
        }
        chain
    }

    /// Class `name` and its ancestors starting in `scope`, most derived first, paired with each
    /// class's defining scope (`Some(ado_scope)` or `None` for global/built-in classes).
    fn class_chain_in(&self, name: &str, scope: Option<&str>) -> CachedClassChain {
        match scope {
            None => {
                if let Some(hit) = self.global_class_chains.get(name) {
                    return Arc::clone(hit);
                }
            }
            Some(scope) => {
                if let Some(hit) = self
                    .scoped_class_chains
                    .get(scope)
                    .and_then(|m| m.get(name))
                {
                    return Arc::clone(hit);
                }
            }
        }
        Arc::from(self.compute_class_chain(name, scope))
    }

    /// Cached class chain lookup for `(scope, name)` (zero allocations on cache hit).
    fn class_chain_cached(&mut self, name: &str, scope: Option<&str>) -> CachedClassChain {
        match scope {
            None => {
                if let Some(hit) = self.global_class_chains.get(name) {
                    return Arc::clone(hit);
                }
            }
            Some(scope) => {
                if let Some(hit) = self
                    .scoped_class_chains
                    .get(scope)
                    .and_then(|m| m.get(name))
                {
                    return Arc::clone(hit);
                }
            }
        }
        let chain: CachedClassChain = Arc::from(self.compute_class_chain(name, scope));
        match scope {
            None => {
                self.global_class_chains
                    .insert(name.to_string(), Arc::clone(&chain));
            }
            Some(scope) => {
                self.scoped_class_chains
                    .entry(Arc::from(scope))
                    .or_default()
                    .insert(name.to_string(), Arc::clone(&chain));
            }
        }
        chain
    }

    /// Class `name` and its ancestors in the active `.ado` (or global) scope, most derived first.
    fn class_chain(&self, name: &str) -> CachedClassChain {
        self.class_chain_in(name, self.active_ado_scope())
    }

    #[inline]
    fn get_static_slot(
        &self,
        owner_scope: Option<&str>,
        class: &str,
        name: &str,
    ) -> Option<VarSlotId> {
        match owner_scope {
            None => self
                .global_statics
                .get(class)
                .and_then(|m| m.get(name))
                .copied(),
            Some(scope) => self
                .scoped_statics
                .get(scope)
                .and_then(|c| c.get(class))
                .and_then(|m| m.get(name))
                .copied(),
        }
    }

    fn ensure_exact_static_slot(
        &mut self,
        owner_scope: Option<&Arc<str>>,
        def: &ClassDef,
        name: &str,
    ) -> MataResult<Option<VarSlotId>> {
        let Some(member) = def.members.iter().find(|m| {
            is_static_member(m)
                && m.declarators
                    .iter()
                    .any(|d| d.params.is_none() && d.name.name == name)
        }) else {
            return Ok(None);
        };
        if let Some(id) = self.get_static_slot(owner_scope.map(Arc::as_ref), &def.name.name, name) {
            return Ok(Some(id));
        }
        let v = self.default_value(Some(&member.ty))?;
        let id = self.slots.alloc(v)?;
        self.pinned.insert(id);
        match owner_scope {
            None => {
                self.global_statics
                    .entry(def.name.name.clone())
                    .or_default()
                    .insert(name.to_string(), id);
            }
            Some(s) => {
                self.scoped_statics
                    .entry(Arc::clone(s))
                    .or_default()
                    .entry(def.name.name.clone())
                    .or_default()
                    .insert(name.to_string(), id);
            }
        }
        Ok(Some(id))
    }

    fn static_slot_from_chain(
        &mut self,
        chain: &[ClassChainLink],
        name: &str,
    ) -> MataResult<Option<VarSlotId>> {
        for link in chain {
            let declares_static = link.def.members.iter().any(|m| {
                is_static_member(m)
                    && m.declarators
                        .iter()
                        .any(|d| d.params.is_none() && d.name.name == name)
            });
            if !declares_static {
                continue;
            }
            if let Some(id) = self.get_static_slot(link.scope.as_deref(), &link.name, name) {
                return Ok(Some(id));
            }
            return self.ensure_exact_static_slot(link.scope.as_ref(), &link.def, name);
        }
        Ok(None)
    }

    /// The slot of static member `name` of class `class` (or an ancestor) starting in `scope`,
    /// created with its default value on first use.
    pub(super) fn static_slot_in(
        &mut self,
        class: &str,
        scope: Option<&str>,
        name: &str,
    ) -> MataResult<Option<VarSlotId>> {
        if let Some(entry) = self.cached_class_field_entry(class, scope, name)
            && let Some((ref owner_scope, ref owner)) = entry.static_owner
            && let Some(id) = self.get_static_slot(owner_scope.as_deref(), owner, name)
        {
            return Ok(Some(id));
        }
        let chain = self.class_chain_cached(class, scope);
        self.static_slot_from_chain(&chain, name)
    }

    /// Look up a method body owned directly by `(owner_scope, class)` (user-defined or built-in).
    ///
    /// Black-box StataNow/SE 19.5:
    /// - When `owner_scope == Some(scope)`, check `scoped_methods[scope][class][name]` first; if
    ///   absent and `declared` is true, fall back to global `self.methods[class][name]` (never to
    ///   built-in `AssociativeArray` methods, so an `.ado`-private `AssociativeArray` stays
    ///   isolated).
    /// - When `owner_scope == None`, check `scoped_methods[active_scope][class][name]` first so an
    ///   `.ado`-private method body attached to a global class wins while running inside that
    ///   `.ado` (even through global helpers), then global `self.methods`, then built-in classes.
    fn lookup_own_method_in(
        &self,
        owner_scope: Option<&str>,
        class: &str,
        name: &str,
        declared: bool,
        active_scope: Option<&str>,
    ) -> Option<Arc<UserFunction>> {
        if let Some(scope) = owner_scope {
            if let Some(f) = self
                .scoped_methods
                .get(scope)
                .and_then(|c| c.get(class))
                .and_then(|m| m.get(name))
            {
                return Some(Arc::clone(f));
            }
            if declared {
                return self.methods.get(class).and_then(|m| m.get(name)).cloned();
            }
            return None;
        }
        if let Some(active) = active_scope
            && let Some(f) = self
                .scoped_methods
                .get(active)
                .and_then(|c| c.get(class))
                .and_then(|m| m.get(name))
        {
            return Some(Arc::clone(f));
        }
        self.methods
            .get(class)
            .and_then(|m| m.get(name))
            .cloned()
            .or_else(|| {
                if self.classes.contains_key(class) {
                    None
                } else {
                    crate::assoc_class::lookup_builtin_method(class, name)
                }
            })
    }

    /// Look up the body of `class::name` by name in the running `active_scope`
    /// (`scoped_methods[active_scope]` first, then global `self.methods`, then built-in
    /// `AssociativeArray` when unshadowed). Matches StataNow/SE 19.5's rule that once dispatch
    /// selects a class name on the instance's creation-time chain, the body resolves in the
    /// running `.ado` (or global) scope and returns `None` (`r(3499)`) if not visible there.
    #[inline]
    fn lookup_method_body_in_active(
        &self,
        class: &Arc<str>,
        name: &str,
        active_scope: Option<&str>,
    ) -> Option<(ScopedClassName, Arc<UserFunction>)> {
        let this_scope = match active_scope {
            Some(scope) => self
                .scoped_classes
                .get_key_value(scope)
                .and_then(|(s, m)| m.contains_key(class.as_ref()).then(|| Arc::clone(s))),
            None => None,
        };
        if let Some(active) = active_scope
            && let Some(f) = self
                .scoped_methods
                .get(active)
                .and_then(|c| c.get(class.as_ref()))
                .and_then(|m| m.get(name))
        {
            return Some(((this_scope, Arc::clone(class)), Arc::clone(f)));
        }
        if let Some(f) = self.methods.get(class.as_ref()).and_then(|m| m.get(name)) {
            return Some(((None, Arc::clone(class)), Arc::clone(f)));
        }
        if this_scope.is_none()
            && !self.classes.contains_key(class.as_ref())
            && let Some(f) = crate::assoc_class::lookup_builtin_method(class, name)
        {
            return Some(((None, Arc::clone(class)), f));
        }
        None
    }

    fn compute_class_method_entry(
        &self,
        start: &str,
        eval_scope: Option<&str>,
        name: &str,
    ) -> Option<ClassMethodEntry> {
        let chain = self.class_chain_in(start, eval_scope);
        // Black-box StataNow/SE 19.5 method-binding rule (verified across all access × virtual
        // combinations):
        // 1. Walk root -> start. A declaration of `name` is an override (`ovr`) iff an ancestor
        //    already opened a virtual slot for `name` (whatever the access); otherwise `virtual`
        //    opens a new virtual slot (`ovr`); otherwise it is a non-virtual function (`nv`).
        // 2. For a given caller accessibility mode (`external`: public only; `internal`: `start`'s
        //    own members plus non-private ancestors), walk start -> root and pick the first
        //    accessible `nv` method (inaccessible ones are skipped).
        // 3. If no accessible `nv` exists, fall back to the virtual slot if its most-derived
        //    declaration at or above `start` is accessible.
        let decl_at = |link: &ClassChainLink| -> Option<(Access, bool)> {
            link.def.members.iter().find_map(|m| {
                m.declarators
                    .iter()
                    .any(|d| d.params.is_some() && d.name.name == name)
                    .then(|| {
                        (
                            member_access(m),
                            m.modifiers.contains(&MemberModifier::Virtual),
                        )
                    })
            })
        };

        let mut slot_root: Option<usize> = None;
        let mut nv: Vec<(usize, Access, bool)> = Vec::new();
        let mut ovr: Vec<(usize, Access, bool)> = Vec::new();

        for i in (0..chain.len()).rev() {
            let link = &chain[i];
            if let Some((acc, is_virt_kw)) = decl_at(link) {
                if slot_root.is_some() {
                    ovr.push((i, acc, true));
                } else if is_virt_kw {
                    slot_root = Some(i);
                    ovr.push((i, acc, true));
                } else {
                    nv.push((i, acc, true));
                }
            } else if self
                .lookup_own_method_in(link.scope.as_deref(), &link.name, name, false, eval_scope)
                .is_some()
            {
                if slot_root.is_some() {
                    ovr.push((i, Access::Public, false));
                } else {
                    nv.push((i, Access::Public, false));
                }
            }
        }

        if nv.is_empty() && ovr.is_empty() {
            return None;
        }

        let build_resolved = |idx: usize, declared: bool, is_virtual: bool| -> ResolvedMethod {
            let link = &chain[idx];
            let own_body = self.lookup_own_method_in(
                link.scope.as_deref(),
                &link.name,
                name,
                declared,
                eval_scope,
            );
            let decl_owner = (link.scope.clone(), Arc::clone(&link.name));
            let body = own_body.map(|f| (decl_owner.clone(), f));
            ResolvedMethod {
                decl_owner,
                is_virtual,
                body,
            }
        };

        let resolve_for = |in_class: bool| -> Option<ResolvedMethod> {
            let is_accessible = |idx: usize, acc: Access| {
                if in_class {
                    idx == 0 || acc != Access::Private
                } else {
                    acc == Access::Public
                }
            };
            // `nv` is ordered root -> start, so `.rev()` walks start -> root.
            if let Some(&(idx, _, declared)) = nv
                .iter()
                .rev()
                .find(|&&(idx, acc, _)| is_accessible(idx, acc))
            {
                return Some(build_resolved(idx, declared, false));
            }
            if let Some(&(idx, acc, declared)) = ovr.last()
                && is_accessible(idx, acc)
            {
                return Some(build_resolved(idx, declared, true));
            }
            None
        };

        let (denied_idx, denied_access) = match (nv.last(), ovr.last()) {
            (Some(&(ni, na, _)), Some(&(oi, oa, _))) => {
                if ni <= oi {
                    (ni, na)
                } else {
                    (oi, oa)
                }
            }
            (Some(&(ni, na, _)), None) => (ni, na),
            (None, Some(&(oi, oa, _))) => (oi, oa),
            (None, None) => unreachable!(),
        };

        Some(ClassMethodEntry {
            external: resolve_for(false),
            internal: resolve_for(true),
            denied_access,
            denied_declaring: Arc::clone(&chain[denied_idx].name),
        })
    }

    /// Cached method metadata lookup for `(eval_scope, start, name)`.
    /// Zero heap allocations and zero chain walks on cache hit.
    fn cached_class_method_entry(
        &mut self,
        start: &str,
        eval_scope: Option<&str>,
        name: &str,
    ) -> Option<ClassMethodEntry> {
        match eval_scope {
            None => {
                if let Some(hit) = self
                    .global_class_methods
                    .get(start)
                    .and_then(|m| m.get(name))
                {
                    return hit.clone();
                }
            }
            Some(scope) => {
                if let Some(hit) = self
                    .scoped_class_methods
                    .get(scope)
                    .and_then(|c| c.get(start))
                    .and_then(|m| m.get(name))
                {
                    return hit.clone();
                }
            }
        }
        let entry = self.compute_class_method_entry(start, eval_scope, name);
        match eval_scope {
            None => {
                self.global_class_methods
                    .entry(start.to_string())
                    .or_default()
                    .insert(name.to_string(), entry.clone());
            }
            Some(scope) => {
                self.scoped_class_methods
                    .entry(Arc::from(scope))
                    .or_default()
                    .entry(start.to_string())
                    .or_default()
                    .insert(name.to_string(), entry.clone());
            }
        }
        entry
    }

    /// Look up struct `name` in `scope` first, then global, returning its defining scope.
    fn lookup_struct_with_scope(
        &self,
        name: &str,
        scope: Option<&str>,
    ) -> Option<(Option<Arc<str>>, StoredStruct)> {
        if let Some(scope) = scope
            && let Some(def) = self.scoped_structs.get(scope).and_then(|m| m.get(name))
        {
            return Some((Some(Arc::from(scope)), def.clone()));
        }
        self.structs.get(name).map(|def| (None, def.clone()))
    }

    /// Resolve an unscoped [`DeclaredNominal`] in lexical scope `lexical_scope` (`current_scope`).
    fn resolve_declared_nominal(
        &self,
        decl: &DeclaredNominal,
        lexical_scope: Option<&str>,
    ) -> StaticNominal {
        let scope = match decl.kind {
            NominalKind::Class => self
                .lookup_class_with_scope(&decl.name, lexical_scope)
                .and_then(|(s, _)| s),
            NominalKind::Struct => self
                .lookup_struct_with_scope(&decl.name, lexical_scope)
                .and_then(|(s, _)| s),
        };
        StaticNominal {
            kind: decl.kind,
            scope,
            name: Arc::clone(&decl.name),
            ptr_depth: decl.ptr_depth,
        }
    }

    /// The declared nominal type of a field on class or struct `(kind, scope, type_name)`,
    /// resolving the field's target nominal type in `lexical_scope` (`current_scope`).
    fn member_nominal_in(
        &self,
        kind: NominalKind,
        type_scope: Option<&str>,
        type_name: &str,
        field: &str,
        lexical_scope: Option<&str>,
    ) -> Option<StaticNominal> {
        let decl = match kind {
            NominalKind::Class => {
                self.class_chain_in(type_name, type_scope)
                    .iter()
                    .find_map(|link| {
                        link.def.members.iter().find_map(|m| {
                            m.declarators
                                .iter()
                                .any(|d| d.params.is_none() && d.name.name == field)
                                .then(|| declared_nominal(&m.ty))
                                .flatten()
                        })
                    })?
            }
            NominalKind::Struct => {
                let stored = self.lookup_struct_in(type_name, type_scope)?;
                stored.def.fields.iter().find_map(|f| {
                    f.names
                        .iter()
                        .any(|n| n.name == field)
                        .then(|| declared_nominal(&f.ty))
                        .flatten()
                })?
            }
        };
        Some(self.resolve_declared_nominal(&decl, lexical_scope))
    }

    /// The declared nominal return type of method `method` on class `(class_scope, class_name)`,
    /// respecting member accessibility for `in_class` callers and resolving the return type in
    /// `lexical_scope`.
    fn method_return_nominal_in(
        &self,
        class_scope: Option<&str>,
        class_name: &str,
        method: &str,
        in_class: bool,
        lexical_scope: Option<&str>,
    ) -> Option<StaticNominal> {
        let chain = self.class_chain_in(class_name, class_scope);
        let decl = chain.iter().enumerate().find_map(|(idx, link)| {
            link.def.members.iter().find_map(|m| {
                let accessible = if in_class {
                    idx == 0 || member_access(m) != Access::Private
                } else {
                    member_access(m) == Access::Public
                };
                (accessible
                    && m.declarators
                        .iter()
                        .any(|d| d.params.is_some() && d.name.name == method))
                .then(|| declared_nominal(&m.ty))
                .flatten()
            })
        })?;
        Some(self.resolve_declared_nominal(&decl, lexical_scope))
    }

    /// True when `e` is an unparenthesized symbol-rooted chain
    /// `ident (.field | ->field | [sub] | [|range|])*` (no parens on any prefix, no `*deref`,
    /// no `Assign`/`Ternary`/`Call`).
    fn expr_is_simple_symbol_chain(e: &Expr) -> bool {
        if e.parenthesized {
            return false;
        }
        match &e.kind {
            ExprKind::Ident(_) => true,
            ExprKind::Member { base, .. }
            | ExprKind::Index { base, .. }
            | ExprKind::Submatrix { base, .. } => Self::expr_is_simple_symbol_chain(base),
            _ => false,
        }
    }

    /// True when assignment target `lv` (ignoring outer parens around the entire target) is an
    /// unparenthesized symbol-rooted lvalue chain `ident (.field | ->field | [sub] | [|range|])*`.
    /// Black-box StataNow/SE 19.5: `(target = value)` carries `target`'s static nominal type iff
    /// this returns `true`; otherwise (`*p`, `(*ppw)->p`, `(w).p`, `(w.pv)[i]`, `(w = w2).p`,
    /// `(cond ? p1 : p2)->p`, etc.) it carries `value`'s static nominal type.
    fn lvalue_is_simple_symbol_chain(lv: &Lvalue, is_outer: bool) -> bool {
        if !is_outer && lv.parenthesized {
            return false;
        }
        match &lv.kind {
            LvalueKind::Var(_) => true,
            LvalueKind::Field { base, .. }
            | LvalueKind::Index { base, .. }
            | LvalueKind::Submatrix { base, .. } => {
                Self::lvalue_is_simple_symbol_chain(base, false)
            }
            LvalueKind::Arrow { pointer, .. } => Self::expr_is_simple_symbol_chain(pointer),
            LvalueKind::Deref(_) | LvalueKind::Expr(_) => false,
        }
    }

    /// The static nominal type of an identifier (`Var` or `Ident`), including `this` and bare
    /// class members, resolved lexically in `lexical`.
    fn static_nominal_of_ident(&self, name: &str, lexical: Option<&str>) -> Option<StaticNominal> {
        let frame = self.frames.last()?;
        if let Some(decl) = frame.nominal_type(name) {
            return Some(self.resolve_declared_nominal(decl, lexical));
        }
        if frame.lookup_local(name).is_some()
            || frame
                .active_bytecode
                .as_ref()
                .is_some_and(|bf| bf.is_non_member_local(name))
        {
            return None;
        }
        let ctx = frame.this.as_ref()?;
        if name == "this" {
            return Some(StaticNominal {
                kind: NominalKind::Class,
                scope: ctx.scope.clone(),
                name: Arc::clone(&ctx.class),
                ptr_depth: 0,
            });
        }
        self.member_nominal_in(
            NominalKind::Class,
            ctx.scope.as_deref(),
            &ctx.class,
            name,
            lexical,
        )
    }

    /// The static nominal type of an lvalue target, resolved lexically in [`Self::current_scope`].
    fn static_nominal_of_lvalue(&self, lv: &Lvalue) -> Option<StaticNominal> {
        let lexical = self.current_scope();
        match &lv.kind {
            LvalueKind::Var(name) => self.static_nominal_of_ident(name, lexical),
            LvalueKind::Field { base, field } => {
                let base_nom = self.static_nominal_of_lvalue(base)?;
                if base_nom.ptr_depth != 0 {
                    return None;
                }
                self.member_nominal_in(
                    base_nom.kind,
                    base_nom.scope.as_deref(),
                    &base_nom.name,
                    &field.name,
                    lexical,
                )
            }
            LvalueKind::Arrow { pointer, field } => {
                let base_nom = self.static_nominal_of(pointer)?;
                if base_nom.ptr_depth != 1 {
                    return None;
                }
                self.member_nominal_in(
                    base_nom.kind,
                    base_nom.scope.as_deref(),
                    &base_nom.name,
                    &field.name,
                    lexical,
                )
            }
            LvalueKind::Index { base, .. } | LvalueKind::Submatrix { base, .. } => {
                self.static_nominal_of_lvalue(base)
            }
            LvalueKind::Deref(expr) => {
                let mut nom = self.static_nominal_of(expr)?;
                nom.ptr_depth = nom.ptr_depth.checked_sub(1)?;
                Some(nom)
            }
            LvalueKind::Expr(e) => self.static_nominal_of(e),
        }
    }

    /// The static nominal type of an expression, resolved lexically in [`Self::current_scope`].
    /// Resolve a compiled [`crate::bytecode::BcNominalStep`] chain to a static nominal class for
    /// `CallMethodBegin` (exact mirror of [`Self::static_nominal_of`]).
    fn resolve_bc_static_chain(
        &self,
        root: &str,
        steps: &[crate::bytecode::BcNominalStep],
        final_arrow: bool,
    ) -> Option<ScopedClassName> {
        let lexical = self.current_scope();
        let mut nom = self.static_nominal_of_ident(root, lexical)?;
        for step in steps {
            match step {
                crate::bytecode::BcNominalStep::Member { field, arrow } => {
                    if nom.ptr_depth != u8::from(*arrow) {
                        return None;
                    }
                    nom = self.member_nominal_in(
                        nom.kind,
                        nom.scope.as_deref(),
                        &nom.name,
                        field.as_ref(),
                        lexical,
                    )?;
                }
                crate::bytecode::BcNominalStep::Deref => {
                    nom.ptr_depth = nom.ptr_depth.checked_sub(1)?;
                }
                crate::bytecode::BcNominalStep::AddrOf => {
                    nom.ptr_depth = nom.ptr_depth.checked_add(1)?;
                }
            }
        }
        (nom.kind == NominalKind::Class && nom.ptr_depth == u8::from(final_arrow))
            .then_some((nom.scope, nom.name))
    }

    fn static_nominal_of(&self, e: &Expr) -> Option<StaticNominal> {
        let lexical = self.current_scope();
        match &e.kind {
            ExprKind::Ident(name) => self.static_nominal_of_ident(name, lexical),
            ExprKind::Member { base, field, arrow } => {
                let base_nom = self.static_nominal_of(base)?;
                if base_nom.ptr_depth != u8::from(*arrow) {
                    return None;
                }
                self.member_nominal_in(
                    base_nom.kind,
                    base_nom.scope.as_deref(),
                    &base_nom.name,
                    &field.name,
                    lexical,
                )
            }
            ExprKind::Index { base, .. } | ExprKind::Submatrix { base, .. } => {
                self.static_nominal_of(base)
            }
            ExprKind::Unary {
                op: UnaryOp::AddrOf,
                operand,
            } => {
                let mut nom = self.static_nominal_of(operand)?;
                nom.ptr_depth = nom.ptr_depth.checked_add(1)?;
                Some(nom)
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let mut nom = self.static_nominal_of(operand)?;
                nom.ptr_depth = nom.ptr_depth.checked_sub(1)?;
                Some(nom)
            }
            ExprKind::Unary {
                op: UnaryOp::Transpose,
                operand,
            } => self.static_nominal_of(operand),
            ExprKind::Binary {
                op: BinaryOp::RowJoin | BinaryOp::ColJoin,
                lhs,
                rhs,
            } => {
                let l = self.static_nominal_of(lhs)?;
                let r = self.static_nominal_of(rhs)?;
                (l.kind == r.kind
                    && l.ptr_depth == r.ptr_depth
                    && l.name == r.name
                    && l.scope == r.scope)
                    .then_some(l)
            }
            ExprKind::Ternary {
                then_expr,
                else_expr,
                ..
            } => {
                // Black-box StataNow/SE 19.5: `(cond ? a : b)` keeps `a`'s static nominal type
                // iff both arms carry a static nominal type of the same kind and pointer depth;
                // if either arm is untyped or `NULL`, the ternary degrades to untyped (`None`).
                let t = self.static_nominal_of(then_expr)?;
                let el = self.static_nominal_of(else_expr)?;
                (t.kind == el.kind && t.ptr_depth == el.ptr_depth).then_some(t)
            }
            ExprKind::Assign { target, value, .. } => {
                // Black-box StataNow/SE 19.5: `(target = value)` carries `target`'s static
                // nominal type iff `target` (ignoring outer parens) is an unparenthesized
                // symbol-rooted lvalue chain; otherwise it carries `value`'s static nominal type.
                if Self::lvalue_is_simple_symbol_chain(target, true) {
                    self.static_nominal_of_lvalue(target)
                } else {
                    self.static_nominal_of(value)
                }
            }
            ExprKind::Call { callee, .. } => {
                let in_class = self.this_ctx().is_some();
                match &callee.kind {
                    ExprKind::Member { base, field, arrow } => {
                        if !arrow
                            && matches!(&base.kind, ExprKind::Ident(b) if b == "super")
                            && let Some(ctx) = self.this_ctx()
                        {
                            let (_, def) =
                                self.lookup_class_with_scope(&ctx.class, ctx.scope.as_deref())?;
                            let pname = def.extends.as_ref()?.name.as_str();
                            let pscope = self
                                .lookup_class_with_scope(pname, ctx.scope.as_deref())
                                .and_then(|(s, _)| s);
                            return self.method_return_nominal_in(
                                pscope.as_deref(),
                                pname,
                                &field.name,
                                true,
                                lexical,
                            );
                        }
                        let base_nom = self.static_nominal_of(base)?;
                        if base_nom.kind != NominalKind::Class
                            || base_nom.ptr_depth != u8::from(*arrow)
                        {
                            return None;
                        }
                        self.method_return_nominal_in(
                            base_nom.scope.as_deref(),
                            &base_nom.name,
                            &field.name,
                            in_class,
                            lexical,
                        )
                    }
                    ExprKind::Ident(name) if !name.starts_with("::") => {
                        let frame = self.frames.last()?;
                        let ctx = frame.this.as_ref()?;
                        self.method_return_nominal_in(
                            ctx.scope.as_deref(),
                            &ctx.class,
                            name,
                            true,
                            lexical,
                        )
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Where the method call at `pc` goes, if the last one there had all in common with it.
    pub(super) fn method_site(&self, fn_id: u32, pc: usize, obj: &Loc) -> Option<MethodTarget> {
        let node = self.loc_node(obj).ok()?;
        let at = self.known_method_site(fn_id, pc, node.instance()?.layout())?;
        Some(self.method_sites[fn_id as usize][at].target.clone())
    }

    /// The place of that call, on an object of this layout, among the `method_sites` of the running
    /// function.
    fn known_method_site(
        &self,
        fn_id: u32,
        pc: usize,
        layout: &Arc<StructLayout>,
    ) -> Option<usize> {
        let sites = self.method_sites.get(fn_id as usize)?;
        let at = sites.binary_search_by_key(&(pc as u32), |s| s.pc).ok()?;
        let site = &sites[at];
        let caller = self.this_ctx().map(|c| (&c.scope, &c.class));
        let same = Arc::ptr_eq(layout, &site.layout)
            && caller == site.caller.as_ref().map(|(scope, class)| (scope, class))
            && self.active_ado_scope() == site.active_scope.as_deref();
        same.then_some(at)
    }

    pub(super) fn keep_method_site(
        &mut self,
        fn_id: u32,
        pc: usize,
        obj: &Loc,
        target: &MethodTarget,
    ) {
        let Ok(node) = self.loc_node(obj) else {
            return;
        };
        let Some(instance) = node.instance() else {
            return;
        };
        let site = MethodSite {
            pc: pc as u32,
            layout: Arc::clone(instance.layout()),
            active_scope: self.active_ado_scope_arc(),
            caller: self.this_ctx().map(|c| (c.scope.clone(), c.class.clone())),
            target: target.clone(),
        };
        let fn_i = fn_id as usize;
        if self.method_sites.len() <= fn_i {
            self.method_sites.resize_with(fn_i + 1, Vec::new);
        }
        let sites = &mut self.method_sites[fn_i];
        match sites.binary_search_by_key(&site.pc, |s| s.pc) {
            Ok(at) => sites[at] = site,
            Err(at) => sites.insert(at, site),
        }
    }

    /// Resolve receiver validation, access checks, virtual dispatch, and method body for
    /// `obj.name(...)` (shared by AST `call_method` and Bytecode `CallMethodBegin`).
    pub(super) fn resolve_method_call(
        &mut self,
        obj: &Loc,
        static_class: Option<ScopedClassName>,
        name: &str,
        via_super: bool,
        via_arrow: bool,
    ) -> MataResult<(ScopedClassName, Arc<UserFunction>)> {
        let (runtime_scope, runtime, inst_chain) = {
            let node = self.loc_node(obj)?;
            match node.instance() {
                Some(s) if s.is_class() => (
                    s.class_scope_arc().cloned(),
                    Arc::clone(s.type_name_arc()),
                    Arc::clone(s.class_chain_arc()),
                ),
                Some(s) => {
                    return Err(MataError::runtime(
                        3000,
                        format!("struct {} has no member function {name}()", s.type_name()),
                    ));
                }
                None => match node {
                    Node::Value(MataValue::Struct(m))
                        if m.as_slice().iter().any(MataStruct::is_class) =>
                    {
                        return Err(scalar_required(&format!("{name}()")));
                    }
                    Node::Value(MataValue::Struct(m)) if m.is_empty() => {
                        return Err(MataError::runtime(
                            3000,
                            format!("empty struct/class matrix has no member function {name}()"),
                        ));
                    }
                    Node::Value(MataValue::Struct(m)) => {
                        return Err(MataError::runtime(
                            3000,
                            format!(
                                "struct {} has no member function {name}()",
                                m.as_slice()[0].type_name()
                            ),
                        ));
                    }
                    _ => {
                        return Err(MataError::type_mismatch(format!(
                            "{name}(): class scalar required"
                        )));
                    }
                },
            }
        };
        let active_scope = self.active_ado_scope_arc();
        let has_static_class = static_class.is_some();
        let (start_scope, start) = match static_class {
            Some(sc) => sc,
            None => {
                let s = self
                    .lookup_class_with_scope(&runtime, active_scope.as_deref())
                    .and_then(|(s, _)| s);
                (s, Arc::clone(&runtime))
            }
        };
        let start_eval_scope = start_scope.as_deref();
        let Some(entry) = self.cached_class_method_entry(&start, start_eval_scope, name) else {
            return Err(MataError::runtime(
                3000,
                format!("class {start} has no member function {name}()"),
            ));
        };
        let resolved_opt = if let Some(ctx) = self.this_ctx() {
            // Black-box StataNow/SE 19.5 rule: for `p->m()` through a statically typed pointer
            // `pointer(class S scalar)` written in a member function of any class other than `S`,
            // if outside (public-only) lookup from `S` lands on the virtual slot, dispatch
            // through that virtual slot; otherwise use the standard in-class (`c_eff = S`) binding.
            if via_arrow
                && has_static_class
                && !via_super
                && (ctx.scope != start_scope || ctx.class != start)
                && entry.external.as_ref().is_some_and(|e| e.is_virtual)
            {
                entry.external
            } else {
                entry.internal
            }
        } else {
            entry.external
        };
        let Some(resolved) = resolved_opt else {
            return Err(MataError::runtime(
                3000,
                format!(
                    "{}::{name} is {}",
                    entry.denied_declaring,
                    entry.denied_access.keyword()
                ),
            ));
        };
        let (decl_scope, declaring) = resolved.decl_owner;
        if resolved.is_virtual && !via_super {
            // Fast path (zero heap allocations): same class, same scope, active scope matches
            // runtime scope (so no caller `.ado` can shadow an ancestor in `inst_chain[1..]`),
            // and identical cached chain.
            if runtime == start
                && runtime_scope == start_scope
                && active_scope == runtime_scope
                && Arc::ptr_eq(
                    &inst_chain,
                    &self.class_chain_cached(&start, start_eval_scope),
                )
            {
                return resolved
                    .body
                    .ok_or_else(|| MataError::UnresolvedFunction(format!("{runtime}::{name}")));
            }
            // Black-box StataNow/SE 19.5 virtual dispatch rule:
            // 1. Choose the most-derived overriding class name on the instance's creation-time
            //    `class_chain` (matching `declaring` by class name across shadowing boundaries).
            // 2. Every proper ancestor `inst_chain[1..]` of the runtime class must resolve in the
            //    running `active_scope` to a compatible class declaration; otherwise Stata fails
            //    with `r(3499)`.
            // 3. Look up the body `override_class::name` by name in the running `active_scope`
            //    (its private bodies, then global); if not visible there, fail with `r(3499)`.
            if let Some(decl_pos) = inst_chain.iter().position(|l| l.name == declaring) {
                let target = inst_chain[..=decl_pos].iter().find_map(|link| {
                    let declared = Self::class_declares_method(&link.def, name);
                    let has_own_body = match link.scope.as_deref() {
                        Some(s) => self
                            .scoped_methods
                            .get(s)
                            .and_then(|c| c.get(link.name.as_ref()))
                            .and_then(|m| m.get(name))
                            .is_some(),
                        None => {
                            active_scope.as_deref().is_some_and(|a| {
                                self.scoped_methods
                                    .get(a)
                                    .and_then(|c| c.get(link.name.as_ref()))
                                    .and_then(|m| m.get(name))
                                    .is_some()
                            }) || self
                                .methods
                                .get(link.name.as_ref())
                                .and_then(|m| m.get(name))
                                .is_some()
                                || (!self.classes.contains_key(link.name.as_ref())
                                    && crate::assoc_class::lookup_builtin_method(&link.name, name)
                                        .is_some())
                        }
                    };
                    (declared || has_own_body).then(|| Arc::clone(&link.name))
                });
                if let Some(target_class) = target {
                    for anc_idx in 1..inst_chain.len() {
                        let anc = &inst_chain[anc_idx];
                        let Some((active_anc_scope, active_def)) =
                            self.lookup_class_with_scope(&anc.name, active_scope.as_deref())
                        else {
                            return Err(MataError::UnresolvedFunction(format!(
                                "{}::{name}",
                                anc.name
                            )));
                        };
                        if !Arc::ptr_eq(&anc.def, &active_def) {
                            let active_anc_chain =
                                self.class_chain_in(&anc.name, active_anc_scope.as_deref());
                            if !Self::class_chains_compatible(
                                &inst_chain[anc_idx..],
                                &active_anc_chain,
                            ) {
                                return Err(MataError::UnresolvedFunction(format!(
                                    "{}::{name}",
                                    anc.name
                                )));
                            }
                        }
                        // Once `active_scope` itself defines `anc`, its effective descriptor
                        // already encodes its ancestors in `active_scope`; stop walking.
                        if active_anc_scope == active_scope {
                            break;
                        }
                    }
                    return self
                        .lookup_method_body_in_active(&target_class, name, active_scope.as_deref())
                        .ok_or_else(|| {
                            MataError::UnresolvedFunction(format!("{target_class}::{name}"))
                        });
                }
            }
        }
        if decl_scope.is_none() && active_scope.is_some() {
            return self
                .lookup_method_body_in_active(&declaring, name, active_scope.as_deref())
                .ok_or_else(|| MataError::UnresolvedFunction(format!("{declaring}::{name}")));
        }
        resolved
            .body
            .ok_or_else(|| MataError::UnresolvedFunction(format!("{declaring}::{name}")))
    }

    /// Call method `name` on the object at `obj`. `static_class` is the object's declared
    /// `(scope, class)` (`None`: resolve its runtime class name in active scope); `via_super`
    /// calls exactly that class's version; `via_arrow` marks `p->name(...)` calls.
    #[allow(clippy::too_many_arguments)]
    fn call_method(
        &mut self,
        host: &mut dyn MataHost,
        obj: Loc,
        static_class: Option<ScopedClassName>,
        name: &str,
        args: &[Expr],
        via_super: bool,
        via_arrow: bool,
    ) -> MataResult<MataValue> {
        let ((class_scope, class), f) =
            self.resolve_method_call(&obj, static_class, name, via_super, via_arrow)?;
        self.push_pending_arg_frame();
        if let Err(e) = self.set_pending_receiver_loc(obj) {
            self.discard_pending_arg_frame();
            return Err(e);
        }
        let eval_res = self.eval_args_inner(host, args);
        let (mut arg_buf, receiver, mut pending_owned) = self.pop_pending_arg_frame();
        if let Err(e) = eval_res {
            self.free_pending_slots(pending_owned);
            arg_buf.clear();
            self.arg_buf_pool.push(arg_buf);
            return Err(e);
        }
        let this_loc = match self.finish_pending_receiver_loc(receiver, &mut pending_owned) {
            Ok(loc) => loc,
            Err(e) => {
                self.free_pending_slots(pending_owned);
                arg_buf.clear();
                self.arg_buf_pool.push(arg_buf);
                return Err(e);
            }
        };
        let res = self.call_user(
            host,
            &f,
            arg_buf,
            Some(ThisCtx {
                loc: this_loc,
                class,
                scope: class_scope,
            }),
        );
        self.free_pending_slots(pending_owned);
        res
    }

    fn min_instance_bytes_from_chain(chain: &[ClassChainLink]) -> usize {
        let base = std::mem::size_of::<MataStruct>()
            .saturating_add(2 * std::mem::size_of::<usize>())
            .saturating_add(std::mem::size_of::<Arc<StructLayout>>())
            .saturating_add(std::mem::size_of::<Vec<MataValue>>());
        let mut own_fields: usize = 0;
        for link in chain {
            for m in link.def.members.iter().filter(|m| !is_static_member(m)) {
                let n_decls = m.declarators.iter().filter(|d| d.params.is_none()).count();
                own_fields = own_fields.saturating_add(n_decls);
            }
        }
        base.saturating_add(own_fields.saturating_mul(std::mem::size_of::<MataValue>()))
    }

    #[cfg(test)]
    fn min_instance_bytes(&self, name: &str, is_class: bool) -> MataResult<usize> {
        if is_class {
            return Ok(Self::min_instance_bytes_from_chain(&self.class_chain(name)));
        }
        let base = std::mem::size_of::<MataStruct>()
            .saturating_add(2 * std::mem::size_of::<usize>())
            .saturating_add(std::mem::size_of::<Arc<StructLayout>>())
            .saturating_add(std::mem::size_of::<Vec<MataValue>>());
        let mut own_fields: usize = 0;
        if let Some(stored) = self.lookup_struct_in(name, self.current_scope()) {
            for f in &stored.def.fields {
                own_fields = own_fields.saturating_add(f.names.len());
            }
        }
        Ok(base.saturating_add(own_fields.saturating_mul(std::mem::size_of::<MataValue>())))
    }

    fn cached_class_ctor_plan(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        eval_scope: Option<&str>,
    ) -> MataResult<Arc<ClassCtorPlan>> {
        match eval_scope {
            None => {
                if let Some(hit) = self.global_class_ctors.get(name) {
                    return Ok(Arc::clone(hit));
                }
            }
            Some(scope) => {
                if let Some(hit) = self.scoped_class_ctors.get(scope).and_then(|m| m.get(name)) {
                    return Ok(Arc::clone(hit));
                }
            }
        }
        self.ensure_default_type_loaded(host, true, name)?;
        let chain = self.class_chain_cached(name, eval_scope);
        if chain.is_empty() {
            return Err(not_found(&format!("class {name}")));
        }
        let class_scope = chain.first().and_then(|l| l.scope.clone());
        let mut keys = Vec::new();
        let mut member_tys = Vec::new();
        let mut all_embedded_loaded = true;
        for link in chain.iter().rev() {
            for m in &link.def.members {
                if is_static_member(m) {
                    continue;
                }
                for d in m.declarators.iter().filter(|d| d.params.is_none()) {
                    keys.push((link.name.to_string(), d.name.name.clone()));
                    if default_for_org(m.ty.orgtype) == (1, 1) {
                        match &m.ty.eltype {
                            Some(ElType::Class(inner))
                                if self
                                    .lookup_class_with_scope(&inner.name, eval_scope)
                                    .is_none() =>
                            {
                                all_embedded_loaded = false;
                            }
                            Some(ElType::Struct(inner))
                                if self
                                    .lookup_struct_in(&inner.name, self.current_scope())
                                    .is_none() =>
                            {
                                all_embedded_loaded = false;
                            }
                            _ => {}
                        }
                    }
                    member_tys.push(m.ty.clone());
                }
            }
        }
        let layout = StructLayout::new_scoped_class(
            name,
            qualify_shadowed_names(&keys),
            class_scope,
            Arc::clone(&chain),
        )?;
        let news: Vec<(ScopedClassName, Arc<UserFunction>)> = chain
            .iter()
            .rev()
            .filter_map(|link| {
                self.lookup_own_method_in(
                    link.scope.as_deref(),
                    &link.name,
                    "new",
                    Self::class_declares_method(&link.def, "new"),
                    eval_scope,
                )
                .map(|f| ((link.scope.clone(), Arc::clone(&link.name)), f))
            })
            .collect();
        let destroys: Vec<(ScopedClassName, Arc<UserFunction>)> = chain
            .iter()
            .filter_map(|link| {
                self.lookup_own_method_in(
                    link.scope.as_deref(),
                    &link.name,
                    "destroy",
                    Self::class_declares_method(&link.def, "destroy"),
                    eval_scope,
                )
                .map(|f| ((link.scope.clone(), Arc::clone(&link.name)), f))
            })
            .collect();
        let has_constructor = self.class_has_constructor_in(name, eval_scope)?;
        let min_bytes = Self::min_instance_bytes_from_chain(&chain);
        let plan = Arc::new(ClassCtorPlan {
            chain,
            layout,
            member_tys: Arc::from(member_tys),
            news: Arc::from(news),
            destroys: Arc::from(destroys),
            has_constructor,
            min_bytes,
        });
        if all_embedded_loaded {
            match eval_scope {
                None => {
                    self.global_class_ctors
                        .insert(name.to_string(), Arc::clone(&plan));
                }
                Some(scope) => {
                    self.scoped_class_ctors
                        .entry(Arc::from(scope))
                        .or_default()
                        .insert(name.to_string(), Arc::clone(&plan));
                }
            }
        }
        Ok(plan)
    }

    /// A new instance of class `name` in the active `.ado` (or global) scope: default members
    /// (class members constructed dynamically in the active scope), then `new()` of every class
    /// in the chain, the root ancestor's first.
    fn construct(&mut self, host: &mut dyn MataHost, name: &str) -> MataResult<MataStruct> {
        let eval_scope = self.active_ado_scope_arc();
        let plan = self.cached_class_ctor_plan(host, name, eval_scope.as_deref())?;
        self.construct_from_plan(host, name, &plan)
    }

    fn construct_from_plan(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        plan: &ClassCtorPlan,
    ) -> MataResult<MataStruct> {
        if self.constructing >= MAX_CONSTRUCT_DEPTH {
            return Err(MataError::runtime(
                3003,
                format!("class {name}: instances nested too deeply"),
            ));
        }
        self.constructing += 1;
        let result = self.construct_from_plan_inner(host, name, plan);
        self.constructing -= 1;
        result
    }

    fn construct_from_plan_inner(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        plan: &ClassCtorPlan,
    ) -> MataResult<MataStruct> {
        let mut values = crate::value::alloc_elements(1, plan.layout.field_names().len())?;
        for ty in plan.member_tys.iter() {
            values.push(self.member_default(host, ty)?);
        }
        let instance = MataStruct::from_layout(Arc::clone(&plan.layout), values)?;
        if plan.news.is_empty() {
            return Ok(instance);
        }
        let id = self.slots.alloc(MataValue::structure(instance))?;
        let mut result = Ok(());
        for ((scope, class), f) in plan.news.iter() {
            let ctx = ThisCtx {
                loc: Loc::slot(id),
                class: Arc::clone(class),
                scope: scope.clone(),
            };
            if let Err(e) = self.call_user(host, f, Vec::new(), Some(ctx)) {
                result = Err(e);
                break;
            }
        }
        let v = if self.pinned.contains(&id) {
            self.slots.get(id)?.clone()
        } else {
            self.free_raw_slot(id)?
        };
        result?;
        match v {
            MataValue::Struct(m) if m.is_scalar() => Ok(m.as_slice()[0].clone()),
            other => Err(MataError::type_mismatch(format!(
                "class {name}: new() replaced this with {}",
                other.type_name()
            ))),
        }
    }

    /// The initial value of a member or variable declared `ty`: class scalars are constructed
    /// dynamically in the active `.ado` (or global) scope, autoloading library types on demand.
    fn member_default(&mut self, host: &mut dyn MataHost, ty: &TypeSpec) -> MataResult<MataValue> {
        if default_for_org(ty.orgtype) == (1, 1) {
            match &ty.eltype {
                Some(ElType::Class(name)) => {
                    return Ok(MataValue::structure(self.construct(host, &name.name)?));
                }
                Some(ElType::Struct(name)) => {
                    self.ensure_default_type_loaded(host, false, &name.name)?;
                }
                _ => {}
            }
        }
        self.default_value(Some(ty))
    }

    /// Like [`Self::default_value`], but autoloads any missing library `class` or `struct` types
    /// needed to materialize a scalar default value (e.g., omitted optional function parameters).
    fn default_value_with_host(
        &mut self,
        host: &mut dyn MataHost,
        ty: Option<&TypeSpec>,
    ) -> MataResult<MataValue> {
        if let Some(ty) = ty
            && default_for_org(ty.orgtype) == (1, 1)
        {
            match &ty.eltype {
                Some(ElType::Class(name)) => {
                    self.ensure_default_type_loaded(host, true, &name.name)?;
                }
                Some(ElType::Struct(name)) => {
                    self.ensure_default_type_loaded(host, false, &name.name)?;
                }
                _ => {}
            }
        }
        self.default_value(ty)
    }

    /// `name(...)` for a struct or class `name`: `name()` is one instance, `name(n)` a
    /// `1 x n` row of them, `name(r, c)` an `r x c` matrix. `None` when `name` is neither.
    fn construct_call(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        args: &[Expr],
    ) -> Option<MataResult<MataValue>> {
        let is_class = self.lookup_class(name).is_some();
        if !is_class && self.lookup_struct_in(name, self.current_scope()).is_none() {
            return None;
        }
        Some(self.construct_matrix(host, name, args, is_class))
    }

    /// Whether constructing `class` (or any scalar class member inside it) in `eval_scope` runs
    /// any `new()` method. Classes without constructors share a single prototype via CoW in
    /// `C(r, c)`.
    ///
    /// Iterative O(V + E) graph traversal with fallible allocations so deep acyclic chains and
    /// cyclic class graphs (`class C { class C scalar l, r }`) never overflow the Rust/WASM stack.
    fn class_has_constructor_in(&self, name: &str, eval_scope: Option<&str>) -> MataResult<bool> {
        let mut visited: HashSet<String> = HashSet::new();
        let mut stack: Vec<String> = Vec::new();
        stack
            .try_reserve(1)
            .map_err(|_| MataError::runtime(3900, "out of memory"))?;
        stack.push(name.to_string());
        while let Some(cur) = stack.pop() {
            if visited.contains(&cur) {
                continue;
            }
            visited
                .try_reserve(1)
                .map_err(|_| MataError::runtime(3900, "out of memory"))?;
            visited.insert(cur.clone());
            let chain = self.class_chain_in(&cur, eval_scope);
            for link in chain.iter() {
                if self
                    .lookup_own_method_in(
                        link.scope.as_deref(),
                        &link.name,
                        "new",
                        Self::class_declares_method(&link.def, "new"),
                        eval_scope,
                    )
                    .is_some()
                {
                    return Ok(true);
                }
                for m in &link.def.members {
                    if is_static_member(m) {
                        continue;
                    }
                    if let Some(ElType::Class(inner)) = &m.ty.eltype
                        && default_for_org(m.ty.orgtype) == (1, 1)
                        && m.declarators.iter().any(|d| d.params.is_none())
                        && !visited.contains(&inner.name)
                    {
                        stack
                            .try_reserve(1)
                            .map_err(|_| MataError::runtime(3900, "out of memory"))?;
                        stack.push(inner.name.clone());
                    }
                }
            }
        }
        Ok(false)
    }

    pub(super) fn construct_matrix_dims(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        r: usize,
        c: usize,
        is_class: bool,
    ) -> MataResult<MataValue> {
        let total = r
            .checked_mul(c)
            .ok_or_else(|| MataError::runtime(3900, format!("{name}(): out of memory")))?;
        if total == 0 {
            return Ok(MataValue::Struct(Matrix::empty(r, c)?));
        }
        if !is_class {
            self.ensure_default_type_loaded(host, false, name)?;
            let proto = self.new_struct(name)?;
            if total == 1 {
                return Ok(MataValue::structure(proto));
            }
            let items = crate::value::alloc_filled(r, c, proto)?;
            return Ok(MataValue::Struct(Matrix::from_vec(r, c, items)?));
        }
        let eval_scope = self.active_ado_scope_arc();
        let plan = self.cached_class_ctor_plan(host, name, eval_scope.as_deref())?;
        if total == 1 {
            let inst = self.construct_from_plan(host, name, &plan)?;
            return Ok(MataValue::structure(inst));
        }
        if !plan.has_constructor {
            // Constructor-free classes have identical default instances; share one prototype
            // through copy-on-write (`Arc<MataStructInner>`) so `Box(1, N)` performs a single
            // fallible handle-vector allocation with zero per-instance heap churn.
            let proto = self.construct_from_plan(host, name, &plan)?;
            let items = crate::value::alloc_filled(r, c, proto)?;
            return Ok(MataValue::Struct(Matrix::from_vec(r, c, items)?));
        }
        // Constructor-bearing classes require independent per-element construction; preflight
        // only the guaranteed structural lower bound (`total * per_inst_min`) before running any
        // `new()` method, then let incremental fallible per-instance allocations report genuine
        // exhaustion (`r(3900)`) without extrapolating instance #1's variable payload across the
        // remaining `total - 1` instances.
        let per_inst_min = plan.min_bytes;
        let est_min = total
            .checked_mul(per_inst_min)
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or_else(|| MataError::runtime(3900, format!("{name}(): out of memory")))?;
        crate::value::try_probe_bytes(est_min)?;
        let mut items = crate::value::alloc_elements(r, c)?;
        for _ in 0..total {
            crate::value::try_probe_bytes(per_inst_min)?;
            items.push(self.construct_from_plan(host, name, &plan)?);
        }
        Ok(MataValue::Struct(Matrix::from_vec(r, c, items)?))
    }

    fn construct_matrix(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        args: &[Expr],
        is_class: bool,
    ) -> MataResult<MataValue> {
        let mut dims = Vec::new();
        for a in args {
            let v = self.eval(host, a)?;
            let n = match &v {
                MataValue::RealMatrix(m) if m.is_scalar() => m.as_slice()[0].value(),
                MataValue::RealMatrix(_) => return Err(scalar_required(&format!("{name}()"))),
                other => return Err(real_required(&format!("{name}(): {}", other.type_name()))),
            };
            let n = n.ok_or_else(|| {
                MataError::runtime(3300, format!("{name}(): argument out of range"))
            })?;
            dims.push(crate::value::f64_to_count_usize(n, &format!("{name}()"))?);
        }
        let (r, c) = match dims.as_slice() {
            [] => (1, 1),
            [n] => (1, *n),
            [r, c] => (*r, *c),
            _ => {
                return Err(MataError::runtime(
                    RC_ARGS,
                    format!("{name}() expects 0 to 2 arguments"),
                ));
            }
        };
        self.construct_matrix_dims(host, name, r, c, is_class)
    }

    /// Run `destroy()` (most derived class first) on a class instance about to be freed.
    fn destroy_instance(&mut self, host: &mut dyn MataHost, id: VarSlotId) {
        if !self.has_any_methods() {
            return;
        }
        let (class, class_scope, inst_chain) = match self.slots.get(id) {
            Ok(MataValue::Struct(m)) if m.is_scalar() && m.as_slice()[0].is_class() => {
                let s = &m.as_slice()[0];
                (
                    Arc::clone(s.type_name_arc()),
                    s.class_scope_arc().cloned(),
                    Arc::clone(s.class_chain_arc()),
                )
            }
            _ => return,
        };
        let eval_scope = class_scope.or_else(|| self.active_ado_scope_arc());
        let cached_destroys = match eval_scope.as_deref() {
            None => self.global_class_ctors.get(class.as_ref()),
            Some(scope) => self
                .scoped_class_ctors
                .get(scope)
                .and_then(|m| m.get(class.as_ref())),
        }
        .filter(|p| inst_chain.is_empty() || Arc::ptr_eq(&inst_chain, &p.chain))
        .map(|p| Arc::clone(&p.destroys));
        if let Some(destroys) = cached_destroys {
            if destroys.is_empty() {
                return;
            }
            for ((scope, cls), f) in destroys.iter() {
                let ctx = ThisCtx {
                    loc: Loc::slot(id),
                    class: Arc::clone(cls),
                    scope: scope.clone(),
                };
                let _ = self.call_user(host, f, Vec::new(), Some(ctx));
            }
            return;
        }
        let chain = if inst_chain.is_empty() {
            self.class_chain_cached(&class, eval_scope.as_deref())
        } else {
            inst_chain
        };
        let destroys: Vec<(ScopedClassName, Arc<UserFunction>)> = chain
            .iter()
            .filter_map(|link| {
                self.lookup_own_method_in(
                    link.scope.as_deref(),
                    &link.name,
                    "destroy",
                    Self::class_declares_method(&link.def, "destroy"),
                    eval_scope.as_deref(),
                )
                .map(|f| ((link.scope.clone(), Arc::clone(&link.name)), f))
            })
            .collect();
        for ((scope, cls), f) in destroys {
            let ctx = ThisCtx {
                loc: Loc::slot(id),
                class: cls,
                scope,
            };
            let _ = self.call_user(host, &f, Vec::new(), Some(ctx));
        }
    }

    // ----- Arguments (used by the standard library) -----------------------------------------

    /// The element of a struct matrix that is argument `a` (`f(s[2])`), or that the parameter `a`
    /// stands for.
    #[inline]
    pub(crate) fn element(&self, a: &Arg<'_>) -> Option<&MataStruct> {
        let node = match a {
            Arg::Member { slot, path } if matches!(path.last(), Some(PathStep::Elem(_))) => {
                self.loc_node_parts(*slot, path)
            }
            Arg::Slot(id) if self.active_member_args > 0 => self.loc_node_parts(*id, &[]),
            _ => return None,
        };
        match node {
            Ok(Node::Elem(s)) => Some(s),
            _ => None,
        }
    }

    /// The copy of the element `s` that `entry` gets as its argument `i`, which it only reads.
    pub(crate) fn element_copy(
        entry: &crate::stdlib::BuiltinEntry,
        i: usize,
        s: &MataStruct,
    ) -> MataResult<MataValue> {
        // Other built-ins could keep the handle (`deriv_init_argument()`) or return it (`select()`).
        // In Stata it is the element's own one.
        let is_safe = match entry.name {
            "rows" | "cols" | "length" | "eltype" | "orgtype" | "asarray" => true,
            name => i == 0 && name.starts_with("deriv"),
        };
        if !is_safe {
            crate::stdlib::refuse_handle_copy(s)?;
        }
        Ok(MataValue::structure(s.clone()))
    }

    /// Fails in a worker of a parallel loop if a call would change an element of a struct matrix, or
    /// what is in it. The loop takes `s[2]` in `f(s[2])` for a copy, so the worker would lose the
    /// change. After the error the loop goes on without workers.
    pub(crate) fn check_worker_args(
        &self,
        args: &[Arg<'_>],
        is_changed: impl Fn(usize) -> bool,
    ) -> MataResult<()> {
        let is_element = |path: &[PathStep]| matches!(path.last(), Some(PathStep::Elem(_)));
        let frames = || self.suspended_frames.iter().flatten().chain(&self.frames);
        for (_, a) in args.iter().enumerate().filter(|(i, _)| is_changed(*i)) {
            let Some(loc) = self.arg_loc(a)? else {
                continue;
            };
            let holds = |m: &Loc| *m == loc || loc.is_inside(m);
            let mut params = frames().flat_map(|f| &f.member_args);
            if is_element(&loc.path)
                || params.any(|m| !m.detached && is_element(&m.loc.path) && holds(&m.loc))
            {
                return Err(MataError::Internal("changed element in a worker".into()));
            }
        }
        Ok(())
    }

    /// Runs built-in `entry`, whose arguments are in the frame `idx` of the pending ones, with a
    /// variable for every element of a struct matrix that it can change, and with copies of the others.
    ///
    /// Black-box Stata 19.5: a built-in changes a handle in its place (`deriv_init_params(s[2], p)`).
    /// Any other new value (`swap(x, y)`, `st_view(x, .)`) leaves `s[2]` as it is, and a parameter `x`
    /// that stood for `s[2]` becomes a variable of its own.
    pub(crate) fn with_elements(
        &mut self,
        idx: usize,
        entry: crate::stdlib::BuiltinEntry,
        run: impl FnOnce(&mut Self) -> MataResult<MataValue>,
    ) -> MataResult<MataValue> {
        let args = self.pending_args[idx].args.clone();
        let changes = entry.meta.arg_mode.mode_for_arity(args.len());
        let changes = changes.mutated_mask();
        let mut vars: Vec<(Arg<'static>, VarSlotId, MataStruct)> = Vec::new();
        // `swap(T, s[2])`: in Stata the variable `T` shares the element from then on, and `*p` is the
        // other one after `swap(*p, s[1])`. Only `swap(s[1], s[2])` changes nothing
        let is_plain = |a: &Arg<'_>| match a {
            Arg::Member { slot, path } if self.element(a).is_some() => {
                let (slot, path) = (*slot, path.clone());
                let ptr = self.live_path_ptr_by_loc.get(&Loc { slot, path });
                ptr.is_none_or(|ptr| ptr.strong_count() == 0)
            }
            _ => false,
        };
        let is_shared = entry.name == "swap" && !args.iter().all(is_plain);
        for (i, place) in args.into_iter().enumerate() {
            let Some(s) = self.element(&place) else {
                continue;
            };
            if is_shared {
                crate::stdlib::refuse_handle_copy(s)?;
            }
            // `f(x, x)` stays one variable
            let same = vars
                .iter()
                .find(|(p, ..)| matches!((p, &place), (Arg::Slot(a), Arg::Slot(b)) if a == b));
            let var = if i >= 32 || (changes >> i) & 1 == 0 {
                Arg::Temp(Self::element_copy(&entry, i, s)?)
            } else if let Some(&(_, id, _)) = same {
                Arg::Slot(id)
            } else {
                let s = s.clone();
                let id = self.slots.alloc(MataValue::structure(s.clone()))?;
                self.pending_args[idx].owned.push(id);
                vars.push((place.clone(), id, s));
                Arg::Slot(id)
            };
            self.pending_args[idx].args[i] = var;
            if matches!(place, Arg::Member { .. }) {
                self.pending_member_args -= 1;
            }
        }
        // As arguments of a pending call the places move along if a callback replaces the matrix
        self.push_pending_arg_frame();
        for (place, ..) in &vars {
            self.push_pending_arg(place.clone());
        }
        let out = run(self);
        let (places, _, owned) = self.pop_pending_arg_frame();
        let mut places = places.into_iter().zip(vars);
        let kept = places.try_for_each(|(place, (_, id, old))| {
            self.keep_element(place, id, &old, entry.name != "swap")
        });
        self.free_pending_slots(owned);
        out.and_then(|v| kept.map(|()| v))
    }

    /// Writes the value of the variable `id` back to the element `place`, which was `old`, if a
    /// built-in changed it.
    fn keep_element(
        &mut self,
        place: Arg<'static>,
        id: VarSlotId,
        old: &MataStruct,
        in_place: bool,
    ) -> MataResult<()> {
        let new = self.slots.get(id)?.clone();
        let of_struct = match &new {
            MataValue::Struct(m) if m.is_scalar() => Some(&m.as_slice()[0]),
            _ => None,
        };
        if of_struct.is_some_and(|new| old.ptr_eq(new)) {
            return Ok(());
        }
        // A callback changed the handle too
        if !self.element(&place).is_some_and(|now| now.ptr_eq(old)) {
            crate::stdlib::refuse_handle_copy(old)?;
        }
        let in_place = in_place && of_struct.is_some();
        match place {
            Arg::Slot(x) if in_place => self.loc_write(&self.resolve_live_loc(&Loc::slot(x)), new),
            Arg::Slot(x) => {
                self.write_local_slot(x, new)?;
                // `swap(x, E)`: what stands for `E[2]` now stands for `x[2]`
                self.move_references(&Loc::slot(id), &Loc::slot(x));
                Ok(())
            }
            Arg::Member { slot, path } if in_place => self.loc_write(&Loc { slot, path }, new),
            _ => Ok(()),
        }
    }

    pub(crate) fn arg_raw<'a>(&'a self, a: &'a Arg<'a>) -> MataResult<&'a MataValue> {
        match a {
            Arg::Slot(id) => match self.loc_node_parts(*id, &[])? {
                Node::Value(v) => Ok(v),
                Node::Elem(_) => Err(MataError::type_mismatch("struct element argument")),
            },
            Arg::Member { slot, path } => match self.loc_node_parts(*slot, path)? {
                Node::Value(v) => Ok(v),
                Node::Elem(_) => Err(MataError::type_mismatch("struct element argument")),
            },
            Arg::Temp(v) => Ok(v),
            Arg::ReadOnlyRef { value, .. } => Ok(*value),
        }
    }

    pub(crate) fn arg_val<'a>(
        &'a self,
        host: &mut dyn MataHost,
        a: &'a Arg<'a>,
    ) -> MataResult<Cow<'a, MataValue>> {
        match a {
            Arg::Slot(id) => match self.loc_node_parts(*id, &[])? {
                Node::Value(v) => Self::materialize(host, v),
                Node::Elem(s) => Ok(Cow::Owned(MataValue::structure(s.clone()))),
            },
            Arg::Member { slot, path } => match self.loc_node_parts(*slot, path)? {
                Node::Value(v) => Self::materialize(host, v),
                Node::Elem(s) => Ok(Cow::Owned(MataValue::structure(s.clone()))),
            },
            Arg::Temp(v) => Self::materialize(host, v),
            Arg::ReadOnlyRef { value, .. } => Self::materialize(host, value),
        }
    }

    pub(crate) fn set_arg(&mut self, a: &Arg<'_>, v: MataValue) -> MataResult<()> {
        match a {
            Arg::Slot(id) => self.write_local_slot(*id, v),
            Arg::Member { slot, path } => self.loc_write(
                &Loc {
                    slot: *slot,
                    path: path.clone(),
                },
                v,
            ),
            Arg::Temp(_) => Ok(()),
            Arg::ReadOnlyRef { .. } => Err(MataError::Internal(
                "attempted c.set() on ReadOnlyRef argument".into(),
            )),
        }
    }

    pub(crate) fn arg_mut(&mut self, a: &Arg<'_>) -> MataResult<&mut MataValue> {
        match a {
            Arg::Slot(id) => match self.loc_node_mut_parts(*id, &[])? {
                NodeMut::Value(v) => Ok(v),
                NodeMut::Elem(_) => Err(MataError::type_mismatch("struct element argument")),
            },
            Arg::Member { slot, path } => match self.loc_node_mut_parts(*slot, path)? {
                NodeMut::Value(v) => Ok(v),
                NodeMut::Elem(_) => Err(MataError::type_mismatch("struct element argument")),
            },
            Arg::Temp(_) => Err(MataError::runtime(
                3011,
                "invalid lval: argument must be a variable",
            )),
            Arg::ReadOnlyRef { .. } => Err(MataError::Internal(
                "attempted c.arg_mut() on ReadOnlyRef argument".into(),
            )),
        }
    }

    /// Number of arguments passed to the running function (`args()`).
    pub(crate) fn current_nargs(&self) -> usize {
        self.frames.last().map_or(0, |f| f.nargs)
    }

    #[cfg(test)]
    pub(crate) fn alloc_test_slot(&mut self, v: MataValue) -> VarSlotId {
        self.slots.alloc(v).expect("test slot alloc")
    }

    #[cfg(test)]
    pub(crate) fn free_test_slot(&mut self, id: VarSlotId) -> MataResult<()> {
        self.free_raw_slot(id).map(|_| ())
    }

    /// Slot of global variable `name` (`findexternal()`).
    pub(crate) fn global_slot(&self, name: &str) -> Option<VarSlotId> {
        self.globals.get(name).copied()
    }

    /// Keep slot `id` alive after its frame exits (a pointer now refers to it).
    pub(crate) fn pin(&mut self, id: VarSlotId) {
        self.pinned.insert(id);
    }

    /// Create global variable `name` (`crexternal()`).
    pub(crate) fn create_global(&mut self, name: &str, v: MataValue) -> MataResult<VarSlotId> {
        let id = self.slots.alloc(v)?;
        self.globals.insert(name.to_string(), id);
        Ok(id)
    }

    /// Remove global variable `name` (`rmexternal()`); pointers to it become stale.
    pub(crate) fn remove_global(&mut self, name: &str) {
        if let Some(id) = self.globals.remove(name) {
            self.pinned.remove(&id);
            let _ = self.free_raw_slot(id);
        }
    }

    /// Allocate a pinned anonymous slot (target of `&expr`).
    pub(crate) fn alloc_pinned(&mut self, v: MataValue) -> MataResult<VarSlotId> {
        let id = self.slots.alloc(v)?;
        self.pinned.insert(id);
        Ok(id)
    }

    // ----- Functions --------------------------------------------------------------------

    fn current_scope(&self) -> Option<&str> {
        match self.frames.last() {
            Some(frame) => frame.function.scope.as_deref(),
            None => self.scope.as_deref(),
        }
    }

    /// Nearest enclosing `.ado` scope on the active call stack (or `self.scope` at top level).
    ///
    /// Black-box StataNow/SE 19.5: free functions and structs resolve lexically via
    /// [`Self::current_scope`], whereas class names and `.ado`-private method bodies attached to
    /// global classes resolve dynamically against the running `.ado` scope.
    #[inline]
    fn active_ado_scope(&self) -> Option<&str> {
        for frame in self.frames.iter().rev() {
            if let Some(scope) = frame.function.scope.as_deref() {
                return Some(scope);
            }
        }
        self.scope.as_deref()
    }

    /// Shared `Arc<str>` mirror of [`Self::active_ado_scope`] (zero heap allocations).
    #[inline]
    fn active_ado_scope_arc(&self) -> Option<Arc<str>> {
        for frame in self.frames.iter().rev() {
            if let Some(scope) = &frame.function.scope_arc {
                return Some(Arc::clone(scope));
            }
        }
        self.scope_arc.clone()
    }

    /// Interned ID and string of the disk `.ado` / `.mata` source whose code is running.
    #[inline]
    fn active_source_sha_id(&self) -> Option<u32> {
        match self.frames.last() {
            Some(frame) => frame.function.source_sha_id,
            None => self.source_sha_id,
        }
    }

    /// SHA-256 of the disk `.ado` / `.mata` source whose code is running: the defining file
    /// of the executing user function, or (at the interactive level) the file being run.
    /// `None` for interactive and do-file code.
    fn active_source_sha256(&self) -> Option<&str> {
        match self.frames.last() {
            Some(frame) => frame.function.source_sha256.as_deref(),
            None => self.source_sha256.as_deref(),
        }
    }

    /// Record a call of built-in `(builtin_id, name)` made by disk `.ado` / `.mata` code as a
    /// [`MataHost::record_mata_fn_trace`] entry tagged with that file's SHA-256 (once per
    /// `(name, file)` pair) using an O(1) allocation-free bitset check.
    #[inline]
    pub(crate) fn trace_builtin_call(
        &mut self,
        host: &mut dyn MataHost,
        builtin_id: u16,
        name: &str,
    ) {
        let Some(sha_id) = self.active_source_sha_id() else {
            return;
        };
        let sha_idx = sha_id as usize;
        let word = (builtin_id as usize) >> 6;
        let mask = 1u64 << (builtin_id & 63);
        if let Some(words) = self.traced_builtin_bits.get(sha_idx)
            && let Some(&w) = words.get(word)
            && (w & mask) != 0
        {
            return;
        }
        self.record_builtin_trace_miss(host, sha_idx, word, mask, name);
    }

    #[cold]
    #[inline(never)]
    fn record_builtin_trace_miss(
        &mut self,
        host: &mut dyn MataHost,
        sha_idx: usize,
        word: usize,
        mask: u64,
        name: &str,
    ) {
        if self.traced_builtin_bits.len() <= sha_idx {
            self.traced_builtin_bits.resize_with(sha_idx + 1, Vec::new);
        }
        let words = &mut self.traced_builtin_bits[sha_idx];
        if words.len() <= word {
            words.resize(word + 1, 0);
        }
        words[word] |= mask;
        if let Some(sha) = self.active_source_sha256().map(str::to_string) {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ev) = &mut self.worker_trace_events {
                ev.push(WorkerTraceEvent::Builtin {
                    sha_idx,
                    word,
                    mask,
                    name: name.to_string(),
                    sha,
                });
                return;
            }
            host.record_mata_fn_trace(name, &sha);
        }
    }

    #[inline]
    pub(super) fn has_any_methods(&self) -> bool {
        !self.methods.is_empty() || !self.scoped_methods.is_empty()
    }

    #[inline]
    fn has_any_types(&self) -> bool {
        !self.classes.is_empty()
            || !self.scoped_classes.is_empty()
            || !self.structs.is_empty()
            || !self.scoped_structs.is_empty()
    }

    fn lookup_function_in(&self, name: &str, scope: Option<&str>) -> Option<Arc<UserFunction>> {
        if let Some(scope) = scope
            && let Some(f) = self.scoped_functions.get(scope).and_then(|m| m.get(name))
        {
            return Some(f.clone());
        }
        self.functions.get(name).cloned()
    }

    fn lookup_struct_in(&self, name: &str, scope: Option<&str>) -> Option<StoredStruct> {
        if let Some(scope) = scope
            && let Some(def) = self.scoped_structs.get(scope).and_then(|m| m.get(name))
        {
            return Some(def.clone());
        }
        self.structs.get(name).cloned()
    }

    fn lookup_function(&self, name: &str) -> Option<Arc<UserFunction>> {
        self.lookup_function_in(name, self.current_scope())
    }

    /// Read-only scoped user-function lookup used by `parallel` static purity checks (no autoload).
    pub(crate) fn lookup_function_in_scope(
        &self,
        name: &str,
        scope: Option<&str>,
    ) -> Option<Arc<UserFunction>> {
        self.lookup_function_in(name, scope)
    }

    /// Whether `name` resolves to a struct or class constructor in `scope`.
    pub(crate) fn is_struct_or_class_in_scope(&self, name: &str, scope: Option<&str>) -> bool {
        (self.has_any_types() || crate::assoc_class::is_builtin_class(name))
            && (self.lookup_class_in(name, scope).is_some()
                || self.lookup_struct_in(name, scope).is_some())
    }

    /// True iff `name` resolves to an unshadowed built-in function in `scope`.
    pub(crate) fn is_unshadowed_builtin_in_scope(&self, name: &str, scope: Option<&str>) -> bool {
        self.lookup_function_in(name, scope).is_none()
            && !self.is_struct_or_class_in_scope(name, scope)
            && crate::stdlib::is_builtin(name)
    }

    /// Read-only slot inspection for `parallel` runtime precondition validation.
    pub(crate) fn slot_is_attached_member(&self, id: VarSlotId) -> bool {
        self.attached_member_loc(id).is_some()
    }

    /// Whether `id` has any live descendant path-pointer roots.
    pub(crate) fn slot_has_live_path_ptrs(&self, id: VarSlotId) -> bool {
        self.live_path_ptr_roots.contains(&id)
    }

    /// True iff `id` is a private slot owned strictly by the active frame with no escaping
    /// pointer (`pinned`), attached member, live path pointer, or `Struct`/class value — e.g. a
    /// non-escaping local promoted to a slot solely by `CallPushLocal` during a serial pilot or
    /// earlier call.
    pub(crate) fn slot_is_unaliased_frame_private(&self, id: VarSlotId) -> bool {
        self.frames.last().is_some_and(|f| f.owned.contains(&id))
            && !self.pinned.contains(&id)
            && !self.slot_is_attached_member(id)
            && !self.slot_has_live_path_ptrs(id)
            && !matches!(self.slot_raw_value(id), Some(MataValue::Struct(_)))
    }

    /// Borrow the raw value stored in `id` for read-only parallel pre-flight validation.
    pub(crate) fn slot_raw_value(&self, id: VarSlotId) -> Option<&MataValue> {
        self.slots.get(id).ok()
    }

    /// Mutably borrow a non-attached, path-pointer-free local slot for thread-0 parallel commit.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn slot_raw_value_mut(&mut self, id: VarSlotId) -> MataResult<&mut MataValue> {
        self.slots.get_mut(id)
    }

    /// Fast in-place scalar update on a local slot (used by thread-0 parallel commit).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn write_scalar_slot_fast(&mut self, id: VarSlotId, r: MataReal) -> MataResult<()> {
        if self.attached_member_loc(id).is_some()
            || !self.slots.try_set_real_scalar_in_place(id, r)?
        {
            self.write_local_slot(id, MataValue::RealMatrix(Matrix::scalar(r)))?;
        }
        Ok(())
    }

    /// Whether `name` resolves to a user or built-in function from the running code.
    pub(crate) fn function_exists(&self, name: &str) -> bool {
        self.lookup_function(name).is_some() || crate::stdlib::is_builtin(name)
    }

    /// Resolve `&name()`, autoloading from persisted Mata libraries when not yet in memory.
    pub(crate) fn resolve_function_addr(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
    ) -> MataResult<MataValue> {
        if !self.function_exists(name) && self.autoload(host, name)?.is_none() {
            return Err(MataError::UnresolvedFunction(name.to_string()));
        }
        Ok(MataValue::Pointer(Matrix::scalar(MataPointer::function(
            name,
        ))))
    }

    /// Resolve `findexternal("name()")`, autoloading user/library functions when absent.
    /// Matches Stata 19.5: built-in functions return `None` (`NULL`); invalid names return `r(3300)`.
    pub(crate) fn find_function_external(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
    ) -> MataResult<Option<MataValue>> {
        let valid = !name.is_empty()
            && name.chars().count() <= 32
            && name
                .chars()
                .next()
                .is_some_and(|ch| ch == '_' || (ch.is_alphabetic() && !ch.is_numeric()))
            && name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || !ch.is_ascii());
        if !valid {
            return Err(MataError::runtime(
                3300,
                format!("findexternal(): invalid function name `{name}()`"),
            ));
        }
        if self.lookup_function(name).is_some() || self.autoload(host, name)?.is_some() {
            Ok(Some(MataValue::Pointer(Matrix::scalar(
                MataPointer::function(name),
            ))))
        } else {
            Ok(None)
        }
    }

    fn eval_args(
        &mut self,
        host: &mut dyn MataHost,
        args: &[Expr],
    ) -> MataResult<(Vec<Arg<'static>>, Vec<VarSlotId>)> {
        self.push_pending_arg_frame();
        let res = self.eval_args_inner(host, args);
        let (mut out, _recv, owned) = self.pop_pending_arg_frame();
        match res {
            Ok(()) => Ok((out, owned)),
            Err(e) => {
                self.free_pending_slots(owned);
                out.clear();
                self.arg_buf_pool.push(out);
                Err(e)
            }
        }
    }

    /// Whether `e` is, or could be, a location that goes to a function by reference: a member (`s.n`,
    /// `ss[1].n`, `p->n`), a pointer dereference (`*p`, `**pp`) or an element of a struct matrix (`ss[1]`).
    fn is_place(&mut self, e: &Expr) -> bool {
        let place = |e: &Expr| {
            matches!(&e.kind, ExprKind::Member { .. })
                || matches!(&e.kind, ExprKind::Unary { op, .. } if *op == UnaryOp::Deref)
        };
        match &e.kind {
            ExprKind::Index { base, .. } => match &base.kind {
                ExprKind::Ident(name) => matches!(self.name_loc(name), Ok(Some(loc))
                    if matches!(self.loc_node(&loc), Ok(Node::Value(MataValue::Struct(_)) | Node::Elem(_)))),
                _ => place(base),
            },
            _ => place(e),
        }
    }

    fn eval_args_inner(&mut self, host: &mut dyn MataHost, args: &[Expr]) -> MataResult<()> {
        for mut e in args {
            // Black-box Stata 19.5: `f(c ? a : s[2])` passes `a` or `s[2]` by reference
            while let ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } = &e.kind
            {
                let is_true = self.cond(host, cond)?;
                e = if is_true { then_expr } else { else_expr };
            }
            // `f(V = expr)` (also `(V = expr)` and `V = W = expr`): perform the assignment,
            // then pass the outermost target variable by reference.
            if let ExprKind::Assign { target, .. } = &e.kind
                && let LvalueKind::Var(name) = &target.kind
            {
                self.eval(host, e)?;
                match self.name_loc(name)? {
                    Some(loc) if loc.path.is_empty() => self.push_pending_arg(Arg::Slot(loc.slot)),
                    Some(loc) => self.push_pending_loc_arg(loc)?,
                    None => return Err(not_found(name)),
                }
                continue;
            }
            if let ExprKind::Ident(name) = &e.kind {
                match self.name_loc(name)? {
                    Some(loc) if loc.path.is_empty() => self.push_pending_arg(Arg::Slot(loc.slot)),
                    Some(loc) => self.push_pending_loc_arg(loc)?,
                    None if !self.frames.is_empty() => {
                        let id = self.create_var(name, MataValue::default())?;
                        self.push_pending_arg(Arg::Slot(id));
                    }
                    None => return Err(not_found(name)),
                }
                continue;
            }
            if self.is_place(e) {
                match self.eval_expr_or_loc(host, e)? {
                    ExprOrLoc::Loc(loc) => self.push_pending_loc_arg(loc)?,
                    ExprOrLoc::Val(v) => self.push_pending_arg(Arg::Temp(v)),
                }
                continue;
            }
            let v = self.eval(host, e)?;
            self.push_pending_arg(Arg::Temp(v));
        }
        Ok(())
    }

    fn call_named(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        args: Vec<Arg<'static>>,
    ) -> MataResult<MataValue> {
        if let Some(f) = self.lookup_function(name) {
            return self.call_user(host, &f, args, None);
        }
        if let Some(entry) = crate::stdlib::lookup_builtin(name) {
            let idx = self.push_pending_arg_frame();
            for a in args {
                self.push_pending_arg(a);
            }
            let out = crate::stdlib::call_builtin_pending(self, host, entry, idx);
            self.discard_pending_arg_frame();
            return out;
        }
        if let Some(f) = self.autoload(host, name)? {
            return self.call_user(host, &f, args, None);
        }
        Err(MataError::UnresolvedFunction(name.to_string()))
    }

    /// Load the library member for `name` (if present in the host's persisted Mata libraries)
    /// and define all functions, structs, classes, and methods it contains.
    pub(super) fn autoload_symbol(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
    ) -> MataResult<bool> {
        let name = name.trim_start_matches("::");
        let Some(src) = host.mata_library_lookup(name)? else {
            return Ok(false);
        };
        let program = crate::parser::parse_program(src.as_bytes()).map_err(MataError::from)?;
        self.define(&program, &RunOptions::abort())?;
        Ok(true)
    }

    /// Define `name` from the host's persisted Mata libraries
    /// ([`MataHost::mata_library_lookup`]) when it has it.
    fn autoload(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
    ) -> MataResult<Option<Arc<UserFunction>>> {
        let name = name.trim_start_matches("::");
        if !self.autoload_symbol(host, name)? {
            return Ok(None);
        }
        Ok(self.lookup_function(name))
    }

    /// Ensure class `name` and every ancestor in its `extends` chain are defined, autoloading
    /// missing classes from Mata libraries on demand. Cycle-safe and bounded at 64 ancestors.
    fn ensure_class_chain_loaded(&mut self, host: &mut dyn MataHost, name: &str) -> MataResult<()> {
        let scope = self.active_ado_scope_arc();
        self.ensure_class_chain_loaded_in(host, name, scope.as_deref())
    }

    fn ensure_class_chain_loaded_in(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        scope: Option<&str>,
    ) -> MataResult<()> {
        let mut seen: Vec<(Option<Arc<str>>, String)> = Vec::new();
        let mut next: Option<String> = Some(name.to_string());
        while let Some(cur) = next {
            if seen.len() > 64 {
                break;
            }
            if self.lookup_class_with_scope(&cur, scope).is_none() {
                self.autoload_symbol(host, &cur)?;
            }
            let Some((found_scope, def)) = self.lookup_class_with_scope(&cur, scope) else {
                break;
            };
            if seen
                .iter()
                .any(|(s, n)| n == &def.name.name && *s == found_scope)
            {
                break;
            }
            seen.push((found_scope, def.name.name.clone()));
            next = def.extends.as_ref().map(|p| p.name.clone());
        }
        Ok(())
    }

    /// Ensure `root_name` (class or struct) and every transitively embedded scalar struct/class
    /// field or ancestor class needed for default construction is loaded from Mata libraries.
    fn ensure_default_type_loaded(
        &mut self,
        host: &mut dyn MataHost,
        root_is_class: bool,
        root_name: &str,
    ) -> MataResult<()> {
        let mut visited: HashSet<(bool, String)> = HashSet::new();
        let mut stack: Vec<(bool, String)> = vec![(root_is_class, root_name.to_string())];
        while let Some((is_class, cur)) = stack.pop() {
            if !visited.insert((is_class, cur.clone())) {
                continue;
            }
            if is_class {
                self.ensure_class_chain_loaded(host, &cur)?;
                let chain = self.class_chain(&cur);
                for link in chain.iter() {
                    for m in link.def.members.iter().filter(|m| !is_static_member(m)) {
                        if default_for_org(m.ty.orgtype) != (1, 1)
                            || !m.declarators.iter().any(|d| d.params.is_none())
                        {
                            continue;
                        }
                        match &m.ty.eltype {
                            Some(ElType::Class(inner)) => {
                                stack.push((true, inner.name.clone()));
                            }
                            Some(ElType::Struct(inner)) => {
                                stack.push((false, inner.name.clone()));
                            }
                            _ => {}
                        }
                    }
                }
            } else {
                if self.lookup_struct_in(&cur, self.current_scope()).is_none() {
                    self.autoload_symbol(host, &cur)?;
                }
                if let Some(stored) = self.lookup_struct_in(&cur, self.current_scope()) {
                    for field in &stored.def.fields {
                        if default_for_org(field.ty.orgtype) != (1, 1) {
                            continue;
                        }
                        match &field.ty.eltype {
                            Some(ElType::Class(inner)) => {
                                stack.push((true, inner.name.clone()));
                            }
                            Some(ElType::Struct(inner)) if inner.name != cur => {
                                stack.push((false, inner.name.clone()));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn call_user(
        &mut self,
        host: &mut dyn MataHost,
        f: &Arc<UserFunction>,
        mut args: Vec<Arg<'static>>,
        this: Option<ThisCtx>,
    ) -> MataResult<MataValue> {
        if host.is_interrupted() {
            args.clear();
            self.arg_buf_pool.push(args);
            return Err(MataError::Interrupted);
        }
        let def = &f.def;
        let nargs = args.len();
        if nargs < def.required_params() || nargs > def.params.len() {
            args.clear();
            self.arg_buf_pool.push(args);
            return Err(MataError::runtime(
                RC_ARGS,
                format!(
                    "{}() expects {} to {} arguments, {} given",
                    def.name.name,
                    def.required_params(),
                    def.params.len(),
                    nargs
                ),
            ));
        }
        if self.base_call_depth + self.frames.len() >= MAX_CALL_DEPTH {
            args.clear();
            self.arg_buf_pool.push(args);
            return Err(MataError::runtime(
                3003,
                "stack overflow: Mata functions nested too deeply",
            ));
        }
        if let Some(native) = f.native_method {
            let res = match this {
                Some(ctx) => (native)(self, host, &ctx.loc, &args),
                None => Err(MataError::Internal(format!(
                    "native method {}() called without receiver",
                    def.name.name
                ))),
            };
            args.clear();
            self.arg_buf_pool.push(args);
            return res;
        }
        if let Some(sha) = &f.source_sha256 {
            let fn_idx = f.id as usize;
            if self.traced_user_fn_counts.len() <= fn_idx {
                self.traced_user_fn_counts.resize(fn_idx + 1, 0);
            }
            let count = &mut self.traced_user_fn_counts[fn_idx];
            if *count < MAX_USER_FN_TRACE_HITS {
                *count += 1;
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(ev) = &mut self.worker_trace_events {
                    ev.push(WorkerTraceEvent::UserFn {
                        fn_id: f.id,
                        name: def.name.name.clone(),
                        sha: sha.clone(),
                    });
                } else {
                    host.record_mata_fn_trace(&def.name.name, sha);
                }
                #[cfg(target_arch = "wasm32")]
                host.record_mata_fn_trace(&def.name.name, sha);
            }
        }
        // Check declared parameter types, then bind (moving Arg::Temp without cloning).
        if f.has_param_type_checks {
            for (param, arg) in def.params.iter().zip(&args) {
                if let Some(ty) = &param.ty {
                    let copy = self.element(arg).map(|s| MataValue::structure(s.clone()));
                    let v = match copy.as_ref().map_or_else(|| self.arg_raw(arg), Ok) {
                        Ok(v) => v,
                        Err(e) => {
                            args.clear();
                            self.arg_buf_pool.push(args);
                            return Err(e);
                        }
                    };
                    if let Err(e) = check_declared(ty, v, &param.name.name) {
                        args.clear();
                        self.arg_buf_pool.push(args);
                        return Err(e);
                    }
                }
            }
        }
        let method_bytecode;
        let active_bytecode = if self.engine_mode != MataEngineMode::Bytecode {
            None
        } else if f.bytecode.is_some() {
            f.bytecode.as_ref()
        } else if f.def.class.is_some()
            && let Some(ref ctx) = this
        {
            method_bytecode = self.get_or_compile_method_bytecode(f, ctx);
            method_bytecode.as_ref()
        } else {
            None
        };
        if self.in_parallel_worker {
            let summary = active_bytecode.map(|bf| &bf.summary);
            let is_changed = |i| {
                summary.is_none_or(|s| {
                    !s.structurally_pure || i >= 32 || (s.direct_mutated_params >> i) & 1 == 1
                })
            };
            if let Err(e) = self.check_worker_args(&args, is_changed) {
                args.clear();
                self.arg_buf_pool.push(args);
                return Err(e);
            }
        }
        let is_bytecode = active_bytecode.is_some();
        let slot_layout = if is_bytecode {
            LocalSlotLayout::Bytecode
        } else {
            LocalSlotLayout::Map
        };
        let mut frame = match self.frame_pool.pop() {
            Some(mut frame) => {
                frame.function.clone_from(f);
                frame
            }
            None => Box::new(Frame::new(f.clone())),
        };
        frame.active_bytecode = active_bytecode.cloned();
        frame.slot_layout = slot_layout;
        frame.nargs = nargs;
        frame.this = this;
        if let Some(bf) = active_bytecode {
            frame.local_slots.resize(bf.num_locals as usize, None);
        }
        let mut bc_scratch = if is_bytecode {
            let mut s = self.bc_scratch_pool.pop().unwrap_or_default();
            s.regs.clear();
            s.owned_births.clear();
            Some(s)
        } else {
            None
        };
        let mut bind_err = None;
        // Protect a member/element method receiver (`o.b.step(...)` or `arr[2].step(...)`) as an
        // attached `MemberArg` so overwriting `o` or `arr` inside the method body detaches `this`
        // onto the original object instead of redirecting writes into the replacement container.
        if let Some(ctx) = &mut frame.this {
            let live_this = self.resolve_live_loc(&ctx.loc);
            if !live_this.path.is_empty() {
                match self.canonical_loc(live_this) {
                    Ok((canon, _is_elem)) => {
                        if let Err(e) = self.ensure_unique_struct_ancestors(&canon) {
                            bind_err = Some(e);
                        } else {
                            match self.slots.alloc(MataValue::Void) {
                                Ok(id) => {
                                    frame.owned.push(id);
                                    frame.member_args.push(MemberArg {
                                        slot: id,
                                        loc: canon,
                                        detached: false,
                                    });
                                    self.active_member_args += 1;
                                    ctx.loc = Loc::slot(id);
                                }
                                Err(e) => bind_err = Some(e),
                            }
                        }
                    }
                    Err(e) => bind_err = Some(e),
                }
            }
        }
        let mut arg_iter = args.drain(..);
        if let Some(bc_sc) = bc_scratch.as_mut() {
            for (i, param) in def.params.iter().enumerate() {
                if bind_err.is_some() {
                    break;
                }
                match arg_iter.next() {
                    Some(Arg::Slot(id)) => {
                        frame.local_slots[i] = Some(id);
                        bc_sc.regs.push(bc_exec::BcReg::Slot(id));
                    }
                    Some(Arg::Member { slot, path }) => {
                        let raw_loc = Loc { slot, path };
                        let (loc, is_elem) = match self.canonical_loc(raw_loc) {
                            Ok(res) => res,
                            Err(e) => {
                                bind_err = Some(e);
                                break;
                            }
                        };
                        // `f(s[2], s[2])`: each parameter can become a variable of its own
                        let id = if let Some(existing) = frame
                            .member_args
                            .iter()
                            .find(|m| !is_elem && !m.detached && m.loc == loc)
                        {
                            existing.slot
                        } else {
                            if let Err(e) = self.ensure_unique_struct_ancestors(&loc) {
                                bind_err = Some(e);
                                break;
                            }
                            match self.slots.alloc(MataValue::Void) {
                                Ok(id) => {
                                    frame.owned.push(id);
                                    frame.member_args.push(MemberArg {
                                        slot: id,
                                        loc,
                                        detached: false,
                                    });
                                    self.active_member_args += 1;
                                    id
                                }
                                Err(e) => {
                                    bind_err = Some(e);
                                    break;
                                }
                            }
                        };
                        frame.local_slots[i] = Some(id);
                        bc_sc.regs.push(bc_exec::BcReg::Slot(id));
                    }
                    Some(Arg::Temp(v)) => {
                        if bc_exec::bc_is_scalar_class(self, &v) {
                            match self.slots.alloc(v) {
                                Ok(id) => {
                                    frame.owned.push(id);
                                    frame.local_slots[i] = Some(id);
                                    bc_sc.owned_births.push((i as u32 + 1, id));
                                    bc_sc.regs.push(bc_exec::BcReg::Slot(id));
                                }
                                Err(e) => {
                                    bind_err = Some(e);
                                    break;
                                }
                            }
                        } else {
                            bc_sc.regs.push(bc_exec::BcReg::from_value(v));
                        }
                    }
                    Some(Arg::ReadOnlyRef { .. }) => {
                        bind_err = Some(MataError::Internal(
                            "unexpected ReadOnlyRef passed to user function".into(),
                        ));
                        break;
                    }
                    None => match self.default_value_with_host(host, param.ty.as_ref()) {
                        Ok(v) => {
                            if bc_exec::bc_is_scalar_class(self, &v) {
                                match self.slots.alloc(v) {
                                    Ok(id) => {
                                        frame.owned.push(id);
                                        frame.local_slots[i] = Some(id);
                                        bc_sc.owned_births.push((i as u32 + 1, id));
                                        bc_sc.regs.push(bc_exec::BcReg::Slot(id));
                                    }
                                    Err(e) => {
                                        bind_err = Some(e);
                                        break;
                                    }
                                }
                            } else {
                                bc_sc.regs.push(bc_exec::BcReg::from_value(v));
                            }
                        }
                        Err(e) => {
                            bind_err = Some(e);
                            break;
                        }
                    },
                }
            }
        } else {
            for param in &def.params {
                if bind_err.is_some() {
                    break;
                }
                if let Some(nom) = param.ty.as_ref().and_then(declared_nominal) {
                    frame.nominal_types.insert(param.name.name.clone(), nom);
                }
                let id = match arg_iter.next() {
                    Some(Arg::Slot(id)) => id,
                    Some(Arg::Member { slot, path }) => {
                        let raw_loc = Loc { slot, path };
                        let (loc, is_elem) = match self.canonical_loc(raw_loc) {
                            Ok(res) => res,
                            Err(e) => {
                                bind_err = Some(e);
                                break;
                            }
                        };
                        if let Some(existing) = frame
                            .member_args
                            .iter()
                            .find(|m| !is_elem && !m.detached && m.loc == loc)
                        {
                            existing.slot
                        } else {
                            if let Err(e) = self.ensure_unique_struct_ancestors(&loc) {
                                bind_err = Some(e);
                                break;
                            }
                            match self.slots.alloc(MataValue::Void) {
                                Ok(id) => {
                                    frame.owned.push(id);
                                    frame.member_args.push(MemberArg {
                                        slot: id,
                                        loc,
                                        detached: false,
                                    });
                                    self.active_member_args += 1;
                                    id
                                }
                                Err(e) => {
                                    bind_err = Some(e);
                                    break;
                                }
                            }
                        }
                    }
                    Some(Arg::Temp(v)) => match self.slots.alloc(v) {
                        Ok(id) => {
                            frame.owned.push(id);
                            id
                        }
                        Err(e) => {
                            bind_err = Some(e);
                            break;
                        }
                    },
                    Some(Arg::ReadOnlyRef { .. }) => {
                        bind_err = Some(MataError::Internal(
                            "unexpected ReadOnlyRef passed to user function".into(),
                        ));
                        break;
                    }
                    // Black-box Stata 19.5: an unpassed optional parameter starts as its declared
                    // type's initial value (`string scalar` is "", `real scalar` is ., `real
                    // rowvector` is 1 x 0, `pointer scalar` is NULL; untyped is 0 x 0 real).
                    None => match self
                        .default_value_with_host(host, param.ty.as_ref())
                        .and_then(|v| self.slots.alloc(v))
                    {
                        Ok(id) => {
                            frame.owned.push(id);
                            id
                        }
                        Err(e) => {
                            bind_err = Some(e);
                            break;
                        }
                    },
                };
                frame.locals.insert(param.name.name.clone(), id);
            }
        }
        drop(arg_iter);
        args.clear();
        self.arg_buf_pool.push(args);

        self.frames.push(frame);
        let result = match bind_err {
            Some(e) => {
                if let Some(mut bc_sc) = bc_scratch {
                    bc_sc.regs.clear();
                    bc_sc.owned_births.clear();
                    if self.bc_scratch_pool.len() < 16 {
                        self.bc_scratch_pool.push(bc_sc);
                    }
                }
                Err(e)
            }
            // Grow the native stack on demand so `MAX_CALL_DEPTH` nested calls fit on any
            // thread (debug builds and small worker stacks included); the depth limit, not
            // the native stack, bounds recursion.
            #[cfg(not(target_arch = "wasm32"))]
            None => stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || {
                if let Some(bc_sc) = bc_scratch
                    && let Some(bf) = active_bytecode
                {
                    if self.collect_counters {
                        self.exec_counters.bytecode_calls += 1;
                    }
                    self.exec_bc_function_body(host, f.id, bf, bc_sc)
                } else {
                    if self.collect_counters {
                        self.exec_counters.ast_calls += 1;
                    }
                    self.exec_function_body(host, f)
                }
            }),
            #[cfg(target_arch = "wasm32")]
            None => {
                if let Some(bc_sc) = bc_scratch
                    && let Some(bf) = active_bytecode
                {
                    if self.collect_counters {
                        self.exec_counters.bytecode_calls += 1;
                    }
                    self.exec_bc_function_body(host, f.id, bf, bc_sc)
                } else {
                    if self.collect_counters {
                        self.exec_counters.ast_calls += 1;
                    }
                    self.exec_function_body(host, f)
                }
            }
        };
        let mut frame = self.frames.pop().expect("frame pushed above");
        let kept = self.release_frame(host, &mut frame);
        frame.local_slots.clear();
        frame.locals.clear();
        frame.nominal_types.clear();
        frame.active_bytecode = None;
        frame.this = None;
        self.frame_pool.push(frame);
        let value = result?;
        kept?;
        calls::ResultRule::of(def.return_type.as_ref()).apply(value, &def.name.name)
    }

    /// Frees what `frame` owned, whose function has ended, after the destructors of its objects.
    fn release_frame(&mut self, host: &mut dyn MataHost, frame: &mut Frame) -> MataResult<()> {
        let has_member_args = !frame.member_args.is_empty();
        let attached = || frame.member_args.iter().filter(|m| !m.detached);
        self.active_member_args -= attached().count();
        let mut kept = Ok(());
        let check_pinned = !self.pinned.is_empty();
        let check_methods = self.has_any_methods();
        if !self.path_ptr_targets.is_empty() && (frame.owned.len() > 1 || has_member_args) {
            // Free non-pointed local slots (e.g. pointer vectors holding pointers into a sibling
            // local struct array) BEFORE freeing slots with tracked path pointers into them, so
            // dead local-only pointers drop without unnecessary snapshot detachment while
            // escaping/global pointers still detach cleanly.
            let mut deferred: Vec<VarSlotId> = Vec::new();
            for &id in &frame.owned {
                if check_pinned && self.pinned.contains(&id) {
                    continue;
                }
                if self.live_path_ptr_roots.contains(&id)
                    || self.live_detached_ptrs_by_slot.contains_key(&id)
                {
                    deferred.push(id);
                    continue;
                }
                if check_methods
                    && (!has_member_args || !frame.member_args.iter().any(|m| m.slot == id))
                {
                    self.destroy_instance(host, id);
                }
                let _ = self.free_raw_slot(id);
            }
            // `p = &x` that outlives the parameter `x` gets a copy of the element `x` stands for
            for m in attached() {
                let ptrs = self.live_detached_ptrs_by_slot.get(&m.slot);
                if ptrs.is_some_and(|p| p.values().any(|p| p.strong_count() > 0)) {
                    if let Ok(Node::Elem(s)) = self.loc_node(&m.loc) {
                        kept = kept.and(crate::stdlib::refuse_handle_copy(s));
                    }
                    let _ = self.slots.set(m.slot, self.detached_copy(&m.loc));
                }
            }
            for id in deferred {
                if check_methods
                    && (!has_member_args || !frame.member_args.iter().any(|m| m.slot == id))
                {
                    self.destroy_instance(host, id);
                }
                let _ = self.free_raw_slot(id);
            }
        } else {
            for &id in &frame.owned {
                if !check_pinned || !self.pinned.contains(&id) {
                    if check_methods
                        && (!has_member_args || !frame.member_args.iter().any(|m| m.slot == id))
                    {
                        self.destroy_instance(host, id);
                    }
                    let _ = self.free_raw_slot(id);
                }
            }
        }
        #[cfg(debug_assertions)]
        debug_assert_eq!(self.active_member_args, self.count_active_member_args());
        frame.owned.clear();
        frame.member_args.clear();
        kept
    }

    fn exec_function_body(
        &mut self,
        host: &mut dyn MataHost,
        f: &UserFunction,
    ) -> MataResult<MataValue> {
        self.exec_hoisted_decls(host, &f.hoisted_decls)?;
        match self.exec_block_stmts(host, &f.def.body.stmts)? {
            Flow::Return(v) => Ok(v),
            Flow::Normal => Ok(MataValue::Void),
            Flow::Break | Flow::Continue => {
                Err(MataError::Syntax("break or continue outside a loop".into()))
            }
            Flow::Goto(label) => Err(MataError::Syntax(format!("label {label} not found"))),
        }
    }

    // ----- Statements -------------------------------------------------------------------

    fn exec_block_stmts(&mut self, host: &mut dyn MataHost, stmts: &[Stmt]) -> MataResult<Flow> {
        let mut pc = 0usize;
        while pc < stmts.len() {
            match self.exec_stmt(host, &stmts[pc])? {
                Flow::Normal => pc += 1,
                Flow::Goto(label) => {
                    let target = stmts
                        .iter()
                        .position(|s| matches!(&s.kind, StmtKind::Label(l) if l.name == label));
                    match target {
                        Some(t) => {
                            if t <= pc && host.is_interrupted() {
                                return Err(MataError::Interrupted);
                            }
                            pc = t + 1;
                        }
                        None => return Ok(Flow::Goto(label)),
                    }
                }
                other => return Ok(other),
            }
        }
        Ok(Flow::Normal)
    }

    fn exec_stmt(&mut self, host: &mut dyn MataHost, stmt: &Stmt) -> MataResult<Flow> {
        match &stmt.kind {
            StmtKind::Expr(e) => {
                let need_check = self
                    .frames
                    .last()
                    .is_none_or(|f| f.function.has_static_type_err);
                if need_check {
                    check_static_types_deep(e)?;
                }
                if crate::display::is_displayed(e) {
                    let v = self.eval(host, e)?;
                    crate::display::display(host, &v)?;
                } else {
                    self.eval_discard(host, e)?;
                }
                Ok(Flow::Normal)
            }
            StmtKind::Decl(_) => {
                // Function-scoped declarations are hoisted and executed once at function entry
                // (`exec_hoisted_decls` in AST; prologue `BcOp::DeclLocals` in Bytecode).
                Ok(Flow::Normal)
            }
            StmtKind::Block(b) => self.exec_block(host, b),
            StmtKind::If { .. } => {
                // Walk `if / else if / else` chains iteratively.
                let mut current = stmt;
                loop {
                    let StmtKind::If {
                        cond,
                        then_branch,
                        else_branch,
                    } = &current.kind
                    else {
                        return self.exec_stmt(host, current);
                    };
                    if self.cond(host, cond)? {
                        return self.exec_stmt(host, then_branch);
                    }
                    match else_branch {
                        Some(next) => current = next,
                        None => return Ok(Flow::Normal),
                    }
                }
            }
            StmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(init) = init {
                    self.eval_discard(host, init)?;
                }
                loop {
                    if host.is_interrupted() {
                        return Err(MataError::Interrupted);
                    }
                    if let Some(end) = self.finish_outer_loop(host, stmt) {
                        return end.map(|()| Flow::Normal);
                    }
                    if let Some(cond) = cond
                        && !self.cond(host, cond)?
                    {
                        break;
                    }
                    match self.exec_stmt(host, body)? {
                        Flow::Break => break,
                        Flow::Normal | Flow::Continue => {}
                        other => return Ok(other),
                    }
                    if let Some(step) = step {
                        self.eval_discard(host, step)?;
                    }
                }
                Ok(Flow::Normal)
            }
            StmtKind::While { cond, body } => {
                loop {
                    if host.is_interrupted() {
                        return Err(MataError::Interrupted);
                    }
                    if let Some(end) = self.finish_outer_loop(host, stmt) {
                        return end.map(|()| Flow::Normal);
                    }
                    if !self.cond(host, cond)? {
                        break;
                    }
                    match self.exec_stmt(host, body)? {
                        Flow::Break => break,
                        Flow::Normal | Flow::Continue => {}
                        other => return Ok(other),
                    }
                }
                Ok(Flow::Normal)
            }
            StmtKind::DoWhile { body, cond } => {
                loop {
                    if host.is_interrupted() {
                        return Err(MataError::Interrupted);
                    }
                    if let Some(end) = self.finish_outer_loop(host, stmt) {
                        return end.map(|()| Flow::Normal);
                    }
                    match self.exec_stmt(host, body)? {
                        Flow::Break => break,
                        Flow::Normal | Flow::Continue => {}
                        other => return Ok(other),
                    }
                    if !self.cond(host, cond)? {
                        break;
                    }
                }
                Ok(Flow::Normal)
            }
            StmtKind::Break => Ok(Flow::Break),
            StmtKind::Continue => Ok(Flow::Continue),
            StmtKind::Return(e) => {
                let v = match e {
                    Some(e) => self.eval(host, e)?,
                    None => MataValue::Void,
                };
                Ok(Flow::Return(v))
            }
            StmtKind::Goto(label) => Ok(Flow::Goto(label.name.clone())),
            StmtKind::Label(_)
            | StmtKind::Pragma { .. }
            | StmtKind::Version(_)
            | StmtKind::Empty => Ok(Flow::Normal),
        }
    }

    fn exec_block(&mut self, host: &mut dyn MataHost, b: &Block) -> MataResult<Flow> {
        self.exec_block_stmts(host, &b.stmts)
    }

    /// A condition: a real scalar, true when nonzero (missing is true).
    fn cond(&mut self, host: &mut dyn MataHost, e: &Expr) -> MataResult<bool> {
        let v = self.eval(host, e)?;
        cond_value(&v)
    }

    /// Resolve or create a global slot for an `external [ty] name` declaration, validating any
    /// pre-existing global against `ty` (`check_external_declared`) as StataNow/SE 19.5 does.
    pub(crate) fn bind_external_decl(
        &mut self,
        name: &str,
        ty: Option<&TypeSpec>,
    ) -> MataResult<VarSlotId> {
        if let Some(id) = self.globals.get(name).copied()
            && self.slots.is_live(id)
        {
            if let Some(ty) = ty {
                let v = self.slots.get(id)?;
                check_external_declared(ty, v, name)?;
            }
            return Ok(id);
        }
        let v = self.external_default_value(ty)?;
        let id = self.slots.alloc(v)?;
        self.globals.insert(name.to_string(), id);
        Ok(id)
    }

    /// Initial value of a newly created `external` global: matches Stata 19.5 where an uncreated
    /// `external struct S` / `external class C` starts as a `NULL` pointer matrix rather than
    /// invoking constructors.
    fn external_default_value(&self, ty: Option<&TypeSpec>) -> MataResult<MataValue> {
        if let Some(ty) = ty
            && matches!(ty.eltype, Some(ElType::Struct(_) | ElType::Class(_)))
        {
            let (r, c) = default_for_org(ty.orgtype);
            return Ok(MataValue::Pointer(Matrix::filled(r, c, MataPointer::Null)?));
        }
        self.default_value(ty)
    }

    fn exec_hoisted_decls(
        &mut self,
        host: &mut dyn MataHost,
        decls: &[HoistedDecl],
    ) -> MataResult<()> {
        let this_ctx = self
            .this_ctx()
            .map(|c| (Arc::clone(&c.class), c.scope.clone()));
        for decl in decls {
            let nom = decl.ty.as_ref().and_then(declared_nominal);
            if decl.external {
                let id = self.bind_external_decl(&decl.name, decl.ty.as_ref())?;
                // Black-box Stata 19.5: inside a class method, a class member variable (instance
                // or static) still takes precedence over an `external` declaration of the same
                // name, while the global itself is still created/checked.
                let shadowed_by_field = this_ctx
                    .as_ref()
                    .is_some_and(|(c, s)| self.class_declares_field(c, s.as_deref(), &decl.name));
                if !shadowed_by_field && let Some(frame) = self.frames.last_mut() {
                    if let Some(nom) = nom {
                        frame.nominal_types.insert(decl.name.clone(), nom);
                    }
                    frame.bind_local(&decl.name, id);
                }
                continue;
            }
            if let Some(nom) = nom
                && let Some(frame) = self.frames.last_mut()
            {
                frame.nominal_types.insert(decl.name.clone(), nom);
            }
            let v = match decl.ty.as_ref() {
                Some(ty) => self.member_default(host, ty)?,
                None => MataValue::default(),
            };
            if let Some(id) = self.frames.last().and_then(|f| f.lookup_local(&decl.name)) {
                self.write_local_slot(id, v)?;
            } else {
                self.create_var(&decl.name, v)?;
            }
        }
        Ok(())
    }

    /// The initial value of a variable or struct member declared with `ty`.
    pub(crate) fn default_value(&self, ty: Option<&TypeSpec>) -> MataResult<MataValue> {
        let Some(ty) = ty else {
            return Ok(MataValue::default());
        };
        let (r, c) = default_for_org(ty.orgtype);
        if (r, c) == (1, 1) {
            match &ty.eltype {
                Some(ElType::Struct(name)) => {
                    return Ok(MataValue::structure(
                        self.build_default_instance(false, &name.name)?,
                    ));
                }
                Some(ElType::Class(name)) => {
                    return Ok(MataValue::structure(
                        self.build_default_instance(true, &name.name)?,
                    ));
                }
                _ => {}
            }
        }
        Self::simple_default_value(ty, r, c)
    }

    fn simple_default_value(ty: &TypeSpec, r: usize, c: usize) -> MataResult<MataValue> {
        Ok(match &ty.eltype {
            Some(ElType::String) => {
                MataValue::StringMatrix(Matrix::filled(r, c, MataString::new())?)
            }
            Some(ElType::Complex) => {
                MataValue::ComplexMatrix(Matrix::filled(r, c, MataComplex::MISSING)?)
            }
            Some(ElType::Pointer(_)) => {
                MataValue::Pointer(Matrix::filled(r, c, MataPointer::Null)?)
            }
            Some(ElType::Struct(_) | ElType::Class(_)) => MataValue::Struct(Matrix::empty(r, c)?),
            _ => MataValue::RealMatrix(Matrix::filled(r, c, MataReal::MISSING)?),
        })
    }

    /// A new instance of struct `name` with default members.
    pub(crate) fn new_struct(&self, name: &str) -> MataResult<MataStruct> {
        self.build_default_instance(false, name)
    }

    /// Explicit heap-stack iterative builder for default struct instances (`new_struct`) and
    /// raw default class instances inside struct/static members (`raw_instance`).
    ///
    /// Uses O(1) Rust/WASM call stack so arbitrary acyclic struct chains (>64 levels) succeed
    /// identically to Stata 19.5 and remain independent of class constructor nesting
    /// (`self.constructing`), while detecting indirect/mixed struct cycles (`r(3304)`) and
    /// recursive raw class cycles (`r(3003)`) cleanly.
    fn build_default_instance(
        &self,
        root_is_class: bool,
        root_name: &str,
    ) -> MataResult<MataStruct> {
        enum BuildFrame {
            Struct {
                name: String,
                stored: StoredStruct,
                field_idx: usize,
                name_idx: usize,
                values: Vec<MataValue>,
            },
            RawClass {
                name: String,
                scope: Option<Arc<str>>,
                chain: CachedClassChain,
                decls: Vec<(String, String, TypeSpec)>,
                idx: usize,
                fields: Vec<(String, String, MataValue)>,
            },
        }

        impl BuildFrame {
            fn is_class(&self) -> bool {
                matches!(self, Self::RawClass { .. })
            }

            fn name(&self) -> &str {
                match self {
                    Self::Struct { name, .. } | Self::RawClass { name, .. } => name,
                }
            }
        }

        let make_frame = |is_class: bool, name: &str| -> MataResult<BuildFrame> {
            if is_class {
                let chain = self.class_chain(name);
                if chain.is_empty() {
                    return Err(not_found(&format!("class {name}")));
                }
                let class_scope = chain.first().and_then(|l| l.scope.clone());
                let mut decls: Vec<(String, String, TypeSpec)> = Vec::new();
                for link in chain.iter().rev() {
                    for m in link.def.members.iter().filter(|m| !is_static_member(m)) {
                        for d in m.declarators.iter().filter(|d| d.params.is_none()) {
                            decls
                                .try_reserve(1)
                                .map_err(|_| MataError::runtime(3900, "out of memory"))?;
                            decls.push((link.name.to_string(), d.name.name.clone(), m.ty.clone()));
                        }
                    }
                }
                let fields = crate::value::alloc_elements(1, decls.len())?;
                Ok(BuildFrame::RawClass {
                    name: name.to_string(),
                    scope: class_scope,
                    chain,
                    decls,
                    idx: 0,
                    fields,
                })
            } else {
                let stored = self
                    .lookup_struct_in(name, self.current_scope())
                    .ok_or_else(|| not_found(&format!("struct {name}")))?;
                let cap = stored
                    .layout
                    .as_ref()
                    .map_or(stored.def.fields.len(), |l| l.field_names().len());
                let values = crate::value::alloc_elements(1, cap)?;
                Ok(BuildFrame::Struct {
                    name: name.to_string(),
                    stored,
                    field_idx: 0,
                    name_idx: 0,
                    values,
                })
            }
        };

        let mut stack: Vec<BuildFrame> = Vec::new();
        stack
            .try_reserve(1)
            .map_err(|_| MataError::runtime(3900, "out of memory"))?;
        stack.push(make_frame(root_is_class, root_name)?);

        loop {
            enum Action {
                PushChild(bool, String),
                Finished,
            }

            let action = match stack.last_mut().expect("non-empty build stack") {
                BuildFrame::Struct {
                    name,
                    stored,
                    field_idx,
                    name_idx,
                    values,
                } => loop {
                    if *field_idx >= stored.def.fields.len() {
                        break Action::Finished;
                    }
                    let field = &stored.def.fields[*field_idx];
                    if *name_idx >= field.names.len() {
                        *field_idx += 1;
                        *name_idx = 0;
                        continue;
                    }
                    *name_idx += 1;
                    let (r, c) = default_for_org(field.ty.orgtype);
                    if (r, c) == (1, 1) {
                        match &field.ty.eltype {
                            Some(ElType::Struct(inner)) if inner.name == *name => {
                                values
                                    .try_reserve(1)
                                    .map_err(|_| MataError::runtime(3900, "out of memory"))?;
                                values.push(MataValue::Struct(Matrix::empty(0, 0)?));
                                continue;
                            }
                            Some(ElType::Struct(inner)) => {
                                break Action::PushChild(false, inner.name.clone());
                            }
                            Some(ElType::Class(inner)) => {
                                break Action::PushChild(true, inner.name.clone());
                            }
                            _ => {}
                        }
                    }
                    let v = Self::simple_default_value(&field.ty, r, c)?;
                    values
                        .try_reserve(1)
                        .map_err(|_| MataError::runtime(3900, "out of memory"))?;
                    values.push(v);
                },
                BuildFrame::RawClass {
                    decls, idx, fields, ..
                } => loop {
                    if *idx >= decls.len() {
                        break Action::Finished;
                    }
                    let cur_idx = *idx;
                    *idx += 1;
                    let (ref owner, ref fname, ref ty) = decls[cur_idx];
                    let (r, c) = default_for_org(ty.orgtype);
                    let v = match &ty.eltype {
                        Some(ElType::Class(_)) => MataValue::Struct(Matrix::empty(0, 0)?),
                        Some(ElType::Struct(inner)) if (r, c) == (1, 1) => {
                            break Action::PushChild(false, inner.name.clone());
                        }
                        _ => Self::simple_default_value(ty, r, c)?,
                    };
                    fields
                        .try_reserve(1)
                        .map_err(|_| MataError::runtime(3900, "out of memory"))?;
                    fields.push((owner.clone(), fname.clone(), v));
                },
            };

            match action {
                Action::PushChild(child_is_class, child_name) => {
                    if !child_is_class
                        && stack
                            .iter()
                            .any(|f| !f.is_class() && f.name() == child_name)
                    {
                        return Err(MataError::runtime(
                            3304,
                            format!("struct {child_name}: recursive struct definition"),
                        ));
                    }
                    if child_is_class
                        && stack.iter().any(|f| f.is_class() && f.name() == child_name)
                    {
                        return Err(MataError::runtime(
                            3003,
                            format!("class {child_name}: instances nested too deeply"),
                        ));
                    }
                    let frame = make_frame(child_is_class, &child_name)?;
                    stack
                        .try_reserve(1)
                        .map_err(|_| MataError::runtime(3900, "out of memory"))?;
                    stack.push(frame);
                }
                Action::Finished => {
                    let built = match stack.pop().expect("non-empty build stack") {
                        BuildFrame::Struct {
                            name,
                            stored,
                            values,
                            ..
                        } => {
                            if let Some(layout) = stored.layout {
                                MataStruct::from_layout(layout, values)?
                            } else {
                                let mut field_names =
                                    crate::value::alloc_elements(1, values.len())?;
                                for field in &stored.def.fields {
                                    for n in &field.names {
                                        field_names.push(n.name.clone());
                                    }
                                }
                                let layout = StructLayout::new(&name, field_names, false)?;
                                MataStruct::from_layout(layout, values)?
                            }
                        }
                        BuildFrame::RawClass {
                            name,
                            scope,
                            chain,
                            fields,
                            ..
                        } => MataStruct::new_scoped_class(
                            &name,
                            qualify_shadowed(fields),
                            scope,
                            chain,
                        )?,
                    };
                    let Some(parent) = stack.last_mut() else {
                        return Ok(built);
                    };
                    let child_val = MataValue::structure(built);
                    match parent {
                        BuildFrame::Struct { values, .. } => {
                            values
                                .try_reserve(1)
                                .map_err(|_| MataError::runtime(3900, "out of memory"))?;
                            values.push(child_val);
                        }
                        BuildFrame::RawClass {
                            decls, idx, fields, ..
                        } => {
                            let (ref owner, ref fname, _) = decls[*idx - 1];
                            fields
                                .try_reserve(1)
                                .map_err(|_| MataError::runtime(3900, "out of memory"))?;
                            fields.push((owner.clone(), fname.clone(), child_val));
                        }
                    }
                }
            }
        }
    }

    // ----- Expressions ------------------------------------------------------------------

    /// Evaluate an expression and discard its result (avoids cloning RHS on statement assigns
    /// and mutates scalar `++`/`--` targets in place).
    fn eval_discard(&mut self, host: &mut dyn MataHost, e: &Expr) -> MataResult<()> {
        match &e.kind {
            ExprKind::Assign { op, target, value } => {
                if let Some(bop) = op.binary_op() {
                    let place = self.resolve_place_rmw(host, target)?;
                    let cur = self.read_place(host, &place)?;
                    let rhs = self.eval(host, value)?;
                    let v = self.eval_binary_op(bop, cur, rhs)?;
                    let v = match v {
                        MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                        v => v,
                    };
                    return self.write_place(host, &place, v);
                }
                let v = match &value.kind {
                    ExprKind::Binary { op, lhs, rhs }
                        if matches!(op, BinaryOp::RowJoin | BinaryOp::ColJoin) =>
                    {
                        let a = self.eval(host, lhs)?;
                        let b = self.eval(host, rhs)?;
                        // Class instances can need `slice_to_declared` below
                        if could_grow_at_target(&a, &b, *op == BinaryOp::ColJoin)
                            && (self.frames.is_empty() || !matches!(a, MataValue::Struct(_)))
                        {
                            let place = self.resolve_place(host, target)?;
                            let grown = match place.index {
                                None => self.grow_at(&place.loc, *op, a, b)?,
                                Some(_) => Err((a, b)),
                            };
                            let Err((a, b)) = grown else {
                                return Ok(());
                            };
                            let v = self.eval_binary_op(*op, a, b)?;
                            return self.assign_at(host, place, target, value, v).map(|_| ());
                        }
                        self.eval_binary_op(*op, a, b)?
                    }
                    _ => self.eval(host, value)?,
                };
                let v = match v {
                    MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                    v => v,
                };
                let v = if !self.frames.is_empty() {
                    self.slice_to_declared(target, value, v)?
                } else {
                    v
                };
                self.assign(host, target, value, v).map(|_| ())
            }
            ExprKind::IncDec { op, target } => {
                if let LvalueKind::Var(name) = &target.kind
                    && let Some(id) = self.lookup_var(name)
                    && self.attached_member_loc(id).is_none()
                    && let Ok(MataValue::RealMatrix(m)) = self.slots.get_mut(id)
                    && let Some(cell) = m.scalar_mut()
                {
                    let delta = if op.is_increment() { 1.0 } else { -1.0 };
                    *cell = unary_real(*cell, |y| y + delta);
                    return Ok(());
                }
                self.eval_incdec(host, *op, target)?;
                Ok(())
            }
            _ => {
                self.eval(host, e)?;
                Ok(())
            }
        }
    }

    /// Evaluate an expression to a value (views are materialized).
    pub(crate) fn eval(&mut self, host: &mut dyn MataHost, e: &Expr) -> MataResult<MataValue> {
        match &e.kind {
            ExprKind::Real(n) => Ok(real_scalar_value(n.value)),
            ExprKind::Imaginary(n) => Ok(MataValue::complex(0.0, n.value)),
            ExprKind::Missing(tag) => Ok(MataValue::missing(*tag)),
            ExprKind::String { value, .. } => Ok(MataValue::string(value.clone())),
            ExprKind::Null => Ok(MataValue::null_pointer()),
            ExprKind::Ident(name) => self.var_value(host, name),
            ExprKind::FuncAddr(id) => self.resolve_function_addr(host, &id.name),
            ExprKind::Unary { op, operand } => self.eval_unary(host, *op, operand),
            ExprKind::IncDec { op, target } => self.eval_incdec(host, *op, target),
            ExprKind::Binary { op, lhs, rhs } => self.eval_binary(host, *op, lhs, rhs),
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                if self.cond(host, cond)? {
                    self.eval(host, then_expr)
                } else {
                    self.eval(host, else_expr)
                }
            }
            ExprKind::Assign { op, target, value } => {
                if let Some(bop) = op.binary_op() {
                    let place = self.resolve_place_rmw(host, target)?;
                    let cur = self.read_place(host, &place)?;
                    let rhs = self.eval(host, value)?;
                    let v = self.eval_binary_op(bop, cur, rhs)?;
                    let v = match v {
                        MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                        v => v,
                    };
                    self.write_place(host, &place, v.clone())?;
                    return Ok(v);
                }
                let v = self.eval(host, value)?;
                // A void result used as a value is a 0 x 0 real matrix (Stata 19.5).
                let v = match v {
                    MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                    v => v,
                };
                let v = if !self.frames.is_empty() {
                    self.slice_to_declared(target, value, v)?
                } else {
                    v
                };
                self.assign(host, target, value, v.clone())?;
                Ok(v)
            }
            ExprKind::Call { callee, args } => self.eval_call(host, callee, args),
            ExprKind::Index { base, subscript } => self.eval_index(host, base, subscript),
            ExprKind::Submatrix { base, range } => self.eval_submatrix(host, base, range),
            ExprKind::Member { .. } => {
                // Read the member in place (no copy of the enclosing instance), evaluating once.
                match self.eval_expr_or_loc(host, e)? {
                    ExprOrLoc::Loc(loc) => self.loc_value(host, &loc),
                    ExprOrLoc::Val(v) => Ok(Self::materialize(host, &v)?.into_owned()),
                }
            }
        }
    }

    /// Evaluate `e`, keeping a variable's view unmaterialized (for subscripting).
    fn eval_maybe_view(&mut self, host: &mut dyn MataHost, e: &Expr) -> MataResult<MataValue> {
        if let ExprKind::Ident(name) = &e.kind {
            return match self.name_loc(name)? {
                Some(loc) => match self.loc_node(&loc)? {
                    Node::Value(v) => Ok(v.clone()),
                    Node::Elem(s) => Ok(MataValue::structure(s.clone())),
                },
                None if !self.frames.is_empty() => Ok(MataValue::default()),
                None => Err(not_found(name)),
            };
        }
        self.eval(host, e)
    }

    /// The location a pointer refers to.
    fn pointer_loc(&self, p: &MataValue) -> MataResult<Loc> {
        let MataValue::Pointer(m) = p else {
            return Err(MataError::TypeMismatch {
                rc: RC_POINTER_REQUIRED,
                message: "nonpointer found where pointer required".into(),
            });
        };
        if !m.is_scalar() {
            return Err(scalar_required("pointer"));
        }
        match &m.as_slice()[0] {
            MataPointer::Path(p) => {
                let (slot, path) = self.pointer_path_target(p);
                Ok(Loc {
                    slot,
                    path: path.to_vec(),
                })
            }
            _ => self.pointer_target(p).map(Loc::slot),
        }
    }

    fn pointer_target(&self, p: &MataValue) -> MataResult<VarSlotId> {
        let MataValue::Pointer(m) = p else {
            return Err(MataError::TypeMismatch {
                rc: RC_POINTER_REQUIRED,
                message: "nonpointer found where pointer required".into(),
            });
        };
        if !m.is_scalar() {
            return Err(scalar_required("pointer"));
        }
        match &m.as_slice()[0] {
            MataPointer::Slot(id) => Ok(*id),
            MataPointer::Path(p) => Ok(self.pointer_path_target(p).0),
            MataPointer::Null => Err(MataError::NullPointer("*NULL".into())),
            MataPointer::Function(name) => Err(MataError::type_mismatch(format!(
                "pointer to function {name}() dereferenced as a value"
            ))),
        }
    }

    fn eval_unary(
        &mut self,
        host: &mut dyn MataHost,
        op: UnaryOp,
        operand: &Expr,
    ) -> MataResult<MataValue> {
        match op {
            UnaryOp::Void => {
                self.eval_discard(host, operand)?;
                Ok(MataValue::Void)
            }
            UnaryOp::AddrOf => {
                if let ExprKind::Ident(name) = &operand.kind {
                    let loc = match self.name_loc(name)? {
                        Some(loc) => loc,
                        None => Loc::slot(self.var_slot_or_create(name)?),
                    };
                    return self.pointer_for_loc(&loc);
                }
                // `&s.M`, `&p->M`, `&(arr[3])`: a pointer into the variable itself, evaluating once.
                if matches!(
                    operand.kind,
                    ExprKind::Member { .. } | ExprKind::Index { .. }
                ) {
                    return match self.eval_expr_or_loc(host, operand)? {
                        ExprOrLoc::Loc(loc) => self.pointer_for_loc(&loc),
                        ExprOrLoc::Val(v) => {
                            let id = self.alloc_pinned(v)?;
                            Ok(MataValue::pointer(id))
                        }
                    };
                }
                let v = self.eval(host, operand)?;
                let id = self.alloc_pinned(v)?;
                Ok(MataValue::pointer(id))
            }
            UnaryOp::Deref => {
                let p = self.eval(host, operand)?;
                if let MataValue::Pointer(m) = &p
                    && m.is_scalar()
                    && let MataPointer::Function(name) = &m.as_slice()[0]
                {
                    return Ok(MataValue::Pointer(Matrix::scalar(MataPointer::Function(
                        name.clone(),
                    ))));
                }
                let loc = self.pointer_loc(&p)?;
                self.loc_value(host, &loc)
            }
            UnaryOp::Transpose => {
                let v = self.eval(host, operand)?;
                self.eval_transpose_value(&v)
            }
            UnaryOp::Neg => {
                let v = self.eval(host, operand)?;
                match v {
                    MataValue::RealMatrix(m) => Ok(MataValue::RealMatrix(self.eval_neg_real(m)?)),
                    MataValue::ComplexMatrix(m) => {
                        Ok(MataValue::ComplexMatrix(m.try_map_owned(|c| {
                            MataComplex::from_parts(
                                unary_real(c.re, |y| -y),
                                unary_real(c.im, |y| -y),
                            )
                        })?))
                    }
                    other => Err(nonreal(&format!("-{}", other.type_name()))),
                }
            }
            UnaryOp::Not => {
                let v = self.eval(host, operand)?;
                match v {
                    MataValue::RealMatrix(m) => Ok(MataValue::RealMatrix(
                        m.try_map_owned(|x| real_bool(!truth(x)))?,
                    )),
                    other => Err(real_required(&format!("!{}", other.type_name()))),
                }
            }
            UnaryOp::Plus => self.eval(host, operand),
        }
    }

    fn eval_incdec(
        &mut self,
        host: &mut dyn MataHost,
        op: IncDecOp,
        target: &Lvalue,
    ) -> MataResult<MataValue> {
        let place = self.resolve_place_rmw(host, target)?;
        let cur = self.read_place(host, &place)?;
        let delta = if op.is_increment() { 1.0 } else { -1.0 };
        let new = match &cur {
            MataValue::RealMatrix(m) => {
                MataValue::RealMatrix(m.try_map(|x| unary_real(*x, |y| y + delta))?)
            }
            other => {
                return Err(real_required(&format!(
                    "{}{}",
                    op.symbol(),
                    other.type_name()
                )));
            }
        };
        self.write_place(host, &place, new.clone())?;
        Ok(if op.is_prefix() { new } else { cur })
    }

    fn eval_binary(
        &mut self,
        host: &mut dyn MataHost,
        op: BinaryOp,
        lhs: &Expr,
        rhs: &Expr,
    ) -> MataResult<MataValue> {
        let is_transpose = |e: &Expr| {
            matches!(
                e.kind,
                ExprKind::Unary {
                    op: UnaryOp::Transpose,
                    ..
                }
            )
        };
        if op == BinaryOp::Mul
            && self.engine_mode == MataEngineMode::Bytecode
            && (is_transpose(lhs) || is_transpose(rhs))
        {
            let (a, transpose_a) = self.eval_factor(host, lhs)?;
            let (b, transpose_b) = self.eval_factor(host, rhs)?;
            return self.transpose_mul(a, b, transpose_a, transpose_b);
        }
        // Mata evaluates both operands eagerly (including `&`/`|` and `&&`/`||`), then delegates
        // uniformly to `eval_binary_op` so Void->0x0 coercion and error precedence match Fast.
        let a = self.eval(host, lhs)?;
        let b = self.eval(host, rhs)?;
        self.eval_binary_op(op, a, b)
    }

    /// A factor of a product, and whether the product still has to transpose it. Only a real matrix
    /// is left as it is: for other values the transposition can fail, and it does so before the
    /// other factor is evaluated.
    fn eval_factor(&mut self, host: &mut dyn MataHost, e: &Expr) -> MataResult<(MataValue, bool)> {
        let ExprKind::Unary {
            op: UnaryOp::Transpose,
            operand,
        } = &e.kind
        else {
            return Ok((self.eval(host, e)?, false));
        };
        let v = self.eval(host, operand)?;
        if matches!(v, MataValue::RealMatrix(_)) {
            return Ok((v, true));
        }
        Ok((self.eval_transpose_value(&v)?, false))
    }

    fn eval_call(
        &mut self,
        host: &mut dyn MataHost,
        callee: &Expr,
        args: &[Expr],
    ) -> MataResult<MataValue> {
        let name = match &callee.kind {
            ExprKind::Ident(name) => {
                if let Some(global) = name.strip_prefix("::") {
                    // `::f()` bypasses a method of the same name.
                    global.to_string()
                } else {
                    // Inside a method, a bare call of an accessible member function calls it on
                    // `this` even when a local, parameter, or member variable shares the same name
                    // (inaccessible private ancestor methods still fall through to free functions,
                    // matching Stata 19.5).
                    if let Some(ctx) = self.this_ctx().cloned()
                        && self
                            .cached_class_method_entry(&ctx.class, ctx.scope.as_deref(), name)
                            .is_some_and(|e| e.internal.is_some())
                    {
                        return self.call_method(
                            host,
                            ctx.loc,
                            Some((ctx.scope, ctx.class)),
                            name,
                            args,
                            false,
                            false,
                        );
                    }
                    name.clone()
                }
            }
            ExprKind::Member { base, field, arrow } => {
                return self.eval_method_call(host, base, &field.name, *arrow, args);
            }
            _ => {
                let p = self.eval(host, callee)?;
                match &p {
                    MataValue::Pointer(m) if m.is_scalar() => match &m.as_slice()[0] {
                        MataPointer::Function(name) => name.to_string(),
                        MataPointer::Null => {
                            return Err(MataError::NullPointer("call through NULL".into()));
                        }
                        MataPointer::Slot(_) | MataPointer::Path(_) => {
                            return Err(MataError::type_mismatch(
                                "pointer to a variable called as a function",
                            ));
                        }
                    },
                    _ => {
                        return Err(MataError::TypeMismatch {
                            rc: RC_POINTER_REQUIRED,
                            message: "nonpointer found where function pointer required".into(),
                        });
                    }
                }
            }
        };
        if let Some(f) = self.lookup_function(&name) {
            let (args, pending_owned) = self.eval_args(host, args)?;
            let res = self.call_user(host, &f, args, None);
            self.free_pending_slots(pending_owned);
            return res;
        }
        if (self.has_any_types() || crate::assoc_class::is_builtin_class(&name))
            && let Some(result) = self.construct_call(host, &name, args)
        {
            return result;
        }
        if let Some(entry) = crate::stdlib::lookup_builtin(&name) {
            let pf_idx = self.push_pending_arg_frame();
            let res = match self.eval_args_inner(host, args) {
                Ok(()) => crate::stdlib::call_builtin_pending(self, host, entry, pf_idx),
                Err(e) => Err(e),
            };
            self.discard_pending_arg_frame();
            return res;
        }
        if self.autoload_symbol(host, &name)? {
            if let Some(f) = self.lookup_function(&name) {
                let (args, pending_owned) = self.eval_args(host, args)?;
                let res = self.call_user(host, &f, args, None);
                self.free_pending_slots(pending_owned);
                return res;
            }
            if let Some(result) = self.construct_call(host, &name, args) {
                return result;
            }
        }
        Err(MataError::UnresolvedFunction(name))
    }

    /// `obj.f(...)`, `p->f(...)`, `super.f(...)`, `this.f(...)`.
    fn eval_method_call(
        &mut self,
        host: &mut dyn MataHost,
        base: &Expr,
        name: &str,
        arrow: bool,
        args: &[Expr],
    ) -> MataResult<MataValue> {
        if !arrow
            && matches!(&base.kind, ExprKind::Ident(b) if b == "super")
            && let Some(ctx) = self.this_ctx().cloned()
        {
            let eval_scope = ctx.scope.as_deref();
            let (parent_scope, parent) = self
                .lookup_class_with_scope(&ctx.class, eval_scope)
                .and_then(|(_, d)| {
                    let pname = d.extends.as_ref()?.name.as_str();
                    let pscope = self
                        .lookup_class_with_scope(pname, eval_scope)
                        .and_then(|(s, _)| s);
                    Some((pscope, Arc::from(pname)))
                })
                .ok_or_else(|| {
                    MataError::runtime(3000, format!("class {} has no parent", ctx.class))
                })?;
            return self.call_method(
                host,
                ctx.loc,
                Some((parent_scope, parent)),
                name,
                args,
                true,
                false,
            );
        }
        let expected_depth = u8::from(arrow);
        let static_class = self
            .static_nominal_of(base)
            .filter(|n| n.kind == NominalKind::Class && n.ptr_depth == expected_depth)
            .map(|n| (n.scope, n.name));
        let obj = if arrow {
            let p = self.eval(host, base)?;
            ExprOrLoc::Loc(self.pointer_loc(&p)?)
        } else {
            self.eval_expr_or_loc(host, base)?
        };
        match obj {
            ExprOrLoc::Loc(obj) => {
                self.call_method(host, obj, static_class, name, args, false, arrow)
            }
            ExprOrLoc::Val(v) => {
                // A temporary object (`f().m()`).
                let id = self.slots.alloc(v)?;
                let result =
                    self.call_method(host, Loc::slot(id), static_class, name, args, false, arrow);
                if !self.pinned.contains(&id) {
                    let _ = self.free_raw_slot(id);
                }
                result
            }
        }
    }

    /// Hand the VM to the host for a re-entrant `stata()` call.
    pub(crate) fn exec_stata(
        &mut self,
        host: &mut dyn MataHost,
        cmd: &[u8],
        options: ExecStataOptions,
    ) -> MataResult<i32> {
        self.view_copies.clear();
        let done = host.exec_stata_with_vm(cmd, options, self);
        crate::stdlib::others_ran();
        done
    }

    // ----- Subscripts -------------------------------------------------------------------

    fn eval_index(
        &mut self,
        host: &mut dyn MataHost,
        base: &Expr,
        subscript: &Subscript,
    ) -> MataResult<MataValue> {
        // Subscript a variable or member in place (no copy of the whole matrix, views read
        // lazily).
        if let ExprKind::Ident(name) = &base.kind {
            let loc = match self.name_loc(name)? {
                Some(loc) => loc,
                None if !self.frames.is_empty() => {
                    Loc::slot(self.create_var(name, MataValue::default())?)
                }
                None => return Err(not_found(name)),
            };
            return self.select_at(host, &loc, subscript);
        }
        if matches!(
            base.kind,
            ExprKind::Member { .. }
                | ExprKind::Unary {
                    op: UnaryOp::Deref,
                    ..
                }
        ) {
            return match self.eval_expr_or_loc(host, base)? {
                ExprOrLoc::Loc(loc) => self.select_at(host, &loc, subscript),
                ExprOrLoc::Val(b) => {
                    let (rows, cols) = self.subscript_indices(host, subscript, b.shape())?;
                    match &b {
                        MataValue::View(view) => view_read_dimsel(host, view, &rows, &cols),
                        other => select_value_dimsel(other, &rows, &cols),
                    }
                }
            };
        }
        let b = self.eval(host, base)?;
        let (rows, cols) = self.subscript_indices(host, subscript, b.shape())?;
        select_value_dimsel(&b, &rows, &cols)
    }

    fn select_at(
        &mut self,
        host: &mut dyn MataHost,
        loc: &Loc,
        subscript: &Subscript,
    ) -> MataResult<MataValue> {
        let shape = self.loc_node(loc)?.shape();
        let (rows, cols) = self.subscript_indices(host, subscript, shape)?;
        match self.loc_node(loc)? {
            Node::Value(MataValue::View(view)) => view_read_dimsel(host, view, &rows, &cols),
            Node::Value(v) => select_value_dimsel(v, &rows, &cols),
            Node::Elem(s) => select_value_dimsel(&MataValue::structure(s.clone()), &rows, &cols),
        }
    }

    /// One subscript list resolved against a dimension of length `dim`.
    /// Shares the zero-alloc ascending integer range shortcut (`a..b` / `a::b`) with the bytecode
    /// VM so AST and Bytecode agree identically on large empty-matrix ranges (`A[., 1..1e18]`,
    /// `A[., n..n]`).
    fn index_list(&mut self, host: &mut dyn MataHost, e: &Expr, dim: usize) -> MataResult<DimSel> {
        if e.is_missing_dot() {
            return Ok(DimSel::All);
        }
        if let ExprKind::Binary {
            op: op @ (BinaryOp::RowRange | BinaryOp::ColRange),
            lhs,
            rhs,
        } = &e.kind
        {
            let a = self.eval(host, lhs)?;
            let b = self.eval(host, rhs)?;
            if let (Some(x), Some(y)) = (a.as_real_scalar(), b.as_real_scalar())
                && let Some(sel) = try_range_dim_sel(x, y, dim)
            {
                return Ok(sel);
            }
            let range_val = self.eval_binary_op(*op, a, b)?;
            return dim_sel_from_value(&range_val, dim);
        }
        let v = self.eval(host, e)?;
        crate::fast_ir::dim_sel_from_value_fast(&v, dim)
    }

    fn subscript_indices(
        &mut self,
        host: &mut dyn MataHost,
        subscript: &Subscript,
        shape: (usize, usize),
    ) -> MataResult<Selection> {
        match subscript {
            Subscript::Pair(r, c) => {
                let rows = self.index_list(host, r, shape.0)?;
                let cols = self.index_list(host, c, shape.1)?;
                Ok((rows, cols))
            }
            Subscript::Single(i) => {
                let (r, c) = shape;
                if r == 1 {
                    let cols = self.index_list(host, i, c)?;
                    Ok((DimSel::One(0), cols))
                } else if c == 1 {
                    let rows = self.index_list(host, i, r)?;
                    Ok((rows, DimSel::One(0)))
                } else {
                    Err(MataError::runtime(
                        RC_VECTOR_REQUIRED,
                        "subscript: vector required",
                    ))
                }
            }
        }
    }

    fn eval_submatrix(
        &mut self,
        host: &mut dyn MataHost,
        base: &Expr,
        range: &Expr,
    ) -> MataResult<MataValue> {
        // Black-box StataNow/SE 19.5: when `base` is an in-place variable or member
        // (`A[|...|]` / `s.M[|...|]`), `range` is evaluated against the live slot so
        // mutations made during `range` (e.g. `A[|1, shrink(A)|]`) govern BOTH the
        // resolved shape and the selected elements. For non-lvalue expressions
        // (`f()[|g()|]`), `base` runs before `range`.
        if let ExprKind::Ident(name) = &base.kind {
            let loc = match self.name_loc(name)? {
                Some(loc) => loc,
                None if !self.frames.is_empty() => {
                    Loc::slot(self.create_var(name, MataValue::default())?)
                }
                None => return Err(not_found(name)),
            };
            return self.select_submatrix_at(host, &loc, range);
        }
        if matches!(
            base.kind,
            ExprKind::Member { .. }
                | ExprKind::Unary {
                    op: UnaryOp::Deref,
                    ..
                }
        ) {
            return match self.eval_expr_or_loc(host, base)? {
                ExprOrLoc::Loc(loc) => self.select_submatrix_at(host, &loc, range),
                ExprOrLoc::Val(b) => {
                    let rv = self.eval(host, range)?;
                    let (rows, cols) = range_indices_from_value(&rv, b.shape())?;
                    match &b {
                        MataValue::View(view) => view_read_dimsel(host, view, &rows, &cols),
                        other => select_value_dimsel(other, &rows, &cols),
                    }
                }
            };
        }
        let b = self.eval_maybe_view(host, base)?;
        let rv = self.eval(host, range)?;
        let (rows, cols) = range_indices_from_value(&rv, b.shape())?;
        match &b {
            MataValue::View(view) => view_read_dimsel(host, view, &rows, &cols),
            other => select_value_dimsel(other, &rows, &cols),
        }
    }

    fn select_submatrix_at(
        &mut self,
        host: &mut dyn MataHost,
        loc: &Loc,
        range: &Expr,
    ) -> MataResult<MataValue> {
        let rv = self.eval(host, range)?;
        let shape = self.loc_node(loc)?.shape();
        let (rows, cols) = range_indices_from_value(&rv, shape)?;
        match self.loc_node(loc)? {
            Node::Value(MataValue::View(view)) => view_read_dimsel(host, view, &rows, &cols),
            Node::Value(v) => select_value_dimsel(v, &rows, &cols),
            Node::Elem(s) => select_value_dimsel(&MataValue::structure(s.clone()), &rows, &cols),
        }
    }

    // ----- Assignment -------------------------------------------------------------------

    /// Resolve a place for read-modify-write (`+=`, `++`, `--`): at the interactive top level,
    /// an undefined global raises `r(3499)`; inside a function, an unassigned local starts as
    /// `0 x 0` real (`J(0, 0, .)`), matching StataNow/SE 19.5.
    fn resolve_place_rmw(&mut self, host: &mut dyn MataHost, target: &Lvalue) -> MataResult<Place> {
        if let LvalueKind::Var(name) = &target.kind {
            let loc = match self.name_loc(name)? {
                Some(loc) => loc,
                None if !self.frames.is_empty() => {
                    Loc::slot(self.create_var(name, MataValue::default())?)
                }
                None => return Err(not_found(name)),
            };
            return Ok(Place { loc, index: None });
        }
        self.resolve_place(host, target)
    }

    fn resolve_place(&mut self, host: &mut dyn MataHost, target: &Lvalue) -> MataResult<Place> {
        match &target.kind {
            LvalueKind::Var(name) => {
                let loc = match self.name_loc(name)? {
                    Some(loc) => loc,
                    None => Loc::slot(self.var_slot_or_create(name)?),
                };
                Ok(Place { loc, index: None })
            }
            LvalueKind::Deref(e) => {
                let p = self.eval(host, e)?;
                Ok(Place {
                    loc: self.pointer_loc(&p)?,
                    index: None,
                })
            }
            LvalueKind::Arrow { pointer, field } => {
                let p = self.eval(host, pointer)?;
                let base = self.pointer_loc(&p)?;
                Ok(Place {
                    loc: self.member_loc(base, &field.name)?,
                    index: None,
                })
            }
            LvalueKind::Expr(expr) => {
                // `(s = smatrix()).M = X` or `(arr[i++] = b).x++`: perform the inner assignment
                // resolving its target Place ONCE, then return that exact Place without re-evaluating
                // any subscripts or side effects.
                match &expr.kind {
                    ExprKind::Assign { op, target, value } => {
                        if let Some(bop) = op.binary_op() {
                            let place = self.resolve_place_rmw(host, target)?;
                            let cur = self.read_place(host, &place)?;
                            let rhs = self.eval(host, value)?;
                            let v = self.eval_binary_op(bop, cur, rhs)?;
                            let v = match v {
                                MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                                v => v,
                            };
                            self.write_place(host, &place, v)?;
                            Ok(place)
                        } else {
                            let v = self.eval(host, value)?;
                            let v = match v {
                                MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                                v => v,
                            };
                            let v = if !self.frames.is_empty() {
                                self.slice_to_declared(target, value, v)?
                            } else {
                                v
                            };
                            self.assign(host, target, value, v)
                        }
                    }
                    _ => {
                        self.eval(host, expr)?;
                        Err(MataError::type_mismatch("expression is not assignable"))
                    }
                }
            }
            LvalueKind::Field { base, field } => {
                let place = self.resolve_place(host, base)?;
                let loc = self.place_instance(place)?;
                Ok(Place {
                    loc: self.member_loc(loc, &field.name)?,
                    index: None,
                })
            }
            LvalueKind::Index { base, subscript } => {
                let place = self.resolve_place(host, base)?;
                if place.index.is_some() {
                    return Err(MataError::NotImplemented(
                        "chained subscripted assignment".into(),
                    ));
                }
                let shape = self.loc_node(&place.loc)?.shape();
                let (rows, cols) = self.subscript_indices(host, subscript, shape)?;
                Ok(Place {
                    loc: place.loc,
                    index: Some((rows, cols)),
                })
            }
            LvalueKind::Submatrix { base, range } => {
                let place = self.resolve_place(host, base)?;
                if place.index.is_some() {
                    return Err(MataError::NotImplemented(
                        "chained subscripted assignment".into(),
                    ));
                }
                let rv = self.eval(host, range)?;
                let shape = self.loc_node(&place.loc)?.shape();
                let (rows, cols) = range_indices_from_value(&rv, shape)?;
                Ok(Place {
                    loc: place.loc,
                    index: Some((rows, cols)),
                })
            }
        }
    }

    /// The struct or class instance a place denotes: the place itself, or the one element a
    /// subscript picks from a struct matrix (`u[2].M = X`).
    fn place_instance(&self, place: Place) -> MataResult<Loc> {
        let Some((rows, cols)) = place.index else {
            return Ok(place.loc);
        };
        let shape = match self.loc_node(&place.loc)? {
            Node::Value(MataValue::Struct(m)) => m.shape(),
            Node::Value(v) => {
                let text = format!("member of a subscripted {}", v.type_name());
                return Err(MataError::type_mismatch(text));
            }
            Node::Elem(_) => {
                single_element_dimsel(&rows, &cols, (1, 1))?;
                return Ok(place.loc); // `x[1]` is `x`
            }
        };
        let (row, col) = single_element_dimsel(&rows, &cols, shape)?;
        Ok(place.loc.child(PathStep::Elem(row * shape.1 + col)))
    }

    fn read_place(&self, host: &mut dyn MataHost, place: &Place) -> MataResult<MataValue> {
        Self::read_node(host, self.loc_node(&place.loc)?, place.index.as_ref())
    }

    fn read_node(
        host: &mut dyn MataHost,
        node: Node<'_>,
        index: Option<&Selection>,
    ) -> MataResult<MataValue> {
        let Some((rows, cols)) = index else {
            return Self::node_value(host, node);
        };
        match node {
            Node::Value(MataValue::View(view)) => view_read_dimsel(host, view, rows, cols),
            Node::Value(v) => select_value_dimsel(v, rows, cols),
            Node::Elem(s) => select_value_dimsel(&MataValue::structure(s.clone()), rows, cols),
        }
    }

    pub(super) fn write_place(
        &mut self,
        host: &mut dyn MataHost,
        place: &Place,
        value: MataValue,
    ) -> MataResult<()> {
        self.write_place_with_validated_bounds(host, place, (usize::MAX, usize::MAX), value)
    }

    pub(super) fn write_place_with_validated_bounds(
        &mut self,
        host: &mut dyn MataHost,
        place: &Place,
        validated_dims: (usize, usize),
        mut value: MataValue,
    ) -> MataResult<()> {
        let Some((rows, cols)) = &place.index else {
            // Black-box Stata 19.5: after `*q = deriv_init()` with `q = &D[2]`, `*q` is the new handle and
            // `D[2]` the old one. Here both would be the new one.
            if let Ok(Node::Elem(s)) = self.loc_node(&place.loc)
                && s.type_name() == crate::stdlib::DERIV_HANDLE
                && !place.loc.path.is_empty()
            {
                crate::stdlib::refuse_handle_copy(s)?;
            }
            return self.loc_write(&place.loc, value);
        };
        let (rows_val, cols_val) = validated_dims;
        // Subscripted assignment: through a view, or in place.
        if let Node::Value(MataValue::View(view)) = self.loc_node(&place.loc)? {
            let view = view.clone();
            return view_write_dimsel(host, &view, rows, cols, &value);
        }
        if !self.has_live_member_refs() {
            return match self.loc_node_mut(&place.loc)? {
                NodeMut::Value(target) => {
                    crate::fast_ir::assign_elements_dimsel_with_validated_bounds(
                        target, rows, rows_val, cols, cols_val, value,
                    )
                }
                NodeMut::Elem(s) => {
                    let mut whole = MataValue::structure(s.clone());
                    crate::fast_ir::assign_elements_dimsel_with_validated_bounds(
                        &mut whole, rows, rows_val, cols, cols_val, value,
                    )?;
                    if let MataValue::Struct(m) = whole {
                        *s = m.as_slice()[0].clone();
                    }
                    Ok(())
                }
            };
        }
        // Preflight bounds, conformability, types, and fallible CoW detachment BEFORE detaching
        // live member-argument aliases so any error (`r(3900)`, `r(3200)`, `r(3250)`, `r(3301)`)
        // leaves all aliases intact.
        let will_overwrite_struct = match self.loc_node_mut(&place.loc)? {
            NodeMut::Value(target) => preflight_struct_subassign(target, rows, cols, &value)?,
            NodeMut::Elem(_) => {
                crate::fast_ir::validate_dimsel_with_hint(rows, 1, rows_val, "row")?;
                crate::fast_ir::validate_dimsel_with_hint(cols, 1, cols_val, "column")?;
                let (nr, nc) = crate::fast_ir::check_assigned_shape(rows, cols, (1, 1), &value)?;
                matches!(&value, MataValue::Struct(_)) && nr > 0 && nc > 0
            }
        };
        if will_overwrite_struct {
            self.detach_member_args_for_struct_subassign(&place.loc, rows, cols, &value)?;
            self.prepare_struct_copy(&mut value)?;
        }
        match self.loc_node_mut(&place.loc)? {
            NodeMut::Value(target) => crate::fast_ir::assign_elements_dimsel_with_validated_bounds(
                target, rows, rows_val, cols, cols_val, value,
            ),
            NodeMut::Elem(s) => {
                let mut whole = MataValue::structure(s.clone());
                crate::fast_ir::assign_elements_dimsel_with_validated_bounds(
                    &mut whole, rows, rows_val, cols, cols_val, value,
                )?;
                if let MataValue::Struct(m) = whole {
                    *s = m.as_slice()[0].clone();
                }
                Ok(())
            }
        }
    }

    fn assign(
        &mut self,
        host: &mut dyn MataHost,
        target: &Lvalue,
        from: &Expr,
        value: MataValue,
    ) -> MataResult<Place> {
        let place = self.resolve_place(host, target)?;
        self.assign_at(host, place, target, from, value)
    }

    /// Black-box Stata 19.5: the class variable at `loc` gets new instances from `s = s` and from any
    /// other expression of a declared class.
    pub(super) fn renew_class_instances(&mut self, loc: &Loc, value: &MataValue) -> MataResult<()> {
        if let MataValue::Struct(new) = value
            && new.as_slice().first().is_some_and(MataStruct::is_class)
            && let Node::Value(MataValue::Struct(old)) = self.loc_node(loc)?
            && old.same_struct_storage(new)
        {
            let (canon, _) = self.canonicalize_loc(loc)?;
            self.detach_member_args_for_loc(&canon)?;
        }
        Ok(())
    }

    /// [`Self::assign`], where `place` is what `target` stands for.
    fn assign_at(
        &mut self,
        host: &mut dyn MataHost,
        place: Place,
        target: &Lvalue,
        from: &Expr,
        value: MataValue,
    ) -> MataResult<Place> {
        // The result of a function and an untyped `*p` are the variable itself.
        if self.has_live_member_refs()
            && matches!(target.kind, LvalueKind::Var(_))
            && !matches!(from.kind, ExprKind::Call { .. })
            && self.static_nominal_of(from).is_some()
        {
            self.renew_class_instances(&place.loc, &value)?;
        }
        let by_pointer = matches!(target.kind, LvalueKind::Deref(_));
        if place.index.is_some()
            || !self.write_stored(&place.loc, &value, is_stored(from), by_pointer)?
        {
            self.write_place(host, &place, value)?;
        }
        Ok(place)
    }
}

/// Whether `y` is a variable, a field, `*p`, an assignment, or `c ? a : b` with two of these. Black-box
/// Stata 19.5: `x = y` then writes into the struct element that the parameter `x` stands for, and so
/// does `*r = y` with `r = &x`. Any other value (`S()`, `t[2]`) moves the variable away from it. `None`:
/// `f(t)` can be `t` itself, and with `c ? t : S()` the branch that is taken decides.
pub(super) fn is_stored(y: &Expr) -> Option<bool> {
    match &y.kind {
        ExprKind::Ident(_) | ExprKind::Member { .. } => Some(true),
        // `a[1, .] = y` has the value `y`, not a part of `a`
        ExprKind::Assign { target, value, .. } => match target.kind {
            LvalueKind::Index { .. } | LvalueKind::Submatrix { .. } => is_stored(value),
            _ => Some(true),
        },
        ExprKind::Unary { op, .. } => Some(*op == UnaryOp::Deref),
        ExprKind::Ternary {
            then_expr,
            else_expr,
            ..
        } => is_stored(then_expr).filter(|y| is_stored(else_expr) == Some(*y)),
        ExprKind::Call { .. } => None,
        _ => Some(false),
    }
}

/// `true` when a condition value holds.
pub(crate) fn cond_value(v: &MataValue) -> MataResult<bool> {
    match v {
        MataValue::RealMatrix(m) if m.is_scalar() => Ok(truth(m.as_slice()[0])),
        MataValue::RealMatrix(_) => Err(scalar_required("condition")),
        // A pointer scalar holds when it is not NULL (`if (pRperp)`).
        MataValue::Pointer(m) if m.is_scalar() => Ok(!m.as_slice()[0].is_null()),
        MataValue::Pointer(_) => Err(scalar_required("condition")),
        other => Err(MataError::type_mismatch(format!(
            "condition of type {}",
            other.type_name()
        ))),
    }
}

fn logical_scalar(v: &MataValue, op: BinaryOp) -> MataResult<bool> {
    match v {
        MataValue::RealMatrix(m) if m.is_scalar() => Ok(truth(m.as_slice()[0])),
        MataValue::Pointer(m) if m.is_scalar() => Ok(!m.as_slice()[0].is_null()),
        MataValue::RealMatrix(_) | MataValue::Pointer(_) => Err(scalar_required(op.symbol())),
        other => Err(MataError::type_mismatch(format!(
            "{} {}",
            other.type_name(),
            op.symbol()
        ))),
    }
}

pub(crate) fn check_static_types_deep(e: &Expr) -> MataResult<()> {
    check_static_types(e)?;
    match &e.kind {
        ExprKind::Binary { lhs, rhs, .. } => {
            check_static_types_deep(lhs)?;
            check_static_types_deep(rhs)
        }
        ExprKind::Unary { operand, .. } => check_static_types_deep(operand),
        ExprKind::Assign { value, .. } => check_static_types_deep(value),
        ExprKind::Call { args, .. } => args.iter().try_for_each(check_static_types_deep),
        ExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            check_static_types_deep(cond)?;
            check_static_types_deep(then_expr)?;
            check_static_types_deep(else_expr)
        }
        _ => Ok(()),
    }
}

fn stmt_has_static_type_err(mut stmt: &Stmt) -> bool {
    loop {
        match &stmt.kind {
            StmtKind::Expr(e) => return check_static_types_deep(e).is_err(),
            StmtKind::Block(b) => return block_has_static_type_err(b),
            StmtKind::If {
                then_branch,
                else_branch,
                ..
            } => {
                if stmt_has_static_type_err(then_branch) {
                    return true;
                }
                match else_branch.as_deref() {
                    Some(eb) => stmt = eb,
                    None => return false,
                }
            }
            StmtKind::While { body, .. }
            | StmtKind::DoWhile { body, .. }
            | StmtKind::For { body, .. } => stmt = body,
            StmtKind::Decl(_)
            | StmtKind::Return(_)
            | StmtKind::Break
            | StmtKind::Continue
            | StmtKind::Goto(_)
            | StmtKind::Label(_)
            | StmtKind::Pragma { .. }
            | StmtKind::Version(_)
            | StmtKind::Empty => return false,
        }
    }
}

fn block_has_static_type_err(block: &Block) -> bool {
    block.stmts.iter().any(stmt_has_static_type_err)
}

/// Zero-alloc ascending integer range shortcut shared by AST (`index_list`) and Bytecode
/// (`eval_dim_sel`). Uses checked count conversion so dimensions >= 2^32 on wasm32 or
/// >= 2^64 on 64-bit never saturate silently.
pub(super) fn try_range_dim_sel(x: MataReal, y: MataReal, dim: usize) -> Option<DimSel> {
    match (x.value(), y.value()) {
        (None, _) | (_, None) => Some(DimSel::All),
        (Some(xf), Some(yf))
            if xf.fract() == 0.0
                && yf.fract() == 0.0
                && xf >= 1.0
                && xf <= yf
                && yf <= dim as f64 =>
        {
            let xu = crate::value::f64_to_count_usize(xf, "range subscript").ok()?;
            let yu = crate::value::f64_to_count_usize(yf, "range subscript").ok()?;
            if xu < 1 || xu > yu || yu > dim {
                None
            } else if xu == yu {
                Some(DimSel::One(xu - 1)) // takes a scalar only, as the index itself does
            } else {
                Some(DimSel::Range(xu - 1, yu))
            }
        }
        _ => None,
    }
}

/// Resolve one subscript value against a dimension into a compact [`DimSel`].
pub(crate) fn dim_sel_from_value(v: &MataValue, dim: usize) -> MataResult<DimSel> {
    let MataValue::RealMatrix(m) = v else {
        return Err(real_required("subscript"));
    };
    if let Some(x) = m.as_scalar_copy() {
        let Some(f) = x.value() else {
            return Ok(DimSel::All);
        };
        let k = f.trunc();
        if k < 1.0 || k > dim as f64 {
            return Err(MataError::IndexOutOfBounds(format!("{k} of {dim}")));
        }
        return Ok(DimSel::One(k as usize - 1));
    }
    if m.rows() > 1 && m.cols() > 1 {
        return Err(MataError::runtime(
            RC_VECTOR_REQUIRED,
            "subscript must be a vector",
        ));
    }
    let mut out = crate::value::alloc_elements(1, m.len())?;
    for x in m.as_slice() {
        let Some(f) = x.value() else {
            return Err(MataError::IndexOutOfBounds("missing subscript".into()));
        };
        let k = f.trunc();
        if k < 1.0 || k > dim as f64 {
            return Err(MataError::IndexOutOfBounds(format!("{k} of {dim}")));
        }
        out.push(k as usize - 1);
    }
    Ok(DimSel::List(out))
}

/// Resolve `[|r1, c1 \ r2, c2|]` corners from an evaluated range matrix.
pub(crate) fn range_indices_from_value(
    v: &MataValue,
    shape: (usize, usize),
) -> MataResult<Selection> {
    let MataValue::RealMatrix(m) = v else {
        return Err(real_required("range subscript"));
    };
    range_indices(m.as_slice(), m.shape(), shape)
}

/// [`range_indices_from_value`] of the row-major `s`, a matrix of shape `range`.
///
/// Black-box StataNow/SE 19.5, every failure `r(3301)`:
/// - 2 x 2 `[|r1, c1 \ r2, c2|]` is a block, 1 x 2 `[|r, c|]` one element, row or column;
/// - 2 x 1 `[|a \ b|]` and 1 x 1 `[|k|]` run along a vector;
/// - a missing corner is the end of its dimension, and so is one strictly between 0 and 1;
/// - an empty matrix has no ranges.
///
/// Never two of `All` and `One`: that is how [`check_assigned_shape`] knows a range.
///
/// [`check_assigned_shape`]: crate::fast_ir::check_assigned_shape
pub(crate) fn range_indices(
    s: &[MataReal],
    range: (usize, usize),
    (rows, cols): (usize, usize),
) -> MataResult<Selection> {
    let invalid = || {
        let (r, c) = range;
        MataError::IndexOutOfBounds(format!("{r} x {c} range of a {rows} x {cols} matrix"))
    };
    let corner = |x: MataReal, dim: usize| match x.value() {
        Some(f) if f >= 1.0 && f.trunc() <= dim as f64 => Ok(Some(f as usize)),
        Some(f) if f <= 0.0 || f >= 1.0 => Err(invalid()),
        _ => Ok(None),
    };
    let span = |from: MataReal, to: MataReal, dim: usize| {
        let (a, b) = (
            corner(from, dim)?.unwrap_or(1),
            corner(to, dim)?.unwrap_or(dim),
        );
        if a > b {
            return Err(invalid());
        }
        Ok(DimSel::Range(a - 1, b))
    };
    if rows == 0 || cols == 0 {
        return Err(invalid());
    }
    match range {
        (2, 2) => Ok((span(s[0], s[2], rows)?, span(s[1], s[3], cols)?)),
        (1, 2) => Ok(match (corner(s[0], rows)?, corner(s[1], cols)?) {
            (Some(r), Some(c)) => (DimSel::Range(r - 1, r), DimSel::Range(c - 1, c)),
            (Some(r), None) => (DimSel::Range(r - 1, r), DimSel::All),
            (None, Some(c)) => (DimSel::All, DimSel::Range(c - 1, c)),
            (None, None) => (DimSel::Range(0, rows), DimSel::All),
        }),
        (1 | 2, 1) if rows == 1 || cols == 1 => {
            let along = span(s[0], s[range.0 - 1], rows.max(cols))?;
            Ok(if cols == 1 {
                (along, DimSel::One(0))
            } else {
                (DimSel::One(0), along)
            })
        }
        _ => Err(invalid()),
    }
}

/// The struct a member read `x.member` addresses. Black-box Stata 19.5: inside a compiled
/// function a member read through a struct VECTOR or matrix addresses its first element
/// (`real scalar f(struct s rowvector sp) return(sp.a)` is `sp[1].a`).
fn struct_scalar<'a>(v: &'a MataValue, what: &str) -> MataResult<&'a MataStruct> {
    match v {
        MataValue::Struct(m) if !m.as_slice().is_empty() => Ok(&m.as_slice()[0]),
        MataValue::Struct(_) => Err(scalar_required(what)),
        other => Err(MataError::type_mismatch(format!(
            "{what}: {} found where struct required",
            other.type_name()
        ))),
    }
}

fn struct_field_ref<'a>(v: &'a MataValue, field: &str) -> MataResult<&'a MataValue> {
    let s = struct_scalar(v, field)?;
    s.field(field)
        .ok_or_else(|| MataError::runtime(3000, format!("{} has no member {field}", s.type_name())))
}

fn struct_field_mut<'a>(v: &'a mut MataValue, field: &str) -> MataResult<&'a mut MataValue> {
    let found = v.type_name();
    let MataValue::Struct(m) = v else {
        return Err(MataError::type_mismatch(format!(
            "{field}: {found} found where struct required"
        )));
    };
    // As for reads ([`struct_scalar`]), a member write through a struct vector or matrix
    // addresses its first element (black-box Stata 19.5: `sv.M[2,] = x` in a function).
    if m.as_slice().is_empty() {
        return Err(scalar_required(field));
    }
    let s = &mut m.try_make_mut()?[0];
    let tn = s.type_name().to_string();
    s.try_field_mut(field)?
        .ok_or_else(|| MataError::runtime(3000, format!("{tn} has no member {field}")))
}

fn struct_field(v: &MataValue, field: &str) -> MataResult<MataValue> {
    Ok(struct_field_ref(v, field)?.clone())
}

/// Check a pre-existing global against an `external [ty] name` declaration, matching
/// StataNow/SE 19.5: organization contracts (`scalar`/`vector`/`rowvector`/`colvector`) are
/// checked BEFORE element types (except `AssocArray` which skips org checks), and then element
/// type is enforced (`real`/`complex`/`numeric` require matching element types; `string` rejects
/// only `real` globals; `pointer`/`struct`/`class`/`transmorphic` accept any element type).
fn check_external_declared(ty: &TypeSpec, v: &MataValue, name: &str) -> MataResult<()> {
    if !matches!(v, MataValue::AssocArray(_)) {
        let (r, c) = v.shape();
        match ty.orgtype {
            Some(OrgType::Scalar) if (r, c) != (1, 1) => return Err(scalar_required(name)),
            Some(OrgType::RowVector) if r != 1 => {
                return Err(MataError::runtime(
                    RC_ROWVECTOR_REQUIRED,
                    format!("{name}: rowvector required"),
                ));
            }
            Some(OrgType::ColVector) if c != 1 => {
                return Err(MataError::runtime(
                    RC_COLVECTOR_REQUIRED,
                    format!("{name}: colvector required"),
                ));
            }
            Some(OrgType::Vector) if r != 1 && c != 1 => {
                return Err(MataError::runtime(
                    RC_VECTOR_REQUIRED,
                    format!("{name}: vector required"),
                ));
            }
            _ => {}
        }
    }
    let v_el = match v {
        MataValue::View(view) => match view.kind() {
            ViewKind::Numeric => "real",
            ViewKind::String => "string",
        },
        other => eltype_name(other),
    };
    match &ty.eltype {
        Some(ElType::Real) if v_el != "real" => return Err(real_required(name)),
        Some(ElType::Complex) if v_el != "complex" => {
            return Err(MataError::TypeMismatch {
                rc: 3252,
                message: format!("{name}: noncomplex found where complex required"),
            });
        }
        Some(ElType::Numeric) if v_el != "real" && v_el != "complex" => {
            return Err(MataError::TypeMismatch {
                rc: 3251,
                message: format!("{name}: nonnumeric found where numeric required"),
            });
        }
        Some(ElType::String) if v_el == "real" => return Err(string_required(name)),
        _ => {}
    }
    Ok(())
}

/// Check a value against a declared parameter type.
fn check_declared(ty: &TypeSpec, v: &MataValue, name: &str) -> MataResult<()> {
    let v_el = match v {
        MataValue::View(view) => match view.kind() {
            ViewKind::Numeric => "real",
            ViewKind::String => "string",
        },
        other => eltype_name(other),
    };
    match &ty.eltype {
        Some(ElType::Real) if v_el != "real" => return Err(real_required(name)),
        Some(ElType::Numeric) if v_el != "real" && v_el != "complex" => {
            return Err(MataError::TypeMismatch {
                rc: 3251,
                message: format!("{name}: nonnumeric found where numeric required"),
            });
        }
        Some(ElType::String) if v_el != "string" => return Err(string_required(name)),
        Some(ElType::Pointer(_)) if v_el != "pointer" => {
            return Err(MataError::TypeMismatch {
                rc: RC_POINTER_REQUIRED,
                message: format!("{name}: nonpointer found where pointer required"),
            });
        }
        _ => {}
    }
    if matches!(v, MataValue::AssocArray(_)) {
        return Ok(());
    }
    // Organization contracts (checked after the element type, as Stata does). `0 x 1` is a
    // column vector and `1 x 0` a row vector; `0 x 0` is neither.
    let (r, c) = v.shape();
    match ty.orgtype {
        Some(OrgType::Scalar) if (r, c) != (1, 1) => Err(scalar_required(name)),
        Some(OrgType::RowVector) if r != 1 => Err(MataError::runtime(
            RC_ROWVECTOR_REQUIRED,
            format!("{name}: rowvector required"),
        )),
        Some(OrgType::ColVector) if c != 1 => Err(MataError::runtime(
            RC_COLVECTOR_REQUIRED,
            format!("{name}: colvector required"),
        )),
        Some(OrgType::Vector) if r != 1 && c != 1 => Err(MataError::runtime(
            RC_VECTOR_REQUIRED,
            format!("{name}: vector required"),
        )),
        _ => Ok(()),
    }
}

fn type_text(ty: &TypeSpec) -> String {
    let el = match &ty.eltype {
        None => "transmorphic".to_string(),
        Some(ElType::Transmorphic) => "transmorphic".into(),
        Some(ElType::Numeric) => "numeric".into(),
        Some(ElType::Real) => "real".into(),
        Some(ElType::Complex) => "complex".into(),
        Some(ElType::String) => "string".into(),
        Some(ElType::Void) => return "void".into(),
        Some(ElType::Pointer(_)) => "pointer".into(),
        Some(ElType::Struct(n)) => format!("struct {}", n.name),
        Some(ElType::Class(n)) => format!("class {}", n.name),
    };
    let org = ty.orgtype.map_or("matrix", OrgType::keyword);
    format!("{el} {org}")
}

fn report_error(host: &mut dyn MataHost, err: &MataError) {
    host.write_error(&format!("{}\n", err));
}

// ---------------------------------------------------------------------------------------------
// Binary operators
// ---------------------------------------------------------------------------------------------

fn compare_reals(op: BinaryOp, a: MataReal, b: MataReal) -> bool {
    use std::cmp::Ordering::*;
    let ord = a.stata_cmp(b);
    match op {
        BinaryOp::Eq | BinaryOp::ColonEq => ord == Equal,
        BinaryOp::Ne | BinaryOp::ColonNe => ord != Equal,
        BinaryOp::Lt | BinaryOp::ColonLt => ord == Less,
        BinaryOp::Le | BinaryOp::ColonLe => ord != Greater,
        BinaryOp::Gt | BinaryOp::ColonGt => ord == Greater,
        BinaryOp::Ge | BinaryOp::ColonGe => ord != Less,
        _ => false,
    }
}

fn compare_strings(op: BinaryOp, a: &MataString, b: &MataString) -> bool {
    use std::cmp::Ordering::*;
    let ord = a.as_bytes().cmp(b.as_bytes());
    match op {
        BinaryOp::Eq | BinaryOp::ColonEq => ord == Equal,
        BinaryOp::Ne | BinaryOp::ColonNe => ord != Equal,
        BinaryOp::Lt | BinaryOp::ColonLt => ord == Less,
        BinaryOp::Le | BinaryOp::ColonLe => ord != Greater,
        BinaryOp::Gt | BinaryOp::ColonGt => ord == Greater,
        BinaryOp::Ge | BinaryOp::ColonGe => ord != Less,
        _ => false,
    }
}

fn complex_eq(a: &MataComplex, b: &MataComplex) -> bool {
    a.re.stata_cmp(b.re) == std::cmp::Ordering::Equal
        && a.im.stata_cmp(b.im) == std::cmp::Ordering::Equal
}

fn complex_abs_real(z: &MataComplex) -> MataReal {
    match (z.re.value(), z.im.value()) {
        (Some(re), Some(im)) => MataReal::new(re.hypot(im)),
        _ => MataReal::MISSING,
    }
}

/// Whole-matrix comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`).
fn whole_compare(op: BinaryOp, a: &MataValue, b: &MataValue) -> MataResult<MataValue> {
    let is_eq = matches!(op, BinaryOp::Eq | BinaryOp::Ne);
    if is_eq {
        let equal = a.shape() == b.shape()
            && match (a, b) {
                (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => x
                    .as_slice()
                    .iter()
                    .zip(y.as_slice())
                    .all(|(p, q)| p.stata_cmp(*q) == std::cmp::Ordering::Equal),
                (MataValue::StringMatrix(x), MataValue::StringMatrix(y)) => x == y,
                (MataValue::Pointer(x), MataValue::Pointer(y)) => x == y,
                (MataValue::ComplexMatrix(x), MataValue::ComplexMatrix(y)) => x
                    .as_slice()
                    .iter()
                    .zip(y.as_slice())
                    .all(|(p, q)| complex_eq(p, q)),
                (MataValue::RealMatrix(x), MataValue::ComplexMatrix(y)) => x
                    .as_slice()
                    .iter()
                    .zip(y.as_slice())
                    .all(|(p, q)| complex_eq(&MataComplex::from_real(*p), q)),
                (MataValue::ComplexMatrix(x), MataValue::RealMatrix(y)) => x
                    .as_slice()
                    .iter()
                    .zip(y.as_slice())
                    .all(|(p, q)| complex_eq(p, &MataComplex::from_real(*q))),
                (MataValue::Struct(x), MataValue::Struct(y)) => x == y,
                // Values of different element types are never equal (`"a" == 1` is 0).
                _ => false,
            };
        return Ok(bool_value(if op == BinaryOp::Eq { equal } else { !equal }));
    }
    // Black-box StataNow/SE 19.5: relational `<`, `<=`, `>`, `>=` require identical dimensions
    // (checked before element type: `(1,2) < "a"` and `1 <= J(0,0,.)` are both `r(3200)`).
    if a.shape() != b.shape() {
        let ((ar, ac), (br, bc)) = (a.shape(), b.shape());
        return Err(conformability(format!(
            "{ar} x {ac} {} {br} x {bc}",
            op.symbol()
        )));
    }
    let empty_holds = matches!(op, BinaryOp::Le | BinaryOp::Ge);
    let holds = match (a, b) {
        (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => {
            if let (Some(p), Some(q)) = (x.as_scalar_copy(), y.as_scalar_copy()) {
                compare_reals(op, p, q)
            } else if x.is_empty() {
                empty_holds
            } else {
                x.as_slice()
                    .iter()
                    .zip(y.as_slice())
                    .all(|(p, q)| compare_reals(op, *p, *q))
            }
        }
        (MataValue::StringMatrix(x), MataValue::StringMatrix(y)) => {
            if x.is_empty() {
                empty_holds
            } else {
                x.as_slice()
                    .iter()
                    .zip(y.as_slice())
                    .all(|(p, q)| compare_strings(op, p, q))
            }
        }
        (MataValue::ComplexMatrix(x), MataValue::ComplexMatrix(y)) => {
            if x.is_empty() {
                empty_holds
            } else {
                x.as_slice()
                    .iter()
                    .zip(y.as_slice())
                    .all(|(p, q)| compare_reals(op, complex_abs_real(p), complex_abs_real(q)))
            }
        }
        (MataValue::ComplexMatrix(x), MataValue::RealMatrix(y)) => {
            if x.is_empty() {
                empty_holds
            } else {
                x.as_slice().iter().zip(y.as_slice()).all(|(p, q)| {
                    compare_reals(
                        op,
                        complex_abs_real(p),
                        q.value()
                            .map_or(MataReal::MISSING, |r| MataReal::new(r.abs())),
                    )
                })
            }
        }
        (MataValue::RealMatrix(x), MataValue::ComplexMatrix(y)) => {
            if x.is_empty() {
                empty_holds
            } else {
                x.as_slice().iter().zip(y.as_slice()).all(|(p, q)| {
                    compare_reals(
                        op,
                        p.value()
                            .map_or(MataReal::MISSING, |r| MataReal::new(r.abs())),
                        complex_abs_real(q),
                    )
                })
            }
        }
        (MataValue::Pointer(_), MataValue::Pointer(_)) => {
            return Err(MataError::runtime(
                3012,
                format!(
                    "pointer {} pointer: invalid operation on pointers",
                    op.symbol()
                ),
            ));
        }
        _ => {
            return Err(MataError::type_mismatch(format!(
                "{} {} {}",
                a.type_name(),
                op.symbol(),
                b.type_name()
            )));
        }
    };
    Ok(bool_value(holds))
}

/// Specialized SIMD-friendly elementwise comparison of two [`RealMatrix`] values.
/// Sound because [`MataReal`] never holds NaN and encodes `. < .a < ... < .z` strictly above
/// `MAX_MATA_DOUBLE`, so raw IEEE-754 `<`/`<=`/`>`/`>=`/`==`/`!=` match [`MataReal::stata_cmp`].
fn colon_compare_reals(op: BinaryOp, x: &RealMatrix, y: &RealMatrix) -> MataResult<RealMatrix> {
    #[inline(always)]
    fn run(
        x: &RealMatrix,
        y: &RealMatrix,
        cmp: impl Fn(f64, f64) -> bool,
    ) -> MataResult<RealMatrix> {
        let sx = x.shape();
        let sy = y.shape();
        let (rows, cols) = colon_shape(sx, sy)?;
        if rows == 0 || cols == 0 {
            return Matrix::empty(rows, cols);
        }
        let xs = x.as_slice();
        let ys = y.as_slice();
        if rows == 1 && cols == 1 {
            return Ok(Matrix::scalar(real_bool(cmp(
                xs[0].to_stata_double(),
                ys[0].to_stata_double(),
            ))));
        }
        let mut out = crate::value::alloc_filled(rows, cols, MataReal::ZERO)?;
        if sx == sy {
            for ((dst, &a), &b) in out.iter_mut().zip(xs).zip(ys) {
                *dst = if cmp(a.to_stata_double(), b.to_stata_double()) {
                    MataReal::ONE
                } else {
                    MataReal::ZERO
                };
            }
        } else if sx == (1, 1) {
            let a = xs[0].to_stata_double();
            for (dst, &b) in out.iter_mut().zip(ys) {
                *dst = if cmp(a, b.to_stata_double()) {
                    MataReal::ONE
                } else {
                    MataReal::ZERO
                };
            }
        } else if sy == (1, 1) {
            let b = ys[0].to_stata_double();
            for (dst, &a) in out.iter_mut().zip(xs) {
                *dst = if cmp(a.to_stata_double(), b) {
                    MataReal::ONE
                } else {
                    MataReal::ZERO
                };
            }
        } else if sx.0 == 1 {
            for (out_row, y_row) in out.chunks_exact_mut(cols).zip(ys.chunks_exact(cols)) {
                for ((dst, &a), &b) in out_row.iter_mut().zip(xs).zip(y_row) {
                    *dst = if cmp(a.to_stata_double(), b.to_stata_double()) {
                        MataReal::ONE
                    } else {
                        MataReal::ZERO
                    };
                }
            }
        } else if sy.0 == 1 {
            for (out_row, x_row) in out.chunks_exact_mut(cols).zip(xs.chunks_exact(cols)) {
                for ((dst, &a), &b) in out_row.iter_mut().zip(x_row).zip(ys) {
                    *dst = if cmp(a.to_stata_double(), b.to_stata_double()) {
                        MataReal::ONE
                    } else {
                        MataReal::ZERO
                    };
                }
            }
        } else if sx.1 == 1 {
            for ((out_row, &a_cell), y_row) in out
                .chunks_exact_mut(cols)
                .zip(xs)
                .zip(ys.chunks_exact(cols))
            {
                let a = a_cell.to_stata_double();
                for (dst, &b) in out_row.iter_mut().zip(y_row) {
                    *dst = if cmp(a, b.to_stata_double()) {
                        MataReal::ONE
                    } else {
                        MataReal::ZERO
                    };
                }
            }
        } else {
            for ((out_row, x_row), &b_cell) in out
                .chunks_exact_mut(cols)
                .zip(xs.chunks_exact(cols))
                .zip(ys)
            {
                let b = b_cell.to_stata_double();
                for (dst, &a) in out_row.iter_mut().zip(x_row) {
                    *dst = if cmp(a.to_stata_double(), b) {
                        MataReal::ONE
                    } else {
                        MataReal::ZERO
                    };
                }
            }
        }
        Matrix::from_vec(rows, cols, out)
    }
    match op {
        BinaryOp::ColonEq => run(x, y, |a, b| a == b),
        BinaryOp::ColonNe => run(x, y, |a, b| a != b),
        BinaryOp::ColonLt => run(x, y, |a, b| a < b),
        BinaryOp::ColonLe => run(x, y, |a, b| a <= b),
        BinaryOp::ColonGt => run(x, y, |a, b| a > b),
        BinaryOp::ColonGe => run(x, y, |a, b| a >= b),
        _ => unreachable!("colon_compare_reals only handles colon comparisons"),
    }
}

fn colon_compare(
    op: BinaryOp,
    a: &MataValue,
    b: &MataValue,
    use_simd: bool,
    scratch: Option<&mut crate::scratch_pool::ScratchPool>,
) -> MataResult<(MataValue, bool)> {
    let mut used_simd = false;
    let m: RealMatrix = match (a, b) {
        (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => {
            if use_simd {
                let cmp_op = match op {
                    BinaryOp::ColonEq => crate::simd_kernels::SimdCmpOp::Eq,
                    BinaryOp::ColonNe => crate::simd_kernels::SimdCmpOp::Ne,
                    BinaryOp::ColonLt => crate::simd_kernels::SimdCmpOp::Lt,
                    BinaryOp::ColonLe => crate::simd_kernels::SimdCmpOp::Le,
                    BinaryOp::ColonGt => crate::simd_kernels::SimdCmpOp::Gt,
                    BinaryOp::ColonGe => crate::simd_kernels::SimdCmpOp::Ge,
                    _ => unreachable!("colon_compare only handles colon comparisons"),
                };
                let (out, did_simd) =
                    crate::simd_kernels::colon_compare_simd_with_scratch(cmp_op, x, y, scratch)?;
                used_simd = did_simd;
                out
            } else {
                colon_compare_reals(op, x, y)?
            }
        }
        (MataValue::StringMatrix(x), MataValue::StringMatrix(y)) => {
            colon_map(x, y, |p, q| real_bool(compare_strings(op, p, q)))?
        }
        (MataValue::Pointer(x), MataValue::Pointer(y))
            if matches!(op, BinaryOp::ColonEq | BinaryOp::ColonNe) =>
        {
            colon_map(x, y, |p, q| {
                real_bool((p == q) == (op == BinaryOp::ColonEq))
            })?
        }
        (
            MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_),
            MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_),
        ) if matches!(op, BinaryOp::ColonEq | BinaryOp::ColonNe) => {
            let x = try_complex_of(a)?.expect("numeric");
            let y = try_complex_of(b)?.expect("numeric");
            colon_map(&x, &y, |p, q| {
                real_bool(complex_eq(p, q) == (op == BinaryOp::ColonEq))
            })?
        }
        _ if !matches!(op, BinaryOp::ColonEq | BinaryOp::ColonNe) => {
            return Err(real_required(op.symbol()));
        }
        _ => {
            return Err(MataError::type_mismatch(format!(
                "{} {} {}",
                a.type_name(),
                op.symbol(),
                b.type_name()
            )));
        }
    };
    Ok((MataValue::RealMatrix(m), used_simd))
}

fn range_values(a: &MataValue, b: &MataValue) -> MataResult<Vec<MataReal>> {
    let (Some(x), Some(y)) = (a.as_real_scalar(), b.as_real_scalar()) else {
        if !matches!(a, MataValue::RealMatrix(_)) || !matches!(b, MataValue::RealMatrix(_)) {
            return Err(real_required("range"));
        }
        return Err(scalar_required("range"));
    };
    // A missing endpoint makes the range the missing scalar: `1...` (`1 .. .`) is `.`, which
    // as a subscript selects every row or column (`x[1...,1]` is `x[.,1]`; black-box verified
    // against Stata 19.5).
    let (Some(x), Some(y)) = (x.value(), y.value()) else {
        return Ok(vec![MataReal::MISSING]);
    };
    // Black-box verified against live StataNow/SE 19.5: Mata's `a..b` / `a::b` emits exactly
    // `floor(|b - a|) + 1` elements `x ± step` (so `cols(0.4..1.4) == 1`, `rows((-0.4)::(-1.4)) == 1`,
    // `cols(0.15..1.15) == 1`, `sum((11,22,33)[1, 1.3..2.3]) == 11`, `cols(0.1..1.1) == 2`,
    // `cols((-0.7)..0.3) == 2` with element 2 = `-0.7 + 1.0`, and `cols(0.3..(-0.7)) == 2`).
    let span = (y - x).abs();
    if !span.is_finite() {
        return Err(MataError::runtime(3900, "range: out of memory"));
    }
    let est = crate::value::f64_to_count_usize(span.floor(), "range")?
        .checked_add(1)
        .ok_or_else(|| MataError::runtime(3900, "range: out of memory"))?;
    let mut out = crate::value::alloc_elements(1, est)?;
    if x <= y {
        for step in 0..est {
            out.push(MataReal::new(x + (step as f64)));
        }
    } else {
        for step in 0..est {
            out.push(MataReal::new(x - (step as f64)));
        }
    }
    Ok(out)
}

/// Fast scalar binary op on two [`MataReal`]s. Returns `None` for joins/ranges/kron
/// which must construct matrices.
#[inline]
pub(crate) fn scalar_binary_real(op: BinaryOp, x: MataReal, y: MataReal) -> Option<MataReal> {
    use BinaryOp as B;
    Some(match op {
        B::Add | B::ColonAdd => arith(x, y, |s, t| s + t),
        B::Sub | B::ColonSub => arith(x, y, |s, t| s - t),
        B::Mul | B::ColonMul => arith(x, y, |s, t| s * t),
        B::Div | B::ColonDiv => arith(x, y, |s, t| if t == 0.0 { f64::NAN } else { s / t }),
        B::Pow | B::ColonPow => arith(x, y, crate::vmath::power),
        B::Eq
        | B::Ne
        | B::Lt
        | B::Le
        | B::Gt
        | B::Ge
        | B::ColonEq
        | B::ColonNe
        | B::ColonLt
        | B::ColonLe
        | B::ColonGt
        | B::ColonGe => real_bool(compare_reals(op, x, y)),
        B::And | B::ColonAnd => real_bool(truth(x) && truth(y)),
        B::Or | B::ColonOr => real_bool(truth(x) || truth(y)),
        B::Kron => arith(x, y, |s, t| s * t),
        B::ColJoin | B::RowJoin | B::RowRange | B::ColRange => return None,
    })
}

/// Counter-tracked binary operator for unit-test reference comparisons (`use_opt = false`
/// exercises the scalar reference path).
#[cfg(test)]
pub(crate) fn binary_op_with_opt(
    op: BinaryOp,
    a: MataValue,
    b: MataValue,
    use_opt: bool,
) -> MataResult<(MataValue, bool, bool)> {
    let (res, qw, simd, _) = binary_op_inner(op, a, b, use_opt, None, usize::MAX)?;
    Ok((res, qw, simd))
}

#[inline]
fn recycle_real_matrix_within_budget(
    pool: &mut crate::scratch_pool::ScratchPool,
    budget: usize,
    m: RealMatrix,
) {
    if budget >= crate::scratch_pool::MAX_SCRATCH_BYTES {
        pool.recycle_real_matrix(m);
    } else if let Some(v) = m.try_into_unique_vec() {
        let cap_bytes = v.capacity().saturating_mul(std::mem::size_of::<MataReal>());
        if pool.retained_bytes().saturating_add(cap_bytes) <= budget {
            pool.recycle_vec(v);
        }
    }
}

#[inline]
fn conservative_simd_scratch_fits(
    pool: &crate::scratch_pool::ScratchPool,
    budget: usize,
    x: &RealMatrix,
    y: &RealMatrix,
) -> bool {
    if budget >= crate::scratch_pool::MAX_SCRATCH_BYTES {
        return true;
    }
    // `take_reals` / `Vec` growth can hand out capacity up to `2 * len` (at least 64 reals).
    let cap_est = |m: &RealMatrix| {
        if m.len() <= 1 {
            0usize
        } else {
            m.len()
                .saturating_mul(2)
                .max(64)
                .saturating_mul(std::mem::size_of::<MataReal>())
        }
    };
    pool.retained_bytes()
        .saturating_add(cap_est(x))
        .saturating_add(cap_est(y))
        <= budget
}

/// Binary operator with optional VM-wide bounded scratch recycling and exact per-worker byte cap.
pub(crate) fn binary_op_detailed_with_scratch_budget(
    op: BinaryOp,
    a: MataValue,
    b: MataValue,
    scratch: Option<&mut crate::scratch_pool::ScratchPool>,
    scratch_budget: usize,
) -> MataResult<(MataValue, bool, bool, Option<bool>)> {
    binary_op_inner(op, a, b, true, scratch, scratch_budget)
}

fn binary_op_inner(
    op: BinaryOp,
    a: MataValue,
    b: MataValue,
    use_opt: bool,
    mut scratch: Option<&mut crate::scratch_pool::ScratchPool>,
    scratch_budget: usize,
) -> MataResult<(MataValue, bool, bool, Option<bool>)> {
    use BinaryOp as B;
    // Ultra-fast scalar-real path (zero heap allocation, zero shape-check branches).
    if let (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) = (&a, &b)
        && let (Some(xv), Some(yv)) = (x.as_scalar_copy(), y.as_scalar_copy())
        && let Some(res) = scalar_binary_real(op, xv, yv)
    {
        return Ok((
            MataValue::RealMatrix(Matrix::scalar(res)),
            false,
            false,
            None,
        ));
    }
    // A void operand is a 0 x 0 real matrix (Stata 19.5: `vf() + 1` is r(3200)).
    let void_as_empty = |v: MataValue| -> MataResult<MataValue> {
        match v {
            MataValue::Void => Ok(MataValue::RealMatrix(Matrix::empty(0, 0)?)),
            v => Ok(v),
        }
    };
    let (a, b) = (void_as_empty(a)?, void_as_empty(b)?);
    let plain = |v: MataResult<MataValue>| v.map(|val| (val, false, false, None));
    match op {
        B::ColJoin | B::RowJoin => plain(match (a, b) {
            (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => {
                join_reals(x, y, op == B::ColJoin, scratch, scratch_budget)
                    .map(MataValue::RealMatrix)
            }
            (mut a, b) => {
                let horizontal = op == B::ColJoin;
                if try_append_value(&mut a, &b, horizontal)? {
                    Ok(a)
                } else {
                    join_values(&a, &b, horizontal)
                }
            }
        }),
        B::RowRange => plain(Ok(MataValue::RealMatrix(Matrix::row_vector(range_values(
            &a, &b,
        )?)))),
        B::ColRange => plain(Ok(MataValue::RealMatrix(Matrix::col_vector(range_values(
            &a, &b,
        )?)))),
        B::Eq | B::Ne | B::Lt | B::Le | B::Gt | B::Ge => plain(whole_compare(op, &a, &b)),
        B::ColonEq | B::ColonNe | B::ColonLt | B::ColonLe | B::ColonGt | B::ColonGe => {
            let (v, used_simd) = colon_compare(op, &a, &b, use_opt, scratch.as_deref_mut())?;
            if let Some(pool) = scratch {
                if let MataValue::RealMatrix(m) = a {
                    recycle_real_matrix_within_budget(pool, scratch_budget, m);
                }
                if let MataValue::RealMatrix(m) = b {
                    recycle_real_matrix_within_budget(pool, scratch_budget, m);
                }
            }
            Ok((v, false, used_simd, None))
        }
        B::And | B::Or => {
            let x = logical_scalar(&a, op)?;
            let y = logical_scalar(&b, op)?;
            plain(Ok(bool_value(if op == B::And { x && y } else { x || y })))
        }
        B::ColonAnd | B::ColonOr => match (&a, &b) {
            (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => {
                plain(Ok(MataValue::RealMatrix(colon_map(x, y, |p, q| {
                    real_bool(if op == B::ColonAnd {
                        truth(*p) && truth(*q)
                    } else {
                        truth(*p) || truth(*q)
                    })
                })?)))
            }
            _ => Err(real_required(op.symbol())),
        },
        B::Add | B::Sub | B::ColonAdd | B::ColonSub => {
            let colon = matches!(op, B::ColonAdd | B::ColonSub);
            let sub = matches!(op, B::Sub | B::ColonSub);
            match (a, b) {
                (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => {
                    if !colon && x.shape() != y.shape() {
                        return Err(conformability(format!(
                            "{} x {} {} {} x {}",
                            x.rows(),
                            x.cols(),
                            op.symbol(),
                            y.rows(),
                            y.cols()
                        )));
                    }
                    if use_opt && !x.has_missing() && !y.has_missing() {
                        let simd_op = if sub {
                            crate::simd_kernels::SimdBinOp::Sub
                        } else {
                            crate::simd_kernels::SimdBinOp::Add
                        };
                        let simd_scratch = scratch.filter(|pool| {
                            conservative_simd_scratch_fits(pool, scratch_budget, &x, &y)
                        });
                        let (m, used_simd, cow_reused) =
                            crate::simd_kernels::elementwise_binop_owned_tracked_with_scratch(
                                x,
                                y,
                                simd_op,
                                simd_scratch,
                            )?;
                        return Ok((MataValue::RealMatrix(m), false, used_simd, cow_reused));
                    }
                    if x.shape() == y.shape() {
                        let cow_reused = if !x.is_scalar() && !x.is_empty() {
                            Some(x.is_unique_dense())
                        } else {
                            None
                        };
                        let finite = x.as_slice().iter().all(|v| !v.is_missing())
                            && y.as_slice().iter().all(|v| !v.is_missing());
                        let m = if finite {
                            if sub {
                                x.try_zip_map_owned(&y, |p, q| {
                                    MataReal::new(p.to_stata_double() - q.to_stata_double())
                                })?
                            } else {
                                x.try_zip_map_owned(&y, |p, q| {
                                    MataReal::new(p.to_stata_double() + q.to_stata_double())
                                })?
                            }
                        } else if sub {
                            x.try_zip_map_owned(&y, |p, q| arith(p, *q, |s, t| s - t))?
                        } else {
                            x.try_zip_map_owned(&y, |p, q| arith(p, *q, |s, t| s + t))?
                        };
                        return Ok((MataValue::RealMatrix(m), false, false, cow_reused));
                    }
                    let f = |p: &MataReal, q: &MataReal| {
                        if sub {
                            arith(*p, *q, |s, t| s - t)
                        } else {
                            arith(*p, *q, |s, t| s + t)
                        }
                    };
                    let m = if colon {
                        colon_map(&x, &y, f)?
                    } else {
                        same_shape_map(&x, &y, false, op.symbol(), f)?
                    };
                    let cow_reused = (!m.is_scalar() && !m.is_empty()).then_some(false);
                    Ok((MataValue::RealMatrix(m), false, false, cow_reused))
                }
                (MataValue::StringMatrix(x), MataValue::StringMatrix(y)) if !sub => {
                    let f = |p: &MataString, q: &MataString| -> MataResult<MataString> {
                        let mut joined = p.clone();
                        joined.try_push_bytes(q.as_bytes())?;
                        Ok(joined)
                    };
                    let m = if colon {
                        try_colon_map(&x, &y, f)?
                    } else {
                        try_same_shape_map(&x, &y, false, op.symbol(), f)?
                    };
                    plain(Ok(MataValue::StringMatrix(m)))
                }
                (
                    a @ (MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_)),
                    b @ (MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_)),
                ) => {
                    let x = try_complex_of(&a)?.expect("numeric");
                    let y = try_complex_of(&b)?.expect("numeric");
                    let f = |p: &MataComplex, q: &MataComplex| {
                        if sub { c_sub(*p, *q) } else { c_add(*p, *q) }
                    };
                    let m = if colon {
                        colon_map(&x, &y, f)?
                    } else {
                        same_shape_map(&x, &y, false, op.symbol(), f)?
                    };
                    plain(Ok(complex_value(m)))
                }
                (MataValue::Pointer(x), MataValue::RealMatrix(_)) if !colon && x.is_scalar() => {
                    Err(MataError::NotImplemented("pointer arithmetic".into()))
                }
                (_, _) if colon => Err(nonreal(op.symbol())),
                (a, b) => Err(MataError::type_mismatch(format!(
                    "{} {} {}",
                    a.type_name(),
                    op.symbol(),
                    b.type_name()
                ))),
            }
        }
        B::Mul => match (a, b) {
            (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => {
                let (res, used_quick_win, used_simd) =
                    matmul_inner(&x, &y, use_opt, scratch.as_deref_mut())?;
                if let Some(pool) = scratch {
                    recycle_real_matrix_within_budget(pool, scratch_budget, x);
                    recycle_real_matrix_within_budget(pool, scratch_budget, y);
                }
                Ok((MataValue::RealMatrix(res), used_quick_win, used_simd, None))
            }
            (MataValue::StringMatrix(x), MataValue::RealMatrix(y)) if y.is_scalar() => {
                let n = y.as_slice()[0];
                let mut data = crate::value::alloc_elements(x.rows(), x.cols())?;
                for s in x.as_slice() {
                    data.push(try_repeat_string(s, n)?);
                }
                plain(Ok(MataValue::StringMatrix(Matrix::from_vec(
                    x.rows(),
                    x.cols(),
                    data,
                )?)))
            }
            (MataValue::RealMatrix(y), MataValue::StringMatrix(x)) if y.is_scalar() => {
                let n = y.as_slice()[0];
                let mut data = crate::value::alloc_elements(x.rows(), x.cols())?;
                for s in x.as_slice() {
                    data.push(try_repeat_string(s, n)?);
                }
                plain(Ok(MataValue::StringMatrix(Matrix::from_vec(
                    x.rows(),
                    x.cols(),
                    data,
                )?)))
            }
            (
                a @ (MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_)),
                b @ (MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_)),
            ) => {
                let x = try_complex_of(&a)?.expect("numeric");
                let y = try_complex_of(&b)?.expect("numeric");
                if x.is_scalar() || y.is_scalar() {
                    return plain(Ok(complex_value(colon_map(&x, &y, |p, q| c_mul(*p, *q))?)));
                }
                if x.cols() != y.rows() {
                    return Err(conformability("complex matrix product"));
                }
                if let Some(product) = crate::simd_kernels::complex_matmul(&x, &y)? {
                    return plain(Ok(complex_value(product)));
                }
                let (n, k, m) = (x.rows(), x.cols(), y.cols());
                let mut data = crate::value::alloc_elements(n, m)?;
                for i in 0..n {
                    for j in 0..m {
                        let mut acc = MataComplex::new(0.0, 0.0);
                        for p in 0..k {
                            acc =
                                c_add(acc, c_mul(x.as_slice()[i * k + p], y.as_slice()[p * m + j]));
                        }
                        data.push(acc);
                    }
                }
                plain(Ok(complex_value(Matrix::from_vec(n, m, data)?)))
            }
            (a, b) => Err(nonreal(&format!("{} * {}", a.type_name(), b.type_name()))),
        },
        B::ColonMul | B::ColonDiv | B::ColonPow => {
            let f: fn(f64, f64) -> f64 = match op {
                B::ColonMul => |p, q| p * q,
                B::ColonDiv => |p, q| if q == 0.0 { f64::NAN } else { p / q },
                _ => crate::vmath::power,
            };
            match (a, b) {
                (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => {
                    if use_opt && op != B::ColonPow && !x.has_missing() && !y.has_missing() {
                        let simd_op = if op == B::ColonMul {
                            crate::simd_kernels::SimdBinOp::Mul
                        } else {
                            crate::simd_kernels::SimdBinOp::Div
                        };
                        let simd_scratch = scratch.filter(|pool| {
                            conservative_simd_scratch_fits(pool, scratch_budget, &x, &y)
                        });
                        let (m, used_simd, cow_reused) =
                            crate::simd_kernels::elementwise_binop_owned_tracked_with_scratch(
                                x,
                                y,
                                simd_op,
                                simd_scratch,
                            )?;
                        return Ok((MataValue::RealMatrix(m), false, used_simd, cow_reused));
                    }
                    if x.shape() == y.shape() {
                        let cow_reused = if !x.is_scalar() && !x.is_empty() {
                            Some(x.is_unique_dense())
                        } else {
                            None
                        };
                        return Ok((
                            MataValue::RealMatrix(x.try_zip_map_owned(&y, |p, q| arith(p, *q, f))?),
                            false,
                            false,
                            cow_reused,
                        ));
                    }
                    let m = colon_map(&x, &y, |p, q| arith(*p, *q, f))?;
                    let cow_reused = (!m.is_scalar() && !m.is_empty()).then_some(false);
                    Ok((MataValue::RealMatrix(m), false, false, cow_reused))
                }
                (MataValue::StringMatrix(x), MataValue::RealMatrix(y)) if op == B::ColonMul => {
                    plain(Ok(MataValue::StringMatrix(try_colon_map(
                        &x,
                        &y,
                        |p, q| try_repeat_string(p, *q),
                    )?)))
                }
                (MataValue::RealMatrix(y), MataValue::StringMatrix(x)) if op == B::ColonMul => {
                    plain(Ok(MataValue::StringMatrix(try_colon_map(
                        &y,
                        &x,
                        |q, p| try_repeat_string(p, *q),
                    )?)))
                }
                (
                    a @ (MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_)),
                    b @ (MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_)),
                ) => {
                    let x = try_complex_of(&a)?.expect("numeric");
                    let y = try_complex_of(&b)?.expect("numeric");
                    let g = |p: &MataComplex, q: &MataComplex| match op {
                        B::ColonMul => c_mul(*p, *q),
                        B::ColonDiv => c_div(*p, *q),
                        _ => crate::stdlib::complex::pow(*p, *q),
                    };
                    plain(Ok(complex_value(colon_map(&x, &y, g)?)))
                }
                _ => Err(nonreal(op.symbol())),
            }
        }
        B::Div => match (a, b) {
            (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => {
                let Some(d) = y.as_scalar_copy() else {
                    return Err(scalar_required("/"));
                };
                if use_opt && !x.has_missing() && !d.is_missing() {
                    let (m, used_simd, cow_reused) =
                        crate::simd_kernels::elementwise_binop_owned_tracked_with_scratch(
                            x,
                            y,
                            crate::simd_kernels::SimdBinOp::Div,
                            scratch,
                        )?;
                    return Ok((MataValue::RealMatrix(m), false, used_simd, cow_reused));
                }
                let cow_reused = if !x.is_scalar() && !x.is_empty() {
                    Some(x.is_unique_dense())
                } else {
                    None
                };
                let m = x.try_map_owned(|p| {
                    arith(p, d, |s, t| if t == 0.0 { f64::NAN } else { s / t })
                })?;
                Ok((MataValue::RealMatrix(m), false, false, cow_reused))
            }
            (
                a @ (MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_)),
                b @ (MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_)),
            ) => {
                let x = try_complex_of(&a)?.expect("numeric");
                let y = try_complex_of(&b)?.expect("numeric");
                if !y.is_scalar() {
                    return Err(scalar_required("/"));
                }
                let d = y.as_slice()[0];
                plain(Ok(complex_value(x.try_map(|p| c_div(*p, d))?)))
            }
            _ => Err(nonreal("/")),
        },
        B::Pow if a.shape() != (1, 1) || b.shape() != (1, 1) => Err(scalar_required("^")),
        B::Pow => binary_op_inner(B::ColonPow, a, b, use_opt, scratch, scratch_budget),
        B::Kron => match (&a, &b) {
            (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) => {
                plain(Ok(MataValue::RealMatrix(kron(x, y, |p, q| {
                    arith(*p, *q, |s, t| s * t)
                })?)))
            }
            (MataValue::ComplexMatrix(x), MataValue::ComplexMatrix(y)) => {
                plain(Ok(complex_value(kron(x, y, |p, q| c_mul(*p, *q))?)))
            }
            // Stata takes real cells for `C(x, 1)` beside complex ones: `2 # C(1, 2)` is 5i there.
            _ => Err(nonreal("#")),
        },
    }
}

// ---------------------------------------------------------------------------------------------
// `mata set` parsing helpers
// ---------------------------------------------------------------------------------------------

fn split_mata_set_options(rest: &str) -> (&str, Option<&str>) {
    let bytes = rest.as_bytes();
    let mut compound_depth = 0usize;
    let mut in_double = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"`\"") && !in_double {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i..].starts_with(b"\"'") {
            compound_depth -= 1;
            i += 2;
            continue;
        }
        if compound_depth == 0 {
            match bytes[i] {
                b'"' => in_double = !in_double,
                b',' if !in_double => {
                    return (&rest[..i], Some(rest[i + 1..].trim()));
                }
                _ => {}
            }
        }
        i += 1;
    }
    (rest, None)
}

fn is_single_stata_quoted_string(value: &str) -> bool {
    let s = value.trim();
    if s.starts_with("`\"") {
        let bytes = s.as_bytes();
        let mut depth = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i..].starts_with(b"`\"") {
                depth += 1;
                i += 2;
                continue;
            }
            if depth > 0 && bytes[i..].starts_with(b"\"'") {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    return i == bytes.len();
                }
                continue;
            }
            i += 1;
        }
        false
    } else if let Some(inner) = s.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        !inner.contains('"')
    } else {
        false
    }
}

// ---------------------------------------------------------------------------------------------
// Value display (interactive expression statements, `display`)
// ---------------------------------------------------------------------------------------------

/// Fixed-capacity stack `fmt::Write` buffer for zero-double-alloc plain float formatting.
struct StackFmtBuf {
    buf: [u8; 40],
    len: usize,
}

impl std::fmt::Write for StackFmtBuf {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        let next = self.len + bytes.len();
        if next > self.buf.len() {
            return Err(std::fmt::Error);
        }
        self.buf[self.len..next].copy_from_slice(bytes);
        self.len = next;
        Ok(())
    }
}

/// Format an integer `n` (`|n| < 1e15`) directly on the stack into an exact-sized `String`.
#[inline]
fn format_i64_plain(n: i64) -> String {
    const DIGITS: &[u8; 200] = b"0001020304050607080910111213141516171819\
                                 2021222324252627282930313233343536373839\
                                 4041424344454647484950515253545556575859\
                                 6061626364656667686970717273747576777879\
                                 8081828384858687888990919293949596979899";
    let mut buf = [0u8; 24];
    let mut pos = buf.len();
    let neg = n < 0;
    let mut u = n.unsigned_abs();
    while u >= 100 {
        let rem = (u % 100) as usize * 2;
        u /= 100;
        pos -= 2;
        buf[pos] = DIGITS[rem];
        buf[pos + 1] = DIGITS[rem + 1];
    }
    if u >= 10 {
        let rem = u as usize * 2;
        pos -= 2;
        buf[pos] = DIGITS[rem];
        buf[pos + 1] = DIGITS[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + (u as u8);
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    std::str::from_utf8(&buf[pos..])
        .expect("ASCII digits")
        .to_owned()
}

/// Format a real for display the way Mata's default `%9.0g`-style listing roughly does.
pub(crate) fn format_real_plain(x: MataReal) -> String {
    match x.missing_tag() {
        Some(tag) => tag.as_str().to_string(),
        None => {
            let v = x.to_stata_double();
            if v == v.trunc() && v.abs() < 1e15 {
                if v == 0.0 {
                    return if v.is_sign_negative() {
                        "-0".to_string()
                    } else {
                        "0".to_string()
                    };
                }
                return format_i64_plain(v as i64);
            }
            let mut sb = StackFmtBuf {
                buf: [0u8; 40],
                len: 0,
            };
            if write!(sb, "{v}").is_ok() {
                let s = std::str::from_utf8(&sb.buf[..sb.len]).expect("ASCII float");
                if let Some(r) = s.strip_prefix("0.") {
                    let mut out = String::with_capacity(r.len() + 1);
                    out.push('.');
                    out.push_str(r);
                    return out;
                }
                if let Some(r) = s.strip_prefix("-0.") {
                    let mut out = String::with_capacity(r.len() + 2);
                    out.push_str("-.");
                    out.push_str(r);
                    return out;
                }
                return s.to_owned();
            }
            let mut s = format!("{v}");
            if s.starts_with("0.") {
                s.remove(0);
            } else if s.starts_with("-0.") {
                s.remove(1);
            }
            s
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::host::{AddVarType, MatrixStripe, ObsSpec, SelectVar, VarRef, VarSpec};
    use crate::value::{MissingTag, StringMatrix, ViewHandle, ViewRows};
    use std::cell::Cell;
    use std::path::PathBuf;

    /// In-memory host: one numeric dataset column `x`, Stata scalars/matrices, output.
    #[derive(Default)]
    pub(crate) struct TestHost {
        pub dataset_revision: u64,
        pub structural_revision: u64,
        pub column: Vec<MataReal>,
        /// The columns of each view: `column`, `column + 1` and so on (0 = 1).
        pub view_cols: usize,
        pub scalars: BTreeMap<String, MataReal>,
        pub strscalars: BTreeMap<String, String>,
        pub matrices: BTreeMap<String, RealMatrix>,
        pub output: String,
        pub trace: Vec<(String, String)>,
        /// Polls answered `false` before `is_interrupted` turns `true` (`None` = never).
        pub interrupt_after: Option<usize>,
        pub polls: Cell<usize>,
        /// Another thread can set this to interrupt.
        pub break_key: std::sync::Arc<std::sync::atomic::AtomicBool>,
        pub stata_calls: Vec<String>,
        pub library: BTreeMap<String, String>,
        /// Threads of `try_run_in_pool` (0 = no pool).
        pub threads: usize,
        /// Files in memory, if the host has no others.
        pub files: Option<std::cell::RefCell<BTreeMap<PathBuf, Vec<u8>>>>,
        /// So many bytes were given to `fs_write_bytes`.
        pub written: Cell<usize>,
    }

    impl MataHost for TestHost {
        fn processors(&self) -> usize {
            self.threads.max(1)
        }
        fn try_run_in_pool(&self, n_workers: usize, worker: &(dyn Fn(usize) + Sync)) -> bool {
            std::thread::scope(|s| {
                for wid in 0..self.threads.min(n_workers) {
                    s.spawn(move || worker(wid));
                }
            });
            self.threads > 0
        }
        fn dataset_revision(&self) -> u64 {
            self.dataset_revision
        }
        fn structural_revision(&self) -> u64 {
            self.structural_revision
        }
        fn st_nobs(&self) -> usize {
            self.column.len()
        }
        fn st_nvar(&self) -> usize {
            1
        }
        fn st_data(
            &self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
        ) -> MataResult<RealMatrix> {
            Ok(Matrix::col_vector(self.column.clone()))
        }
        fn st_sdata(
            &self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
        ) -> MataResult<StringMatrix> {
            Err(MataError::NotImplemented("st_sdata".into()))
        }
        fn st_store(
            &mut self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
            v: &RealMatrix,
        ) -> MataResult<()> {
            self.column = v.as_slice().to_vec();
            self.dataset_revision += 1;
            Ok(())
        }
        fn st_sstore(
            &mut self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
            _: &StringMatrix,
        ) -> MataResult<()> {
            Err(MataError::NotImplemented("st_sstore".into()))
        }
        fn st_view(
            &self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
        ) -> MataResult<ViewHandle> {
            ViewHandle::new(
                self.structural_revision,
                ViewKind::Numeric,
                vec![0; self.view_cols.max(1)],
                vec!["x".into(); self.view_cols.max(1)],
                ViewRows::All(self.column.len()),
            )
        }
        fn st_sview(
            &self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
        ) -> MataResult<ViewHandle> {
            Err(MataError::NotImplemented("st_sview".into()))
        }
        fn view_read(
            &self,
            view: &ViewHandle,
            rows: Option<&[usize]>,
            cols: Option<&[usize]>,
        ) -> MataResult<MataValue> {
            view.ensure_valid(self.structural_revision)?;
            let row = |x: &MataReal| -> Vec<MataReal> {
                let cell = |k| x.value().map_or(*x, |x| MataReal::new(x + k as f64));
                (0..view.cols()).map(cell).collect()
            };
            Ok(MataValue::RealMatrix(
                Matrix::from_rows(self.column.iter().map(row).collect())?.select(rows, cols)?,
            ))
        }
        fn view_write(
            &mut self,
            view: &ViewHandle,
            rows: Option<&[usize]>,
            _: Option<&[usize]>,
            values: &MataValue,
        ) -> MataResult<()> {
            view.ensure_valid(self.structural_revision)?;
            let v = values.as_real().expect("real");
            let rows: Vec<usize> = rows.map_or_else(|| (0..view.rows()).collect(), <[_]>::to_vec);
            for (k, r) in rows.into_iter().enumerate() {
                self.column[r] = v.as_slice()[k];
            }
            self.dataset_revision += 1;
            Ok(())
        }
        fn st_addvar(&mut self, _: &[AddVarType], _: &[String], _: bool) -> MataResult<Vec<usize>> {
            Err(MataError::NotImplemented("st_addvar".into()))
        }
        fn st_addobs(&mut self, n: usize, _: bool) -> MataResult<()> {
            self.column
                .extend(std::iter::repeat_n(MataReal::MISSING, n));
            self.structural_revision += 1;
            self.dataset_revision += 1;
            Ok(())
        }
        fn st_varindex(&self, name: &str, _: bool) -> MataResult<Option<usize>> {
            Ok((name == "x").then_some(1))
        }
        fn st_varname(&self, _: usize) -> MataResult<String> {
            Ok("x".into())
        }
        fn st_isnumvar(&self, _: &VarRef) -> MataResult<bool> {
            Ok(true)
        }
        fn st_isstrvar(&self, _: &VarRef) -> MataResult<bool> {
            Ok(false)
        }
        fn st_matrix(&self, name: &str) -> MataResult<Option<RealMatrix>> {
            Ok(self.matrices.get(name).cloned())
        }
        fn st_matrix_set(&mut self, name: &str, value: Option<&RealMatrix>) -> MataResult<()> {
            match value {
                Some(v) => {
                    self.matrices.insert(name.into(), v.clone());
                }
                None => {
                    self.matrices.remove(name);
                }
            }
            Ok(())
        }
        fn st_replacematrix(&mut self, name: &str, value: &RealMatrix) -> MataResult<()> {
            self.matrices.insert(name.into(), value.clone());
            Ok(())
        }
        fn st_matrixrowstripe(&self, _: &str) -> MataResult<Option<MatrixStripe>> {
            Ok(None)
        }
        fn st_matrixcolstripe(&self, _: &str) -> MataResult<Option<MatrixStripe>> {
            Ok(None)
        }
        fn st_matrixrowstripe_set(
            &mut self,
            _: &str,
            _: Option<&[(String, String)]>,
        ) -> MataResult<()> {
            Ok(())
        }
        fn st_matrixcolstripe_set(
            &mut self,
            _: &str,
            _: Option<&[(String, String)]>,
        ) -> MataResult<()> {
            Ok(())
        }
        fn st_numscalar(&self, name: &str) -> MataResult<Option<MataReal>> {
            Ok(self.scalars.get(name).copied())
        }
        fn st_numscalar_set(&mut self, name: &str, value: Option<MataReal>) -> MataResult<()> {
            match value {
                Some(v) => {
                    self.scalars.insert(name.into(), v);
                }
                None => {
                    self.scalars.remove(name);
                }
            }
            Ok(())
        }
        fn st_strscalar(&self, name: &str) -> MataResult<Option<Vec<u8>>> {
            Ok(self.strscalars.get(name).map(|v| v.as_bytes().to_vec()))
        }
        fn st_strscalar_set(&mut self, name: &str, value: Option<&[u8]>) -> MataResult<()> {
            match value {
                Some(v) => {
                    self.strscalars
                        .insert(name.into(), String::from_utf8_lossy(v).into_owned());
                }
                None => {
                    self.strscalars.remove(name);
                }
            }
            Ok(())
        }
        fn st_local(&self, _: &str) -> MataResult<Vec<u8>> {
            Ok(Vec::new())
        }
        fn st_local_set(&mut self, _: &str, _: &[u8]) -> MataResult<()> {
            Ok(())
        }
        fn st_global(&self, _: &str) -> MataResult<Vec<u8>> {
            Ok(Vec::new())
        }
        fn st_global_set(&mut self, _: &str, _: &[u8]) -> MataResult<()> {
            Ok(())
        }
        fn exec_stata(&mut self, cmd: &str, _: ExecStataOptions) -> MataResult<i32> {
            self.stata_calls.push(cmd.to_string());
            if cmd.starts_with("sort") {
                self.structural_revision += 1;
                self.dataset_revision += 1;
                return Ok(0);
            }
            // `write <file>=<text>`, with `~` for the ends of its lines.
            if let Some((name, text)) = cmd.strip_prefix("write ").and_then(|c| c.split_once('=')) {
                let text = text.replace('~', "\n").into_bytes();
                match &self.files {
                    Some(files) => drop(files.borrow_mut().insert(name.into(), text)),
                    None => std::fs::write(name, text).unwrap(),
                }
                return Ok(0);
            }
            if cmd.starts_with("replace") {
                for x in &mut self.column {
                    *x = unary_real(*x, |v| v * 2.0);
                }
                self.dataset_revision += 1;
                return Ok(0);
            }
            Ok(if cmd.starts_with("fail") { 111 } else { 0 })
        }
        fn exec_stata_with_vm(
            &mut self,
            cmd: &[u8],
            opts: ExecStataOptions,
            vm: &mut MataVm,
        ) -> MataResult<i32> {
            let s = String::from_utf8_lossy(cmd);
            if let Some(code) = s.strip_prefix("mata:") {
                self.stata_calls.push(s.to_string());
                vm.run(self, code, &RunOptions::abort())?;
                return Ok(0);
            }
            self.exec_stata(&s, opts)
        }
        fn write_output(&mut self, text: &str) {
            self.output.push_str(text);
        }
        fn record_mata_fn_trace(&mut self, name: &str, sha: &str) {
            self.trace.push((name.into(), sha.into()));
        }
        fn is_interrupted(&self) -> bool {
            let n = self.polls.get() + 1;
            self.polls.set(n);
            self.interrupt_after.is_some_and(|after| n > after)
                || (self.break_key).load(std::sync::atomic::Ordering::Relaxed)
        }
        fn resolve_path(&self, path: &str) -> MataResult<PathBuf> {
            Ok(PathBuf::from(path))
        }
        fn fs_uses_virtual(&self) -> bool {
            self.files.is_some()
        }
        fn fs_is_file(&self, path: &std::path::Path) -> bool {
            match &self.files {
                Some(files) => files.borrow().contains_key(path),
                None => path.is_file(),
            }
        }
        fn fs_exists(&self, path: &std::path::Path) -> bool {
            self.fs_is_file(path) || (self.files.is_none() && path.exists())
        }
        fn fs_read_bytes(&self, path: &std::path::Path) -> std::io::Result<Vec<u8>> {
            let Some(files) = &self.files else {
                return std::fs::read(path);
            };
            let bytes = files.borrow().get(path).cloned();
            bytes.ok_or_else(|| std::io::ErrorKind::NotFound.into())
        }
        fn fs_write_bytes(
            &self,
            path: &std::path::Path,
            bytes: &[u8],
            _: bool,
            append: bool,
        ) -> std::io::Result<()> {
            self.written.set(self.written.get() + bytes.len());
            let mut files = self.files.as_ref().unwrap().borrow_mut();
            let file = files.entry(path.to_path_buf()).or_default();
            if !append {
                file.clear();
            }
            file.extend_from_slice(bytes);
            Ok(())
        }
        fn fs_remove_file(&self, path: &std::path::Path) -> std::io::Result<()> {
            let Some(files) = &self.files else {
                return std::fs::remove_file(path);
            };
            let removed = files.borrow_mut().remove(path);
            removed
                .map(drop)
                .ok_or_else(|| std::io::ErrorKind::NotFound.into())
        }
        fn rng_uniform(&mut self) -> f64 {
            0.25
        }
        fn rng_normal(&mut self) -> f64 {
            0.0
        }
        fn rng_set_seed(&mut self, _: u64) -> MataResult<()> {
            Ok(())
        }
        fn mata_library_lookup(&self, name: &str) -> MataResult<Option<String>> {
            Ok(self.library.get(name).cloned())
        }
    }

    pub(crate) fn run(vm: &mut MataVm, host: &mut TestHost, src: &str) -> MataResult<()> {
        vm.run(host, src, &RunOptions::abort())
    }

    pub(crate) fn scalar(host: &TestHost, name: &str) -> f64 {
        host.scalars
            .get(name)
            .and_then(|v| v.value())
            .unwrap_or_else(|| panic!("scalar {name} missing: {:?}", host.scalars.get(name)))
    }

    fn eval_scalar(src: &str) -> f64 {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(&mut vm, &mut host, &format!("st_numscalar(\"r\", {src})"))
            .unwrap_or_else(|e| panic!("{src}: {e}"));
        scalar(&host, "r")
    }

    fn rc_of(src: &str) -> i32 {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(&mut vm, &mut host, src).map_or_else(|e| e.stata_rc(), |()| 0)
    }

    #[test]
    fn interrupt_polling_aborts_infinite_loops_with_rc_1() {
        for src in [
            "while (1) { }",
            "for (i = 1; 1; i++) { }",
            "do { } while (1)",
            "void spin() { while (1) { } }\nspin()",
            "void rec(real scalar n)\n{\nrec(n + 1)\n}\nrec(1)",
            "void g()\n{\ntop:\ngoto top\n}\ng()",
        ] {
            let mut vm = MataVm::new();
            let mut host = TestHost {
                interrupt_after: Some(50),
                ..TestHost::default()
            };
            let err = run(&mut vm, &mut host, src).unwrap_err();
            assert_eq!(err, MataError::Interrupted, "{src}");
            assert_eq!(err.stata_rc(), 1, "{src}");
            assert!(
                host.polls.get() > 50,
                "{src}: polled {} times",
                host.polls.get()
            );
        }
    }

    #[test]
    fn control_flow_and_operators() {
        assert_eq!(eval_scalar("1 + 2 * 3"), 7.0);
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(
            &mut vm,
            &mut host,
            r#"
real scalar fib(real scalar n)
{
    real scalar a, b, t, i
    a = 0; b = 1
    for (i = 1; i <= n; i++) {
        t = a + b; a = b; b = t
    }
    return(a)
}
s = 0
i = 0
while (1) {
    i++
    if (i > 10) break
    if (mod(i, 2) == 0) continue
    s = s + i
}
k = 0
do {
    k = k + 1
} while (k < 5)
if (k == 1) z = 1
else if (k == 2) z = 2
else if (k == 5) z = 5
else z = 0
st_numscalar("fib", fib(10))
st_numscalar("s", s)
st_numscalar("k", k)
st_numscalar("z", z)
"#,
        )
        .unwrap();
        assert_eq!(scalar(&host, "fib"), 55.0);
        assert_eq!(scalar(&host, "s"), 25.0);
        assert_eq!(scalar(&host, "k"), 5.0);
        assert_eq!(scalar(&host, "z"), 5.0);
    }

    #[test]
    fn pass_by_reference_aliasing_and_temporaries() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(
            &mut vm,
            &mut host,
            r#"
void twice(real scalar a, real scalar b)
{
    a = a + 1
    b = b * 10
}
void bump(real scalar a) a = a + 100
x = 1
twice(x, x)
y = 5
bump(y + 1)
st_numscalar("x", x)
st_numscalar("y", y)
"#,
        )
        .unwrap();
        assert_eq!(scalar(&host, "x"), 20.0);
        assert_eq!(scalar(&host, "y"), 5.0);
    }

    #[test]
    fn views_write_through_rebind_and_copy() {
        let mut vm = MataVm::new();
        let mut host = TestHost {
            column: vec![MataReal::new(1.0), MataReal::new(2.0)],
            ..TestHost::default()
        };
        run(
            &mut vm,
            &mut host,
            r#"
V = .
st_view(V, ., "x")
Y = V
V[., .] = (10 \ 20)
Y[1] = -1
st_numscalar("y1", Y[1])
st_numscalar("v1", V[1])
stata("replace x = x * 2")
st_numscalar("v1b", V[1])
V = (7 \ 8)
st_numscalar("v1c", V[1])
"#,
        )
        .unwrap();
        assert_eq!(host.column[0].value(), Some(20.0));
        assert_eq!(scalar(&host, "y1"), -1.0);
        assert_eq!(scalar(&host, "v1"), 10.0);
        assert_eq!(scalar(&host, "v1b"), 20.0);
        assert_eq!(scalar(&host, "v1c"), 7.0);
        // Structural change invalidates a view.
        let err = run(
            &mut vm,
            &mut host,
            "W = .\nst_view(W, ., \"x\")\nstata(\"sort x\")\nz = W",
        )
        .unwrap_err();
        assert_eq!(err.stata_rc(), 3498);
    }

    /// What a worker of a parallel loop writes into elements would be lost, so such a loop goes on
    /// without workers. A loop that only reads the elements keeps them.
    #[test]
    fn parallel_loops_write_into_struct_elements() {
        let defs = "struct S {
            real scalar v
            }
            struct B {
            struct S scalar one
            real matrix m
            }
            real scalar put(struct S scalar x, real scalar a) { x.v = x.v + a; return(x.v); }
            real scalar get(struct S scalar x, real scalar a) return(x.v + a)
            real scalar own(struct S scalar x, real scalar a) { x = S(); x.v = a; return(x.v); }
            real scalar nested(struct S vector s, real scalar i) return(put(s[mod(i, 3) + 1], i))
            real scalar deep(struct S vector s, real scalar i) return(get(s[mod(i, 3) + 1], i))
            real scalar again(struct S scalar x, struct S vector s, real scalar a) { x.v = x.v + a; x = s[1]; return(a); }
            real scalar two(struct S scalar x, struct S scalar y, real scalar a) { y.v = x.v + a; return(x.v); }
            real scalar pass(struct S scalar x, struct S vector s, real scalar a) return(again(x, s, a))
            real scalar inner(struct B scalar b, real scalar a) return(put(b.one, a))
            real scalar innerget(struct B scalar b, real scalar a) return(get(b.one, a) + sum(b.m))
            real scalar trade(struct S scalar x, real scalar a) { struct S scalar l; l.v = a; swap(x, l); return(x.v + l.v); }
            real scalar solve(struct B scalar b, real scalar a) { real matrix x; qrd((a, 1 \\ 2, 3), x, b.m); return(a); }";
        // The call in the loop, and whether workers can run it: only if it does not write into `s` or `b`
        for (call, is_parallel) in [
            ("get(s[mod(i, 3) + 1], i)", true),
            ("deep(s, i)", true),
            ("innerget(b[mod(i, 3) + 1], i)", true),
            ("get(i > 9 ? s[2] : s[1], i)", true),
            ("put(s[mod(i, 3) + 1], i)", false),
            ("nested(s, i)", false),
            ("own(s[mod(i, 3) + 1], i)", false),
            ("again(s[1], s, i)", false),
            ("pass(s[1], s, i)", false),
            ("two(s[2], s[2], i)", false),
            ("inner(b[mod(i, 3) + 1], i)", false),
            ("put(b[2].one, i)", false),
            ("trade(s[mod(i, 3) + 1], i)", false),
            ("solve(b[mod(i, 3) + 1], i)", false),
            ("put(i > 9 ? s[2] : s[1], i)", false),
        ] {
            let run = |threads: usize| {
                let mut vm = MataVm::new();
                vm.set_parallel_force_dispatch(true);
                vm.set_collect_counters(true);
                let mut host = TestHost {
                    threads,
                    ..TestHost::default()
                };
                let code = format!(
                    "{defs}
                    real rowvector run() {{
                        struct S vector s; struct B vector b; real colvector y; real scalar i
                        s = S(3); b = B(3); y = J(600, 1, 0)
                        for (i = 1; i <= 3; i++) {{ s[i].v = b[i].one.v = i; b[i].m = i; }}
                        for (i = 1; i <= 600; i++) y[i] = {call}
                        y = sum(y)
                        for (i = 1; i <= 3; i++) y = y, s[i].v, b[i].one.v, sum(b[i].m)
                        return(y)
                    }}
                    V = run()"
                );
                vm.run(&mut host, &code, &RunOptions::abort()).unwrap();
                let v = vm.global("V").unwrap().as_real().unwrap().clone();
                (v, vm.exec_counters().parallel_loop_iters)
            };
            let ((one, _), (four, iters)) = (run(0), run(4));
            assert_eq!(one.as_slice(), four.as_slice(), "{call}");
            assert_eq!(iters > 300, is_parallel, "{call}: {iters} in workers");
        }
    }

    #[test]
    fn error_codes_match_stata() {
        assert_eq!(rc_of("x = nosuchfn_zz(1)"), 3499);
        assert_eq!(rc_of("x = undefined_zz + 1"), 3499);
        // Refused: copies of an array are not told from the array
        assert_eq!(rc_of("A = asarray_create(); anyof(A, A)"), 3250);
        // Refused: copies of a handle that would share it in Stata. Functions get the handle itself.
        for (rc, read) in [
            (3499, "x = D[2]"),
            (3499, "p = &D; x = (*p)[2]"),
            (3499, "x = 1 ? D[2] : D[1]"),
            (0, "p = &D[2]; deriv_init_params(1 ? *p : *p, 1)"),
            (3499, "p = &D[2]; fresh(*p)"),
            (3499, "p = &D[2]; q = &(p); p = NULL; p = &D[2]; fresh(**q)"),
            (3499, "p = left(D[2])"),
            (3499, "p = &D[2]; *p = deriv_init()"),
            (3499, "x = deriv_init(); swap(x, D[2])"),
            (0, "swap(D[1], D[2])"),
            (
                0,
                "p = &D[2]; E = D[(2, 1)]; swap(D, E); deriv_init_params(*p, 1)",
            ),
            (
                0,
                "p = &D[2]; D[2] = deriv_init(); deriv_init_params(*p, 1)",
            ),
            (3499, "fresh(D[2])"),
            (3499, "x = deriv_init(); b[2].s = x; swap(D[2], b[2].s)"),
            (3499, "deriv_init_argument(D[1], 1, D[2])"),
            (3499, "x = select(D[2], 1)"),
            (0, "kept(D[2])"),
            (0, "deriv_init_params(1 ? D[2] : D[1], 1)"),
            (3499, "b[2].s = D; x = b[2]"),
            (
                0,
                "deriv_init_params(D[1..1], 1); x = deriv_init_params(D[1])",
            ),
            (0, "p = &D[2]; deriv_init_params(*p, 1)"),
            (0, "b[2].s = D; g(b[2]); p = &b[2]; g(*p)"),
        ] {
            let code = format!(
                "struct h {{\ntransmorphic s\n}}
                void g(struct h scalar x) deriv_init_params(x.s[2], 1)
                void fresh(transmorphic x) x = deriv_init()
                pointer scalar left(transmorphic x) return(&x)
                void kept(transmorphic x) {{ pointer scalar p; p = &x; deriv_init_params(*p, 1); }}
                void f() {{
                    struct h vector b
                    b = h(2); D = (deriv_init(), deriv_init()); {read}
                }}
                f()"
            );
            assert_eq!(rc_of(&code), rc, "{read}");
        }
        assert_eq!(rc_of("x = 1 + (1, 2)"), 3200);
        assert_eq!(rc_of("x = (1, 2)[3]"), 3301);
        assert_eq!(rc_of("x = (1, 2 \\ 3, 4)[3]"), 3201);
        assert_eq!(rc_of("x = 1 + \"a\""), 3000);
        assert_eq!(rc_of("a = 1; b = \"x\"; c = a + b"), 3250);
        assert_eq!(rc_of("B = (1, 2 \\ 3, 4); B[1, .] = 0"), 3200);
        assert_eq!(rc_of("B = (1, 2 \\ 3, 4); B[1, 1] = \"a\""), 3253);
        assert_eq!(rc_of("x = (1, 2) & (1, 1)"), 3204);
        assert_eq!(rc_of("mata mlib index"), 199);
        assert_eq!(
            rc_of("real scalar f(real scalar a, real scalar b) return(a + b)\nz = f(1)"),
            3001
        );
    }

    /// Impossible allocations are a recoverable `r(3900)` (no abort), and
    /// `qrinv()` of a tall column uses the thin QR instead of materialising an `m x m` `Q`.
    #[test]
    fn impossible_allocations_are_rc_3900_and_tall_qrinv_is_thin() {
        for src in [
            "X = J(100000000, 100000000, 1)",
            "X = I(100000000)",
            "X = J(100000000, 100000000, \"a\")",
            "X = J(100000000, 100000000, 1i)",
            "X = cross(J(0, 100000000, 0), J(0, 100000000, 0))",
        ] {
            assert_eq!(rc_of(src), 3900, "{src}");
        }
        // Deterministic r(3900) check for cross(J(0, 65536, 0), J(0, 65536, 0)) without
        // requesting 32 GiB on large-RAM 64-bit hosts (and overflow-checked on 32-bit wasm32).
        {
            let _guard = crate::value::TestAllocLimitGuard::new(1_000_000);
            assert_eq!(
                rc_of("X = cross(J(0, 65536, 0), J(0, 65536, 0))"),
                3900,
                "cross(J(0, 65536, 0), J(0, 65536, 0)) must fail cleanly with r(3900)"
            );
        }
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let err = run(&mut vm, &mut host, "X = I(100000000)").expect_err("r(3900)");
        assert_eq!(err.stata_rc(), 3900);
        let started = std::time::Instant::now();
        run(
            &mut vm,
            &mut host,
            "P = qrinv(J(35000, 1, 1)); st_numscalar(\"r\", rows(P)); \
             st_numscalar(\"c\", cols(P)); st_numscalar(\"dev\", max(abs(P :- 1/35000)))",
        )
        .expect("thin qrinv after a failed allocation");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "qrinv(J(35000, 1, 1)) took {:?}",
            started.elapsed()
        );
        assert_eq!(scalar(&host, "r"), 1.0);
        assert_eq!(scalar(&host, "c"), 35000.0);
        assert!(
            scalar(&host, "dev") < 1e-15,
            "dev = {}",
            scalar(&host, "dev")
        );
    }

    #[test]
    fn missing_ordering_and_propagation() {
        assert_eq!(eval_scalar(".a > ."), 1.0);
        assert_eq!(eval_scalar("5 < ."), 1.0);
        assert_eq!(eval_scalar("(1 + .a) == ."), 1.0);
        assert_eq!(eval_scalar("!."), 0.0);
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(&mut vm, &mut host, "x = .b").unwrap();
        assert_eq!(
            vm.global("x")
                .and_then(MataValue::as_real_scalar)
                .and_then(MataReal::missing_tag),
            Some(MissingTag::B)
        );
    }

    #[test]
    fn structs_pointers_and_function_pointers() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(
            &mut vm,
            &mut host,
            r#"
struct pt {
    real scalar x
    real scalar y
}
real scalar norm2(struct pt scalar p) return(p.x^2 + p.y^2)
real scalar sq(real scalar v) return(v * v)
real scalar apply(pointer(real scalar function) scalar f, real scalar v) return((*f)(v))
struct pt scalar mk(real scalar a, real scalar b)
{
    struct pt scalar r
    r.x = a
    r.y = b
    return(r)
}
s = mk(3, 4)
st_numscalar("n", norm2(s))
p = &s
p->x = 6
st_numscalar("px", s.x)
q = &x0
x0 = 9
*q = 11
st_numscalar("x0", x0)
st_numscalar("ap", apply(&sq(), 7))
"#,
        )
        .unwrap();
        assert_eq!(scalar(&host, "n"), 25.0);
        assert_eq!(scalar(&host, "px"), 6.0);
        assert_eq!(scalar(&host, "x0"), 11.0);
        assert_eq!(scalar(&host, "ap"), 49.0);
    }

    #[test]
    fn scoped_functions_and_trace() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let opts = RunOptions {
            abort_on_error: true,
            scope: Some("file.ado".into()),
            source_sha256: Some("abc".into()),
        };
        vm.run(&mut host, "real scalar hid() return(42)", &opts)
            .unwrap();
        vm.run(&mut host, "st_numscalar(\"h\", hid())", &opts)
            .unwrap();
        assert_eq!(scalar(&host, "h"), 42.0);
        // A user function is traced on every call; a builtin run from `.ado` Mata once per
        // (name, source SHA-256).
        vm.run(&mut host, "st_numscalar(\"h2\", hid())", &opts)
            .unwrap();
        let entry = |name: &str| (name.to_string(), "abc".to_string());
        assert_eq!(
            host.trace,
            vec![entry("hid"), entry("st_numscalar"), entry("hid")]
        );
        let err = run(&mut vm, &mut host, "z = hid()").unwrap_err();
        assert_eq!(err.stata_rc(), 3499);
    }

    /// `mata clear` keeps `.ado`-private functions (their file's programs stay cached and do
    /// not reload); global functions, globals, and structs go. `drop_scope` drops the file's.
    #[test]
    fn clear_keeps_ado_scoped_functions_until_the_scope_is_dropped() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        let opts = RunOptions {
            abort_on_error: true,
            scope: Some("file.ado".into()),
            source_sha256: None,
        };
        vm.run(&mut host, "real scalar hid() return(42)", &opts)
            .unwrap();
        run(
            &mut vm,
            &mut host,
            "real scalar pub() return(1)\nstruct sx {\n real scalar a\n}\ng = 5",
        )
        .unwrap();
        assert_eq!(vm.struct_names().collect::<Vec<_>>(), vec!["sx"]);
        run(&mut vm, &mut host, "mata clear").unwrap();
        assert_eq!(vm.struct_names().count(), 0);
        assert_eq!(
            run(&mut vm, &mut host, "z = pub()").unwrap_err().stata_rc(),
            3499
        );
        vm.run(&mut host, "st_numscalar(\"h\", hid())", &opts)
            .unwrap();
        assert_eq!(scalar(&host, "h"), 42.0);
        vm.drop_scope("file.ado");
        let err = vm.run(&mut host, "z = hid()", &opts).unwrap_err();
        assert_eq!(err.stata_rc(), 3499);
    }

    #[test]
    fn non_colon_blocks_continue_past_errors() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        vm.run(
            &mut host,
            "st_numscalar(\"a\", 1)\ny = nosuch_zz()\nst_numscalar(\"b\", 2)",
            &RunOptions::default(),
        )
        .unwrap();
        assert_eq!(scalar(&host, "a"), 1.0);
        assert_eq!(scalar(&host, "b"), 2.0);
        assert!(host.output.contains("nosuch_zz() not found"));
    }

    #[test]
    fn frames_free_their_slots() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(
            &mut vm,
            &mut host,
            "real scalar f(real scalar a)\n{\nreal scalar b\nb = a * 2\nreturn(b)\n}",
        )
        .unwrap();
        let before = vm.live_slots();
        run(
            &mut vm,
            &mut host,
            "for (i = 1; i <= 100; i++) z = f(i + 1)",
        )
        .unwrap();
        // Only the globals `i` and `z` remain.
        assert_eq!(vm.live_slots(), before + 2);
    }

    #[test]
    fn compiled_subscript_revalidates_after_mutation_read_and_write() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(
            &mut vm,
            &mut host,
            r#"
real scalar shrink(transmorphic matrix x) {
    x = 1
    return(2)
}
real scalar reshape_col(transmorphic matrix x) {
    x = (30 \ 40)
    return(2)
}
real scalar test_read_shrink() {
    real matrix A
    A = (10, 20)
    return(A[1, shrink(A)])
}
real scalar test_read_reshape() {
    real matrix A
    A = (10, 20)
    return(A[1, reshape_col(A)])
}
void test_write_shrink() {
    real matrix A
    A = (10, 20)
    A[1, shrink(A)] = 99
}
"#,
        )
        .unwrap();
        assert_eq!(
            run(&mut vm, &mut host, "z = test_read_shrink()")
                .unwrap_err()
                .stata_rc(),
            3301
        );
        assert_eq!(
            run(&mut vm, &mut host, "z = test_read_reshape()")
                .unwrap_err()
                .stata_rc(),
            3301
        );
        assert_eq!(
            run(&mut vm, &mut host, "test_write_shrink()")
                .unwrap_err()
                .stata_rc(),
            3301
        );
    }

    #[test]
    fn duplicate_parameter_names_do_not_corrupt_or_panic() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        run(
            &mut vm,
            &mut host,
            r#"
real scalar dup_f(real scalar x, real scalar x) {
    real scalar y
    y = 9
    return(x * 10 + y)
}
st_numscalar("out", dup_f(1, 2))
"#,
        )
        .unwrap();
        assert_eq!(scalar(&host, "out"), 29.0);
    }

    #[test]
    fn engine_and_kernel_mode_switches_and_counters() {
        let src = r#"
real scalar calc(real matrix A, real matrix B) {
    real matrix C
    C = (A' * B) + J(cols(A), cols(B), 1)
    return(sum(C))
}
st_numscalar("out", calc((1, 2 \ 3, 4), (5, 6 \ 7, 8)))
"#;
        let mut results = Vec::new();
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            run(&mut vm, &mut host, src).unwrap();
            let out = scalar(&host, "out");
            let c = vm.exec_counters().clone();
            match engine {
                MataEngineMode::Ast => {
                    assert!(c.ast_calls >= 1, "{engine:?}: expected ast_calls >= 1");
                    assert_eq!(
                        c.bytecode_calls, 0,
                        "{engine:?}: expected bytecode_calls == 0"
                    );
                }
                MataEngineMode::Bytecode => {
                    assert!(
                        c.bytecode_calls >= 1,
                        "{engine:?}: expected bytecode_calls >= 1"
                    );
                    assert_eq!(c.ast_calls, 0, "{engine:?}: expected ast_calls == 0");
                }
            }
            results.push(out.to_bits());
        }
        assert!(results.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn extended_compound_indexed_assign_matches_between_ast_and_fast() {
        let src = r#"
struct ce_S {
    real rowvector M
}
void ce_run() {
    real rowvector A, A2, A3, A4
    real scalar i, i2, i3, i4, i5, i6, v2, v5
    struct ce_S scalar s, s2

    // 1. Statement compound indexed assign on local
    A = (10, 20, 30, 40)
    i = 1
    A[i++] += 5
    st_numscalar("a1_1", A[1])
    st_numscalar("a1_2", A[2])
    st_numscalar("i1", i)

    // 2. Expression compound indexed assign on local
    A2 = (10, 20, 30, 40)
    i2 = 1
    v2 = (A2[i2++] += 5)
    st_numscalar("a2_1", A2[1])
    st_numscalar("a2_2", A2[2])
    st_numscalar("i2", i2)
    st_numscalar("v2", v2)

    // 3. Compound indexed assign where RHS observes updated i
    A3 = (10, 20, 30, 40)
    i3 = 1
    A3[i3++] += (i3 * 100)
    st_numscalar("a3_1", A3[1])
    st_numscalar("a3_2", A3[2])
    st_numscalar("i3", i3)

    // 4. Struct member statement compound indexed assign (AssignGeneral in Fast)
    s.M = (10, 20, 30)
    i4 = 1
    s.M[i4++] += 7
    st_numscalar("a4_1", s.M[1])
    st_numscalar("a4_2", s.M[2])
    st_numscalar("i4", i4)

    // 5. Struct member expression compound indexed assign (AssignGeneral in Fast)
    s2.M = (10, 20, 30)
    i5 = 1
    v5 = (s2.M[i5++] += (i5 * 100))
    st_numscalar("a5_1", s2.M[1])
    st_numscalar("a5_2", s2.M[2])
    st_numscalar("i5", i5)
    st_numscalar("v5", v5)

    // 6. Compound submatrix assignment
    A4 = (10, 20, 30, 40)
    i6 = 1
    A4[|1, i6++ \ 1, 2|] += (1, 2)
    st_numscalar("a6_1", A4[1])
    st_numscalar("a6_2", A4[2])
    st_numscalar("i6", i6)
}
ce_run()
"#;
        let program = crate::parser::parse_program_with(
            src.as_bytes(),
            crate::parser::ParseOptions::extended(),
        )
        .expect("extended parse");

        let mut outputs = Vec::new();
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run_program(&mut host, &program, &RunOptions::abort())
                .unwrap();
            assert_eq!(scalar(&host, "a1_1"), 15.0, "{engine:?}");
            assert_eq!(scalar(&host, "a1_2"), 20.0, "{engine:?}");
            assert_eq!(scalar(&host, "i1"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "a2_1"), 15.0, "{engine:?}");
            assert_eq!(scalar(&host, "a2_2"), 20.0, "{engine:?}");
            assert_eq!(scalar(&host, "i2"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "v2"), 15.0, "{engine:?}");
            assert_eq!(scalar(&host, "a3_1"), 210.0, "{engine:?}");
            assert_eq!(scalar(&host, "a3_2"), 20.0, "{engine:?}");
            assert_eq!(scalar(&host, "i3"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "a4_1"), 17.0, "{engine:?}");
            assert_eq!(scalar(&host, "a4_2"), 20.0, "{engine:?}");
            assert_eq!(scalar(&host, "i4"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "a5_1"), 210.0, "{engine:?}");
            assert_eq!(scalar(&host, "a5_2"), 20.0, "{engine:?}");
            assert_eq!(scalar(&host, "i5"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "v5"), 210.0, "{engine:?}");
            assert_eq!(scalar(&host, "a6_1"), 11.0, "{engine:?}");
            assert_eq!(scalar(&host, "a6_2"), 22.0, "{engine:?}");
            assert_eq!(scalar(&host, "i6"), 2.0, "{engine:?}");
            let bits: Vec<(String, u64)> = host
                .scalars
                .iter()
                .map(|(k, v)| (k.clone(), v.to_stata_double().to_bits()))
                .collect();
            outputs.push(bits);
        }
        assert_eq!(outputs[0], outputs[1], "Ast vs Fast must be bit-identical");
    }

    #[test]
    fn struct_layout_sharing_and_zero_alloc_borrow_walk_parity() {
        let src = r#"
struct Inner {
    real scalar x
    real matrix M
}
struct Outer {
    struct Inner scalar inner
    real scalar y
}
class Secret {
    private real scalar p
    public static real scalar s
    public real scalar pubv
    void new()
}
void Secret::new() {
    p = 77
    s = 88
    pubv = 99
}

real scalar read_nested(struct Outer scalar o) {
    return(o.inner.x + o.y + o.inner.M[1, 1])
}

real scalar read_vec_first() {
    struct Inner rowvector v
    v = Inner(2)
    v[1].x = 41
    v[2].x = 999
    return(v.x)
}

real scalar read_empty_struct() {
    struct Inner matrix e
    return(e.x)
}

real scalar read_pointer_arrow(struct Outer scalar o) {
    pointer(struct Outer scalar) scalar p
    p = &o
    return(p->inner.x + p->y)
}

real scalar read_class_static_and_pub() {
    class Secret scalar c
    return(c.s + c.pubv)
}

real scalar read_class_private_forbidden() {
    class Secret scalar c
    return(c.p)
}
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap();

            // Two instances of Outer share the exact same Arc<StructLayout>.
            let a = vm.new_struct("Outer").unwrap();
            let b = vm.new_struct("Outer").unwrap();
            assert!(Arc::ptr_eq(a.layout(), b.layout()));

            vm.run(
                &mut host,
                br#"
o = Outer()
o.inner.x = 10
o.inner.M = (3, 4)
o.y = 5
st_numscalar("r_nested", read_nested(o))
st_numscalar("r_vec", read_vec_first())
st_numscalar("r_arrow", read_pointer_arrow(o))
st_numscalar("r_cls", read_class_static_and_pub())
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "r_nested"), 18.0, "{engine:?}");
            assert_eq!(scalar(&host, "r_vec"), 41.0, "{engine:?}");
            assert_eq!(scalar(&host, "r_arrow"), 15.0, "{engine:?}");
            assert_eq!(scalar(&host, "r_cls"), 187.0, "{engine:?}");

            if engine == MataEngineMode::Bytecode {
                assert!(vm.exec_counters().bytecode_calls > 0);
            }

            let err_empty = vm
                .run(&mut host, b"x = read_empty_struct()", &RunOptions::abort())
                .unwrap_err();
            assert_eq!(err_empty.stata_rc(), 3204, "{engine:?}");

            let err_priv = vm
                .run(
                    &mut host,
                    b"x = read_class_private_forbidden()",
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(err_priv.stata_rc(), 3000, "{engine:?}");
        }
    }

    #[test]
    fn effectful_struct_subscript_uses_live_post_eval_stride_across_all_modes() {
        // Resizing a struct matrix during subscript evaluation must use the
        // live post-eval shape in both AST and Fast modes (matching black-box StataNow/SE 19.5:
        // r1=21, r2=21, r3=99, and resize-to-non-struct fails without re-evaluating the subscript).
        let src = r#"
struct S2 {
    real scalar x
}
real scalar change_shape(struct S2 matrix a) {
    a = S2(2, 3)
    a[1, 3].x = 13
    a[2, 1].x = 21
    return(1)
}
real scalar change_to_real(transmorphic a, real scalar counter) {
    counter = counter + 1
    a = J(2, 3, 7)
    return(1)
}
void setx(real scalar v) {
    v = 99
}
void run_case() {
    struct S2 matrix a
    real scalar r1, r2, r3
    a = S2(2, 2)
    r1 = a[2, change_shape(a)].x
    a = S2(2, 2)
    r2 = a[2, change_shape(a)].x[|1, 1|]
    a = S2(2, 2)
    setx(a[2, change_shape(a)].x)
    r3 = a[2, 1].x
    st_numscalar("r1", r1)
    st_numscalar("r2", r2)
    st_numscalar("r3", r3)
}
real scalar run_non_struct_err(real scalar counter) {
    transmorphic a
    a = S2(2, 2)
    return(a[2, change_to_real(a, counter)].x)
}
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap();
            vm.run(&mut host, b"run_case()", &RunOptions::abort())
                .unwrap();
            assert_eq!(scalar(&host, "r1"), 21.0, "{engine:?}");
            assert_eq!(scalar(&host, "r2"), 21.0, "{engine:?}");
            assert_eq!(scalar(&host, "r3"), 99.0, "{engine:?}");

            vm.run(&mut host, b"cnt = 0", &RunOptions::abort()).unwrap();
            let err = vm
                .run(
                    &mut host,
                    b"x = run_non_struct_err(cnt)",
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(err.stata_rc(), 3250, "{engine:?}");
            vm.run(
                &mut host,
                b"st_numscalar(\"cnt_out\", cnt)",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(
                scalar(&host, "cnt_out"),
                1.0,
                "side-effecting subscript must execute exactly once ({engine:?})"
            );
        }
    }

    #[test]
    fn member_arg_aliasing_detachment_and_oom_writeback() {
        // Regression (all behaviors pinned to live StataNow/SE 19.5):
        // 1. Identical member arguments `f(b.x, b.x)` share a single slot (`w == 99`, `b.x == 99`).
        // 2. Rebinding or reshaping an aliased container (`a = Box(2,3)`, `a = Box(1,1)`,
        //    `a = 5`, `a[2,1] = old[2,1]`, `outer.arr = old_arr`) detaches the member argument
        //    cleanly (`rc = 0`, replacement is NOT overwritten).
        // 3. Mutating an unrelated field/element (`s.z = 5` even when CoW-shared, or `a[1,1].x = 5`)
        //    keeps the member argument attached and writes back on return.
        // 4. Forced CoW detachment OOM during attached member-arg writeback propagates `r(3900)`.
        let src = r#"
struct Box {
    real scalar x, z
}
struct Outer {
    struct Box matrix arr
    real scalar tag
}
void setx(real scalar v) {
    v = 99
}
real scalar alias_pair(real scalar v, real scalar w) {
    v = 99
    return(w)
}
void replace_2x3(struct Box matrix a, real scalar y) {
    a = Box(2, 3)
    a[1, 3].x = 13
    a[2, 1].x = 21
    y = 77
}
void shrink_and_set(struct Box matrix a, real scalar v) {
    a = Box(1, 1)
    a[1, 1].x = 11
    v = 77
}
void replace_real(transmorphic a, real scalar y) {
    a = 5
    y = 77
}
void replace_elem_with_copy(struct Box matrix a, struct Box matrix old, real scalar y) {
    a[2, 1] = old[2, 1]
    y = 77
}
void replace_nested_arr(struct Outer scalar o, struct Box matrix old, real scalar y) {
    o.arr = old
    y = 77
}
void mutate_other_field(struct Box scalar s, real scalar y) {
    s.z = 5
    y = 77
}
void mutate_only_owner(struct Box scalar s, real scalar y) {
    s.x = 50
}
void run_all() {
    struct Box scalar b, bcopy
    struct Box matrix a, old
    struct Outer scalar o
    real scalar w_in
    transmorphic t

    b = Box()
    b.x = 7
    w_in = alias_pair(b.x, b.x)
    st_numscalar("p_w_in", w_in)
    st_numscalar("p_bx", b.x)

    a = Box(2, 2)
    replace_2x3(a, a[2, 1].x)
    st_numscalar("p_r23_13", a[1, 3].x)
    st_numscalar("p_r23_21", a[2, 1].x)

    a = Box(1, 2)
    shrink_and_set(a, a[2].x)
    st_numscalar("p_sh_11", a[1, 1].x)

    t = Box(2, 2)
    replace_real(t, t[2, 1].x)
    st_numscalar("p_re_val", t)

    a = Box(2, 2)
    a[2, 1].x = 33
    old = a
    replace_elem_with_copy(a, old, a[2, 1].x)
    st_numscalar("p_el_21", a[2, 1].x)

    o = Outer()
    o.arr = Box(2, 2)
    o.arr[2, 1].x = 44
    old = o.arr
    replace_nested_arr(o, old, o.arr[2, 1].x)
    st_numscalar("p_nest_21", o.arr[2, 1].x)

    b = Box()
    b.x = 1
    b.z = 2
    bcopy = b
    mutate_other_field(b, b.x)
    st_numscalar("p_cow_x", b.x)
    st_numscalar("p_cow_z", b.z)
    st_numscalar("p_cow_orig_x", bcopy.x)

    b = Box()
    b.x = 7
    mutate_only_owner(b, b.x)
    st_numscalar("p_nomut_x", b.x)
}
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap();

            vm.run(&mut host, b"run_all()", &RunOptions::abort())
                .unwrap();
            assert_eq!(scalar(&host, "p_w_in"), 99.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_bx"), 99.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_r23_13"), 13.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_r23_21"), 21.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_sh_11"), 11.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_re_val"), 5.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_el_21"), 33.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_nest_21"), 44.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_cow_x"), 77.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_cow_z"), 5.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_cow_orig_x"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_nomut_x"), 50.0, "{engine:?}");

            // Forced CoW detachment OOM during attached member-arg writeback must return r(3900).
            vm.run(&mut host, b"a = Box(1, 32)\nb = a", &RunOptions::abort())
                .unwrap();
            let err_oom = {
                let _guard = crate::value::TestAllocLimitGuard::new(16);
                vm.run(&mut host, b"setx(a[1].x)", &RunOptions::abort())
                    .unwrap_err()
            };
            assert_eq!(err_oom.stata_rc(), 3900, "{engine:?}");
            // Session recovers cleanly after writeback OOM.
            vm.run(
                &mut host,
                b"st_numscalar(\"ok_after\", 1 + 2)",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "ok_after"), 3.0);
        }
    }

    #[test]
    fn fallible_alloc_and_dimension_overflow_guards_return_r3900() {
        // Regression under deterministic allocation limit.
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        // CrossSide::checked_width overflow on usize::MAX + 1.
        let huge_empty = RealMatrix::empty(0, usize::MAX).unwrap();
        let one_empty = RealMatrix::empty(0, 1).unwrap();
        let err = crate::linalg::cross(
            crate::linalg::CrossSide {
                data: &huge_empty,
                constant: true,
                mean: None,
            },
            None,
            crate::linalg::CrossSide {
                data: &one_empty,
                constant: false,
                mean: None,
            },
            false,
        )
        .unwrap_err();
        assert_eq!(err.stata_rc(), 3900);

        // Oversized empty dimensions above `usize::MAX` must return r(3900), never saturate.
        vm.run(
            &mut host,
            b"struct S1 {\n    real scalar x\n}\n",
            &RunOptions::abort(),
        )
        .unwrap();
        for code in [
            &b"Z = J(0, 1e20, 0)"[..],
            &b"Z = S1(0, 1e20)"[..],
            &b"Z = (1..1e20)"[..],
        ] {
            let err = vm.run(&mut host, code, &RunOptions::abort()).unwrap_err();
            assert_eq!(err.stata_rc(), 3900);
        }

        // Empty range-indexed assignment on huge 0 x N matrix must do ZERO index-buffer allocation.
        vm.run(
            &mut host,
            br#"
void empty_range_assign() {
    real matrix A
    A = J(0, 10000, 1)
    A[., 1..10000] = A
}
"#,
            &RunOptions::abort(),
        )
        .unwrap();
        {
            let _guard = crate::value::TestAllocLimitGuard::new(32);
            vm.run(&mut host, b"empty_range_assign()", &RunOptions::abort())
                .unwrap();
        }

        // Deterministic OOM across all hardened paths (build inputs BEFORE enabling the limit).
        vm.run(
            &mut host,
            br#"
X64 = J(2, 64, 1)
P32 = J(1, 32, 1)
PM64 = (., J(1, 64, 1))
C1 = J(16, 0, 1i)
C2 = J(0, 16, 1i)
M16 = J(16, 16, 2)
M16_alias = M16
M256 = J(1, 256, 2)
V16 = J(2, 16, 1)
H16 = J(16, 4, 1)
SV_A = J(1, 8, .)
SV_B = J(1, 8, 1)
EG_A = J(8, 8, .)
C_RHS = J(16, 2, 1i)
"#,
            &RunOptions::abort(),
        )
        .unwrap();
        let cases: &[(&str, &[u8])] = &[
            ("quadcolsum", b"Z = quadcolsum(X64)"),
            ("quadmean", b"Z = quadmean(X64)"),
            ("polyroots", b"Z = polyroots(P32)"),
            ("polyroots_miss", b"Z = polyroots(PM64)"),
            ("complex_matmul", b"Z = C1 * C2"),
            ("complex_promote_matmul", b"Z = M16 * C_RHS"),
            ("colon_pow", b"Z = M16 :^ 2"),
            ("colon_complex_mul", b"Z = M16 :* 1i"),
            ("incdec_general", b"M16++"),
            ("svsolve_missing", b"Z = svsolve(SV_A, SV_B)"),
            (
                "eigensystem_missing",
                b"X_e = .; L_e = .; eigensystem(EG_A, X_e, L_e)",
            ),
            ("exp_map1", b"Z = exp(M16)"),
            ("floor_map1", b"Z = floor(M16)"),
            ("runningsum", b"Z = runningsum(M256)"),
            ("editmissing", b"Z = editmissing(M16, 0)"),
            ("variance", b"Z = variance(V16)"),
            ("range", b"Z = range(1, 100, 1)"),
            ("range_op_row", b"Z = (1..100)"),
            ("range_op_col", b"Z = (1::100)"),
            ("rangen", b"Z = rangen(1, 10, 100)"),
            ("hjoin", b"Z = (H16, H16)"),
        ];
        for (label, code) in cases {
            let _guard = crate::value::TestAllocLimitGuard::new(32);
            let err = vm.run(&mut host, code, &RunOptions::abort()).unwrap_err();
            assert_eq!(err.stata_rc(), 3900, "{label} should fail with r(3900)");
        }

        // F2: nested assignment `(A[., I] = B).x = 3` borrows Place without cloning `DimSel::List`,
        // so it reaches r(3250) cleanly even when `I` exceeds the allocation limit.
        vm.run(
            &mut host,
            br#"
void nested_place_no_clone() {
    real matrix A_e, I_e, B_e
    A_e = J(0, 1, 1)
    I_e = J(1, 256, 1)
    B_e = J(0, 256, 1)
    (A_e[., I_e] = B_e).x = 3
}
"#,
            &RunOptions::abort(),
        )
        .unwrap();
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            vm.set_engine_mode(engine);
            // Allow `I_e` / `B_e` creation first, then trigger via pre-built globals under tight limit.
            vm.run(
                &mut host,
                b"A_np = J(0, 1, 1)\nI_np = J(1, 256, 1)\nB_np = J(0, 256, 1)",
                &RunOptions::abort(),
            )
            .unwrap();
            let err = {
                // `I_np` is 256 elements (built into `DimSel::List(256)` once); a second clone
                // would fail or double memory. With borrowed `&Place`, total peak list alloc is 1x
                // and the call reaches r(3250) cleanly under limit=256.
                let _guard = crate::value::TestAllocLimitGuard::new(256);
                vm.run(
                    &mut host,
                    b"(A_np[., I_np] = B_np).x = 3",
                    &RunOptions::abort(),
                )
                .unwrap_err()
            };
            assert_eq!(err.stata_rc(), 3250, "{engine:?}: expected r(3250)");
        }

        // F3: single-allocation `MataString` repeat + fallible string concat + O(1) empty repeat
        // + `polyderiv` huge-order clamping.
        vm.run(&mut host, b"S16 = \"a\" * 16", &RunOptions::abort())
            .unwrap();
        {
            let _guard = crate::value::TestAllocLimitGuard::new(32);
            let err = vm
                .run(&mut host, b"S_oom = S16 * 8", &RunOptions::abort())
                .unwrap_err();
            assert_eq!(
                err.stata_rc(),
                3900,
                "string repeat OOM must return r(3900)"
            );
            let err2 = vm
                .run(
                    &mut host,
                    b"S_cat = (S16 + S16) + S16",
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(
                err2.stata_rc(),
                3900,
                "string concat OOM must return r(3900)"
            );
        }
        vm.run(
            &mut host,
            br#"
st_numscalar("f3_e1", strlen("" * 1e18))
st_numscalar("f3_e2", strlen("" * 1e30))
st_numscalar("f3_pd1", polyderiv((1, 2, 3), 1e300))
st_numscalar("f3_pd2", polyderiv((1, 2, 3), 5e9))
"#,
            &RunOptions::abort(),
        )
        .unwrap();
        assert_eq!(scalar(&host, "f3_e1"), 0.0);
        assert_eq!(scalar(&host, "f3_e2"), 0.0);
        assert_eq!(scalar(&host, "f3_pd1"), 0.0);
        assert_eq!(scalar(&host, "f3_pd2"), 0.0);
    }

    #[test]
    fn round4_member_arg_detach_pending_args_and_canonical_pointer_parity() {
        // Across all 4 (engine, kernel) modes:
        // - canonical `&param == &(s.x)` and pointer-keyed `asarray` lookup
        let src = r#"
struct R4Box {
    real scalar x
}
struct R4Outer {
    struct R4Box scalar b
    struct R4Box rowvector arr
}
void r4_ptr_eq(struct R4Box scalar b, real scalar a, pointer scalar q) {
    pointer scalar p
    transmorphic aa
    p = &a
    st_numscalar("peq_q", p == q)
    st_numscalar("peq_bx", p == &(b.x))
    st_numscalar("peq_b11x", p == &(b[1, 1].x))
    st_numscalar("pne_q", p != q)
    aa = asarray_create("pointer", 1)
    asarray(aa, &(b.x), 123)
    st_numscalar("paa_has", asarray_contains(aa, &a))
    st_numscalar("paa_val", asarray(aa, &a))
}
void r4_ptr_nested(real scalar a, pointer scalar q) {
    st_numscalar("peq_nested", (&a) == q)
}
void r4_run_all() {
    struct R4Box scalar b
    struct R4Outer scalar o
    pointer scalar q
    b = R4Box(); b.x = 7
    q = &(b.x)
    r4_ptr_eq(b, b.x, q)

    o = R4Outer()
    o.b.x = 3
    o.arr = R4Box(1, 2)
    o.arr[2].x = 4
    q = &(o.b.x)
    r4_ptr_nested(o.b.x, q)
    st_numscalar("peq_arr", (&(o.arr[2].x)) == (&(o.arr[1, 2].x)))
}
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap();
            vm.run(&mut host, b"r4_run_all()", &RunOptions::abort())
                .unwrap();
            assert_eq!(scalar(&host, "peq_q"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "peq_bx"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "peq_b11x"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "pne_q"), 0.0, "{engine:?}");
            assert_eq!(scalar(&host, "paa_has"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "paa_val"), 123.0, "{engine:?}");
            assert_eq!(scalar(&host, "peq_nested"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "peq_arr"), 1.0, "{engine:?}");
        }
    }

    #[test]
    fn round4_failed_struct_subassign_keeps_alias_attached_and_mata_clear_reclaims_slots() {
        // Forced CoW OOM on `a[1] = r` must NOT detach a live alias `a[1].x`.
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                br#"
struct OomBox {
    real scalar x
}
a = OomBox(1, 32)
a[1].x = 7
old = a
r = OomBox()
void r4_oom_subassign(struct OomBox rowvector arr, struct OomBox scalar repl, real scalar y) {
    arr[1] = repl
}
void r4_oom_write(real scalar y) {
    y = 77
}
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            // Trigger CoW OOM inside `arr[1] = repl` while `y` aliases `a[1].x` in the same call:
            vm.run(
                &mut host,
                br#"
void r4_oom_both(struct OomBox rowvector arr, struct OomBox scalar repl, real scalar y) {
    arr[1] = repl
    y = 77
}
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            {
                let _guard = crate::value::TestAllocLimitGuard::new(16);
                let err = vm
                    .run(
                        &mut host,
                        b"r4_oom_both(a, r, a[1].x)",
                        &RunOptions::abort(),
                    )
                    .unwrap_err();
                assert_eq!(err.stata_rc(), 3900, "{engine:?}");
            }
            // Also verify direct preflight via `write_place` on an active alias:
            // Run `a[1] = r` in a non-colon block (continues after r(3900)) via a helper that
            // catches via top-level `mata` (no colon):
            vm.run(
                &mut host,
                br#"
struct OomBox2 {
    real scalar x
}
a2 = OomBox2(1, 32)
a2[1].x = 7
old2 = a2
r2 = OomBox2()
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            // Pin an alias to `a2[1].x` in a live frame, force `a2[1] = r2` to hit r(3900) through
            // `write_place`, then confirm `y` is STILL attached by assigning `y = 77`.
            let a2_slot = vm.global_slot_id("a2").unwrap();
            let loc = Loc {
                slot: a2_slot,
                path: vec![PathStep::Elem(0), PathStep::Field("x".into())],
            };
            let placeholder = vm.slots.alloc(MataValue::Void).unwrap();
            let dummy_prog = crate::parser::parse_program(b"void _d() {}").unwrap();
            let ItemKind::Function(def) = dummy_prog.items.into_iter().next().unwrap().kind else {
                unreachable!()
            };
            let uf = Arc::new(UserFunction {
                def: *def,
                scope: None,
                scope_arc: None,
                source_sha256: None,
                id: 999,
                source_sha_id: None,
                has_static_type_err: false,
                has_param_type_checks: false,
                hoisted_decls: Vec::new(),
                bytecode: None,
                native_method: None,
            });
            vm.frames.push(Box::new(Frame {
                function: uf,
                active_bytecode: None,
                slot_layout: LocalSlotLayout::Map,
                local_slots: Vec::new(),
                locals: HashMap::new(),
                owned: vec![placeholder],
                nargs: 0,
                this: None,
                nominal_types: HashMap::new(),
                member_args: vec![MemberArg {
                    slot: placeholder,
                    loc,
                    detached: false,
                }],
            }));
            vm.active_member_args += 1;
            let place = Place {
                loc: Loc::slot(a2_slot),
                index: Some((DimSel::One(0), DimSel::One(0))),
            };
            let repl = vm.global("r2").unwrap().clone();
            {
                let _guard = crate::value::TestAllocLimitGuard::new(16);
                let err = vm.write_place(&mut host, &place, repl).unwrap_err();
                assert_eq!(err.stata_rc(), 3900);
            }
            // Alias MUST still be attached after failed `write_place`!
            assert!(
                !vm.frames.last().unwrap().member_args[0].detached,
                "failed struct subassign must not detach live alias"
            );
            vm.write_local_slot(placeholder, MataValue::real(77.0))
                .unwrap();
            let _ = vm.frames.pop();
            vm.active_member_args -= 1;
            let _ = vm.free_raw_slot(placeholder);
            vm.run(
                &mut host,
                b"st_numscalar(\"a2_x\", a2[1].x)",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "a2_x"), 77.0);
        }

        // `mata clear` inside `run()` AND `run_program()` MUST
        // reclaim anonymous pinned pointer targets (`live_slots() == 0`).
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        for _ in 0..5 {
            vm.run(&mut host, b"p = &(J(20, 20, 1))", &RunOptions::abort())
                .unwrap();
            assert!(vm.live_slots() >= 2);
            vm.run(&mut host, b"mata clear", &RunOptions::abort())
                .unwrap();
            assert_eq!(
                vm.live_slots(),
                0,
                "mata clear via run() must reclaim pinned pointer targets"
            );
        }
        let prog_alloc = crate::parser::parse_program(b"p = &(J(20, 20, 1))").unwrap();
        let prog_clear = crate::parser::parse_program(b"mata clear").unwrap();
        vm.run_program(&mut host, &prog_alloc, &RunOptions::abort())
            .unwrap();
        assert!(vm.live_slots() >= 2);
        vm.run_program(&mut host, &prog_clear, &RunOptions::abort())
            .unwrap();
        assert_eq!(
            vm.live_slots(),
            0,
            "mata clear via run_program() must reclaim pinned pointer targets"
        );

        // Fallible QR / string expansion / fast negative polyderiv.
        vm.run(
            &mut host,
            br#"
st_numscalar("pd_neg", cols(polyderiv((1, 2, 3), -200000)))
"#,
            &RunOptions::abort(),
        )
        .unwrap();
        assert_eq!(scalar(&host, "pd_neg"), 200_003.0);
        {
            let _guard = crate::value::TestAllocLimitGuard::new(64);
            let e_sub = vm
                .run(
                    &mut host,
                    br#"S = subinstr("aaaaaaaaaa", "a", "bbbbbbbbbb")"#,
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(e_sub.stata_rc(), 3900);
            let e_sw = vm
                .run(
                    &mut host,
                    br#"S = subinword("a a a a a a a a a a", "a", "bbbbbbbbbb")"#,
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(e_sw.stata_rc(), 3900);
            let e_qr = vm
                .run(&mut host, b"Q = qrinv(J(10, 10, 1))", &RunOptions::abort())
                .unwrap_err();
            assert_eq!(e_qr.stata_rc(), 3900);
        }
    }

    #[test]
    fn round5_unified_detach_swap_method_addrof_and_fallible_allocs() {
        // Across all 4 (engine, kernel) modes.
        let src = r#"
struct R5UBox {
    real scalar x
    real rowvector v
}
struct R5UParent {
    struct R5UBox scalar b
}
struct R5UNode {
    real scalar x
    struct R5UNode matrix nxt
}
class R5ULeaf {
    public:
        real scalar x
        real scalar step()
        real scalar step_replace()
}
class R5UOther {
    public:
        real scalar x
        real scalar step()
}
struct R5UWrap {
    transmorphic b
}
real scalar r5u_clearit(struct R5UWrap scalar w) {
    class R5UOther scalar o2
    o2 = R5UOther()
    o2.x = 5
    w = R5UWrap()
    w.b = o2
    return(33)
}
real scalar R5ULeaf::step(real scalar d) {
    x = x + d
    return(x)
}
real scalar R5UOther::step(real scalar d) {
    x = x - d
    return(x)
}
real scalar R5ULeaf::step_replace(struct R5UWrap scalar w) {
    (void) r5u_clearit(w)
    x = x + 10
    return(x)
}
real scalar r5u_inner_p01(struct R5UParent scalar o, real scalar y) {
    o = R5UParent()
    o.b.x = 5
    y = 33
    return(y)
}
real scalar r5u_outer_p01(struct R5UBox scalar v, real scalar w) {
    return(100 * v.x + w)
}
real scalar r5u_reset_p21(struct R5UParent scalar o) {
    o = R5UParent()
    o.b.x = 5
    return(1)
}
void r5u_h_p21(struct R5UBox scalar bb, real scalar dummy) {
    bb.x = 77
}
real scalar r5u_f_p21(struct R5UParent scalar o, real scalar y) {
    r5u_h_p21(o.b, r5u_reset_p21(o))
    return(y)
}
real scalar r5u_g_p11(real scalar a, struct R5UBox scalar b) {
    b = R5UBox()
    b.x = 5
    a = 9
    return(1)
}
void r5u_put_p11(real scalar v, real scalar dummy) {
    st_numscalar("u_p11_seen", v)
    v = v + 100
}
void r5u_run() {
    struct R5UParent scalar o
    struct R5UBox scalar b
    struct R5UBox rowvector arr
    struct R5UNode scalar n1, n2, n3, tmp
    struct R5UWrap scalar w
    class R5ULeaf scalar lf
    pointer scalar p
    real scalar i

    // P0.1
    o = R5UParent(); o.b.x = 7
    st_numscalar("u_p01_ret", r5u_outer_p01(o.b, r5u_inner_p01(o, o.b.x)))
    st_numscalar("u_p01_obx", o.b.x)

    // P2-1
    o = R5UParent(); o.b.x = 7
    st_numscalar("u_p21_ret", r5u_f_p21(o, o.b.x))
    st_numscalar("u_p21_obx", o.b.x)

    // P0-1
    b = R5UBox(); b.x = 7
    r5u_put_p11(b.x, r5u_g_p11(b.x, b))
    st_numscalar("u_p11_bx", b.x)

    // Fractional ranges matching live StataNow/SE 19.5
    st_numscalar("u_r04", cols(0.4..1.4))
    st_numscalar("u_rneg", rows((-0.4)::(-1.4)))
    st_numscalar("u_ridx", sum((11, 22, 33)[1, 1.3..2.3]))
    st_numscalar("u_r01", cols(0.1..1.1))

    // Overlapping swap() both orders
    n3 = R5UNode(); n3.x = 12
    n2 = R5UNode(); n2.x = 9; n2.nxt = n3
    n1 = R5UNode(); n1.x = 7; n1.nxt = n2
    swap(n1, n1.nxt)
    st_numscalar("u_swap_px", n1.x)
    tmp = n1.nxt
    st_numscalar("u_swap_cx", tmp.x)

    n3 = R5UNode(); n3.x = 12
    n2 = R5UNode(); n2.x = 9; n2.nxt = n3
    n1 = R5UNode(); n1.x = 7; n1.nxt = n2
    swap(n1.nxt, n1)
    st_numscalar("u_rswap_px", n1.x)
    tmp = n1.nxt
    st_numscalar("u_rswap_cx", tmp.x)

    // Polymorphic receiver Leaf replaced by Other during arg eval and inside body
    w = R5UWrap(); lf = R5ULeaf(); lf.x = 7; w.b = lf
    st_numscalar("u_meth_ret", w.b.step(r5u_clearit(w)))
    st_numscalar("u_meth_wx", w.b.x)

    w = R5UWrap(); lf = R5ULeaf(); lf.x = 7; w.b = lf
    st_numscalar("u_methb_ret", w.b.step_replace(w))
    st_numscalar("u_methb_wx", w.b.x)

    // Single-evaluation address-of with effectful subscript on non-struct tail
    arr = R5UBox(1, 2)
    arr[1].v = (10, 11)
    arr[2].v = (20, 21)
    i = 1
    p = &(arr[i++].v[1])
    st_numscalar("u_addr_i", i)
    st_numscalar("u_addr_v", *p)

    // Multi-element struct slice under `&()` succeeds without double eval
    i = 1
    p = &(arr[i++..2])
    st_numscalar("u_slice_i", i)
    st_numscalar("u_slice_c", cols(*p))
}
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap();
            vm.run(&mut host, b"r5u_run()", &RunOptions::abort())
                .unwrap();
            assert_eq!(scalar(&host, "u_p01_ret"), 3333.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_p01_obx"), 5.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_p21_ret"), 77.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_p21_obx"), 5.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_p11_seen"), 9.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_p11_bx"), 5.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_r04"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_rneg"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_ridx"), 11.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_r01"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_swap_px"), 9.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_swap_cx"), 12.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_rswap_px"), 9.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_rswap_cx"), 12.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_meth_ret"), 40.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_meth_wx"), 5.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_methb_ret"), 17.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_methb_wx"), 5.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_addr_i"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_addr_v"), 10.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_slice_i"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "u_slice_c"), 2.0, "{engine:?}");
        }

        // P1.2 (`substr`/`usubstr` streaming + invalid UTF-8 + fallible OOM),
        // P1.3 (constructor-bearing class recursive & actual-footprint preflight),
        // P1.4 (finite `eigensystem` / `lefteigensystem` / `eigensystemselectr` fallible workspace).
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        vm.run(
            &mut host,
            r#"
class R5CtorInner {
    public:
        real scalar a, b, c, d
}
class R5CtorHeavy {
    public:
        class R5CtorInner scalar inner
        real rowvector payload
        void new()
}
void R5CtorHeavy::new() {
    payload = J(1, 32, 1)
}
S_src = "abcdef" * 100
st_strscalar("sub_ok", substr(S_src, 2, 4))
st_strscalar("usub_ok", usubstr("αβγδε", 2, 3))
st_strscalar("usub_neg", usubstr("αβγδε", -2, .))
st_numscalar("usub_bad_len", strlen(usubstr(char(255) + "ab" + char(254), 1, 2)))
A_eig = (1, -2, 0 \ 2, 1, 0 \ 0, 0, 5)
X_eig = .; L_eig = .; XL_eig = .; LL_eig = .; XR_eig = .; LR_eig = .; RC_eig = 1
eigensystem(A_eig, X_eig, L_eig)
lefteigensystem(A_eig, XL_eig, LL_eig)
eigensystem(A_eig, XR_eig, LR_eig, RC_eig)
st_numscalar("eig_sum_re", sum(Re(L_eig)))
st_numscalar("eig_rcond_cols", cols(RC_eig))
"#
            .as_bytes(),
            &RunOptions::abort(),
        )
        .unwrap();
        assert_eq!(
            host.strscalars.get("sub_ok").map(String::as_str),
            Some("bcde")
        );
        assert_eq!(
            host.strscalars.get("usub_ok").map(String::as_str),
            Some("βγδ")
        );
        assert_eq!(
            host.strscalars.get("usub_neg").map(String::as_str),
            Some("δε")
        );
        // Stata 19.5 `usubstr()` preserves invalid UTF-8 byte 0xFF verbatim (1 byte) + 'a' (1 byte) = 2 bytes.
        assert_eq!(scalar(&host, "usub_bad_len"), 2.0);
        assert!((scalar(&host, "eig_sum_re") - 7.0).abs() < 1e-12);
        assert_eq!(scalar(&host, "eig_rcond_cols"), 3.0);

        {
            let _guard = crate::value::TestAllocLimitGuard::new(64);
            // Small slice of a 600-byte string succeeds without allocating an O(n) slice vector!
            vm.run(
                &mut host,
                br#"st_strscalar("sub_small", substr(S_src, 595, 4))"#,
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(
                host.strscalars.get("sub_small").map(String::as_str),
                Some("abcd")
            );
            // Large output slice cleanly returns r(3900).
            let e_sub = vm
                .run(
                    &mut host,
                    b"T = substr(S_src, 1, 200)",
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(e_sub.stata_rc(), 3900);
            let e_usub = vm
                .run(
                    &mut host,
                    b"T = usubstr(S_src, 1, 200)",
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(e_usub.stata_rc(), 3900);
            // Constructor-bearing class matrix fails preflight cleanly with r(3900).
            let e_ctor = vm
                .run(&mut host, b"H = R5CtorHeavy(1, 5)", &RunOptions::abort())
                .unwrap_err();
            assert_eq!(e_ctor.stata_rc(), 3900);
            // Finite eigensystem OOM fails cleanly with r(3900) before complex_vectors.
            let e_eig = vm
                .run(
                    &mut host,
                    b"eigensystem(J(10, 10, 1), X_eig, L_eig)",
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(e_eig.stata_rc(), 3900);
        }
    }

    #[test]
    fn m1_round6_indexed_receiver_deref_cyclic_range_and_oom_fixes() {
        // P0.1 (indexed method receiver descendant recanonicalization),
        // P0.2 (deref subscript parity with address-of and live Stata),
        // P1-1 (cycle-safe memoized constructor preflight + CoW DAG deduplication),
        // range (-0.7)..0.3 parity, and submatrix corner saturation guard across all 4 modes.
        let src = r#"
struct R6Box {
    real scalar x
    struct R6Box matrix kids
}
struct R6Node {
    struct R6Node scalar l, r
}
class R6Holder {
    public:
        struct R6Node scalar root
        real scalar flag
        void new()
}
void R6Holder::new() {
    flag = 1
}
class R6DagCls {
    public:
        struct R6Box scalar root
        void new()
}
void R6DagCls::new() {
    real scalar i
    root = R6Box()
    root.x = 1
    for (i = 1; i <= 12; i++) {
        root.kids = J(1, 10, root)
    }
}
class R6C {
    public:
        struct R6Box scalar b
        real scalar go()
        real scalar go_arr()
}
class R6W {
    public:
        class R6C scalar c
}
real scalar R6C::go(transmorphic w, real scalar y) {
    w = R6W()
    w.c.b.x = 5
    b = R6Box()
    b.x = 11
    return(y)
}
real scalar R6C::go_arr(transmorphic arr, real scalar y) {
    arr = R6C(1, 2)
    arr[2].b.x = 5
    b = R6Box()
    b.x = 11
    return(y)
}
void r6_run() {
    class R6W scalar w
    class R6C rowvector arr
    class R6Holder rowvector hs
    class R6DagCls rowvector ds
    real rowvector r_neg, r_rev
    real colvector r_col

    // scalar receiver vs indexed receiver vs 2-element class array
    w = R6W()
    w.c.b.x = 7
    st_numscalar("p01_scalar", w.c.go(w, w.c.b.x))
    w.c.b.x = 7
    st_numscalar("p01_indexed", w.c[1].go(w, w.c.b.x))
    arr = R6C(1, 2)
    arr[2].b.x = 7
    st_numscalar("p01_arr2", arr[2].go_arr(arr, arr[2].b.x))
    st_numscalar("p01_arr2_newx", arr[2].b.x)

    // self-referential struct inside constructor-bearing class succeeds + 12-layer CoW DAG fast
    hs = R6Holder(1, 2)
    st_numscalar("p11_holder_cols", cols(hs))
    st_numscalar("p11_holder_flag", hs[2].flag)
    ds = R6DagCls(1, 2)
    st_numscalar("p11_dag_cols", cols(ds))

    // Fractional opposite-sign range parity with live StataNow/SE 19.5
    r_neg = (-0.7)..0.3
    r_rev = 0.3..(-0.7)
    r_col = (-0.7)::0.3
    st_numscalar("rng_cols", cols(r_neg))
    st_numscalar("rng_rev_cols", cols(r_rev))
    st_numscalar("rng_col_rows", rows(r_col))
    st_numscalar("rng_el2", r_neg[2])
}
r6_run()
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(scalar(&host, "p01_scalar"), 7.0, "{engine:?}");
            assert_eq!(scalar(&host, "p01_indexed"), 7.0, "{engine:?}");
            assert_eq!(scalar(&host, "p01_arr2"), 7.0, "{engine:?}");
            assert_eq!(scalar(&host, "p01_arr2_newx"), 5.0, "{engine:?}");
            assert_eq!(scalar(&host, "p11_holder_cols"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "p11_holder_flag"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "p11_dag_cols"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "rng_cols"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "rng_rev_cols"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "rng_col_rows"), 2.0, "{engine:?}");
            assert_eq!(
                scalar(&host, "rng_el2").to_bits(),
                (-0.7f64 + 1.0f64).to_bits(),
                "{engine:?}"
            );

            // Cyclic class types (with new(), without new(), mutual cycle) MUST
            // fail instantaneously with r(3003) instead of hanging exponentially.
            let cyc_defs = r#"
class GTree {
    public:
        real scalar key
        class GTree scalar left
        class GTree scalar right
        void new()
}
void GTree::new() {
    key = 0
}
class GNoCtor {
    public:
        class GNoCtor scalar left
        class GNoCtor scalar right
}
class GA {
    public:
        class GB scalar b1
        class GB scalar b2
        void new()
}
class GB {
    public:
        class GA scalar a1
        class GA scalar a2
}
void GA::new() {
}
"#;
            vm.run(&mut host, cyc_defs.as_bytes(), &RunOptions::abort())
                .unwrap();
            for probe in ["GTree(4)", "GNoCtor(1, 2)", "GA(1, 2)"] {
                let err = vm
                    .run(&mut host, probe.as_bytes(), &RunOptions::abort())
                    .unwrap_err();
                assert_eq!(err.stata_rc(), 3003, "{probe} {engine:?}");
            }
            // Submatrix corner > dim returns r(3301) without saturating.
            let corner_err = vm
                .run(
                    &mut host,
                    b"A_c = (1, 2); B_c = A_c[|1, 1 \\ 1, 1e20|]",
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(corner_err.stata_rc(), 3301);
        }

        // Fallible workspace OOM checks on lefteigensystem, invsym(A, order), _svsolve,
        // and streaming Unicode transforms (ustrupper, ustrlower, strproper, ustrreverse).
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        vm.run(
            &mut host,
            r#"
A_e = I(5) + J(5, 5, 0.25)
V_e = .; L_e = .
A_s = I(5) * 4 + J(5, 5, 0.25)
Ord_s = (1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2)
B_s = J(5, 4, 1)
S_u = "αβγΟΣ " * 40
"#
            .as_bytes(),
            &RunOptions::abort(),
        )
        .unwrap();
        {
            let _guard = crate::value::TestAllocLimitGuard::new(16);
            for stmt in [
                "lefteigensystem(A_e, V_e, L_e)",
                "eigensystem(A_e, V_e, L_e)",
                "Z = invsym(A_s, Ord_s)",
                "A_tmp = A_s; B_tmp = B_s; r = _svsolve(A_tmp, B_tmp)",
                "U1 = ustrupper(S_u)",
                "U2 = ustrlower(S_u)",
                "U3 = strproper(S_u)",
                "U4 = ustrreverse(S_u)",
            ] {
                let err = vm
                    .run(&mut host, stmt.as_bytes(), &RunOptions::abort())
                    .unwrap_err();
                assert_eq!(err.stata_rc(), 3900, "expected r(3900) for {stmt}");
            }
        }
    }

    #[test]
    fn m1_round7_receiver_unicode_logical_cycle_estimator_and_linalg_oom() {
        // P0-1 (all 6 scenarios + arr[1]=C() vs *p=C() + w.c vs w.c[1]),
        // P0-2 (all 8 Unicode Final_Sigma strings), P1-1 (logical Void operands -> r(3204)),
        // P1-3 (indirect struct cycles -> r(3304), mixed struct/class cycles, 70-class acyclic
        // chain -> r(3003)), P1-5 (Arc<PointerPath> J(2,2,&(b.x)) CoW + 1x1 RealMatrixBuilder),
        // and P1-6 (class-local-free Fast deref-subscript execution counter assertion).
        let p01_p02_src = r#"
struct R7B {
    real scalar x
}
class R7C {
    public:
        real scalar x
        struct R7B scalar b
        real scalar bump()
        real scalar bump_body()
        real scalar bump_nested()
        real scalar go_sub()
        real scalar go_subm()
        real scalar go_flag()
        real scalar go_w()
}
class R7W {
    public:
        class R7C scalar c
}
real scalar r7_reset(class R7C rowvector arr) {
    arr[2] = R7C()
    arr[2].x = 5
    return(100)
}
real scalar r7_reset_nested(class R7C rowvector arr) {
    arr[2] = R7C()
    arr[2].b.x = 5
    return(100)
}
real scalar R7C::bump(real scalar k) {
    x = x + k
    return(x)
}
real scalar R7C::bump_body(class R7C rowvector arr) {
    arr[2] = R7C()
    arr[2].x = 5
    x = x + 100
    return(x)
}
real scalar R7C::bump_nested(real scalar k) {
    b.x = b.x + k
    return(b.x)
}
real scalar R7C::go_sub(class R7C rowvector arr, real scalar y) {
    arr[2] = R7C()
    b.x = 11
    return(y)
}
real scalar R7C::go_subm(class R7C rowvector arr, real scalar y) {
    arr[|1, 1 \ 1, 2|] = R7C(1, 2)
    b.x = 11
    return(y)
}
real scalar R7C::go_flag(transmorphic arr, real scalar flag) {
    pointer scalar p
    p = &(arr[1])
    if (flag) *p = R7C()
    else arr[1] = R7C()
    arr[1].x = 5
    x = x + 1
    return(x)
}
real scalar R7C::go_w(class R7W scalar w) {
    w.c = R7C()
    w.c.x = 5
    x = x + 1
    return(x)
}
void r7_p01_run() {
    class R7C rowvector arr
    class R7W scalar w
    pointer scalar p

    // 1. arr[2].bump(r7_reset(arr)) -> (105, 105)
    arr = R7C(1, 2); arr[2].x = 7
    st_numscalar("f1_r", arr[2].bump(r7_reset(arr)))
    st_numscalar("f1_x", arr[2].x)

    // 2. pointer p = &(arr[2]); p->bump(r7_reset(arr)) -> (105, 105)
    arr = R7C(1, 2); arr[2].x = 7
    p = &(arr[2])
    st_numscalar("f2_r", p->bump(r7_reset(arr)))
    st_numscalar("f2_x", arr[2].x)

    // 3. method body overwrites arr[2], then x = x + 100 -> (105, 105)
    arr = R7C(1, 2); arr[2].x = 7
    st_numscalar("f3_r", arr[2].bump_body(arr))
    st_numscalar("f3_x", arr[2].x)

    // 4. nested struct member under element receiver -> (105, 105)
    arr = R7C(1, 2); arr[2].b.x = 7
    st_numscalar("f4_r", arr[2].bump_nested(r7_reset_nested(arr)))
    st_numscalar("f4_x", arr[2].b.x)

    // 5. arr[2].go_sub(arr, arr[2].b.x) -> (7, 11)
    arr = R7C(1, 2); arr[2].b.x = 7
    st_numscalar("f5_r", arr[2].go_sub(arr, arr[2].b.x))
    st_numscalar("f5_x", arr[2].b.x)

    // 6. arr[2].go_subm(arr, arr[2].b.x) with submatrix overwrite -> (7, 11)
    arr = R7C(1, 2); arr[2].b.x = 7
    st_numscalar("f6_r", arr[2].go_subm(arr, arr[2].b.x))
    st_numscalar("f6_x", arr[2].b.x)

    // 7. arr[1] = R7C() vs *p = R7C() both yield (6, 6)
    arr = R7C(1, 2); arr[1].x = 7
    st_numscalar("a0_r", arr[1].go_flag(arr, 0))
    st_numscalar("a0_x", arr[1].x)
    arr = R7C(1, 2); arr[1].x = 7
    st_numscalar("a1_r", arr[1].go_flag(arr, 1))
    st_numscalar("a1_x", arr[1].x)

    // 8. w.c.go_w(w) -> (6, 6) vs w.c[1].go_w(w) -> (8, 5)
    w = R7W(); w.c.x = 7
    st_numscalar("ws_r", w.c.go_w(w))
    st_numscalar("ws_x", w.c.x)
    w = R7W(); w.c.x = 7
    st_numscalar("wi_r", w.c[1].go_w(w))
    st_numscalar("wi_x", w.c.x)
}
r7_p01_run()

// Unicode Final_Sigma parity across all 8 cases
st_numscalar("u1", ustrlower("ΑΣ" + uchar(8217) + "Α") == ("ασ" + uchar(8217) + "α"))
st_numscalar("u2", ustrlower("ΑΣ" + uchar(173) + "Α") == ("ασ" + uchar(173) + "α"))
st_numscalar("u3", ustrlower("ΑΣ^Α") == "ασ^α")
st_numscalar("u4", ustrlower("ΑΣ" + uchar(183) + "Α") == ("ασ" + uchar(183) + "α"))
st_numscalar("u5", ustrlower("ΑΣ" + uchar(8205) + "Α") == ("ασ" + uchar(8205) + "α"))
st_numscalar("u6", ustrlower("ΑΣ" + uchar(688)) == ("ας" + uchar(688)))
st_numscalar("u7", ustrlower("Α" + uchar(8217) + "Σ") == ("α" + uchar(8217) + "ς"))
st_numscalar("u8", ustrlower("Α" + uchar(173) + "Σ") == ("α" + uchar(173) + "ς"))
st_numscalar("u9", ustrlower("Α" + uchar(183) + "Σ") == ("α" + uchar(183) + "ς"))

// pointer path matrix CoW sharing
struct R7Pair {
    real scalar x, y
}
void r7_ptr_cow() {
    struct R7Pair scalar b
    pointer matrix P
    b.x = 11
    b.y = 22
    P = J(2, 2, &(b.x))
    P[1, 1] = &(b.y)
    st_numscalar("pcow_11", *(P[1, 1]))
    st_numscalar("pcow_22", *(P[2, 2]))
}
r7_ptr_cow()
"#;

        let p11_src = r#"
void r7_nop() {
}
real scalar r7_bump(real scalar k) {
    k = k + 1
    return(1)
}
real scalar r7_and_l() { return(r7_nop() & 1); }
real scalar r7_or_r()  { return(1 | r7_nop()); }
real scalar r7_and_r() { return(0 & r7_nop()); }
real scalar r7_or_l()  { return(r7_nop() | 0); }
real scalar r7_eager() {
    real scalar k, a, b
    k = 0
    a = 0 & r7_bump(k)
    b = 1 | r7_bump(k)
    return(100 * k + 10 * a + b)
}
"#;

        let p16_deref_src = r#"
struct R7DerefBox {
    real scalar x
}
real scalar r7_kd1(real rowvector v) {
    v = (9, 10)
    return(1)
}
real scalar r7_kd2(real rowvector v) {
    v = (9, 10)
    return(2)
}
void r7_deref_fast() {
    real rowvector v, subm
    struct R7DerefBox rowvector arr
    pointer scalar p, q
    real scalar i
    v = (3, 4); p = &v
    st_numscalar("d_val", (*p)[r7_kd1(v)])
    v = (3, 4); p = &v; q = &((*p)[r7_kd1(v)])
    st_numscalar("d_addr", *q)
    v = (3, 4); p = &v
    subm = (*p)[|1, 1 \ 1, r7_kd2(v)|]
    st_numscalar("d_s1", subm[1])
    st_numscalar("d_s2", subm[2])
    v = (3, 4)
    st_numscalar("d_vval", v[r7_kd1(v)])
    v = (3, 4); q = &(v[r7_kd1(v)])
    st_numscalar("d_vaddr", *q)
    arr = R7DerefBox(1, 2)
    arr[1].x = 10; arr[2].x = 20
    i = 1; p = &(arr[i++..2])
    st_numscalar("d_ai", i)
    st_numscalar("d_ac", cols(*p))
}
r7_deref_fast()
"#;

        // Build a 70-class acyclic chain (with and without new()) for P1-3 depth bound check.
        let mut chain_src = String::new();
        for i in (0..=70).rev() {
            chain_src.push_str(&format!("class R7Ch{i} {{\npublic:\n"));
            if i < 70 {
                chain_src.push_str(&format!("    class R7Ch{} scalar nxt\n", i + 1));
            } else {
                chain_src.push_str("    real scalar x\n    void new()\n");
            }
            chain_src.push_str("}\n");
        }
        chain_src.push_str("void R7Ch70::new() { x = 1; }\n");
        for i in (0..=70).rev() {
            chain_src.push_str(&format!("class R7NoC{i} {{\npublic:\n"));
            if i < 70 {
                chain_src.push_str(&format!("    class R7NoC{} scalar nxt\n", i + 1));
            } else {
                chain_src.push_str("    real scalar x\n");
            }
            chain_src.push_str("}\n");
        }
        chain_src.push_str(
            r#"
struct R7MutA {
    struct R7MutB scalar b
}
struct R7MutB {
    struct R7MutA scalar a
}
struct R7MixS {
    class R7MixC scalar c
}
class R7MixC {
    public:
        struct R7MixS scalar s
}
"#,
        );

        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, p01_p02_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("p01/p02 {engine:?}: {e}"));
            for (k, exp) in [
                ("f1_r", 105.0),
                ("f1_x", 105.0),
                ("f2_r", 105.0),
                ("f2_x", 105.0),
                ("f3_r", 105.0),
                ("f3_x", 105.0),
                ("f4_r", 105.0),
                ("f4_x", 105.0),
                ("f5_r", 7.0),
                ("f5_x", 11.0),
                ("f6_r", 7.0),
                ("f6_x", 11.0),
                ("a0_r", 6.0),
                ("a0_x", 6.0),
                ("a1_r", 6.0),
                ("a1_x", 6.0),
                ("ws_r", 6.0),
                ("ws_x", 6.0),
                ("wi_r", 8.0),
                ("wi_x", 5.0),
                ("u1", 1.0),
                ("u2", 1.0),
                ("u3", 1.0),
                ("u4", 1.0),
                ("u5", 1.0),
                ("u6", 1.0),
                ("u7", 1.0),
                ("u8", 1.0),
                ("u9", 1.0),
                ("pcow_11", 22.0),
                ("pcow_22", 11.0),
            ] {
                assert_eq!(scalar(&host, k), exp, "{k} {engine:?}");
            }

            // AST and Fast both return r(3204) on Void logical operands and remain eager.
            vm.run(&mut host, p11_src.as_bytes(), &RunOptions::abort())
                .unwrap();
            for probe in ["r7_and_l()", "r7_or_r()", "r7_and_r()", "r7_or_l()"] {
                let err = vm
                    .run(&mut host, probe.as_bytes(), &RunOptions::abort())
                    .unwrap_err();
                assert_eq!(err.stata_rc(), 3204, "{probe} {engine:?}");
            }
            vm.run(
                &mut host,
                b"st_numscalar(\"p11_eager\", r7_eager())",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "p11_eager"), 201.0, "{engine:?}");

            // Indirect struct cycles -> r(3304), mixed cycles -> r(3304),
            // 70-class acyclic chains -> r(3003) without stack overflow.
            vm.run(&mut host, chain_src.as_bytes(), &RunOptions::abort())
                .unwrap();
            for (probe, exp_rc) in [
                ("R7MutA()", 3304),
                ("R7MutA(1, 2)", 3304),
                ("R7MixS()", 3304),
                ("R7MixC()", 3304),
                ("R7Ch0()", 3003),
                ("R7Ch0(1, 2)", 3003),
                ("R7NoC0()", 3003),
                ("R7NoC0(1, 2)", 3003),
            ] {
                let err = vm
                    .run(&mut host, probe.as_bytes(), &RunOptions::abort())
                    .unwrap_err();
                assert_eq!(err.stata_rc(), exp_rc, "{probe} {engine:?}");
            }

            // class-local-free deref-subscript driver MUST execute via Fast when Fast is selected.
            let mut vm_d = MataVm::new();
            vm_d.set_engine_mode(engine);
            vm_d.set_collect_counters(true);
            let mut host_d = TestHost::default();
            vm_d.run(&mut host_d, p16_deref_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("p16 {engine:?}: {e}"));
            assert_eq!(scalar(&host_d, "d_val"), 9.0, "{engine:?}");
            assert_eq!(scalar(&host_d, "d_addr"), 9.0, "{engine:?}");
            assert_eq!(scalar(&host_d, "d_s1"), 9.0, "{engine:?}");
            assert_eq!(scalar(&host_d, "d_s2"), 10.0, "{engine:?}");
            assert_eq!(scalar(&host_d, "d_vval"), 9.0, "{engine:?}");
            assert_eq!(scalar(&host_d, "d_vaddr"), 9.0, "{engine:?}");
            assert_eq!(scalar(&host_d, "d_ai"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host_d, "d_ac"), 2.0, "{engine:?}");
            let c = vm_d.exec_counters();
            match engine {
                MataEngineMode::Bytecode => {
                    assert!(
                        c.bytecode_calls >= 6 && c.ast_calls == 0,
                        "P1-6: Bytecode deref driver fell back to AST! bytecode_calls={} ast_calls={}",
                        c.bytecode_calls,
                        c.ast_calls
                    );
                }
                MataEngineMode::Ast => {
                    assert!(c.ast_calls >= 6 && c.bytecode_calls == 0);
                }
            }
        }

        // Constructor-bearing classes holding shared strings or external refs construct
        // cleanly without false `r(3900)` rejection.
        {
            let mut vm = MataVm::new();
            let mut host = TestHost::default();
            let est_src = r#"
class R7SharedStr {
    public:
        string matrix s
        void new()
}
void R7SharedStr::new() {
    s = J(10, 10, "x" * 250000)
}
G_BIG_STR = J(10, 10, "y" * 250000)
class R7ExtRef {
    public:
        string matrix s
        void new()
}
void R7ExtRef::new() {
    external G_BIG_STR
    s = G_BIG_STR
}
arr_shared = R7SharedStr(1, 4)
arr_ext = R7ExtRef(1, 4)
st_numscalar("arr_shared_cols", cols(arr_shared))
st_numscalar("arr_ext_cols", cols(arr_ext))
"#;
            vm.run(&mut host, est_src.as_bytes(), &RunOptions::abort())
                .unwrap();
            assert_eq!(scalar(&host, "arr_shared_cols"), 4.0);
            assert_eq!(scalar(&host, "arr_ext_cols"), 4.0);
        }

        // 1x1 RealMatrixBuilder stores inline with zero Vec allocation.
        {
            let _guard = crate::value::TestAllocLimitGuard::new(0);
            let mut b = crate::value::RealMatrixBuilder::new(1, 1).expect("1x1 builder zero alloc");
            b.push(crate::value::MataReal::new(42.0));
            let m = b.finish().expect("1x1 finish zero alloc");
            assert_eq!(m.shape(), (1, 1));
            assert_eq!(m.as_slice()[0].value(), Some(42.0));
        }

        // Sweep fail_on_nth(1..=10) across linalg.rs & eigen.rs so later internal allocations
        // (such as sweep() column buffer, cholesky_checked() diag, lu_diag, svd_thin, fullsvd) are
        // verified individually instead of being masked by the first allocation.
        {
            let mut vm = MataVm::new();
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
A_p = I(5) * 4 + J(5, 5, 0.25)
Ord_p = (1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2)
B_p = J(5, 3, 1)
U_p = .; s_p = .; Vt_p = .; V_p = .; L_p = .
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap();
            for stmt in [
                "Z = invsym(A_p)",
                "Z = invsym(A_p, Ord_p)",
                "Z = cholinv(A_p)",
                "Z = luinv(A_p)",
                "svd(A_p, U_p, s_p, Vt_p)",
                "fullsvd(A_p, U_p, s_p, Vt_p)",
                "eigensystem(A_p, V_p, L_p)",
            ] {
                let mut saw_oom = false;
                for nth in 1..=10 {
                    let _guard = crate::value::TestAllocLimitGuard::fail_on_nth(nth);
                    match vm.run(&mut host, stmt.as_bytes(), &RunOptions::abort()) {
                        Ok(()) => break,
                        Err(e) => {
                            assert_eq!(
                                e.stata_rc(),
                                3900,
                                "stmt={stmt} fail_on_nth({nth}) returned {e}"
                            );
                            saw_oom = true;
                        }
                    }
                }
                assert!(saw_oom, "expected at least one OOM hit for {stmt}");
            }
        }
    }

    #[test]
    fn m1_round8_rowshape_view_fread_and_struct_depth_parity() {
        // 1. Live Stata 19.5 parity: reshaping a struct matrix replaces the container slot,
        //    detaching any saved element-member pointers (`*pa` stays `31`, `*pa = 99` updates
        //    the detached copy while `a[3, 1].x` remains `31`) across all 4 (Engine x Kernel)
        //    modes.
        let rowshape_prog = r#"
struct R8S {
    real scalar x
}
void r8_rowshape_run() {
    struct R8S matrix a, b
    pointer(real scalar) scalar pa, pb
    a = R8S(2, 2)
    a[1, 1].x = 11; a[1, 2].x = 22; a[2, 1].x = 31; a[2, 2].x = 42
    pa = &(a[2, 1].x)
    a = rowshape(a, 4)
    st_numscalar("pre4", *pa)
    *pa = 99
    st_numscalar("pa_after", *pa)
    st_numscalar("a21", a[2, 1].x)
    st_numscalar("a31", a[3, 1].x)

    b = R8S(2, 2)
    b[1, 1].x = 11; b[1, 2].x = 22; b[2, 1].x = 31; b[2, 2].x = 42
    pb = &(b[2, 1].x)
    b = rowshape(b, 1)
    st_numscalar("pre1", *pb)
    *pb = 88
    st_numscalar("pb_after", *pb)
    st_numscalar("b12", b[1, 2].x)
    st_numscalar("b13", b[1, 3].x)
}
r8_rowshape_run()
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run(&mut host, rowshape_prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("engine={engine:?}: {e}"));
            assert_eq!(scalar(&host, "pre4"), 31.0);
            assert_eq!(scalar(&host, "pa_after"), 99.0);
            assert_eq!(scalar(&host, "a21"), 22.0);
            assert_eq!(scalar(&host, "a31"), 31.0);
            assert_eq!(scalar(&host, "pre1"), 31.0);
            assert_eq!(scalar(&host, "pb_after"), 88.0);
            assert_eq!(scalar(&host, "b12"), 22.0);
            assert_eq!(scalar(&host, "b13"), 31.0);
            if engine == MataEngineMode::Bytecode {
                let c = vm.exec_counters();
                assert!(c.bytecode_calls >= 1 && c.ast_calls == 0);
            }
        }

        // 2. Intentional Stata-compatible view materialization — assigning a struct
        //    view member (whether `b.v` or `make().v`) materializes (`isview == 0`), while reading
        //    `b.v` or `make().v` directly preserves the view (`isview == 1`).
        let view_prog = r#"
struct R8V {
    real colvector v
}
struct R8V scalar r8_make_v() {
    struct R8V scalar s
    st_view(s.v, ., "x")
    return(s)
}
void r8_view_run() {
    struct R8V scalar b
    real colvector a1, a2
    b = r8_make_v()
    st_numscalar("iv_bv", isview(b.v))
    st_numscalar("iv_mk", isview(r8_make_v().v))
    a1 = b.v
    st_numscalar("iv_abv", isview(a1))
    a2 = r8_make_v().v
    st_numscalar("iv_amk", isview(a2))
    a1[1] = 77
    a2[1] = 88
    st_numscalar("after_a", b.v[1])
    b.v[1] = 55
    st_numscalar("after_bv", b.v[1])
    st_numscalar("a1_kept", a1[1])
    st_numscalar("a2_kept", a2[1])
}
r8_view_run()
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost {
                column: vec![MataReal::new(1.0), MataReal::new(2.0), MataReal::new(3.0)],
                ..Default::default()
            };
            vm.run(&mut host, view_prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("engine={engine:?}: {e}"));
            assert_eq!(scalar(&host, "iv_bv"), 1.0);
            assert_eq!(scalar(&host, "iv_mk"), 1.0);
            assert_eq!(scalar(&host, "iv_abv"), 0.0);
            assert_eq!(scalar(&host, "iv_amk"), 0.0);
            assert_eq!(scalar(&host, "after_a"), 1.0);
            assert_eq!(scalar(&host, "after_bv"), 55.0);
            assert_eq!(scalar(&host, "a1_kept"), 77.0);
            assert_eq!(scalar(&host, "a2_kept"), 88.0);
            assert_eq!(host.column[0].value(), Some(55.0));
        }

        // 3. Short `fread(fh, 8*1024*1024)` allocates only actual bytes read (no 8 MiB
        //    spare capacity retained) and handles OOM cleanly via `fail_on_nth`.
        {
            let tmp_path = std::env::temp_dir()
                .join(format!("rustata_m1_r8_fread_{}.txt", std::process::id()));
            std::fs::write(&tmp_path, b"hello!").unwrap();
            let path_escaped = tmp_path.to_string_lossy().replace('\\', "/");
            let fread_prog = format!(
                r#"
class R8FreadHolder {{
public:
    string scalar data
    void new()
}}
void R8FreadHolder::new() {{
    real scalar fh
    fh = fopen("{path_escaped}", "r")
    data = fread(fh, 8388608)
    fclose(fh)
}}
h = R8FreadHolder(1, 10)
st_numscalar("f_len", strlen(h[1, 10].data))
st_numscalar("f_ok", h[1, 10].data == "hello!")
"#
            );
            let mut vm = MataVm::new();
            let mut host = TestHost::default();
            // Even with a tight 65536-element alloc cap, 10 short `fread(fh, 8 MiB)` reads MUST
            // succeed cleanly without ever attempting an 8 MiB allocation!
            {
                let _guard = crate::value::TestAllocLimitGuard::new(65536);
                vm.run(&mut host, fread_prog.as_bytes(), &RunOptions::abort())
                    .expect("10 short fread(fh, 8 MiB) must succeed under 64 KiB cap");
            }
            assert_eq!(scalar(&host, "f_len"), 6.0);
            assert_eq!(scalar(&host, "f_ok"), 1.0);
            // Verify `fread` hits clean `r(3900)` under `fail_on_nth` OOM injection.
            let oom_prog = format!(
                r#"
fh_oom = fopen("{path_escaped}", "r")
s_oom = fread(fh_oom, 8388608)
"#
            );
            let mut saw_oom = false;
            for nth in 1..=6 {
                let mut vm2 = MataVm::new();
                let mut host2 = TestHost::default();
                let _guard = crate::value::TestAllocLimitGuard::fail_on_nth(nth);
                match vm2.run(&mut host2, oom_prog.as_bytes(), &RunOptions::abort()) {
                    Ok(()) => break,
                    Err(e) => {
                        assert_eq!(e.stata_rc(), 3900, "fread fail_on_nth({nth}) returned {e}");
                        saw_oom = true;
                    }
                }
            }
            assert!(saw_oom, "expected fread OOM hit");
            let _ = std::fs::remove_file(&tmp_path);
        }

        // 4. 64 nested `C::new()` calling `S()` AND 65/100-level acyclic
        //    struct chains MUST succeed (`rc = 0`), while indirect/mixed struct cycles return
        //    `r(3304)` and 70-class constructor chains return `r(3003)`.
        {
            let mut deep_src = String::new();
            deep_src.push_str("struct R8Leaf {\n    real scalar x\n}\n");
            deep_src.push_str("class R8DepthC {\npublic:\n    real scalar n\n    void new()\n}\n");
            deep_src.push_str(
                "void R8DepthC::new() {\n    external real scalar r8_k\n    transmorphic child\n    struct R8Leaf scalar s\n    r8_k = r8_k + 1\n    if (r8_k < 64) {\n        child = R8DepthC()\n        n = child.n + 1\n    } else {\n        s = R8Leaf()\n        s.x = 1\n        n = s.x\n    }\n}\n",
            );
            // 100-level acyclic struct chain: R8S100 -> R8S99 -> ... -> R8S1
            deep_src.push_str("struct R8S1 {\n    real scalar x\n}\n");
            for i in 2..=100 {
                deep_src.push_str(&format!(
                    "struct R8S{i} {{\n    struct R8S{} scalar nxt\n}}\n",
                    i - 1
                ));
            }
            deep_src.push_str(
                r#"
void r8_depth_run() {
    external real scalar r8_k
    class R8DepthC scalar c
    struct R8S65 scalar s65
    struct R8S100 scalar s100
    r8_k = 0
    c = R8DepthC()
    st_numscalar("c64_n", c.n)
    s65 = R8S65()
    st_numscalar("s65_ok", eltype(s65) == "struct")
    s100 = R8S100()
    st_numscalar("s100_ok", eltype(s100) == "struct")
}
r8_depth_run()
"#,
            );
            for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut host = TestHost::default();
                vm.run(&mut host, deep_src.as_bytes(), &RunOptions::abort())
                    .unwrap_or_else(|e| panic!("engine={engine:?}: {e}"));
                assert_eq!(scalar(&host, "c64_n"), 64.0);
                assert_eq!(scalar(&host, "s65_ok"), 1.0);
                assert_eq!(scalar(&host, "s100_ok"), 1.0);
            }
        }
    }

    #[test]
    fn m1_round10_var_ctor_and_stritrim_parity() {
        // 1. Variable-sized class constructor where only the first
        //    instance allocates a large payload must NEVER extrapolate instance #1's footprint
        //    across the remaining `total - 1` instances, while genuine per-instance exhaustion
        //    still returns clean `r(3900)`.
        let vary_src = r#"
class R10Vary {
public:
    real rowvector big
    real scalar id
    void new()
}
void R10Vary::new() {
    external real scalar r10_k
    r10_k = r10_k + 1
    id = r10_k
    if (r10_k == 1) big = J(1, 300000, 1)
}
void r10_vary_run() {
    external real scalar r10_k
    class R10Vary rowvector v
    r10_k = 0
    v = R10Vary(1, 1000)
    st_numscalar("v_cols", cols(v))
    st_numscalar("v_first", cols(v[1].big))
    st_numscalar("v_last", cols(v[1000].big))
}
r10_vary_run()
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            // 300_000 * 8 = 2.4 MB for instance #1, while 999 * 2.4 MB = 2.4 GB >> 8 MB limit!
            let _guard = crate::value::TestAllocLimitGuard::new(8 * 1024 * 1024);
            vm.run(&mut host, vary_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("engine={engine:?}: {e}"));
            assert_eq!(scalar(&host, "v_cols"), 1000.0);
            assert_eq!(scalar(&host, "v_first"), 300_000.0);
            assert_eq!(scalar(&host, "v_last"), 0.0);
        }
        // Genuine exhaustion inside incremental constructor loop still fails cleanly with r(3900).
        {
            let mut vm = MataVm::new();
            let mut host = TestHost::default();
            let oom_ctor_src = r#"
class R10Heavy {
public:
    real rowvector big
    void new()
}
void R10Heavy::new() {
    big = J(1, 5000, 1)
}
"#;
            vm.run(&mut host, oom_ctor_src.as_bytes(), &RunOptions::abort())
                .unwrap();
            let _guard = crate::value::TestAllocLimitGuard::new(4096);
            let err = vm
                .run(&mut host, b"arr = R10Heavy(1, 4)", &RunOptions::abort())
                .expect_err("heavy constructor exceeding limit must return r(3900)");
            assert_eq!(err.stata_rc(), 3900);
            drop(_guard);
            // Step-by-step `fail_on_nth` sweep proves every inner allocation fails cleanly with r(3900).
            let mut saw_oom = false;
            for nth in 1..=8 {
                let _g = crate::value::TestAllocLimitGuard::fail_on_nth(nth);
                let res = vm.run(&mut host, b"arr = R10Heavy(1, 4)", &RunOptions::abort());
                if let Err(e) = res {
                    assert_eq!(e.stata_rc(), 3900, "fail_on_nth({nth}) returned {e}");
                    saw_oom = true;
                }
            }
            assert!(
                saw_oom,
                "fail_on_nth sweep must exercise at least one r(3900)"
            );
        }

        // 2. `stritrim()` measures exact trimmed length before allocating (preserving
        //    leading/trailing spaces) and retains ZERO slack capacity; `char()` likewise allocates
        //    exact valid byte count.
        {
            let mut vm = MataVm::new();
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
s_big = "a" + " " * 100000 + "b"
s_pad = "  a" + " " * 100000 + "b   "
s_all = "   "
m_big = J(1, 40, s_big)
m_miss = J(1, 10000, .)
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap();
            // Tight 4 KiB per-allocation ceiling: `stritrim(J(1, 40, s_big))` MUST succeed because
            // each 3-byte result allocates exactly 3 bytes (never 100_002 bytes!).
            let _guard = crate::value::TestAllocLimitGuard::new(4096);
            vm.run(
                &mut host,
                r#"
out_big = stritrim(m_big)
out_pad = stritrim(s_pad)
out_all = stritrim(s_all)
out_empty = stritrim("")
out_char = char(m_miss)
st_numscalar("itrim_sum", sum(strlen(out_big)))
st_numscalar("itrim_pad_ok", out_pad == "  a b   ")
st_numscalar("itrim_all_ok", out_all == "   ")
st_numscalar("itrim_empty_ok", out_empty == "")
st_numscalar("char_len", strlen(out_char))
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "itrim_sum"), 120.0);
            assert_eq!(scalar(&host, "itrim_pad_ok"), 1.0);
            assert_eq!(scalar(&host, "itrim_all_ok"), 1.0);
            assert_eq!(scalar(&host, "itrim_empty_ok"), 1.0);
            assert_eq!(scalar(&host, "char_len"), 0.0);

            let out_big_id = *vm.globals.get("out_big").unwrap();
            let MataValue::StringMatrix(sm) = vm.slots.get(out_big_id).unwrap() else {
                panic!("expected string matrix");
            };
            assert_eq!(sm.as_slice()[0].as_bytes(), b"a b");
            assert_eq!(
                sm.as_slice()[0].capacity(),
                3,
                "stritrim must not retain input-sized buffer capacity"
            );

            let out_char_id = *vm.globals.get("out_char").unwrap();
            let MataValue::StringMatrix(cm) = vm.slots.get(out_char_id).unwrap() else {
                panic!("expected string scalar");
            };
            assert_eq!(
                cm.as_slice()[0].capacity(),
                0,
                "char() on all-missing matrix must not retain input-sized buffer capacity"
            );
        }
    }

    #[test]
    fn m1_round11_ptr_detach_files_and_wide_colsum_parity() {
        // 1. Escaped member pointers (`forward`, `store_nested`, ancestor-first
        //    re-rooting, field replacement vs container replacement, struct element overwrite,
        //    and bounded `detached_ptr_slots` GC across 500 overwrite iterations) across all 4
        //    (Engine x Kernel) modes.
        let ptr_prog = r#"
struct R11Box {
    real scalar x
}
struct R11Outer {
    struct R11Box scalar b
}
void r11_store(real scalar x, pointer scalar p) {
    p = &x
}
void r11_store_box(struct R11Box scalar x, pointer(struct R11Box) scalar p) {
    p = &x
}
void r11_forward(real scalar x, pointer scalar p) {
    r11_store(x, p)
}
void r11_store_nested(struct R11Box scalar b, pointer scalar p) {
    p = &(b.x)
}
void r11_ptr_run() {
    struct R11Box scalar b
    struct R11Outer scalar o
    struct R11Box matrix a
    pointer scalar p, q, r, p2, r2, pf, rf
    pointer(struct R11Box) scalar p1, r1, pe
    real scalar i

    // C1: forward(b.x, p) + direct q = &(b.x) + b = R11Box()
    b = R11Box()
    b.x = 7
    q = &(b.x)
    r11_forward(b.x, p)
    st_numscalar("c1_eq0", p == q)
    b = R11Box()
    b.x = 5
    r = &(b.x)
    st_numscalar("c1_p", *p)
    st_numscalar("c1_q", *q)
    st_numscalar("c1_eq1", p == q)
    st_numscalar("c1_eqnew", p == r)
    *p = 19
    st_numscalar("c1_pw", *p)
    st_numscalar("c1_qw", *q)
    st_numscalar("c1_bx", b.x)

    // C2: store_nested(o.b, p) + o = R11Outer()
    o = R11Outer()
    o.b.x = 7
    r11_store_nested(o.b, p)
    o = R11Outer()
    o.b.x = 5
    r = &(o.b.x)
    st_numscalar("c2_p", *p)
    st_numscalar("c2_eqnew", p == r)
    *p = 23
    st_numscalar("c2_pw", *p)
    st_numscalar("c2_obx", o.b.x)

    // C3: o.b replaced while p1=&(o.b) stays attached and p2=&(o.b.x) detaches
    o = R11Outer()
    o.b.x = 7
    p1 = &(o.b)
    p2 = &(o.b.x)
    o.b = R11Box()
    o.b.x = 5
    r1 = &(o.b)
    r2 = &(o.b.x)
    st_numscalar("c3_p1x", p1->x)
    st_numscalar("c3_p2", *p2)
    st_numscalar("c3_eq1", p1 == r1)
    st_numscalar("c3_eq2", p2 == r2)

    // C4: o replaced -> p1 detaches ancestor-first, p2 re-roots onto p1 so p2 == &(p1->x)
    o = R11Outer()
    o.b.x = 7
    p1 = &(o.b)
    p2 = &(o.b.x)
    o = R11Outer()
    o.b.x = 5
    *p2 = 19
    r2 = &(p1->x)
    st_numscalar("c4_p1x", p1->x)
    st_numscalar("c4_p2", *p2)
    st_numscalar("c4_eq", p2 == r2)
    st_numscalar("c4_obx", o.b.x)

    // C5: a[2,1] overwritten -> pe=&(a[2,1]) stays attached, pf=&(a[2,1].x) detaches;
    //     overwriting a different element a[1,2] leaves pf2=&(a[2,1].x) attached.
    a = R11Box(2, 2)
    a[2, 1].x = 21
    pe = &(a[2, 1])
    pf = &(a[2, 1].x)
    a[2, 1] = R11Box()
    a[2, 1].x = 55
    rf = &(a[2, 1].x)
    st_numscalar("c5_pex", pe->x)
    st_numscalar("c5_pf", *pf)
    st_numscalar("c5_eqf", pf == rf)
    pe->x = 88
    st_numscalar("c5_a21x", a[2, 1].x)
    a[1, 2] = R11Box()
    a[1, 2].x = 44
    st_numscalar("c5_rf_kept", *rf)

    // Loop leak check: 500 detachments with overwritten `p` must reclaim dead detached slots.
    for (i = 1; i <= 500; i++) {
        b = R11Box()
        b.x = i
        p = &(b.x)
        b = R11Box()
    }
    st_numscalar("loop_last", *p)
}
r11_ptr_run()
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run(&mut host, ptr_prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("engine={engine:?}: {e}"));
            assert_eq!(scalar(&host, "c1_eq0"), 1.0);
            assert_eq!(scalar(&host, "c1_p"), 7.0);
            assert_eq!(scalar(&host, "c1_q"), 7.0);
            assert_eq!(scalar(&host, "c1_eq1"), 1.0);
            assert_eq!(scalar(&host, "c1_eqnew"), 0.0);
            assert_eq!(scalar(&host, "c1_pw"), 19.0);
            assert_eq!(scalar(&host, "c1_qw"), 19.0);
            assert_eq!(scalar(&host, "c1_bx"), 5.0);

            assert_eq!(scalar(&host, "c2_p"), 7.0);
            assert_eq!(scalar(&host, "c2_eqnew"), 0.0);
            assert_eq!(scalar(&host, "c2_pw"), 23.0);
            assert_eq!(scalar(&host, "c2_obx"), 5.0);

            assert_eq!(scalar(&host, "c3_p1x"), 5.0);
            assert_eq!(scalar(&host, "c3_p2"), 7.0);
            assert_eq!(scalar(&host, "c3_eq1"), 1.0);
            assert_eq!(scalar(&host, "c3_eq2"), 0.0);

            assert_eq!(scalar(&host, "c4_p1x"), 19.0);
            assert_eq!(scalar(&host, "c4_p2"), 19.0);
            assert_eq!(scalar(&host, "c4_eq"), 1.0);
            assert_eq!(scalar(&host, "c4_obx"), 5.0);

            assert_eq!(scalar(&host, "c5_pex"), 55.0);
            assert_eq!(scalar(&host, "c5_pf"), 21.0);
            assert_eq!(scalar(&host, "c5_eqf"), 0.0);
            assert_eq!(scalar(&host, "c5_a21x"), 88.0);
            assert_eq!(scalar(&host, "c5_rf_kept"), 88.0);
            assert_eq!(scalar(&host, "loop_last"), 500.0);

            assert!(
                vm.detached_ptr_slots.len() < 128,
                "detached_ptr_slots leaked: {}",
                vm.detached_ptr_slots.len()
            );
            if engine == MataEngineMode::Bytecode {
                let c = vm.exec_counters();
                assert!(c.bytecode_calls >= 1 && c.ast_calls == 0);
            }
        }

        // 2. Structural constructor preflight counts ONLY guaranteed
        //    own-shell storage (not nested replaceable structs or inline scalars).
        {
            let mut fields = String::new();
            for i in 1..=52 {
                fields.push_str(&format!("    real scalar f{i}\n"));
            }
            let share_prog = format!(
                r#"
struct R11Big {{
{fields}}}
class R11Holder {{
public:
    struct R11Big scalar d
    void new()
}}
void R11Holder::new() {{
    external struct R11Big scalar r11_shared
    d = r11_shared
}}
r11_shared = R11Big()
r11_shared.f1 = 9
"#
            );
            let mut vm = MataVm::new();
            let mut host = TestHost::default();
            vm.run(&mut host, share_prog.as_bytes(), &RunOptions::abort())
                .unwrap();
            let per_inst = vm.min_instance_bytes("R11Holder", true).unwrap();
            assert!(
                per_inst <= 128,
                "R11Holder own shell should not include 52-field nested default struct, got {per_inst}"
            );
            // Under a 400 KiB probe cap, 3,000 instances MUST succeed (3000 * ~88 B = ~264 KiB;
            // counting the nested 52-field struct would have demanded > 5 MiB!).
            let _guard = crate::value::TestAllocLimitGuard::new(400_000);
            vm.run(
                &mut host,
                b"h = R11Holder(1, 3000); st_numscalar(\"hc\", cols(h)); st_numscalar(\"hf\", h[3000].d.f1)",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "hc"), 3000.0);
            assert_eq!(scalar(&host, "hf"), 9.0);
        }

        // 3. `fget()` / `fread()` compact returned strings (zero
        //    geometric spare capacity), handle OOM fallibly with r(3900) without aborting or
        //    corrupting stream position, and short strings (`<= 14` B) stay inline (16 B total).
        {
            assert_eq!(std::mem::size_of::<MataString>(), 16);
            let short = MataString::from("short_14_bytes");
            assert_eq!(short.len(), 14);
            assert_eq!(short.capacity(), 14);

            let mut vm = MataVm::new();
            let mut host = TestHost::default();
            let dir = std::env::temp_dir().join(format!(
                "rustata_r11_files_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let fget_path = dir.join("unterminated.txt");
            let fread_path = dir.join("short.bin");
            // 16,385 bytes (just past a power-of-two boundary 16,384, no trailing newline)
            // previously retained 32,768 bytes of geometric spare capacity!
            let payload = vec![b'x'; 16_385];
            std::fs::write(&fget_path, &payload).unwrap();
            std::fs::write(&fread_path, &payload).unwrap();

            let src = format!(
                r#"
fh = fopen("{}", "r")
s_get = fget(fh)
fclose(fh)
fh2 = fopen("{}", "r")
s_read = fread(fh2, 65536)
fclose(fh2)
st_numscalar("lg", strlen(s_get))
st_numscalar("lr", strlen(s_read))
"#,
                fget_path.display(),
                fread_path.display()
            );
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap();
            assert_eq!(scalar(&host, "lg"), 16_385.0);
            assert_eq!(scalar(&host, "lr"), 16_385.0);
            for gname in ["s_get", "s_read"] {
                let id = *vm.globals.get(gname).unwrap();
                let MataValue::StringMatrix(sm) = vm.slots.get(id).unwrap() else {
                    panic!("expected string scalar {gname}");
                };
                assert_eq!(
                    sm.as_slice()[0].capacity(),
                    16_385,
                    "{gname} retained spare geometric capacity"
                );
            }

            // Fault-inject `fget()` under `fail_on_nth` sweep: must fail cleanly with r(3900)
            // (never abort, never turn OOM into r(691)), AND cursor must stay at start on OOM.
            let open_src = format!("fh_oom = fopen(\"{}\", \"r\")", fget_path.display());
            vm.run(&mut host, open_src.as_bytes(), &RunOptions::abort())
                .unwrap();
            let mut saw_oom = false;
            for nth in 1..=8 {
                let _g = crate::value::TestAllocLimitGuard::fail_on_nth(nth);
                let res = vm.run(&mut host, b"tmp_oom = fget(fh_oom)", &RunOptions::abort());
                match res {
                    Err(e) => {
                        assert_eq!(e.stata_rc(), 3900, "fget fail_on_nth({nth}) returned {e}");
                        saw_oom = true;
                    }
                    Ok(()) => {
                        // Reset file cursor if this iteration succeeded before hitting limit.
                        vm.run(&mut host, b"fseek(fh_oom, 0, -1)", &RunOptions::abort())
                            .unwrap();
                    }
                }
            }
            assert!(saw_oom, "fget fail_on_nth must exercise r(3900)");
            // After OOM recovery, reading succeeds cleanly from the restored cursor position!
            vm.run(
                &mut host,
                b"fseek(fh_oom, 0, -1); s_ok = fget(fh_oom); fclose(fh_oom); st_numscalar(\"lok\", strlen(s_ok))",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "lok"), 16_385.0);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // 4. Wide column reductions (`colsum`, `quadcolsum`, `mean`, `quadmean`,
        //    `colmin`, `colmax`, `matmul`) stack-tile with ZERO duplicate full-width heap buffer
        //    and remain bit-identical across `Ast` and `Bytecode` (including missing values & weights).
        {
            let wide_prog = r#"
void run_wide() {
    external a_cs, a_qcs, a_m, a_mw, a_qm, a_m0, a_mn, a_mx, a_mm, a_mmiss, a_qmmiss
    x = J(3, 1025, 1.25)
    x[2, 513] = -0.5
    x[3, 1025] = 2.75
    w = (1 \ 2 \ 3)
    w0 = (1 \ -1 \ 0)
    a_cs = colsum(x)
    a_qcs = quadcolsum(x)
    a_m = mean(x)
    a_mw = mean(x, w)
    a_qm = quadmean(x, w)
    a_m0 = mean(x, w0)
    a_mn = colmin(x)
    a_mx = colmax(x)
    a_mm = (1, 2, 3) * x
    xm = x
    xm[2, 7] = .
    a_mmiss = mean(xm, w)
    a_qmmiss = quadmean(xm, w)
}
run_wide()
"#;
            let mut snaps: Vec<Vec<(String, Vec<u64>)>> = Vec::new();
            for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut host = TestHost::default();
                vm.run(&mut host, wide_prog.as_bytes(), &RunOptions::abort())
                    .unwrap();
                let mut row_bits = Vec::new();
                for name in [
                    "a_cs", "a_qcs", "a_m", "a_mw", "a_qm", "a_m0", "a_mn", "a_mx", "a_mm",
                    "a_mmiss", "a_qmmiss",
                ] {
                    let MataValue::RealMatrix(m) = vm.global(name).unwrap() else {
                        panic!("expected real matrix {name}");
                    };
                    let bits: Vec<u64> = m
                        .as_slice()
                        .iter()
                        .map(|v| v.to_stata_double().to_bits())
                        .collect();
                    row_bits.push((name.to_string(), bits));
                }
                snaps.push(row_bits);
            }
            assert_eq!(
                snaps[0], snaps[1],
                "wide reductions diverged between Ast and Bytecode"
            );

            // Direct single-allocation proof for wide `k = 1025` (> STACK_ACC_CAP = 256):
            // failing the 2nd allocation (`fail_on_nth(2)`) MUST STILL SUCCEED for `colsum`,
            // `quadcolsum`, `mean`, `quadmean`, `colmin`, `colmax`, and `1x3 * 3x1025` matmul!
            let mut vm = MataVm::new();
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                b"x = J(3, 1025, 1.5); a = (1, 2, 3)",
                &RunOptions::abort(),
            )
            .unwrap();
            for expr in [
                "y = colsum(x)",
                "y = quadcolsum(x)",
                "y = mean(x)",
                "y = quadmean(x)",
                "y = colmin(x)",
                "y = colmax(x)",
                "y = a * x",
            ] {
                // Allocation #1 is the output matrix itself; failing allocation #2 proves
                // ZERO secondary heap buffer was allocated!
                let _g = crate::value::TestAllocLimitGuard::fail_on_nth(2);
                vm.run(&mut host, expr.as_bytes(), &RunOptions::abort())
                    .unwrap_or_else(|e| panic!("`{expr}` allocated a 2nd heap buffer: {e}"));
            }
        }
    }

    #[test]
    fn m1_round12_o1_ptr_tracking_and_same_object_assign() {
        // O(1) creation, teardown, and simultaneous global-escaped detachment
        // across 2,000 struct-vector element pointers (would hit O(N^2) without indexed prefix
        // maps and HashMap `detached_by_loc`), plus live linked-list traversal and pointer reuse.
        let perf_src = r#"
struct R12Node {
    real scalar val
    pointer scalar next
}
pointer rowvector r12_escape_ptrs(real scalar n) {
    struct R12Node rowvector nodes
    pointer rowvector P
    real scalar i
    nodes = R12Node(1, n)
    P = J(1, n, NULL)
    for (i = 1; i <= n; i++) {
        nodes[i].val = i * 3
        P[i] = &(nodes[i].val)
    }
    return(P)
}
void r12_check_o1() {
    pointer rowvector GP
    struct R12Node rowvector nodes
    pointer scalar p
    real scalar i, acc
    GP = r12_escape_ptrs(2000)
    st_numscalar("esc_first", *GP[1])
    st_numscalar("esc_last", *GP[2000])
    *GP[1000] = 777
    st_numscalar("esc_mid", *GP[1000])

    nodes = R12Node(1, 500)
    for (i = 1; i <= 500; i++) {
        nodes[i].val = i
        nodes[i].next = (i < 500 ? &(nodes[i + 1]) : NULL)
    }
    acc = 0
    p = &(nodes[1])
    while (p != NULL) {
        acc = acc + p->val
        p = p->next
    }
    st_numscalar("ll_sum", acc)
    st_numscalar("ptr_reuse", &(nodes[250]) == nodes[249].next)
}
r12_check_o1()
"#;
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, perf_src.as_bytes(), &RunOptions::abort())
                .unwrap();
            assert_eq!(scalar(&host, "esc_first"), 3.0);
            assert_eq!(scalar(&host, "esc_last"), 6000.0);
            assert_eq!(scalar(&host, "esc_mid"), 777.0);
            assert_eq!(scalar(&host, "ll_sum"), 125_250.0);
            assert_eq!(scalar(&host, "ptr_reuse"), 1.0);
        }
    }

    #[test]
    fn m1_round13_detached_empty_path_ptr_survival() {
        // Each scenario runs in its own isolated `MataVm` with ZERO other live member references
        // so `live_path_ptr_roots` is empty when the callee/pending-arg placeholder slot is freed.
        let cases: &[(&str, &str, f64)] = &[
            (
                "pre_existing_ptr_byref_replace",
                r#"
struct S {
    real scalar x, y
}
void rep(real scalar a, struct S scalar s) { s = S(); a = 42; }
void go() {
    struct S scalar b
    pointer scalar q
    b = S(); b.x = 1
    q = &(b.x)
    rep(b.x, b)
    st_numscalar("out", *q)
}
go()
"#,
                42.0,
            ),
            (
                "returned_ptr_taken_before_replace",
                r#"
struct S {
    real scalar x, y
}
pointer scalar rep_ret(real scalar a, struct S scalar s) {
    pointer scalar p
    p = &a
    s = S()
    a = 43
    return(p)
}
void go() {
    struct S scalar b
    pointer scalar q
    b = S(); b.x = 1
    q = rep_ret(b.x, b)
    st_numscalar("out", *q)
}
go()
"#,
                43.0,
            ),
            (
                "out_param_ptr_before_replace",
                r#"
struct S {
    real scalar x, y
}
void rep_out(real scalar a, struct S scalar s, pointer scalar p) {
    p = &a
    s = S()
    a = 44
}
void go() {
    struct S scalar b
    pointer scalar q
    b = S(); b.x = 1
    rep_out(b.x, b, q)
    st_numscalar("out", *q)
}
go()
"#,
                44.0,
            ),
            (
                "nested_member_byref_replace",
                r#"
struct B {
    real scalar x
}
struct O {
    struct B scalar b
}
void rep_o(real scalar a, struct O scalar o) { o = O(); a = 45; }
void go() {
    struct O scalar o
    pointer scalar q
    o = O(); o.b.x = 1
    q = &(o.b.x)
    rep_o(o.b.x, o)
    st_numscalar("out", *q)
}
go()
"#,
                45.0,
            ),
            (
                "whole_struct_member_byref_replace",
                r#"
struct B {
    real scalar x
}
struct O {
    struct B scalar b
}
void rep_ob(struct B scalar a, struct O scalar o) { o = O(); a.x = 46; }
void go() {
    struct O scalar o
    pointer scalar q
    o = O(); o.b.x = 1
    q = &(o.b)
    rep_ob(o.b, o)
    st_numscalar("out", q->x)
}
go()
"#,
                46.0,
            ),
            (
                "pending_arg_replace",
                r#"
struct S {
    real scalar x
}
real scalar reset_ret(struct S scalar s, real scalar k) {
    s = S()
    s.x = 99
    return(k)
}
void put2(real scalar a, real scalar k) {
    a = a + k
}
void go() {
    struct S scalar b
    pointer scalar q
    b = S(); b.x = 30
    q = &(b.x)
    put2(b.x, reset_ret(b, 17))
    st_numscalar("out", *q)
}
go()
"#,
                47.0,
            ),
            (
                "interactive_top_level_replace",
                r#"
struct S {
    real scalar x, y
}
void rep(real scalar a, struct S scalar s) { s = S(); a = 48; }
b = S(); b.x = 1
q = &(b.x)
rep(b.x, b)
st_numscalar("out", *q)
"#,
                48.0,
            ),
            (
                "detached_whole_struct_and_child_ptr_stay_aliased",
                r#"
struct B {
    real scalar x
}
struct O {
    struct B scalar b
}
pointer scalar rep_both(struct B scalar a, struct O scalar o) {
    o = O()
    a.x = 49
    return(&(a.x))
}
void go() {
    struct O scalar o
    pointer scalar q1, q2
    o = O(); o.b.x = 1
    q1 = &(o.b)
    q2 = rep_both(o.b, o)
    *q2 = 50
    st_numscalar("out", q1->x)
}
go()
"#,
                50.0,
            ),
        ];

        for &(name, src, expected) in cases {
            for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut host = TestHost::default();
                vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                    .unwrap_or_else(|e| panic!("{name} ({engine:?}) failed: {e:?}"));
                assert_eq!(scalar(&host, "out"), expected, "{name} ({engine:?})");
            }
        }
    }

    #[test]
    fn mata_set_validation_abbreviations_and_quotes() {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();

        // Valid forms (including `, perm`, `matasolvetol`, abbreviations, quoted commas).
        for ok_cmd in [
            "mata set matasolvetol 1e-10",
            "mata set matasolvetol .",
            "mata set matasolvetol .a",
            "mata set matasolvetol 0",
            "mata set matasolvetol -1",
            "mata set matasolvetol 1e-10, perm",
            "mata set matasolvetol ., permanently",
            "mata set mataf speed",
            "mata set matafa space",
            "mata set matafav speed",
            "mata set matafavo space",
            "mata set matafavor speed, perm",
            "mata set mata 2000",
            "mata set matac 10",
            "mata set matacach 5000",
            "mata set matacache 2000, perm",
            "mata set matalibs \"a, b\"",
            "mata set matalibs \"a, b\", perm",
            "mata set matalibs `\"a, b\"'",
            "mata set matalibs \"\"",
            "mata set matastrict on",
            "mata set matastrict off, perm",
            "mata set matadebug on",
            "mata set mataoptimize off",
            "mata set matalnum on",
            "mata set matamofirst on",
        ] {
            vm.run(&mut host, ok_cmd.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("expected ok for `{ok_cmd}`, got {e:?}"));
        }

        // Invalid forms and exact return codes matching Stata 19.5.
        for (bad_cmd, want_rc) in [
            ("mata set matafavor SPEED", 198),
            ("mata set matastrict ON", 198),
            ("mata set matafavor space, PERM", 198),
            ("mata set matafavor space, per", 198),
            ("mata set matacache 1", 198),
            ("mata set matacache 9", 198),
            ("mata set matacache 5001", 198),
            ("mata set matacache 100000000", 198),
            ("mata set matacache 2000.5", 198),
            ("mata set matalibs \"a\" \"b\"", 198),
            ("mata set matalibs \"a, b\", bogus", 198),
            ("mata set matalibs lbase", 198),
            ("mata set matastr on", 199),
            ("mata set matasolveto 1e-10", 199),
            ("mata set mataunknown on", 199),
            ("mata set bogus on", 198),
            ("mata set MATAFAVOR space", 198),
            ("mata set matafavor speed extra", 101),
            ("mata set matastrict on extra", 101),
            ("mata set matacache 2000 extra", 101),
            ("mata set matastrict", 100),
            ("mata set", 198),
        ] {
            let err = vm
                .run(&mut host, bad_cmd.as_bytes(), &RunOptions::abort())
                .expect_err(&format!("expected error for `{bad_cmd}`"));
            assert_eq!(
                err.stata_rc(),
                want_rc,
                "rc mismatch for `{bad_cmd}`: {err:?}"
            );
        }
    }

    #[test]
    fn wave2e_m7_stdlib_vm_cache_and_relational_parity() {
        let src = r#"
// 1. displayflush & displayas
displayflush()
v_df = rows(displayflush())
displayas("txt")
displayas("text")
displayas("res")
displayas("result")
displayas("err")
displayas("error")
displayas("inp")
displayas("input")
displayas(1)
displayas(2.5)
displayas(4)

// 2. direxternal
aa_1 = 10
aa_2 = "hi"
AA_1 = 20
é_1 = 30
d_aa = direxternal("aa_*")
d_q = direxternal("é_?")
d_empty = direxternal("")
d_nul = direxternal("aa_*" + char(0) + "ignored")
rmexternal("aa_1")
d_after = direxternal("aa_*")

// 3. st_islmname
lm_ok = st_islmname("0") + st_islmname("1abc") + st_islmname("_a") + st_islmname(31*"a") + st_islmname(31*"é") + st_islmname(char(0)) + st_islmname("a" + char(0) + " ")
lm_bad = st_islmname("") + st_islmname(" a") + st_islmname(32*"a") + st_islmname(32*"é") + st_islmname("a.b")

// 4. hash1 (exact Jenkins one-at-a-time values)
h_abc = hash1("abc")
h_abc_100 = hash1("abc", 100)
h_abc_max = hash1("abc", 2147483647)
h_0 = hash1(0)
h_neg0 = hash1(-0.0)
h_miss = hash1(.)
h_missa = hash1(.a)
h_1_c1 = hash1(1, ., 1)
h_1_c2 = hash1(1, ., 2)
h_c12 = hash1(1+2i) == hash1((1, 2))
h_rm = hash1((1, 2 \ 3, 4)) == hash1((1, 2, 3, 4))
h_null = hash1(NULL)
h_ptr_ok = (hash1(&aa_2, 100) >= 1) & (hash1(&aa_2, 100) <= 100) & (hash1(&aa_2) == hash1(&aa_2)) & (hash1(&aa_2, ., 1) != hash1(&aa_2, ., 2))

// 5. _strtoreal
r_out = .
sr_nf = _strtoreal(("1", "2.5", "bad", "", ".", ".a", "1e309", "1d2", "5" + char(0) + "x"), r_out)
sr_ok = (sr_nf == 2) & (r_out[1] == 1) & (r_out[2] == 2.5) & (r_out[3] == .) & (r_out[5] == .) & (r_out[6] == .a) & (r_out[7] == .) & (r_out[8] == 100) & (r_out[9] == 5)
sr_alias = ("10", "20")
sr_alias_nf = _strtoreal(sr_alias, sr_alias)
sr_alias_ok = (sr_alias_nf == 2) & (sr_alias[1] == .) & (sr_alias[2] == .)

// 6. now
t1 = now()
t2 = now()
now_ok = (t1 > 1e12) & (t2 >= t1) & (rows(t1) == 1) & (cols(t1) == 1)

// 7. Relational < <= > >= on empty and complex
rel_ok = (J(0,0,.) < J(0,0,.) == 0) & (J(0,0,.) <= J(0,0,.) == 1) & (J(0,0,.) > J(0,0,.) == 0) & (J(0,0,.) >= J(0,0,.) == 1) & (J(0,0,"") < J(0,0,"") == 0) & (J(0,0,"") <= J(0,0,"") == 1) & (((1+2i) < (2+1i)) == 0) & (((1+2i) <= (2+1i)) == 1) & (((-5+0i) < 2) == 0) & (((1+2i) < (1+3i)) == 1)

// 8. Class-field cache: inheritance, shadowing, private hiding, static field
class M7Base {
    real scalar x
    private real scalar secret
    static real scalar st_v
    void init_base()
    real scalar get_base_x()
    real scalar get_secret()
    real scalar bump_st()
}
void M7Base::init_base() {
    x = 10
    secret = 5
    st_v = 100
}
real scalar M7Base::get_base_x() return(x)
real scalar M7Base::get_secret() return(secret)
real scalar M7Base::bump_st() {
    st_v = st_v + 1
    return(st_v)
}
class M7Sub extends M7Base {
    real scalar x
    real scalar run_sub()
    real scalar test_priv_local()
}
real scalar M7Sub::run_sub() {
    x = 77
    return(x + get_base_x() + bump_st())
}
real scalar M7Sub::test_priv_local() {
    secret = 999
    return(secret + get_secret())
}
sub = M7Sub()
sub.init_base()
cls_ok = (sub.run_sub() == 188) & (sub.test_priv_local() == 1004)

// 9. Parallel-safe hash1 / st_islmname / _strtoreal inside a counted loop
real colvector par_check(real scalar n) {
    real colvector out
    real scalar i, r, nf
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        nf = _strtoreal("42", r)
        out[i] = hash1(i, 1000) + st_islmname("v1") + (nf == 0) * r
    }
    return(out)
}
par_sum = sum(par_check(64))

st_numscalar("v_df", v_df)
st_numscalar("de_counts", rows(d_aa)*1000 + rows(d_q)*100 + rows(d_empty)*10 + rows(d_after))
st_numscalar("de_nul", rows(d_nul))
st_numscalar("lm_ok", lm_ok)
st_numscalar("lm_bad", lm_bad)
st_numscalar("h_abc", h_abc)
st_numscalar("h_abc_100", h_abc_100)
st_numscalar("h_abc_max", h_abc_max)
st_numscalar("h_0", h_0)
st_numscalar("h_neg0", h_neg0)
st_numscalar("h_miss", h_miss)
st_numscalar("h_missa", h_missa)
st_numscalar("h_1_c1", h_1_c1)
st_numscalar("h_1_c2", h_1_c2)
st_numscalar("h_c12", h_c12)
st_numscalar("h_rm", h_rm)
st_numscalar("h_null", h_null)
st_numscalar("h_ptr_ok", h_ptr_ok)
st_numscalar("sr_ok", sr_ok)
st_numscalar("sr_alias_ok", sr_alias_ok)
st_numscalar("now_ok", now_ok)
st_numscalar("rel_ok", rel_ok)
st_numscalar("cls_ok", cls_ok)
st_numscalar("par_sum", par_sum)
"#;

        let mut par_sums = Vec::new();
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            #[cfg(not(target_arch = "wasm32"))]
            {
                vm.parallel_force_dispatch = engine == MataEngineMode::Bytecode;
            }
            let mut host = TestHost::default();
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e:?}"));
            assert_eq!(scalar(&host, "v_df"), 0.0, "{engine:?}");
            assert_eq!(scalar(&host, "de_counts"), 2101.0, "{engine:?}");
            assert_eq!(scalar(&host, "de_nul"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "lm_ok"), 7.0, "{engine:?}");
            assert_eq!(scalar(&host, "lm_bad"), 0.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_abc"), 3_977_453_404.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_abc_100"), 93.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_abc_max"), 1_988_726_702.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_0"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_neg0"), 662_687_452.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_miss"), 4_147_767_843.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_missa"), 3_277_289_412.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_1_c1"), 3_786_025_246.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_1_c2"), 3_850_450_010.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_c12"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_rm"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_null"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "h_ptr_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "sr_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "sr_alias_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "now_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "rel_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "cls_ok"), 1.0, "{engine:?}");
            par_sums.push(scalar(&host, "par_sum"));

            // Uninitialized loop bound `for (i=1; i<=unset_n; i++)` must fail with r(3200), never loop.
            let loop_err = vm
                .run(
                    &mut host,
                    b"real scalar __m7_loop() { for (i=1; i<=unset_n; i++) return(1); return(0); }\n(void) __m7_loop()",
                    &RunOptions::abort(),
                )
                .unwrap_err();
            assert_eq!(loop_err.stata_rc(), 3200, "{engine:?}");

            // `external` checks orgtype before eltype, and `external string` rejects only real.
            let ext_setup = r#"
g_vec = (1, 2, 3)
g_cpx = 1 + 2i
g_aa = asarray_create()
real scalar __m7_ext_cpx_vec() {
    external complex scalar g_vec
    return(1)
}
real scalar __m7_ext_str_cpx() {
    external string scalar g_cpx
    return(1)
}
real scalar __m7_ext_real_aa() {
    external real scalar g_aa
    return(1)
}
"#;
            vm.run(&mut host, ext_setup.as_bytes(), &RunOptions::abort())
                .unwrap();
            assert_eq!(
                vm.run(
                    &mut host,
                    b"(void) __m7_ext_cpx_vec()",
                    &RunOptions::abort()
                )
                .unwrap_err()
                .stata_rc(),
                3204,
                "{engine:?}"
            );
            vm.run(
                &mut host,
                b"(void) __m7_ext_str_cpx()",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(
                vm.run(
                    &mut host,
                    b"(void) __m7_ext_real_aa()",
                    &RunOptions::abort()
                )
                .unwrap_err()
                .stata_rc(),
                3253,
                "{engine:?}"
            );

            // Class-field cache invalidation on class redefinition, `drop_scope`, and `mata clear`.
            let redef_src = r#"
class M7Redef {
    real scalar f
    real scalar get()
}
real scalar M7Redef::get() return(f)
o = M7Redef()
o.f = 11
st_numscalar("redef_1", o.get())
class M7Redef {
    real scalar g
    real scalar get()
}
real scalar M7Redef::get() {
    f = 22
    return(f + g)
}
o2 = M7Redef()
o2.g = 3
st_numscalar("redef_2", o2.get())
"#;
            vm.run(&mut host, redef_src.as_bytes(), &RunOptions::abort())
                .unwrap();
            assert_eq!(scalar(&host, "redef_1"), 11.0, "{engine:?}");
            assert_eq!(scalar(&host, "redef_2"), 25.0, "{engine:?}");

            vm.clear();
            assert!(vm.global_class_fields.is_empty());
            assert!(vm.scoped_class_fields.is_empty());
        }
        assert_eq!(par_sums[0], par_sums[1], "AST vs parallel Bytecode parity");
    }

    #[test]
    fn wave2e_m8_language_autoload_and_stdlib_parity() {
        let mut library = BTreeMap::new();
        library.insert(
            "M8Inner".to_string(),
            "struct M8Inner {\n    real scalar k\n}\n".to_string(),
        );
        library.insert(
            "M8Outer".to_string(),
            "struct M8Outer {\n    struct M8Inner scalar inner\n    real scalar tag\n}\n"
                .to_string(),
        );
        library.insert(
            "M8Base".to_string(),
            r#"
class M8Base {
    real scalar base_v
    void new()
    real scalar get_base()
}
void M8Base::new() {
    base_v = 100
}
real scalar M8Base::get_base() return(base_v)
"#
            .to_string(),
        );
        library.insert(
            "M8Child".to_string(),
            r#"
class M8Child extends M8Base {
    struct M8Outer scalar st
    real scalar child_v
    void new()
    real scalar total()
}
void M8Child::new() {
    child_v = 23
    st.tag = 7
    st.inner.k = 5
}
real scalar M8Child::total() return(get_base() + child_v + st.tag + st.inner.k)
"#
            .to_string(),
        );

        let src = r#"
// 1. Trailing commas in non-empty call argument lists
real scalar tc_add(real scalar a, real scalar b) return(a + b)
real scalar tc_nargs(real scalar a, | real scalar b) return(args())
class TcCls {
    real scalar x
    real scalar bump()
}
real scalar TcCls::bump(real scalar d) {
    x = x + d
    return(x)
}
o = TcCls()
o.x = 5
pf = &tc_add()
tc_ok = (tc_add(3, 4, ) == 7) & (tc_nargs(10, ) == 1) & (tc_nargs(10, 20, ) == 2) & (o.bump(7, ) == 12) & ((*pf)(11, 22, ) == 33) & (rows(TcCls(2, 3, )) == 2) & (cols(TcCls(2, 3, )) == 3) & (sum((1, 2, 3), ) == 6)
st_numscalar("tc_ok", tc_ok)

// 2. Library class & struct autoloading (ctor, declaration, matrix ctor, optional param, mata clear)
obj = M8Child()
st_numscalar("lib_ctor_v", obj.total())
mata clear
real scalar test_lib_decl() {
    class M8Child scalar c
    struct M8Outer scalar s
    s.inner.k = 11
    return(c.total() + s.inner.k)
}
st_numscalar("lib_decl_v", test_lib_decl())
mata clear
real scalar test_lib_opt2(| struct M8Outer scalar s) {
    s.inner.k = 9
    return(s.inner.k)
}
st_numscalar("lib_opt_v", test_lib_opt2())
mata clear
arr = M8Child(1, 2)
sarr = M8Outer(2, 2)
st_numscalar("lib_mat_v", arr[2].total() * 100 + rows(sarr) * 10 + cols(sarr))

// 3. By-reference `*p` dereference arguments & M7 P3 polishes
struct M8Box {
    string scalar s
    real scalar v
}
void m8_bump(real scalar a) {
    a = a + 10
}
void m8_set2(real scalar a, real scalar b) {
    a = 100
    b = 200
}
void m8_rep(real scalar a, transmorphic b) {
    b = 999
    a = 42
}
real scalar test_deref_and_polishes() {
    real scalar x, y, r, nf, ok
    real matrix M
    string rowvector sv
    pointer scalar px, py, pp, pr, pM, psv, pbx, ps1, ps2
    struct M8Box scalar bx, q, q2
    struct M8Box rowvector bxs

    x = 7; px = &x
    m8_bump(*px)
    pp = &px
    m8_bump(**pp)
    ok = (x == 27)

    y = 3; py = &y
    swap(*px, *py)
    ok = ok & (x == 3) & (y == 27)

    r = 0; pr = &r
    nf = _strtoreal("42", *pr)
    ok = ok & (nf == 0) & (r == 42)

    M = (1, . \ ., 4); pM = &M
    _editmissing(*pM, 0)
    _lowertriangle(*pM, 9)
    ok = ok & (M[1,1] == 9) & (M[1,2] == 0) & (M[2,1] == 0) & (M[2,2] == 9)

    // Aliasing (*px, *px), (x, *px), and _strtoreal(sv, *psv)
    x = 1; px = &x; m8_set2(*px, *px)
    ok = ok & (x == 200)
    x = 1; px = &x; m8_set2(x, *px)
    ok = ok & (x == 200)
    sv = ("10", "20"); psv = &sv
    nf = _strtoreal(sv, *psv)
    ok = ok & (nf == 2) & (sv[1] == .) & (sv[2] == .)

    // Detachment on container replacement
    bx = M8Box(); bx.v = 7
    pbx = &(bx.v)
    m8_rep(*pbx, bx)
    ok = ok & (bx == 999) & (*pbx == 42)

    // 1x1 struct &(s[1]) by-ref vs multi-element struct rows(*ps2)
    q = M8Box(); q.s = "42"; q.v = 5
    ps1 = &(q[1])
    ok = ok & (rows(*ps1) == 1)
    bxs = M8Box(1, 2)
    ps2 = &(bxs[1])
    ok = ok & (rows(*ps2) == 1) & (cols(*ps2) == 1)

    // _strtoreal(q.s, q) vs _strtoreal(q2.s, q2.s)
    nf = _strtoreal(q.s, q)
    ok = ok & (nf == 0) & (q == 42)
    q2 = M8Box(); q2.s = "42"
    nf = _strtoreal(q2.s, q2.s)
    ok = ok & (nf == 1) & (q2.s == .)

    // st_islmname backtick & displayas NUL
    displayas("txt" + char(0) + "junk")
    ok = ok & (st_islmname("`") == 1) & (st_islmname("a`b") == 1)

    // Counted loop with `*p` must fall back cleanly from parallel dispatch and stay exact
    x = 0; px = &x
    for (r = 1; r <= 32; r++) {
        m8_bump(*px)
    }
    ok = ok & (x == 320)
    return(ok)
}
deref_ok = test_deref_and_polishes()

// 4. byteorder, today, issymmetriconly, _lowertriangle, _uppertriangle, pathjoin
bo_v = byteorder()
td_v = today()
iso_ok = (issymmetriconly((1,2\2,3)) == 1) & (issymmetriconly((1,2\3,4)) == 0) & (issymmetriconly((1,.a\.a,1)) == 1) & (issymmetriconly((1,.a\.b,1)) == 0) & (issymmetriconly((1+0i,2+3i\2+3i,4+0i)) == 1) & (issymmetriconly((1+0i,2+3i\2-3i,4+0i)) == 0) & (issymmetriconly((1+0i,.a+0i\.b+0i,1+0i)) == 1) & (issymmetriconly(M8Box()) == 1) & (issymmetriconly(M8Box(2,2)) == 0)

A = (1, 2 \ 3, 4)
_lowertriangle(A, 5+2i)
B = (1+2i, 3+4i \ 5+6i, 7+8i)
_uppertriangle(B, 8)
tri_ok = (eltype(A) == "complex") & (Re(A[1,1]) == 5) & (Im(A[1,1]) == 2) & (Re(A[1,2]) == 0) & (Re(A[2,1]) == 3) & (Re(B[1,1]) == 8) & (Im(B[1,1]) == 0) & (Re(B[2,1]) == 0) & (Im(B[2,1]) == 0)

pj_ok = (pathjoin("a/b", "../c") == "a/c") & (pathjoin("a", "../x") == "a/x") & (pathjoin("ab", "../x") == "x") & (pathjoin("a/b///", "../") == "a/b/") & (pathjoin("a/b", "..//c") == "a/c") & (pathjoin("a/b", "..///c") == "a//c") & (pathjoin("http://x.com/a", "../../../x") == "http:/x") & (pathjoin("é", "../x") == "x") & (pathjoin("a"+char(0)+"z", "b"+char(0)+"y") == "a/b") & (pathjoin("", "\x") == "\x")

// 5. Parallel-safe counted loop using pure M8 built-ins
real colvector m8_par_loop(real scalar n) {
    real colvector out
    real matrix T
    real scalar i
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        T = (1, 2 \ 3, 4)
        _lowertriangle(T, i)
        _uppertriangle(T)
        out[i] = byteorder() + issymmetriconly(T) + strlen(pathjoin("dir/sub", "../file")) + T[1,1]
    }
    return(out)
}
par_sum = sum(m8_par_loop(64))

st_numscalar("deref_ok", deref_ok)
st_numscalar("bo_v", bo_v)
st_numscalar("td_ok", (td_v > 20000) & (td_v == floor(td_v)))
st_numscalar("iso_ok", iso_ok)
st_numscalar("tri_ok", tri_ok)
st_numscalar("pj_ok", pj_ok)
st_numscalar("par_sum", par_sum)
"#;

        let mut par_sums = Vec::new();
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            #[cfg(not(target_arch = "wasm32"))]
            {
                vm.parallel_force_dispatch = engine == MataEngineMode::Bytecode;
            }
            let mut host = TestHost {
                library: library.clone(),
                ..TestHost::default()
            };
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e:?}"));
            assert_eq!(scalar(&host, "tc_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "lib_ctor_v"), 135.0, "{engine:?}");
            assert_eq!(scalar(&host, "lib_decl_v"), 146.0, "{engine:?}");
            assert_eq!(scalar(&host, "lib_opt_v"), 9.0, "{engine:?}");
            assert_eq!(scalar(&host, "lib_mat_v"), 13522.0, "{engine:?}");
            assert_eq!(scalar(&host, "deref_ok"), 1.0, "{engine:?}");
            assert_eq!(
                scalar(&host, "bo_v"),
                if cfg!(target_endian = "big") {
                    1.0
                } else {
                    2.0
                },
                "{engine:?}"
            );
            assert_eq!(scalar(&host, "td_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "iso_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "tri_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "pj_ok"), 1.0, "{engine:?}");
            par_sums.push(scalar(&host, "par_sum"));

            // Trailing comma syntax error checks: `(,)`, `(1,,)`, `(, 1)`.
            for bad in ["(void) sum(,)", "(void) sum(1,,)", "(void) sum(, 1)"] {
                let err = vm
                    .run(&mut host, bad.as_bytes(), &RunOptions::abort())
                    .expect_err(&format!("expected syntax error for `{bad}`"));
                assert_eq!(err.stata_rc(), 3000, "{bad} ({engine:?})");
            }
            // Deref error codes on NULL, non-pointer, non-scalar pointer.
            for (bad, rc) in [
                ("p0 = NULL; m8_bump(*p0)", 3010),
                ("np = 5; m8_bump(*np)", 3257),
                ("pm = (NULL, NULL); m8_bump(*pm)", 3204),
            ] {
                let err = vm
                    .run(&mut host, bad.as_bytes(), &RunOptions::abort())
                    .expect_err(&format!("expected error for `{bad}`"));
                assert_eq!(err.stata_rc(), rc, "{bad} ({engine:?})");
            }
        }
        assert_eq!(par_sums[0], par_sums[1], "AST vs parallel Bytecode parity");
    }

    #[test]
    fn wave2e_m9_qrd_family_and_m8_polishes() {
        let src = r#"
real scalar cdiff(complex matrix X, complex matrix Y) {
    return(max(abs(X - Y)) / max((1, max(abs(Y)))))
}

// 1. Real tall, square, wide, collinear, pinned, subnormal, empty, missing
A = (1, 2, 3 \ 4, 5, 6 \ 7, 8, 10 \ 11, 12, 14)
H = .; t = .; R = .; Q = .; p = .
t2 = .; R2 = .; Q2 = .; Rq2 = .; Hw = .; tw = .; Rw = .; Qw = .; Rqw = .
t3 = .; R3 = .; Ht = .; tt = .; Rt = .; HC = .; tC = .; RC = .; QCp = .; RCp = .
HCi = .; tCi = .; RCi = .; He = .; te = .; Re = .; Hm = .; tm = .; Rm = .
hqrd(A, H, t, R)
Q = hqrdq(H, t)
Q1 = hqrdq1(H, t)
H_ip = H
_hqrdq1(H_ip, t)
X = (1, -2 \ 3, 4 \ -5, 6 \ 7, -8)
real_ok = (mreldif(Q * hqrdr(H), A) < 1e-12) & (mreldif(Q1 * R, A) < 1e-12) & (mreldif(H_ip, Q1) < 1e-12) & (hqrdr1(H) == R) & (mreldif(hqrdmultq(H, t, X, 0), Q * X) < 1e-12) & (mreldif(hqrdmultq(H, t, X, 1, 1), Q' * X) < 1e-12) & (mreldif(hqrdmultq1t(H, t, X, 0), Q1' * X) < 1e-12)

H2 = A; _hqrd(H2, t2, R2)
qrd(A, Q2, Rq2)
real_ok = real_ok & (H2 == H) & (t2 == t) & (R2 == R) & (mreldif(Q2, Q) < 1e-12) & (mreldif(Rq2, hqrdr(H)) < 1e-12)

// Wide + pinned columns (exact LAPACK front-pack order)
Aw = (1, 10, 2, 20, 3 \ 4, 30, 5, 40, 6 \ 7, 50, 8, 60, 9)
pw = (0, 0, 1, 0, 1)
hqrdp(Aw, Hw, tw, Rw, pw)
pin_ok = (pw == (3, 5, 4, 1, 2)) & (mreldif(hqrdq(Hw, tw) * hqrdr(Hw), Aw[., pw]) < 1e-12)
pw2 = (0, 0, 1, 0, 1)
qrdp(Aw, Qw, Rqw, pw2)
pin_ok = pin_ok & (pw2 == pw) & (mreldif(Qw * Rqw, Aw[., pw2]) < 1e-12)

// In-place _hqrdp & subnormal scaling
H3 = Aw; p3 = .
_hqrdp(H3, t3, R3, p3)
At = (3e-310, 1e-310 \ 4e-310, 2e-310)
hqrd(At, Ht, tt, Rt)
pin_ok = pin_ok & (mreldif(hqrdq(H3, t3) * hqrdr(H3), Aw[., p3]) < 1e-12) & (abs(Ht[2,1] - 0.5) < 1e-12) & (abs(tt[1] - 1.6) < 1e-12)

// 2. Complex tall, wide, pure-imag, pinned, qrd, qrdp, hqrdmultq/1t
AC = (1+1i, 10+2i, 2-3i \ 3-1i, 20+1i, 4+2i \ 5+2i, 30-1i, 6-1i \ 7-3i, 40+2i, 8+1i)
hqrd(AC, HC, tC, RC)
QC = hqrdq(HC, tC)
Q1C = hqrdq1(HC, tC)
XC = (2-1i, 1+3i \ -4+2i, 5 \ 0+2i, -1-1i \ 3+1i, 2-4i)
cpx_ok = (cdiff(QC * hqrdr(HC), AC) < 1e-12) & (cdiff(QC' * QC, C(I(4), J(4,4,0))) < 1e-12) & (cdiff(hqrdmultq(HC, tC, XC, 0), QC * XC) < 1e-12) & (cdiff(hqrdmultq(HC, tC, XC, 1), QC' * XC) < 1e-12) & (cdiff(hqrdmultq1t(HC, tC, XC), Q1C' * XC) < 1e-12)
pc = (0, 0, 1)
qrdp(AC, QCp, RCp, pc)
cpx_ok = cpx_ok & (pc == (3, 2, 1)) & (cdiff(QCp * RCp, AC[., pc]) < 1e-12)
hqrd((0+3i, 1+1i \ 0+0i, 2-1i \ 0+0i, 0+0i), HCi, tCi, RCi)
cpx_ok = cpx_ok & (abs(Re(tCi[1]) - 1) < 1e-12) & (abs(Im(tCi[1]) - 1) < 1e-12) & (abs(Re(RCi[1,1]) + 3) < 1e-12) & (Im(RCi[1,1]) == 0)

// 3. Empty & missing semantics
pe03 = .; hqrdp(J(0,3,.), He, te, Re, pe03)
pe03p = (0,1,0); hqrdp(J(0,3,.), He, te, Re, pe03p)
pm = (0, 9); hqrdp((1, . \ 3, 4), Hm, tm, Rm, pm)
edge_ok = (pe03 == (0,0,0)) & (pe03p == (0,1,0)) & (pm == (1,2)) & all(Hm :== .) & (Rm[2,1] == 0) & missing(Rm[1,1]) & (hqrdq(J(3,0,.), J(1,0,.)) == I(3)) & (hqrdr((1,2 \ .a, 4 \ .b, 6))[2,1] == 0)

// 4. M8 P2 polishes: pathjoin raw remainder + issymmetriconly complex missing tags
m8_ok = (pathjoin("ab", "../x\y:z") == "x\y:z") & (pathjoin("a/b", "../../c\d:e") == "c\d:e") & (pathjoin("a/b", "../c\d:e") == "a/c/d/e") & (issymmetriconly((1+0i, C(.a,.a) \ C(.b,.b), 2+0i)) == 0) & (issymmetriconly((1+0i, C(.a,.a) \ C(.a,.a), 2+0i)) == 1) & (issymmetriconly((1+0i, C(1,.) \ C(1,.a), 2+0i)) == 0)

// 5. Parallel-safe counted loop exercising all pure M9 QR built-ins
real colvector m9_par_loop(real scalar n) {
    real colvector out
    real matrix M, H, t, R, p, Q
    real scalar i
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        M = (i, 2, 1 \ 3, i + 1, 4 \ 5, 6, i + 2 \ 1, 0, 2)
        p = .
        _hqrdp(M, t, R, p)
        Q = hqrdq(M, t)
        _hqrdq1(M, t)
        out[i] = trace(R) + sum(p) + sum(hqrdmultq1t(M, t, (1\2\3\4))) + trace(Q)
    }
    return(out)
}
par_sum = sum(m9_par_loop(48))

st_numscalar("real_ok", real_ok)
st_numscalar("pin_ok", pin_ok)
st_numscalar("cpx_ok", cpx_ok)
st_numscalar("edge_ok", edge_ok)
st_numscalar("m8_ok", m8_ok)
st_numscalar("par_sum", par_sum)
"#;

        let mut par_sums = Vec::new();
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            #[cfg(not(target_arch = "wasm32"))]
            {
                vm.parallel_force_dispatch = engine == MataEngineMode::Bytecode;
            }
            let mut host = TestHost::default();
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e:?}"));
            assert_eq!(scalar(&host, "real_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "pin_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "cpx_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "edge_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "m8_ok"), 1.0, "{engine:?}");
            par_sums.push(scalar(&host, "par_sum"));

            for (bad, rc) in [
                ("H = .; t = .; hqrd((1,2\\3,4), H, t)", 3001),
                ("_M = hqrdq1((1,2,3\\4,5,6), (1,1))", 3200),
                ("_M = hqrdq((1,2\\3,4), (1i,1i))", 3250),
                ("_M = hqrdq((1,2\\3,4), \"a\")", 3251),
                ("_M = hqrdq((1,2\\3,4), (1\\1))", 3202),
                ("_M = hqrdmultq((1,2\\3,4), (1,1), (1\\2), 0, 2)", 3300),
                ("_M = hqrdmultq1t((1,2,3\\4,5,6), (1,1), (1\\2))", 3301),
                ("_M = hqrdmultq1t(J(0,0,.), J(1,0,.), J(0,0,.))", 3301),
                (
                    "p = (0, 2); H = .; t = .; R = .; hqrdp((1,2\\3,4), H, t, R, p)",
                    3300,
                ),
                (
                    "p = 0; H = .; t = .; R = .; hqrdp((1,2\\3,4), H, t, R, p)",
                    3300,
                ),
                (
                    "p = (0,0,0); H = .; t = .; R = .; hqrdp((1,2\\3,4), H, t, R, p)",
                    3200,
                ),
                (
                    "p = (0\\0); H = .; t = .; R = .; hqrdp((1,2\\3,4), H, t, R, p)",
                    3202,
                ),
            ] {
                let err = vm
                    .run(&mut host, bad.as_bytes(), &RunOptions::abort())
                    .expect_err(&format!("expected error for `{bad}`"));
                assert_eq!(err.stata_rc(), rc, "{bad} ({engine:?})");
            }
        }
        assert_eq!(par_sums[0], par_sums[1], "AST vs parallel Bytecode parity");
    }

    #[test]
    fn wave2e_m10_scoped_classes_and_qr_polishes() {
        let global_src = r#"
class GlobHelper {
    real scalar h
    void new()
}
void GlobHelper::new() h = 7000

class GlobBase {
    static real scalar gcnt
    real scalar gx
    class GlobHelper scalar helper
    void new()
    void destroy()
    virtual real scalar gval()
    real scalar call_gval()
    real scalar gbump()
}
void GlobBase::new() gx = 3
void GlobBase::destroy() st_numscalar("g_dest", st_numscalar("g_dest") + 1)
real scalar GlobBase::gval() return(50 + gx + helper.h)
real scalar GlobBase::call_gval() return(gval())
real scalar GlobBase::gbump() {
    if (gcnt == .) gcnt = 0
    gcnt = gcnt + 1
    return(gcnt)
}
real scalar glob_call(class GlobBase scalar g) return(g.gval())

class SharedName {
    static real scalar s
    real scalar x
    void new()
    real scalar id()
    real scalar bump()
}
void SharedName::new() x = 11
real scalar SharedName::id() return(100 + x)
real scalar SharedName::bump() {
    if (s == .) s = 0
    s = s + 1
    return(s)
}

class GlobExtTarget {
    real scalar a
    real scalar ado_fn()
}
"#;

        let ado_a_src = r#"
class GlobHelper {
    real scalar h
    void new()
}
void GlobHelper::new() h = 9999

class PrivBase {
    static real scalar cnt
    public real scalar x
    private real scalar sec
    protected real scalar pro
    void new()
    void destroy()
    virtual real scalar tag()
    real scalar call_tag()
    real scalar bump()
}
void PrivBase::new() {
    x = 10
    sec = 111
    pro = 122
}
void PrivBase::destroy() st_numscalar("a_dest", st_numscalar("a_dest") + 1)
real scalar PrivBase::tag() return(100 + x)
real scalar PrivBase::call_tag() return(tag())
real scalar PrivBase::bump() {
    if (cnt == .) cnt = 0
    cnt = cnt + 1
    return(cnt)
}

class PrivChild extends PrivBase {
    real scalar y
    void new()
    void destroy()
    virtual real scalar tag()
    real scalar super_tag()
}
void PrivChild::new() y = 5
void PrivChild::destroy() st_numscalar("a_dest", st_numscalar("a_dest") + 10)
real scalar PrivChild::tag() return(1000 + x + y)
real scalar PrivChild::super_tag() return(super.tag())

class PrivExtGlob extends GlobBase {
    virtual real scalar gval()
    real scalar gsuper()
}
real scalar PrivExtGlob::gval() return(700 + gx + helper.h)
real scalar PrivExtGlob::gsuper() return(super.gval())

class SharedName {
    static real scalar s
    real scalar x
    void new()
    real scalar id()
    real scalar bump()
}
void SharedName::new() x = 22
real scalar SharedName::id() return(200 + x)
real scalar SharedName::bump() {
    if (s == .) s = 0
    s = s + 100
    return(s)
}

class AssociativeArray {
    real scalar k
    void new()
    real scalar custom()
}
void AssociativeArray::new() k = 42
real scalar AssociativeArray::custom() return(k + 1)

struct PrivSt {
    real scalar v
}

real scalar GlobExtTarget::ado_fn() return(999)

real scalar a_bump() {
    class PrivBase scalar o
    return(o.bump())
}
real scalar a_virt_sum() {
    class PrivChild scalar c
    return(c.tag() + c.call_tag() + c.super_tag())
}
real scalar a_extglob_sum() {
    class PrivExtGlob scalar e
    return(e.gval() + e.call_gval() + e.gsuper() + glob_call(e) + e.gbump())
}
// Bytecode-eligible free function (no `class T` locals) testing method call, static dot-access,
// and `destroy()` dispatch via `has_any_methods()`!
real scalar a_bc_check() {
    o = PrivBase()
    o.cnt = o.cnt + 4
    return(o.tag() + o.cnt + rows(o.cnt))
}
real scalar a_aa_shadow() {
    class AssociativeArray scalar a
    return(a.custom())
}
real scalar a_glob_ext() {
    class GlobExtTarget scalar g
    return(g.ado_fn())
}
void a_mk() {
    class PrivBase scalar o
    o.x = 77
    *crexternal("CA") = o
    struct PrivSt scalar s
    s.v = 42
    *crexternal("SA") = s
    class SharedName scalar sh
    *crexternal("SHA") = sh
}
"#;

        let ado_b_src = r#"
class PrivBase {
    static real scalar cnt
    public real scalar x
    private real scalar sec
    protected real scalar pro
    void new()
    void destroy()
    virtual real scalar tag()
    real scalar call_tag()
    real scalar bump()
}
void PrivBase::new() {
    x = 20
    sec = 211
    pro = 222
}
void PrivBase::destroy() st_numscalar("b_dest", st_numscalar("b_dest") + 1)
real scalar PrivBase::tag() return(200 + x)
real scalar PrivBase::call_tag() return(tag())
real scalar PrivBase::bump() {
    if (cnt == .) cnt = 0
    cnt = cnt + 10
    return(cnt)
}

class PrivChild extends PrivBase {
    real scalar y
    void new()
    void destroy()
    virtual real scalar tag()
    real scalar super_tag()
}
void PrivChild::new() y = 9
void PrivChild::destroy() st_numscalar("b_dest", st_numscalar("b_dest") + 10)
real scalar PrivChild::tag() return(2000 + x + y)
real scalar PrivChild::super_tag() return(super.tag())

class PrivExtGlob extends GlobBase {
    virtual real scalar gval()
    real scalar gsuper()
}
real scalar PrivExtGlob::gval() return(800 + gx + helper.h)
real scalar PrivExtGlob::gsuper() return(super.gval())

struct PrivSt {
    real scalar v
}

real scalar b_bump() {
    class PrivBase scalar o
    return(o.bump())
}
real scalar b_virt_sum() {
    class PrivChild scalar c
    return(c.tag() + c.call_tag() + c.super_tag())
}
real scalar b_extglob_sum() {
    class PrivExtGlob scalar e
    return(e.gval() + e.call_gval() + e.gsuper() + glob_call(e) + e.gbump())
}
real scalar b_bc_check() {
    o = PrivBase()
    o.cnt = o.cnt + 40
    return(o.tag() + o.cnt + rows(o.cnt))
}
real scalar b_aa_builtin() {
    class AssociativeArray scalar a
    a.put("k", 99)
    return(a.get("k"))
}
void b_mk() {
    class PrivBase scalar o
    o.x = 77
    *crexternal("CB") = o
    struct PrivSt scalar s
    s.v = 42
    *crexternal("SB") = s
}
"#;

        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            let scope_a = RunOptions {
                scope: Some("ado_a.ado".into()),
                ..RunOptions::abort()
            };
            let scope_b = RunOptions {
                scope: Some("ado_b.ado".into()),
                ..RunOptions::abort()
            };

            vm.run(&mut host, b"st_numscalar(\"a_dest\", 0); st_numscalar(\"b_dest\", 0); st_numscalar(\"g_dest\", 0)", &RunOptions::abort())
                .unwrap();
            vm.run(&mut host, global_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} global: {e:?}"));
            vm.run(&mut host, ado_a_src.as_bytes(), &scope_a)
                .unwrap_or_else(|e| panic!("{engine:?} ado_a: {e:?}"));
            vm.run(&mut host, ado_b_src.as_bytes(), &scope_b)
                .unwrap_or_else(|e| panic!("{engine:?} ado_b: {e:?}"));

            // Interleaved static + method + virtual + super + global-ancestor + bytecode checks
            vm.run(&mut host, b"st_numscalar(\"a1\", a_bump())", &scope_a)
                .unwrap();
            vm.run(&mut host, b"st_numscalar(\"b1\", b_bump())", &scope_b)
                .unwrap();
            vm.run(&mut host, b"st_numscalar(\"a2\", a_bump())", &scope_a)
                .unwrap();
            assert_eq!(scalar(&host, "a1"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "b1"), 10.0, "{engine:?}");
            assert_eq!(scalar(&host, "a2"), 2.0, "{engine:?}");

            // Bytecode-compiled free function method + static dot-access + destroy()
            vm.run(&mut host, b"st_numscalar(\"abc\", a_bc_check())", &scope_a)
                .unwrap();
            vm.run(&mut host, b"st_numscalar(\"bbc\", b_bc_check())", &scope_b)
                .unwrap();
            assert_eq!(scalar(&host, "abc"), 110.0 + 6.0 + 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "bbc"), 220.0 + 50.0 + 1.0, "{engine:?}");

            // Virtual + super + destructor order
            vm.run(
                &mut host,
                b"st_numscalar(\"a_dest\", 0); st_numscalar(\"b_dest\", 0)",
                &RunOptions::abort(),
            )
            .unwrap();
            vm.run(&mut host, b"st_numscalar(\"av\", a_virt_sum())", &scope_a)
                .unwrap();
            vm.run(&mut host, b"st_numscalar(\"bv\", b_virt_sum())", &scope_b)
                .unwrap();
            assert_eq!(scalar(&host, "av"), 1015.0 + 1015.0 + 110.0, "{engine:?}");
            assert_eq!(scalar(&host, "bv"), 2029.0 + 2029.0 + 220.0, "{engine:?}");
            assert_eq!(scalar(&host, "a_dest"), 11.0, "{engine:?}");
            assert_eq!(scalar(&host, "b_dest"), 11.0, "{engine:?}");

            // Global ancestor with shadowed helper member: Stata resolves class names dynamically
            // in the active `.ado` scope (`ado_a`'s `GlobHelper` = 9999; `ado_b` and top-level = 7000).
            vm.run(
                &mut host,
                b"st_numscalar(\"aeg\", a_extglob_sum())",
                &scope_a,
            )
            .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"beg\", b_extglob_sum())",
                &scope_b,
            )
            .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"top_g\", GlobBase().gval())",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(
                scalar(&host, "aeg"),
                10702.0 * 3.0 + 10052.0 + 1.0,
                "{engine:?}"
            );
            assert_eq!(
                scalar(&host, "beg"),
                7803.0 * 3.0 + 7053.0 + 2.0,
                "{engine:?}"
            );
            assert_eq!(scalar(&host, "top_g"), 7053.0, "{engine:?}");

            // Built-in AssociativeArray shadow vs built-in isolation & global-class .ado method
            vm.run(&mut host, b"st_numscalar(\"aas\", a_aa_shadow())", &scope_a)
                .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"aab\", b_aa_builtin())",
                &scope_b,
            )
            .unwrap();
            vm.run(&mut host, b"st_numscalar(\"age\", a_glob_ext())", &scope_a)
                .unwrap();
            assert_eq!(scalar(&host, "aas"), 43.0, "{engine:?}");
            assert_eq!(scalar(&host, "aab"), 99.0, "{engine:?}");
            assert_eq!(scalar(&host, "age"), 999.0, "{engine:?}");
            let err_ge = vm
                .run(
                    &mut host,
                    b"_ = GlobExtTarget().ado_fn()",
                    &RunOptions::abort(),
                )
                .expect_err("global must not see ado-private method on GlobExtTarget");
            assert_eq!(err_ge.stata_rc(), 3499, "{engine:?}");

            // Cross-scope equality & global calls
            vm.run(&mut host, b"a_mk()", &scope_a).unwrap();
            vm.run(&mut host, b"b_mk()", &scope_b).unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"st_eq\", SA == SB); st_numscalar(\"cls_eq\", CA == CB); st_numscalar(\"sha_id\", SHA.id())",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "st_eq"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "cls_eq"), 0.0, "{engine:?}");
            assert_eq!(scalar(&host, "sha_id"), 122.0, "{engine:?}");
            let err_ca = vm
                .run(&mut host, b"_ = CA.tag()", &RunOptions::abort())
                .expect_err("global must not see ado-private PrivBase");
            assert_eq!(err_ca.stata_rc(), 3000, "{engine:?}");

            // Snapshot & rollback of scoped methods/classes on failed load
            let snap = vm.definitions_snapshot("ado_a.ado");
            vm.run(
                &mut host,
                b"real scalar PrivBase::tag() return(99999)",
                &scope_a,
            )
            .unwrap();
            vm.restore_definitions(snap);
            vm.run(
                &mut host,
                b"st_numscalar(\"after_rb\", a_virt_sum())",
                &scope_a,
            )
            .unwrap();
            assert_eq!(
                scalar(&host, "after_rb"),
                1015.0 + 1015.0 + 110.0,
                "{engine:?}"
            );

            // drop_scope drops only ado_a's classes/methods/statics, leaving ado_b intact!
            vm.drop_scope("ado_a.ado");
            vm.run(
                &mut host,
                b"st_numscalar(\"b_after_drop\", b_bump())",
                &scope_b,
            )
            .unwrap();
            assert_eq!(scalar(&host, "b_after_drop"), 60.0, "{engine:?}");

            // mata clear preserves ado_b's classes/methods and resets statics to default
            vm.clear();
            vm.run(
                &mut host,
                b"st_numscalar(\"b_after_mc\", b_bump())",
                &scope_b,
            )
            .unwrap();
            assert_eq!(scalar(&host, "b_after_mc"), 10.0, "{engine:?}");

            // Regression checks:
            // R1 (dynamic shadowed member through global fn), R2a/R2b (.ado-private body on global
            // class via global method & global fn), R3 (shared instance virtual dispatch, static
            // scope, and cross-.ado slicing), and rank-deficient unpivoted `hqrd()`.
            vm.run(
                &mut host,
                br#"
class R1Helper {
    real scalar h
    void new()
}
void R1Helper::new() h = 7000
class R1Holder {
    class R1Helper scalar helper
    real scalar get()
}
real scalar R1Holder::get() return(helper.h)
real scalar r1_g_get() {
    class R1Holder scalar o
    return(o.get())
}
class R2GT {
    real scalar a
    real scalar body()
    real scalar via()
}
real scalar R2GT::via() return(body() + 1)
real scalar r2_g_user(class R2GT scalar g) return(g.body() + 2)
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            let scope_r3a = RunOptions {
                scope: Some("r3_a.ado".into()),
                ..RunOptions::abort()
            };
            let scope_r3b = RunOptions {
                scope: Some("r3_b.ado".into()),
                ..RunOptions::abort()
            };
            vm.run(
                &mut host,
                br#"
class R1Helper {
    real scalar h
    void new()
}
void R1Helper::new() h = 9999
real scalar R2GT::body() return(9000)
real scalar r1_a_via_gfn() return(r1_g_get())
real scalar r2_a_via() {
    class R2GT scalar g
    return(g.via())
}
real scalar r2_a_user() {
    class R2GT scalar g
    return(r2_g_user(g))
}
class R3K {
    static real scalar n
    real scalar x
    void new()
    virtual real scalar tag()
    real scalar bump()
}
void R3K::new() x = 2
real scalar R3K::tag() return(1)
real scalar R3K::bump() {
    if (n == .) n = 0
    n = n + 1
    return(n)
}
class R3D extends R3K {
    virtual real scalar tag()
}
real scalar R3D::tag() return(100)
void r3_a_mk() {
    pointer scalar g
    g = crexternal("r3_sh")
    *g = &(R3D())
}
real scalar r3_a_tag() {
    pointer(class R3K scalar) scalar p
    p = *findexternal("r3_sh")
    return(p->tag())
}
real scalar r3_a_bump() {
    pointer(class R3K scalar) scalar p
    p = *findexternal("r3_sh")
    return(p->bump())
}
real scalar r3_a_ownbump() {
    class R3D scalar d
    return(d.bump())
}
"#,
                &scope_r3a,
            )
            .unwrap();
            vm.run(
                &mut host,
                br#"
class R3K {
    static real scalar n
    real scalar x
    void new()
    virtual real scalar tag()
    real scalar bump()
}
void R3K::new() x = 3
real scalar R3K::tag() return(2)
real scalar R3K::bump() {
    if (n == .) n = 0
    n = n + 1
    return(n)
}
class R3D extends R3K {
    virtual real scalar tag()
}
real scalar R3D::tag() return(200)
real scalar r3_b_tag() {
    pointer(class R3K scalar) scalar p
    p = *findexternal("r3_sh")
    return(p->tag())
}
real scalar r3_b_bump() {
    pointer(class R3K scalar) scalar p
    p = *findexternal("r3_sh")
    return(p->bump())
}
real scalar r3_b_ownbump() {
    class R3D scalar d
    return(d.bump())
}
real scalar r3_b_slice() {
    pointer(class R3D scalar) scalar p
    class R3K scalar b
    p = *findexternal("r3_sh")
    b = *p
    return(b.tag() * 1000 + b.x * 100 + b.bump())
}
"#,
                &scope_r3b,
            )
            .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"r1_top0\", r1_g_get())",
                &RunOptions::abort(),
            )
            .unwrap();
            vm.run(&mut host, b"st_numscalar(\"r1_a\", r1_a_via_gfn()); st_numscalar(\"r2a_via\", r2_a_via()); st_numscalar(\"r2a_usr\", r2_a_user())", &scope_r3a).unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"r1_top1\", r1_g_get())",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "r1_top0"), 7000.0, "{engine:?}");
            assert_eq!(scalar(&host, "r1_a"), 9999.0, "{engine:?}");
            assert_eq!(scalar(&host, "r1_top1"), 7000.0, "{engine:?}");
            assert_eq!(scalar(&host, "r2a_via"), 9001.0, "{engine:?}");
            assert_eq!(scalar(&host, "r2a_usr"), 9002.0, "{engine:?}");
            // R2b: global body coexists with .ado-private override
            vm.run(&mut host, b"real scalar R2GT::body() return(1000); st_numscalar(\"r2b_top0\", r2_g_user(R2GT()))", &RunOptions::abort()).unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"r2b_via\", r2_a_via()); st_numscalar(\"r2b_usr\", r2_a_user())",
                &scope_r3a,
            )
            .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"r2b_top1\", r2_g_user(R2GT()))",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "r2b_top0"), 1002.0, "{engine:?}");
            assert_eq!(scalar(&host, "r2b_via"), 9001.0, "{engine:?}");
            assert_eq!(scalar(&host, "r2b_usr"), 9002.0, "{engine:?}");
            assert_eq!(scalar(&host, "r2b_top1"), 1002.0, "{engine:?}");
            // R3: shared instance virtual dispatch, static scope, and slicing
            vm.run(&mut host, b"r3_a_mk(); st_numscalar(\"r3_atag\", r3_a_tag()); st_numscalar(\"r3_ab1\", r3_a_bump())", &scope_r3a).unwrap();
            vm.run(&mut host, b"st_numscalar(\"r3_btag\", r3_b_tag()); st_numscalar(\"r3_bb2\", r3_b_bump()); st_numscalar(\"r3_bown\", r3_b_ownbump())", &scope_r3b).unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"r3_ab3\", r3_a_bump())",
                &scope_r3a,
            )
            .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"r3_bslice\", r3_b_slice())",
                &scope_r3b,
            )
            .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"r3_aown\", r3_a_ownbump())",
                &scope_r3a,
            )
            .unwrap();
            assert_eq!(scalar(&host, "r3_atag"), 100.0, "{engine:?}");
            assert_eq!(scalar(&host, "r3_btag"), 200.0, "{engine:?}");
            assert_eq!(scalar(&host, "r3_ab1"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "r3_bb2"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "r3_bown"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "r3_ab3"), 3.0, "{engine:?}");
            // b.tag()=2 -> 2000, b.x=2 -> 200, b.bump() increments acmd::R3K::n -> 4 => 2204
            assert_eq!(scalar(&host, "r3_bslice"), 2204.0, "{engine:?}");
            assert_eq!(scalar(&host, "r3_aown"), 5.0, "{engine:?}");

            // Ancestor-visibility & unimplemented-override checks:
            // - Shadowed-root `P0 extends G1 extends G0`: `aP0` virtual `vmid()` -> 41051 at top/bcmd, 42051 in acmd.
            // - Private override visibility: `aP0` virtual `vwho()` -> r(3499) at top/bcmd, 32 in acmd.
            // - Creation-time static slot on global-named instances & cross-scope slices:
            //   tG0/tG1 in acmd -> 101, aG1 in top -> 201, slices keep creation chain statics.
            // - Intermediate ancestor visibility & compatibility (`P1 extends P0 extends G0`):
            //   virtual `vbase()` fails with r(3499) at top (no P0) and in ccmd (mismatched P0),
            //   succeeds in bcmd (compatible P0).
            // - Subclass declaring `virtual vbase()` with no body -> r(3499) (no fallback to parent).
            vm.run(
                &mut host,
                br#"
class M3G0 {
    static real scalar cnt
    real scalar x
    virtual real scalar vwho()
    virtual real scalar vmid()
    virtual real scalar vbase()
    real scalar bump()
}
real scalar M3G0::vwho() return(11)
real scalar M3G0::vmid() return(41)
real scalar M3G0::vbase() return(71)
real scalar M3G0::bump() {
    if (cnt == .) cnt = 0
    cnt = cnt + 1
    return(cnt)
}
class M3G1 extends M3G0 {
    virtual real scalar vmid()
}
real scalar M3G1::vmid() return(51 + 1000 * super.vmid())
class M3NoBody extends M3G0 {
    virtual real scalar vbase()
}
real scalar m3_top_seed() {
    class M3G0 scalar o
    return(o.bump())
}
void m3_top_mk() {
    pointer scalar g
    g = crexternal("M3_TG0"); *g = &(M3G0())
    g = crexternal("M3_TG1"); *g = &(M3G1())
}
real scalar m3_top_call(string scalar ext, string scalar op) {
    pointer(class M3G0 scalar) scalar p
    p = *findexternal(ext)
    if (op == "vmid") return(p->vmid())
    if (op == "vwho") return(p->vwho())
    if (op == "vbase") return(p->vbase())
    return(p->bump())
}
real scalar m3_top_slice_ag1() {
    pointer(class M3G1 scalar) scalar p
    class M3G0 scalar b
    p = *findexternal("M3_AG1")
    b = *p
    return(b.bump())
}
real scalar m3_top_nobody() {
    pointer(class M3G0 scalar) scalar p
    class M3NoBody scalar nb
    p = &nb
    return(p->vbase())
}
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            let scope_m3a = RunOptions {
                scope: Some("m3_a.ado".into()),
                ..RunOptions::abort()
            };
            let scope_m3b = RunOptions {
                scope: Some("m3_b.ado".into()),
                ..RunOptions::abort()
            };
            let scope_m3c = RunOptions {
                scope: Some("m3_c.ado".into()),
                ..RunOptions::abort()
            };
            vm.run(
                &mut host,
                br#"
class M3G0 {
    static real scalar cnt
    real scalar x
    virtual real scalar vwho()
    virtual real scalar vmid()
    virtual real scalar vbase()
    real scalar bump()
}
real scalar M3G0::vwho() return(12)
real scalar M3G0::vmid() return(42)
real scalar M3G0::vbase() return(72)
real scalar M3G0::bump() {
    if (cnt == .) cnt = 0
    cnt = cnt + 100
    return(cnt)
}
class M3P0 extends M3G1 {
    virtual real scalar vwho()
}
real scalar M3P0::vwho() return(32)
class M3Q0 extends M3G0 {
    real scalar qx
}
class M3Q1 extends M3Q0 {
    real scalar qy
}
real scalar m3_a_seed() {
    class M3G0 scalar o
    return(o.bump())
}
void m3_a_mk() {
    pointer scalar g
    g = crexternal("M3_AG1"); *g = &(M3G1())
    g = crexternal("M3_AP0"); *g = &(M3P0())
    g = crexternal("M3_AQ1"); *g = &(M3Q1())
}
real scalar m3_a_call(string scalar ext, string scalar op) {
    pointer(class M3G0 scalar) scalar p
    p = *findexternal(ext)
    if (op == "vmid") return(p->vmid())
    if (op == "vwho") return(p->vwho())
    if (op == "vbase") return(p->vbase())
    return(p->bump())
}
real scalar m3_a_slice_tg1() {
    pointer(class M3G1 scalar) scalar p
    class M3G0 scalar b
    p = *findexternal("M3_TG1")
    b = *p
    return(b.bump())
}
"#,
                &scope_m3a,
            )
            .unwrap();
            vm.run(
                &mut host,
                br#"
class M3Q0 extends M3G0 {
    real scalar qx
}
real scalar m3_b_call(string scalar ext, string scalar op) {
    pointer(class M3G0 scalar) scalar p
    p = *findexternal(ext)
    if (op == "vmid") return(p->vmid())
    if (op == "vwho") return(p->vwho())
    if (op == "vbase") return(p->vbase())
    return(p->bump())
}
"#,
                &scope_m3b,
            )
            .unwrap();
            vm.run(
                &mut host,
                br#"
class M3Q0 extends M3G0 {
    real scalar q_other
}
real scalar m3_c_call(string scalar ext) {
    pointer(class M3G0 scalar) scalar p
    p = *findexternal(ext)
    return(p->vbase())
}
"#,
                &scope_m3c,
            )
            .unwrap();
            // Seed global cnt -> 1, acmd cnt -> 200
            vm.run(
                &mut host,
                b"_ = m3_top_seed(); m3_top_mk()",
                &RunOptions::abort(),
            )
            .unwrap();
            vm.run(
                &mut host,
                b"_ = m3_a_seed(); _ = m3_a_seed(); m3_a_mk()",
                &scope_m3a,
            )
            .unwrap();
            // Finding 1: shadowed-root virtual dispatch
            vm.run(
                &mut host,
                b"st_numscalar(\"m3_top_vmid\", m3_top_call(\"M3_AP0\", \"vmid\"))",
                &RunOptions::abort(),
            )
            .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"m3_b_vmid\", m3_b_call(\"M3_AP0\", \"vmid\"))",
                &scope_m3b,
            )
            .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"m3_a_vmid\", m3_a_call(\"M3_AP0\", \"vmid\"))",
                &scope_m3a,
            )
            .unwrap();
            assert_eq!(scalar(&host, "m3_top_vmid"), 41051.0, "{engine:?}");
            assert_eq!(scalar(&host, "m3_b_vmid"), 41051.0, "{engine:?}");
            assert_eq!(scalar(&host, "m3_a_vmid"), 42051.0, "{engine:?}");
            // Finding 2: private override visibility
            assert_eq!(
                vm.run(
                    &mut host,
                    b"_ = m3_top_call(\"M3_AP0\", \"vwho\")",
                    &RunOptions::abort()
                )
                .expect_err("top must not see acmd::M3P0::vwho")
                .stata_rc(),
                3499,
                "{engine:?}"
            );
            assert_eq!(
                vm.run(
                    &mut host,
                    b"_ = m3_b_call(\"M3_AP0\", \"vwho\")",
                    &scope_m3b
                )
                .expect_err("bcmd must not see acmd::M3P0::vwho")
                .stata_rc(),
                3499,
                "{engine:?}"
            );
            vm.run(
                &mut host,
                b"st_numscalar(\"m3_a_vwho\", m3_a_call(\"M3_AP0\", \"vwho\"))",
                &scope_m3a,
            )
            .unwrap();
            assert_eq!(scalar(&host, "m3_a_vwho"), 32.0, "{engine:?}");
            // Finding 3: creation-time static slot on global-named instances & cross-scope slices
            vm.run(
                &mut host,
                b"st_numscalar(\"m3_a_tg0\", m3_a_call(\"M3_TG0\", \"bump\")); st_numscalar(\"m3_a_sl_tg1\", m3_a_slice_tg1())",
                &scope_m3a,
            )
            .unwrap();
            vm.run(
                &mut host,
                b"st_numscalar(\"m3_top_ag1\", m3_top_call(\"M3_AG1\", \"bump\")); st_numscalar(\"m3_top_sl_ag1\", m3_top_slice_ag1())",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "m3_a_tg0"), 101.0, "{engine:?}");
            assert_eq!(scalar(&host, "m3_a_sl_tg1"), 201.0, "{engine:?}");
            assert_eq!(scalar(&host, "m3_top_ag1"), 201.0, "{engine:?}");
            assert_eq!(scalar(&host, "m3_top_sl_ag1"), 202.0, "{engine:?}");
            // Ancestor visibility/compatibility (`M3Q1 extends M3Q0 extends M3G0`) & unimplemented virtual override
            assert_eq!(
                vm.run(
                    &mut host,
                    b"_ = m3_top_call(\"M3_AQ1\", \"vbase\")",
                    &RunOptions::abort()
                )
                .expect_err("top lacks M3Q0 ancestor")
                .stata_rc(),
                3499,
                "{engine:?}"
            );
            assert_eq!(
                vm.run(&mut host, b"_ = m3_c_call(\"M3_AQ1\")", &scope_m3c)
                    .expect_err("ccmd M3Q0 declaration differs from acmd M3Q0")
                    .stata_rc(),
                3499,
                "{engine:?}"
            );
            vm.run(
                &mut host,
                b"st_numscalar(\"m3_b_aq1\", m3_b_call(\"M3_AQ1\", \"vbase\"))",
                &scope_m3b,
            )
            .unwrap();
            assert_eq!(scalar(&host, "m3_b_aq1"), 71.0, "{engine:?}");
            assert_eq!(
                vm.run(&mut host, b"_ = m3_top_nobody()", &RunOptions::abort())
                    .expect_err("M3NoBody::vbase has no body")
                    .stata_rc(),
                3499,
                "{engine:?}"
            );

            // M9 P2-1/P2-2 + P2-1: -0.0 real pivot sign, rank-deficient bit-exact hqrd & fast QR
            let qr_src = r#"
A0 = (0, 1 \ 1, 0)
An = -A0
qrd(An, Qn=., Rn=.)
hqrd(An, Hn=., tn=., Rnh=.)
pnp = .
hqrdp(An, Hnp=., tnp=., Rnp=., pnp)
Ac = C(An, (0, 1 \ -1, 0))
qrd(Ac, Qc=., Rc=.)
hqrd(Ac, Hc=., tc=., Rch=.)
pcp = .
hqrdp(Ac, Hcp=., tcp=., Rcp=., pcp)
rseed(77)
u = floor(runiform(20, 1) * 5) :- 2
v = floor(runiform(20, 1) * 5) :- 2
Ad = (u, v, u + v, 2:*u - v)
hqrd(Ad, Hd=., td=., Rd=.)
st_numscalar("qr_ok", (Rn[1,1] == -1) & (Rnh[1,1] == -1) & (Rnp[1,1] == -1) & (mreldif(Qn*Rn, An) < 1e-12) & (max(abs(Qc*Rc - Ac)) < 1e-12) & (max(abs(hqrdq1(Hc, tc)*Rch - Ac)) < 1e-12) & (max(abs(hqrdq(Hcp, tcp)*hqrdr(Hcp) - Ac[., pcp])) < 1e-12) & (mreldif(hqrdq1(Hd, td)*Rd, Ad) < 1e-12))
"#;
            vm.run(&mut host, qr_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} qr: {e:?}"));
            assert_eq!(scalar(&host, "qr_ok"), 1.0, "{engine:?}");
        }
    }

    #[test]
    fn wave2e_m11_sublowertriangle_and_class_polishes() {
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();

            // 1. sublowertriangle() & _sublowertriangle() across square, rectangular, complex,
            //    fractional/negative/missing d, empty shapes, pointers, struct members, aliasing,
            //    and parallel-safe loops.
            let slt_src = r#"
struct M11Wrap {
    real matrix m
}
void m11_alias(real matrix A, real matrix B) {
    _sublowertriangle(A, 1)
    st_numscalar("alias_ok", B == (0, 0, 0 \ 4, 0, 0 \ 7, 8, 0))
}
real scalar m11_loop_check() {
    real scalar i, tot
    real matrix T, U
    tot = 0
    for (i = 1; i <= 5; i++) {
        T = (1, 2, 3 \ 4, 5, 6 \ 7, 8, 9) :* i
        U = sublowertriangle(T, 1)
        _sublowertriangle(T, 1)
        tot = tot + sum(U :== T) + T[2,1]
    }
    return(tot)
}
A33 = (1, 2, 3 \ 4, 5, 6 \ 7, 8, 9)
A32 = (1, 2 \ 3, 4 \ 5, 6)
A23 = (1, 2, 3 \ 4, 5, 6)
AC23 = C(A23, A23 :* 10)
AM = (.a, .b, .c \ .d, .e, .f \ .g, .h, .i)

ok1 = (sublowertriangle(A33) == (1, 0, 0 \ 4, 5, 0 \ 7, 8, 9)) &
      (sublowertriangle(A33, 0.9) == (1, 0, 0 \ 4, 5, 0 \ 7, 8, 9)) &
      (sublowertriangle(A33, 1) == (0, 0, 0 \ 4, 0, 0 \ 7, 8, 0)) &
      (sublowertriangle(A33, 1.9) == (0, 0, 0 \ 4, 0, 0 \ 7, 8, 0)) &
      (sublowertriangle(A33, 2) == (0, 0, 0 \ 0, 0, 0 \ 7, 0, 0)) &
      (sublowertriangle(A33, 3) == J(3, 3, 0)) &
      (sublowertriangle(A33, .) == J(3, 3, 0)) &
      (sublowertriangle(A33, .a) == J(3, 3, 0)) &
      (sublowertriangle(A33, 1e20) == J(3, 3, 0)) &
      (sublowertriangle(A33, -0.1) == (1, 2, 0 \ 4, 5, 6 \ 7, 8, 9)) &
      (sublowertriangle(A33, -1) == (1, 2, 0 \ 4, 5, 6 \ 7, 8, 9)) &
      (sublowertriangle(A33, -1.1) == A33) &
      (sublowertriangle(A33, -1e20) == A33)

ok2 = (sublowertriangle(A32, 1) == (0, 0 \ 3, 0 \ 5, 6)) &
      (sublowertriangle(A23, -1) == (1, 2, 0 \ 4, 5, 6)) &
      (sublowertriangle(A23, 1) == (0, 0, 0 \ 4, 0, 0)) &
      (sublowertriangle(AM, 1) == (0, 0, 0 \ .d, 0, 0 \ .g, .h, 0)) &
      (eltype(sublowertriangle(AC23, 1)) == "complex") &
      (sublowertriangle(AC23, 1) == C((0, 0, 0 \ 4, 0, 0), (0, 0, 0 \ 40, 0, 0))) &
      (eltype(sublowertriangle(AC23, .)) == "complex") &
      (sublowertriangle(AC23, .) == J(2, 3, 0i)) &
      (rows(sublowertriangle(J(0, 3, .), 1)) == 0 & cols(sublowertriangle(J(0, 3, .), 1)) == 3) &
      (rows(sublowertriangle(J(3, 0, .), 0)) == 3 & cols(sublowertriangle(J(3, 0, .), 0)) == 0) &
      (rows(sublowertriangle(J(3, 0, .), 3)) == 3 & cols(sublowertriangle(J(3, 0, .), 3)) == 0) &
      (rows(sublowertriangle(J(3, 0, .), .)) == 3 & cols(sublowertriangle(J(3, 0, .), .)) == 0)

X = A33
_sublowertriangle(X, 1)
XC = AC23
_sublowertriangle(XC, -1)
w = M11Wrap()
w.m = A33
_sublowertriangle(w.m, 2)
Xptr = A33
pM = &Xptr
_sublowertriangle(*pM, -0.5)
fp1 = &sublowertriangle()
fp2 = &_sublowertriangle()
Xfp = A33
(*fp2)(Xfp, 1)
ok3 = (X == (0, 0, 0 \ 4, 0, 0 \ 7, 8, 0)) &
      (eltype(XC) == "complex") &
      (XC == C((1, 2, 0 \ 4, 5, 6), (10, 20, 0 \ 40, 50, 60))) &
      (w.m == (0, 0, 0 \ 0, 0, 0 \ 7, 0, 0)) &
      (Xptr == (1, 2, 0 \ 4, 5, 6 \ 7, 8, 9)) &
      ((*fp1)(A33, 1) == X) &
      (Xfp == X)

Xal = A33
m11_alias(Xal, Xal)
st_numscalar("slt_ok", ok1 & ok2 & ok3)
st_numscalar("loop_val", m11_loop_check())
"#;
            vm.run(&mut host, slt_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} slt: {e:?}"));
            assert_eq!(scalar(&host, "slt_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "alias_ok"), 1.0, "{engine:?}");
            assert_eq!(
                scalar(&host, "loop_val"),
                5.0 * 9.0 + 4.0 * 15.0,
                "{engine:?}"
            );

            // Error codes & precedence for sublowertriangle / _sublowertriangle
            for (expr, want_rc) in [
                ("_ = sublowertriangle()", 3001),
                ("_ = sublowertriangle(A33, 1, 2)", 3001),
                ("_sublowertriangle()", 3001),
                ("_sublowertriangle(A33, 1, 2)", 3001),
                ("_ = sublowertriangle(\"a\", (1, 2))", 3251),
                ("_ = sublowertriangle(J(2, 2, NULL), \"b\")", 3251),
                ("_ = sublowertriangle(A33, (1, 2))", 3204),
                ("_ = sublowertriangle(A33, (1, 2) :* 1i)", 3204),
                ("_ = sublowertriangle(A33, 1i)", 3253),
                ("_ = sublowertriangle(A33, \"a\")", 3253),
                ("_ = sublowertriangle(J(0, 0, .), (1, 2))", 3204),
                ("_ = sublowertriangle(J(0, 0, .), 1i)", 3253),
                ("_ = sublowertriangle(J(3, 0, .), 1)", 3301),
                ("_ = sublowertriangle(J(3, 0, 1i), 2)", 3301),
                ("X30 = J(3, 0, .); _sublowertriangle(X30, 1)", 3301),
                ("_sublowertriangle(\"a\", (1, 2))", 3251),
                ("_sublowertriangle(A33, 1i)", 3253),
            ] {
                let err = vm
                    .run(&mut host, expr.as_bytes(), &RunOptions::abort())
                    .expect_err(&format!("{engine:?} expected error on `{expr}`"));
                assert_eq!(err.stata_rc(), want_rc, "{engine:?} `{expr}`");
            }

            // 2. F1: root-most virtual-ness rule
            let f1_src = r#"
class F1A {
    real scalar m()
}
real scalar F1A::m() return(1)
class F1M extends F1A {
    real scalar m()
}
real scalar F1M::m() return(2)
class F1B extends F1A {
    virtual real scalar m()
}
class F1B2 extends F1M {
    virtual real scalar m()
}
class F1B3 extends F1A {
    virtual real scalar m()
}
real scalar F1B3::m() return(3)
class F1B3Sub extends F1B3 {
    real scalar m()
}
real scalar F1B3Sub::m() return(4)
class F1ANoB extends F1A {
    real scalar m()
}
class F1V {
    virtual real scalar m()
}
real scalar F1V::m() return(10)
class F1VSub extends F1V {
    real scalar m()
}
real scalar F1VSub::m() return(20)
class F1W extends F1V {
    virtual real scalar m()
}
class F1WNV extends F1V {
    real scalar m()
}
real scalar f1_b() { class F1B scalar o; return(o.m()); }
real scalar f1_b2() { class F1B2 scalar o; return(o.m()); }
real scalar f1_b3() { class F1B3 scalar o; return(o.m()); }
real scalar f1_b3s() { class F1B3Sub scalar o; return(o.m()); }
real scalar f1_vptr() { class F1VSub scalar o; pointer(class F1V scalar) scalar p; p = &o; return(p->m()); }
real scalar f1_anob() { class F1ANoB scalar o; return(o.m()); }
real scalar f1_w() { class F1W scalar o; return(o.m()); }
real scalar f1_wnv() { class F1WNV scalar o; pointer(class F1V scalar) scalar p; p = &o; return(p->m()); }
st_numscalar("f1_b", f1_b())
st_numscalar("f1_b2", f1_b2())
st_numscalar("f1_b3", f1_b3())
st_numscalar("f1_b3s", f1_b3s())
st_numscalar("f1_vptr", f1_vptr())
"#;
            vm.run(&mut host, f1_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} f1: {e:?}"));
            assert_eq!(scalar(&host, "f1_b"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "f1_b2"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "f1_b3"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "f1_b3s"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "f1_vptr"), 20.0, "{engine:?}");
            for expr in ["_ = f1_anob()", "_ = f1_w()", "_ = f1_wnv()"] {
                let err = vm
                    .run(&mut host, expr.as_bytes(), &RunOptions::abort())
                    .expect_err(&format!("{engine:?} expected r(3499) on `{expr}`"));
                assert_eq!(err.stata_rc(), 3499, "{engine:?} `{expr}`");
            }

            // 2b. Access-aware method binding (Model T) across private/protected/public
            // roots, virtual redeclarations, interactive calls, and bare-call fallthrough.
            let r2_p1_src = r#"
// A1: protected non-virtual root + virtual K1 + K2
class R2P0 {
    protected real scalar m()
    real scalar h0()
}
real scalar R2P0::m() return(10)
real scalar R2P0::h0() return(100 + m())
class R2P1 extends R2P0 {
    virtual real scalar m()
    real scalar h1()
}
real scalar R2P1::m() return(20)
real scalar R2P1::h1() return(200 + m())
class R2P2 extends R2P1 {
    real scalar m()
    real scalar s2()
}
real scalar R2P2::m() return(30)
real scalar R2P2::s2() return(500 + super.m())
real scalar r2p_d1() { class R2P1 scalar o; return(o.m()); }
real scalar r2p_d2() { class R2P2 scalar o; return(o.m()); }
real scalar r2p_p12() { class R2P2 scalar o; pointer(class R2P1 scalar) scalar p; p = &o; return(p->m()); }
real scalar r2p_h1i1() { class R2P1 scalar o; return(o.h1()); }
real scalar r2p_h1i2() { class R2P2 scalar o; return(o.h1()); }
real scalar r2p_s2i2() { class R2P2 scalar o; return(o.s2()); }
real scalar r2p_h0i2() { class R2P2 scalar o; return(o.h0()); }
o_r2p1 = R2P1()
o_r2p2 = R2P2()
p_r2p2 = &o_r2p2
st_numscalar("r2p_d1", r2p_d1())
st_numscalar("r2p_d2", r2p_d2())
st_numscalar("r2p_p12", r2p_p12())
st_numscalar("r2p_h1i1", r2p_h1i1())
st_numscalar("r2p_h1i2", r2p_h1i2())
st_numscalar("r2p_s2i2", r2p_s2i2())
st_numscalar("r2p_h0i2", r2p_h0i2())
st_numscalar("r2p_io1", o_r2p1.m())
st_numscalar("r2p_io2", o_r2p2.m())
st_numscalar("r2p_ipp", p_r2p2->m())

// A2: private non-virtual root + virtual K1 + K2
class R2R0 {
    private real scalar m()
    real scalar h0()
}
real scalar R2R0::m() return(10)
real scalar R2R0::h0() return(100 + m())
class R2R1 extends R2R0 {
    virtual real scalar m()
    real scalar h1()
}
real scalar R2R1::m() return(20)
real scalar R2R1::h1() return(200 + m())
class R2R2 extends R2R1 {
    real scalar m()
    real scalar s2()
}
real scalar R2R2::m() return(30)
real scalar R2R2::s2() return(500 + super.m())
real scalar r2r_d1() { class R2R1 scalar o; return(o.m()); }
real scalar r2r_d2() { class R2R2 scalar o; return(o.m()); }
real scalar r2r_p12() { class R2R2 scalar o; pointer(class R2R1 scalar) scalar p; p = &o; return(p->m()); }
real scalar r2r_h1i1() { class R2R1 scalar o; return(o.h1()); }
real scalar r2r_h1i2() { class R2R2 scalar o; return(o.h1()); }
real scalar r2r_s2i2() { class R2R2 scalar o; return(o.s2()); }
real scalar r2r_h0i2() { class R2R2 scalar o; return(o.h0()); }
st_numscalar("r2r_d1", r2r_d1())
st_numscalar("r2r_d2", r2r_d2())
st_numscalar("r2r_p12", r2r_p12())
st_numscalar("r2r_h1i1", r2r_h1i1())
st_numscalar("r2r_h1i2", r2r_h1i2())
st_numscalar("r2r_s2i2", r2r_s2i2())
st_numscalar("r2r_h0i2", r2r_h0i2())

// A4: private non-virtual root with no body + virtual K1 + K2
class R2N0 {
    private real scalar m()
    real scalar h0()
}
real scalar R2N0::h0() return(100 + m())
class R2N1 extends R2N0 {
    virtual real scalar m()
    real scalar h1()
}
real scalar R2N1::m() return(20)
real scalar R2N1::h1() return(200 + m())
class R2N2 extends R2N1 {
    real scalar m()
}
real scalar R2N2::m() return(30)
real scalar r2n_d1() { class R2N1 scalar o; return(o.m()); }
real scalar r2n_d2() { class R2N2 scalar o; return(o.m()); }
real scalar r2n_p12() { class R2N2 scalar o; pointer(class R2N1 scalar) scalar p; p = &o; return(p->m()); }
real scalar r2n_h1i2() { class R2N2 scalar o; return(o.h1()); }
real scalar r2n_h0i2() { class R2N2 scalar o; return(o.h0()); }
st_numscalar("r2n_d1", r2n_d1())
st_numscalar("r2n_d2", r2n_d2())
st_numscalar("r2n_p12", r2n_p12())
st_numscalar("r2n_h1i2", r2n_h1i2())

// Public root + private non-virtual middle + subclass skipping private middle
class R2S0 {
    public real scalar m()
}
real scalar R2S0::m() return(10)
class R2S1 extends R2S0 {
    private real scalar m()
}
real scalar R2S1::m() return(20)
class R2S2 extends R2S1 {
    real scalar h2()
}
real scalar R2S2::h2() return(400 + m())
real scalar r2s_h2() { class R2S2 scalar o; return(o.h2()); }
real scalar r2s_d2() { class R2S2 scalar o; return(o.m()); }
st_numscalar("r2s_h2", r2s_h2())
st_numscalar("r2s_d2", r2s_d2())

// Bare call inside subclass skips inaccessible private ancestor method and falls through to global
real scalar r2_gm() return(999)
class R2G0 {
    private real scalar r2_gm()
    private real scalar r2_priv_only()
}
real scalar R2G0::r2_gm() return(10)
real scalar R2G0::r2_priv_only() return(11)
class R2G1 extends R2G0 {
    real scalar call_gm()
    real scalar call_priv()
    real scalar call_super()
}
real scalar R2G1::call_gm() return(r2_gm())
real scalar R2G1::call_priv() return(r2_priv_only())
real scalar R2G1::call_super() return(super.r2_priv_only())
real scalar r2g_gm() { class R2G1 scalar o; return(o.call_gm()); }
real scalar r2g_priv() { class R2G1 scalar o; return(o.call_priv()); }
real scalar r2g_super() { class R2G1 scalar o; return(o.call_super()); }
st_numscalar("r2g_gm", r2g_gm())
st_numscalar("r2g_super", r2g_super())

// Controls: C1 public nv root, C2 public virtual root, C3 private nv root without virtual
class R2C1_0 {
    public real scalar m()
}
real scalar R2C1_0::m() return(10)
class R2C1_1 extends R2C1_0 {
    virtual real scalar m()
    real scalar h1()
}
real scalar R2C1_1::m() return(20)
real scalar R2C1_1::h1() return(200 + m())
class R2C1_2 extends R2C1_1 {
    real scalar m()
    real scalar s2()
}
real scalar R2C1_2::m() return(30)
real scalar R2C1_2::s2() return(500 + super.m())
real scalar r2c1_d1() { class R2C1_1 scalar o; return(o.m()); }
real scalar r2c1_d2() { class R2C1_2 scalar o; return(o.m()); }
real scalar r2c1_p12() { class R2C1_2 scalar o; pointer(class R2C1_1 scalar) scalar p; p = &o; return(p->m()); }
real scalar r2c1_h1i2() { class R2C1_2 scalar o; return(o.h1()); }
real scalar r2c1_s2i2() { class R2C1_2 scalar o; return(o.s2()); }
st_numscalar("r2c1_d1", r2c1_d1())
st_numscalar("r2c1_d2", r2c1_d2())
st_numscalar("r2c1_p12", r2c1_p12())
st_numscalar("r2c1_h1i2", r2c1_h1i2())
st_numscalar("r2c1_s2i2", r2c1_s2i2())

class R2C2_0 {
    public virtual real scalar m()
}
real scalar R2C2_0::m() return(10)
class R2C2_1 extends R2C2_0 {
    virtual real scalar m()
    real scalar h1()
}
real scalar R2C2_1::m() return(20)
real scalar R2C2_1::h1() return(200 + m())
class R2C2_2 extends R2C2_1 {
    real scalar m()
    real scalar s2()
}
real scalar R2C2_2::m() return(30)
real scalar R2C2_2::s2() return(500 + super.m())
real scalar r2c2_d1() { class R2C2_1 scalar o; return(o.m()); }
real scalar r2c2_d2() { class R2C2_2 scalar o; return(o.m()); }
real scalar r2c2_p12() { class R2C2_2 scalar o; pointer(class R2C2_1 scalar) scalar p; p = &o; return(p->m()); }
real scalar r2c2_h1i2() { class R2C2_2 scalar o; return(o.h1()); }
real scalar r2c2_s2i2() { class R2C2_2 scalar o; return(o.s2()); }
st_numscalar("r2c2_d1", r2c2_d1())
st_numscalar("r2c2_d2", r2c2_d2())
st_numscalar("r2c2_p12", r2c2_p12())
st_numscalar("r2c2_h1i2", r2c2_h1i2())
st_numscalar("r2c2_s2i2", r2c2_s2i2())

class R2C3_0 {
    private real scalar m()
}
real scalar R2C3_0::m() return(10)
class R2C3_1 extends R2C3_0 {
    real scalar m()
    real scalar h1()
}
real scalar R2C3_1::m() return(20)
real scalar R2C3_1::h1() return(200 + m())
class R2C3_2 extends R2C3_1 {
    real scalar m()
    real scalar s2()
}
real scalar R2C3_2::m() return(30)
real scalar R2C3_2::s2() return(500 + super.m())
real scalar r2c3_d1() { class R2C3_1 scalar o; return(o.m()); }
real scalar r2c3_d2() { class R2C3_2 scalar o; return(o.m()); }
real scalar r2c3_p12() { class R2C3_2 scalar o; pointer(class R2C3_1 scalar) scalar p; p = &o; return(p->m()); }
real scalar r2c3_h1i2() { class R2C3_2 scalar o; return(o.h1()); }
real scalar r2c3_s2i2() { class R2C3_2 scalar o; return(o.s2()); }
st_numscalar("r2c3_d1", r2c3_d1())
st_numscalar("r2c3_d2", r2c3_d2())
st_numscalar("r2c3_p12", r2c3_p12())
st_numscalar("r2c3_h1i2", r2c3_h1i2())
st_numscalar("r2c3_s2i2", r2c3_s2i2())
"#;
            vm.run(&mut host, r2_p1_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} r2_p1: {e:?}"));
            for (name, expected) in [
                // A1 protected nv root
                ("r2p_d1", 20.0),
                ("r2p_d2", 30.0),
                ("r2p_p12", 30.0),
                ("r2p_h1i1", 210.0),
                ("r2p_h1i2", 210.0),
                ("r2p_s2i2", 510.0),
                ("r2p_h0i2", 110.0),
                ("r2p_io1", 20.0),
                ("r2p_io2", 30.0),
                ("r2p_ipp", 30.0),
                // A2 private nv root
                ("r2r_d1", 20.0),
                ("r2r_d2", 30.0),
                ("r2r_p12", 30.0),
                ("r2r_h1i1", 220.0),
                ("r2r_h1i2", 230.0),
                ("r2r_s2i2", 520.0),
                ("r2r_h0i2", 110.0),
                // A4 private nv root no body
                ("r2n_d1", 20.0),
                ("r2n_d2", 30.0),
                ("r2n_p12", 30.0),
                ("r2n_h1i2", 230.0),
                // Public root + private nv middle
                ("r2s_h2", 410.0),
                ("r2s_d2", 10.0),
                // Bare call fallthrough to global + super
                ("r2g_gm", 999.0),
                ("r2g_super", 11.0),
                // Controls C1 / C2 / C3
                ("r2c1_d1", 10.0),
                ("r2c1_d2", 10.0),
                ("r2c1_p12", 10.0),
                ("r2c1_h1i2", 210.0),
                ("r2c1_s2i2", 510.0),
                ("r2c2_d1", 20.0),
                ("r2c2_d2", 30.0),
                ("r2c2_p12", 30.0),
                ("r2c2_h1i2", 230.0),
                ("r2c2_s2i2", 520.0),
                ("r2c3_d1", 20.0),
                ("r2c3_d2", 30.0),
                ("r2c3_p12", 20.0),
                ("r2c3_h1i2", 220.0),
                ("r2c3_s2i2", 520.0),
            ] {
                assert_eq!(scalar(&host, name), expected, "{engine:?} {name}");
            }
            for expr in ["_ = r2n_h0i2()", "_ = r2g_priv()"] {
                let err = vm
                    .run(&mut host, expr.as_bytes(), &RunOptions::abort())
                    .expect_err(&format!("{engine:?} expected r(3499) on `{expr}`"));
                assert_eq!(err.stata_rc(), 3499, "{engine:?} `{expr}`");
            }

            // 3. F2: non-positional ancestor compatibility
            vm.run(
                &mut host,
                br#"
class F2G0 {
    virtual real scalar vbase()
    virtual real scalar vother()
}
real scalar F2G0::vbase() return(71)
real scalar F2G0::vother() return(72)
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            let mk_scope = |name: &str| RunOptions {
                scope: Some(name.into()),
                ..RunOptions::abort()
            };
            vm.run(
                &mut host,
                br#"
class F2Q0 extends F2G0 {
    real scalar qx
    real scalar qz
    real scalar ea()
    real scalar eb()
    virtual real scalar vother()
}
real scalar F2Q0::ea() return(1)
real scalar F2Q0::eb() return(2)
real scalar F2Q0::vother() return(9)
class F2Q1 extends F2Q0 {
    real scalar qy
}
void f2_a_mk() {
    pointer scalar g
    g = crexternal("F2_SH")
    *g = &(F2Q1())
}
f2_a_mk()
"#,
                &mk_scope("f2_a.ado"),
            )
            .unwrap();
            let f2_cases: &[(&str, &str, bool)] = &[
                (
                    "f2_fn_before_var.ado",
                    "real scalar ea()\nreal scalar eb()\nvirtual real scalar vother()\nreal scalar qx\nreal scalar qz",
                    true,
                ),
                (
                    "f2_ovr_reordered_novirt.ado",
                    "real scalar vother()\nreal scalar qx\nreal scalar qz\nreal scalar ea()\nreal scalar eb()",
                    true,
                ),
                (
                    "f2_ovr_final.ado",
                    "real scalar qx\nreal scalar qz\nreal scalar ea()\nfinal real scalar vother()\nreal scalar eb()",
                    true,
                ),
                (
                    "f2_fn_swap.ado",
                    "real scalar qx\nreal scalar qz\nreal scalar eb()\nreal scalar ea()\nvirtual real scalar vother()",
                    false,
                ),
                (
                    "f2_var_swap.ado",
                    "real scalar qz\nreal scalar qx\nreal scalar ea()\nreal scalar eb()\nvirtual real scalar vother()",
                    false,
                ),
                (
                    "f2_ovr_missing.ado",
                    "real scalar qx\nreal scalar qz\nreal scalar ea()\nreal scalar eb()",
                    false,
                ),
                (
                    "f2_extra_field.ado",
                    "real scalar qx\nreal scalar qz\nreal scalar qw\nreal scalar ea()\nreal scalar eb()\nvirtual real scalar vother()",
                    false,
                ),
                (
                    "f2_ovr_public_kw.ado",
                    "real scalar qx\nreal scalar qz\nreal scalar ea()\nreal scalar eb()\npublic virtual real scalar vother()",
                    true,
                ),
                (
                    "f2_ovr_private.ado",
                    "real scalar qx\nreal scalar qz\nreal scalar ea()\nreal scalar eb()\nprivate virtual real scalar vother()",
                    false,
                ),
                (
                    "f2_ovr_protected.ado",
                    "real scalar qx\nreal scalar qz\nreal scalar ea()\nreal scalar eb()\nprotected virtual real scalar vother()",
                    false,
                ),
                (
                    "f2_ovr_private_nokw.ado",
                    "real scalar qx\nreal scalar qz\nreal scalar ea()\nreal scalar eb()\nprivate real scalar vother()",
                    false,
                ),
            ];
            for (scope_name, body, should_succeed) in f2_cases {
                let src = format!(
                    "class F2Q0 extends F2G0 {{\n{body}\n}}\n\
                     real scalar F2Q0::ea() return(1)\n\
                     real scalar F2Q0::eb() return(2)\n\
                     real scalar f2_use() {{\n\
                         pointer(class F2G0 scalar) scalar p\n\
                         p = *findexternal(\"F2_SH\")\n\
                         return(p->vbase())\n\
                     }}\n\
                     st_numscalar(\"f2_res\", f2_use())\n"
                );
                let res = vm.run(&mut host, src.as_bytes(), &mk_scope(scope_name));
                if *should_succeed {
                    res.unwrap_or_else(|e| panic!("{engine:?} {scope_name}: {e:?}"));
                    assert_eq!(scalar(&host, "f2_res"), 71.0, "{engine:?} {scope_name}");
                } else {
                    let err = res.expect_err(&format!("{engine:?} {scope_name} must fail"));
                    assert_eq!(err.stata_rc(), 3499, "{engine:?} {scope_name}");
                }
            }

            // 3b. Inherited virtual slot opened below a non-virtual private root
            vm.run(
                &mut host,
                br#"
class F2N0 {
    virtual real scalar vbase()
    private real scalar vother()
}
real scalar F2N0::vbase() return(81)
real scalar F2N0::vother() return(82)
class F2N1 extends F2N0 {
    virtual real scalar vother()
}
real scalar F2N1::vother() return(83)
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            vm.run(
                &mut host,
                br#"
class F2NQ0 extends F2N1 {
    real scalar qx
    real scalar ea()
    virtual real scalar vother()
}
real scalar F2NQ0::ea() return(1)
real scalar F2NQ0::vother() return(9)
class F2NQ1 extends F2NQ0 {
    real scalar qy
}
void f2n_a_mk() {
    pointer scalar g
    g = crexternal("F2N_SH")
    *g = &(F2NQ1())
}
f2n_a_mk()
"#,
                &mk_scope("f2n_a.ado"),
            )
            .unwrap();
            for (scope_name, body, should_succeed) in [
                (
                    "f2n_reord.ado",
                    "real scalar vother()\nreal scalar qx\nreal scalar ea()",
                    true,
                ),
                (
                    "f2n_priv.ado",
                    "private real scalar vother()\nreal scalar qx\nreal scalar ea()",
                    false,
                ),
            ] {
                let src = format!(
                    "class F2NQ0 extends F2N1 {{\n{body}\n}}\n\
                     real scalar F2NQ0::ea() return(1)\n\
                     real scalar F2NQ0::vother() return(9)\n\
                     real scalar f2n_use() {{\n\
                         pointer(class F2N0 scalar) scalar p\n\
                         p = *findexternal(\"F2N_SH\")\n\
                         return(p->vbase())\n\
                     }}\n\
                     st_numscalar(\"f2n_res\", f2n_use())\n"
                );
                let res = vm.run(&mut host, src.as_bytes(), &mk_scope(scope_name));
                if should_succeed {
                    res.unwrap_or_else(|e| panic!("{engine:?} {scope_name}: {e:?}"));
                    assert_eq!(scalar(&host, "f2n_res"), 81.0, "{engine:?} {scope_name}");
                } else {
                    let err = res.expect_err(&format!("{engine:?} {scope_name} must fail"));
                    assert_eq!(err.stata_rc(), 3499, "{engine:?} {scope_name}");
                }
            }

            // 4. Typed pointer `p->m()` written inside a member function of a class
            // other than `S` uses the virtual slot when outside lookup from `S` lands on it.
            let r3_src = r#"
class R3Base {
    protected real scalar m()
    real scalar in_base()
}
real scalar R3Base::m() return(10)
class R3Mid extends R3Base {
    virtual real scalar m()
    real scalar in_mid()
    real scalar in_mid_addrof()
    real scalar in_mid_asgn()
}
real scalar R3Mid::m() return(20)
class R3Leaf extends R3Mid {
    real scalar m()
    real scalar in_leaf()
}
real scalar R3Leaf::m() return(30)
real scalar R3Base::in_base() {
    class R3Leaf scalar o
    pointer(class R3Mid scalar) scalar p
    p = &o
    return(p->m())
}
real scalar R3Mid::in_mid() {
    class R3Leaf scalar o
    pointer(class R3Mid scalar) scalar q
    q = &o
    return(q->m())
}
real scalar R3Mid::in_mid_addrof() {
    class R3Mid scalar o
    return((&o)->m())
}
real scalar R3Mid::in_mid_asgn() {
    class R3Leaf scalar o
    pointer(class R3Mid scalar) scalar p
    return((p = &o)->m())
}
real scalar R3Leaf::in_leaf() {
    class R3Leaf scalar o
    pointer(class R3Mid scalar) scalar p
    p = &o
    return(p->m())
}
class R3Holder {
    pointer(class R3Mid scalar) scalar p
    pointer(class R3Mid scalar) rowvector pv
    void set()
    real scalar arrow()
    real scalar arg()
    real scalar deref()
    real scalar direct()
    real scalar nested()
    real scalar idx()
    real scalar addrof_mid()
    real scalar tern()
    real scalar asgn()
}
void R3Holder::set(pointer(class R3Mid scalar) scalar q) { p = q; }
real scalar R3Holder::arrow() return(p->m())
real scalar R3Holder::arg(pointer(class R3Mid scalar) scalar q) return(q->m())
real scalar R3Holder::deref() return((*p).m())
real scalar R3Holder::direct() { class R3Mid scalar o; return(o.m()); }
real scalar R3Holder::nested() {
    class R3Leaf scalar o
    class R3Holder scalar h2
    h2.p = &o
    return(h2.p->m())
}
real scalar R3Holder::idx() {
    class R3Leaf scalar o
    pv = (&o, &o)
    return(pv[1]->m())
}
real scalar R3Holder::addrof_mid() { class R3Mid scalar o; return((&o)->m()); }
real scalar R3Holder::tern(real scalar flag) {
    class R3Leaf scalar o
    pointer(class R3Mid scalar) scalar q
    q = &o
    return((flag ? q : q)->m())
}
real scalar R3Holder::asgn() {
    class R3Leaf scalar o
    pointer(class R3Mid scalar) scalar q
    return((q = &o)->m())
}
real scalar r3_arrow() { class R3Leaf scalar o; class R3Holder scalar h; h.set(&o); return(h.arrow()); }
real scalar r3_arg() { class R3Leaf scalar o; class R3Holder scalar h; return(h.arg(&o)); }
real scalar r3_deref() { class R3Mid scalar o; class R3Holder scalar h; h.set(&o); return(h.deref()); }
real scalar r3_direct() { class R3Holder scalar h; return(h.direct()); }
real scalar r3_inmid() { class R3Mid scalar m; return(m.in_mid()); }
real scalar r3_inmid_addrof() { class R3Mid scalar m; return(m.in_mid_addrof()); }
real scalar r3_inmid_asgn() { class R3Mid scalar m; return(m.in_mid_asgn()); }
real scalar r3_inbase() { class R3Base scalar b; return(b.in_base()); }
real scalar r3_inleaf() { class R3Leaf scalar l; return(l.in_leaf()); }
real scalar r3_nested() { class R3Holder scalar h; return(h.nested()); }
real scalar r3_idx() { class R3Holder scalar h; return(h.idx()); }
real scalar r3_addrof_mid() { class R3Holder scalar h; return(h.addrof_mid()); }
real scalar r3_tern() { class R3Holder scalar h; return(h.tern(1)); }
real scalar r3_asgn() { class R3Holder scalar h; return(h.asgn()); }
st_numscalar("r3_arrow", r3_arrow())
st_numscalar("r3_arg", r3_arg())
st_numscalar("r3_deref", r3_deref())
st_numscalar("r3_direct", r3_direct())
st_numscalar("r3_inmid", r3_inmid())
st_numscalar("r3_inmid_addrof", r3_inmid_addrof())
st_numscalar("r3_inmid_asgn", r3_inmid_asgn())
st_numscalar("r3_inbase", r3_inbase())
st_numscalar("r3_inleaf", r3_inleaf())
st_numscalar("r3_nested", r3_nested())
st_numscalar("r3_idx", r3_idx())
st_numscalar("r3_addrof_mid", r3_addrof_mid())
st_numscalar("r3_tern", r3_tern())
st_numscalar("r3_asgn", r3_asgn())

// Depth-4 controls: N7 (pub nv -> prot nv -> pub virt -> ovr) vs P2 (priv nv -> prot nv -> pub virt -> ovr)
class R3N7_0 {
    real scalar m()
}
real scalar R3N7_0::m() return(10)
class R3N7_1 extends R3N7_0 {
    protected real scalar m()
}
real scalar R3N7_1::m() return(20)
class R3N7_2 extends R3N7_1 {
    virtual real scalar m()
}
real scalar R3N7_2::m() return(30)
class R3N7_3 extends R3N7_2 {
    real scalar m()
}
real scalar R3N7_3::m() return(40)
class R3N7H {
    pointer(class R3N7_2 scalar) scalar p
    void set()
    real scalar arrow()
}
void R3N7H::set(pointer(class R3N7_2 scalar) scalar q) { p = q; }
real scalar R3N7H::arrow() return(p->m())
real scalar r3_n7_arrow() { class R3N7_3 scalar o; class R3N7H scalar h; h.set(&o); return(h.arrow()); }
real scalar r3_n7_out() { class R3N7_3 scalar o; pointer(class R3N7_2 scalar) scalar q; q = &o; return(q->m()); }
st_numscalar("r3_n7_arrow", r3_n7_arrow())
st_numscalar("r3_n7_out", r3_n7_out())

class R3P2_0 {
    private real scalar m()
}
real scalar R3P2_0::m() return(10)
class R3P2_1 extends R3P2_0 {
    protected real scalar m()
}
real scalar R3P2_1::m() return(20)
class R3P2_2 extends R3P2_1 {
    virtual real scalar m()
}
real scalar R3P2_2::m() return(30)
class R3P2_3 extends R3P2_2 {
    real scalar m()
}
real scalar R3P2_3::m() return(40)
class R3P2H {
    pointer(class R3P2_2 scalar) scalar p
    void set()
    real scalar arrow()
}
void R3P2H::set(pointer(class R3P2_2 scalar) scalar q) { p = q; }
real scalar R3P2H::arrow() return(p->m())
real scalar r3_p2_arrow() { class R3P2_3 scalar o; class R3P2H scalar h; h.set(&o); return(h.arrow()); }
real scalar r3_p2_out() { class R3P2_3 scalar o; pointer(class R3P2_2 scalar) scalar q; q = &o; return(q->m()); }
st_numscalar("r3_p2_arrow", r3_p2_arrow())
st_numscalar("r3_p2_out", r3_p2_out())
"#;
            vm.run(&mut host, r3_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} r3: {e:?}"));
            for (name, expected) in [
                ("r3_arrow", 30.0),
                ("r3_arg", 30.0),
                ("r3_deref", 10.0),
                ("r3_direct", 10.0),
                ("r3_inmid", 10.0),
                ("r3_inmid_addrof", 10.0),
                ("r3_inmid_asgn", 10.0),
                ("r3_inbase", 30.0),
                ("r3_inleaf", 30.0),
                ("r3_nested", 30.0),
                ("r3_idx", 30.0),
                ("r3_addrof_mid", 20.0),
                ("r3_tern", 30.0),
                ("r3_asgn", 30.0),
                ("r3_n7_arrow", 20.0),
                ("r3_n7_out", 10.0),
                ("r3_p2_arrow", 40.0),
                ("r3_p2_out", 40.0),
            ] {
                assert_eq!(scalar(&host, name), expected, "{engine:?} {name}");
            }

            // 5. M11 R4: unified StaticNominal (P1-1 slicing, P1-2 submatrix/struct/method/deref
            // receivers & bytecode parity, P2-1 lexical cross-.ado static type resolution).
            let r4_src = r#"
class R4NVB {
    real scalar m()
}
real scalar R4NVB::m() return(10)
class R4NVM extends R4NVB {
    real scalar m()
}
real scalar R4NVM::m() return(20)
class R4NVL extends R4NVM {
    real scalar m()
}
real scalar R4NVL::m() return(30)
struct R4NVW {
    pointer(class R4NVM scalar) scalar p
}
pointer(class R4NVM scalar) scalar r4_nv_free(pointer(class R4NVM scalar) scalar p) return(p)
class R4NVH {
    pointer(class R4NVM scalar) scalar p
    struct R4NVW scalar w
    pointer(class R4NVM scalar) scalar mget()
    class R4NVM scalar get_obj()
    void run_slices()
    real scalar nv_deref()
    real scalar nv_submat()
    real scalar nv_struct()
    real scalar nv_mget()
    real scalar nv_get_obj()
    real scalar nv_addr_deref()
    real scalar nv_pp_deref()
}
pointer(class R4NVM scalar) scalar R4NVH::mget() return(p)
class R4NVM scalar R4NVH::get_obj() { class R4NVL scalar o; return(o); }
void R4NVH::run_slices() {
    class R4NVL scalar o
    class R4NVL rowvector ov
    pointer scalar u
    pointer(class R4NVM scalar) scalar pm
    pointer(class R4NVM scalar) rowvector pv
    pointer(class R4NVL scalar) scalar pl
    pointer(pointer(class R4NVM scalar) scalar) scalar pp
    struct R4NVW scalar sw
    class R4NVB scalar b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16
    pm = &o; pl = &o; u = &o; p = &o; pp = &pm; sw.p = &o
    ov = (o, o); pv = (&o, &o)
    b1 = *(u = pm)
    b2 = *(u = &o)
    b3 = *(1 ? pm : u)
    b4 = *(1 ? u : pm)
    b5 = *(1 ? pm : NULL)
    b6 = *(pm = &o)
    b7 = *(1 ? pm : pm)
    b8 = *(1 ? pm : pl)
    b9 = *(0 ? pm : pl)
    b10 = *(&o)
    b11 = *(sw.p)
    b12 = *(*pp)
    b13 = *(this.mget())
    b14 = ov[|1 \ 1|]
    b15 = *(pv[|1 \ 1|])
    b16 = *(r4_nv_free(pm))
    st_numscalar("r4_s_untyped_ok",
        (classname(b1)=="R4NVL") + (classname(b2)=="R4NVL") + (classname(b3)=="R4NVL") +
        (classname(b4)=="R4NVL") + (classname(b5)=="R4NVL") + (classname(b16)=="R4NVL"))
    st_numscalar("r4_s_typed_ok",
        (classname(b6)=="R4NVB") + (classname(b7)=="R4NVB") + (classname(b8)=="R4NVB") +
        (classname(b9)=="R4NVB") + (classname(b10)=="R4NVB") + (classname(b11)=="R4NVB") +
        (classname(b12)=="R4NVB") + (classname(b13)=="R4NVB") + (classname(b14)=="R4NVB") +
        (classname(b15)=="R4NVB"))
}
real scalar R4NVH::nv_deref() return((*p).m())
real scalar R4NVH::nv_submat() { pointer(class R4NVM scalar) rowvector pv; pv = (p, p); return(pv[|1 \ 1|]->m()); }
real scalar R4NVH::nv_struct() return(w.p->m())
real scalar R4NVH::nv_mget() return(this.mget()->m())
real scalar R4NVH::nv_get_obj() return(this.get_obj().m())
real scalar R4NVH::nv_addr_deref() return((&(*p))->m())
real scalar R4NVH::nv_pp_deref() { pointer(pointer(class R4NVM scalar) scalar) scalar pp; pp = &p; return((*pp)->m()); }

class R4PVB {
    protected real scalar m()
}
real scalar R4PVB::m() return(10)
class R4PVM extends R4PVB {
    virtual real scalar m()
    real scalar inmid_submat_asgn()
}
real scalar R4PVM::m() return(20)
class R4PVL extends R4PVM {
    real scalar m()
    pointer(class R4PVM scalar) scalar self_as_m()
    real scalar self_as_m_call()
}
real scalar R4PVL::m() return(30)
pointer(class R4PVM scalar) scalar R4PVL::self_as_m() return(&this)
real scalar R4PVL::self_as_m_call() return(this.self_as_m()->m())
real scalar R4PVM::inmid_submat_asgn() {
    class R4PVL scalar leaf
    pointer(class R4PVM scalar) rowvector pv
    pv = (&leaf, &leaf)
    return((pv[|2 \ 2|] = &leaf)->m())
}
struct R4PVW {
    pointer(class R4PVM scalar) scalar p
}
class R4PVHBase {
    pointer(class R4PVM scalar) scalar p
    struct R4PVW scalar w
    pointer(class R4PVM scalar) scalar mget()
}
pointer(class R4PVM scalar) scalar R4PVHBase::mget() return(p)
class R4PVH extends R4PVHBase {
    real scalar c_submat()
    real scalar c_struct()
    real scalar c_ptr_struct()
    real scalar c_mget()
    real scalar c_super_mget()
    real scalar c_paren_mget()
    real scalar c_addr_deref()
    real scalar c_pp_deref()
}
real scalar R4PVH::c_submat() { pointer(class R4PVM scalar) rowvector pv; pv = (p, p); return(pv[|1 \ 1|]->m()); }
real scalar R4PVH::c_struct() return(w.p->m())
real scalar R4PVH::c_ptr_struct() { pointer(struct R4PVW scalar) scalar pw; pw = &w; return(pw->p->m()); }
real scalar R4PVH::c_mget() return(this.mget()->m())
real scalar R4PVH::c_super_mget() return(super.mget()->m())
real scalar R4PVH::c_paren_mget() return((mget())->m())
real scalar R4PVH::c_addr_deref() return((&(*p))->m())
real scalar R4PVH::c_pp_deref() { pointer(pointer(class R4PVM scalar) scalar) scalar pp; pp = &p; return((*pp)->m()); }
real scalar r4_free_str_nv(struct R4NVW scalar w) return(w.p->m())
real scalar r4_free_str_pv(struct R4PVW scalar w) return(w.p->m())
real scalar r4_free_pp_nv(pointer(pointer(class R4NVM scalar) scalar) scalar pp) return((*pp)->m())

void r4_run() {
    class R4PVL scalar pl; class R4PVM scalar pm; class R4PVH scalar h
    class R4NVL scalar nl; class R4NVH scalar nh
    struct R4NVW scalar nw; struct R4PVW scalar pw
    pointer(class R4NVM scalar) scalar pnm
    h.p = &pl; h.w.p = &pl; nh.p = &nl; nh.w.p = &nl
    nw.p = &nl; pw.p = &pl; pnm = &nl
    nh.run_slices()
    st_numscalar("r4_p_submat", h.c_submat())
    st_numscalar("r4_p_struct", h.c_struct())
    st_numscalar("r4_p_ptr_struct", h.c_ptr_struct())
    st_numscalar("r4_p_mget", h.c_mget())
    st_numscalar("r4_p_super_mget", h.c_super_mget())
    st_numscalar("r4_p_paren_mget", h.c_paren_mget())
    st_numscalar("r4_p_addr_deref", h.c_addr_deref())
    st_numscalar("r4_p_pp_deref", h.c_pp_deref())
    st_numscalar("r4_p_self_as_m", pl.self_as_m_call())
    st_numscalar("r4_p_mid_subasgn", pm.inmid_submat_asgn())
    st_numscalar("r4_nv_deref", nh.nv_deref())
    st_numscalar("r4_nv_submat", nh.nv_submat())
    st_numscalar("r4_nv_struct", nh.nv_struct())
    st_numscalar("r4_nv_mget", nh.nv_mget())
    st_numscalar("r4_nv_get_obj", nh.nv_get_obj())
    st_numscalar("r4_nv_addr_deref", nh.nv_addr_deref())
    st_numscalar("r4_nv_pp_deref", nh.nv_pp_deref())
    st_numscalar("r4_free_str_nv", r4_free_str_nv(nw))
    st_numscalar("r4_free_str_pv", r4_free_str_pv(pw))
    st_numscalar("r4_free_pp_nv", r4_free_pp_nv(&pnm))
}
r4_run()
"#;
            vm.run(&mut host, r4_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} r4: {e:?}"));
            for (name, expected) in [
                ("r4_s_untyped_ok", 6.0),
                ("r4_s_typed_ok", 10.0),
                ("r4_p_submat", 30.0),
                ("r4_p_struct", 30.0),
                ("r4_p_ptr_struct", 30.0),
                ("r4_p_mget", 30.0),
                ("r4_p_super_mget", 30.0),
                ("r4_p_paren_mget", 30.0),
                ("r4_p_addr_deref", 30.0),
                ("r4_p_pp_deref", 30.0),
                ("r4_p_self_as_m", 30.0),
                ("r4_p_mid_subasgn", 10.0),
                ("r4_nv_deref", 20.0),
                ("r4_nv_submat", 20.0),
                ("r4_nv_struct", 20.0),
                ("r4_nv_mget", 20.0),
                ("r4_nv_get_obj", 20.0),
                ("r4_nv_addr_deref", 20.0),
                ("r4_nv_pp_deref", 20.0),
                ("r4_free_str_nv", 20.0),
                ("r4_free_str_pv", 30.0),
                ("r4_free_pp_nv", 20.0),
            ] {
                assert_eq!(scalar(&host, name), expected, "{engine:?} {name}");
            }

            // Cross-.ado lexical static type resolution when caller .ado shadows global class
            vm.run(
                &mut host,
                br#"
class R4GB {
    protected real scalar m()
}
real scalar R4GB::m() return(10)
class R4GM extends R4GB {
    virtual real scalar m()
    real scalar helper()
}
real scalar R4GM::helper() return(5)
real scalar R4GM::m() return(15 + helper())
class R4GH {
    pointer(class R4GM scalar) scalar p
    real scalar go()
}
real scalar R4GH::go() return(p->m())
R4_GI = R4GM()
R4_GH = R4GH()
R4_GH.p = &R4_GI
real scalar r4_global_run() {
    external class R4GH scalar R4_GH
    return(R4_GH.go())
}
void r4_global_set(class R4GH scalar h) {
    external class R4GM scalar R4_GI
    h.p = &R4_GI
}
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            // Caller .ado shadows R4GM with unrelated class, calls global_run -> 20
            vm.run(
                &mut host,
                br#"
class R4GM {
    real scalar unrelated()
}
real scalar R4GM::unrelated() return(999)
st_numscalar("r4_ado_glob", r4_global_run())
class R4AdoSub extends R4GH {
    real scalar dummy()
}
real scalar R4AdoSub::dummy() return(1)
real scalar r4_ado_base_go() {
    class R4AdoSub scalar s
    r4_global_set(s)
    return(s.go())
}
st_numscalar("r4_ado_base_go", r4_ado_base_go())
"#,
                &mk_scope("r4_c_shadow_mid.ado"),
            )
            .unwrap();
            assert_eq!(scalar(&host, "r4_ado_glob"), 20.0, "{engine:?}");
            assert_eq!(scalar(&host, "r4_ado_base_go"), 20.0, "{engine:?}");
            // Caller .ado shadows R4GH itself, calls global_run -> 20
            vm.run(
                &mut host,
                br#"
class R4GH {
    real scalar unrelated()
}
real scalar R4GH::unrelated() return(999)
st_numscalar("r4_ado_shadow_h", r4_global_run())
"#,
                &mk_scope("r4_c_shadow_holder.ado"),
            )
            .unwrap();
            assert_eq!(scalar(&host, "r4_ado_shadow_h"), 20.0, "{engine:?}");
            // Caller .ado shadows R4GM and writes its own method/function using p->m() -> r(3000)
            let err_sub = vm
                .run(
                    &mut host,
                    br#"
class R4GM {
    real scalar unrelated()
}
real scalar R4GM::unrelated() return(999)
class R4AdoSub2 extends R4GH {
    real scalar sub_go()
}
real scalar R4AdoSub2::sub_go() return(p->m())
real scalar r4_ado_sub_go() {
    class R4AdoSub2 scalar s
    r4_global_set(s)
    return(s.sub_go())
}
_ = r4_ado_sub_go()
"#,
                    &mk_scope("r4_c_sub_go.ado"),
                )
                .expect_err("ado-defined method must resolve R4GM in ado scope -> r(3000)");
            assert_eq!(err_sub.stata_rc(), 3000, "{engine:?}");
            // Caller .ado attaches private body R4GM::m() -> 777
            vm.run(
                &mut host,
                br#"
real scalar R4GM::m() return(777)
st_numscalar("r4_ado_attach", r4_global_run())
"#,
                &mk_scope("r4_c_attach.ado"),
            )
            .unwrap();
            assert_eq!(scalar(&host, "r4_ado_attach"), 777.0, "{engine:?}");

            // 6. M11 R5: deref-rooted assigns, value-level Class slicing,
            // lexical member_lookup_scope, and effective parent-chain descriptor.
            let r5_src = r#"
class R5PVM extends R4PVB {
    virtual real scalar m()
    real scalar inmid_deref_asgn()
}
real scalar R5PVM::m() return(20)
class R5PVL extends R5PVM {
    real scalar m()
}
real scalar R5PVL::m() return(30)
real scalar R5PVM::inmid_deref_asgn() {
    class R5PVL scalar pl
    pointer(class R5PVM scalar) scalar pm
    pointer(pointer(class R5PVM scalar) scalar) scalar pp
    pm = &pl; pp = &pm
    return((*pp = &pl)->m())
}
class R4NVM scalar r5_free_nvm() { class R4NVL scalar o; return(o); }
void r5_run() {
    class R4NVL scalar nl, nl2
    class R4NVM scalar nm
    class R4NVH scalar nh
    class R5PVM scalar pvm
    struct R4NVW scalar w
    pointer(struct R4NVW scalar) scalar pw
    pointer(class R4NVM scalar) scalar pm, pm2
    pointer(pointer(class R4NVM scalar) scalar) scalar pp
    pointer(pointer(pointer(class R4NVM scalar) scalar) scalar) scalar ppp
    pointer(class R4NVM scalar) rowvector pv
    pointer(pointer(class R4NVM scalar) rowvector) scalar ppv
    pointer scalar u
    pointer(pointer scalar) scalar ppu
    class R4NVB scalar b_pp_u, b_ppu_nl, b_getobj, b_tern, b_nmasgn, b_drefasgn, b_free, b_ctor
    pm = &nm; pm2 = &nl; pp = &pm; ppp = &pp
    w.p = &nm; pw = &w; pv = (&nm, &nm); ppv = &pv; u = &nl; ppu = &u
    st_numscalar("r5_d_pp_nl", (*pp = &nl)->m())
    st_numscalar("r5_d_pp_pm2", (*pp = pm2)->m())
    st_numscalar("r5_d_mid_pp", pvm.inmid_deref_asgn())
    st_numscalar("r5_d_pwp_nl", ((*pw).p = &nl)->m())
    st_numscalar("r5_d_ppvi_nl", ((*ppv)[2] = &nl)->m())
    st_numscalar("r5_d_ppvs_nl", ((*ppv)[|2 \ 2|] = &nl)->m())
    st_numscalar("r5_d_ppp_nl", (**ppp = &nl)->m())
    st_numscalar("r5_d_pm_nl", (*pm = nl).m())
    st_numscalar("r5_nd_pm_nl", (pm = &nl)->m())
    st_numscalar("r5_nd_wp_nl", (w.p = &nl)->m())
    st_numscalar("r5_nd_pwp_nl", (pw->p = &nl)->m())
    st_numscalar("r5_nd_pvi_nl", (pv[2] = &nl)->m())
    st_numscalar("r5_nd_pvs_nl", (pv[|2 \ 2|] = &nl)->m())
    b_pp_u = *(*pp = u)
    b_ppu_nl = *(*ppu = &nl)
    b_getobj = nh.get_obj()
    b_tern = (1 ? nl : nl2)
    b_nmasgn = (nm = nl)
    pm = &nm
    b_drefasgn = (*pm = nl)
    b_free = r5_free_nvm()
    b_ctor = R4NVL()
    st_numscalar("r5_slice_nvl",
        (classname(b_pp_u)=="R4NVL") + (classname(b_free)=="R4NVL") + (classname(b_ctor)=="R4NVL"))
    st_numscalar("r5_slice_nvb",
        (classname(b_ppu_nl)=="R4NVB") + (classname(b_getobj)=="R4NVB") +
        (classname(b_tern)=="R4NVB") + (classname(b_nmasgn)=="R4NVB") +
        (classname(b_drefasgn)=="R4NVB"))
}
r5_run()
"#;
            vm.run(&mut host, r5_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} r5: {e:?}"));
            for (name, expected) in [
                ("r5_d_pp_nl", 30.0),
                ("r5_d_pp_pm2", 20.0),
                ("r5_d_mid_pp", 30.0),
                ("r5_d_pwp_nl", 30.0),
                ("r5_d_ppvi_nl", 30.0),
                ("r5_d_ppvs_nl", 30.0),
                ("r5_d_ppp_nl", 30.0),
                ("r5_d_pm_nl", 30.0),
                ("r5_nd_pm_nl", 20.0),
                ("r5_nd_wp_nl", 20.0),
                ("r5_nd_pwp_nl", 20.0),
                ("r5_nd_pvi_nl", 20.0),
                ("r5_nd_pvs_nl", 20.0),
                ("r5_slice_nvl", 3.0),
                ("r5_slice_nvb", 5.0),
            ] {
                assert_eq!(scalar(&host, name), expected, "{engine:?} {name}");
            }

            // lexical member_lookup_scope + effective parent-chain descriptor
            vm.run(
                &mut host,
                br#"
class R4GPVL extends R4GM {
    real scalar m()
}
real scalar R4GPVL::m() return(30)
R5_LEAF = R4GPVL()
R5_HL = R4GH()
R5_HL.p = &R5_LEAF
real scalar r5_direct_mid() {
    external class R4GH scalar R4_GH
    return(R4_GH.p->m())
}
real scalar r5_leaf_go() {
    external class R4GH scalar R5_HL
    return(R5_HL.go())
}
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            // Caller .ado shadows R4GH with private p -> global r5_direct_mid still returns 20
            vm.run(
                &mut host,
                br#"
class R4GH {
    private real scalar p
}
st_numscalar("r5_p22_priv", r5_direct_mid())
"#,
                &mk_scope("r5_p22_priv.ado"),
            )
            .unwrap();
            assert_eq!(scalar(&host, "r5_p22_priv"), 20.0, "{engine:?}");
            // Caller .ado shadows R4GM -> R5_LEAF (whose parent is R4GM) fails r(3499)
            let err_mid = vm
                .run(
                    &mut host,
                    br#"
class R4GM {
    real scalar unrelated()
}
_ = r5_leaf_go()
"#,
                    &mk_scope("r5_p23_shad_mid.ado"),
                )
                .expect_err("shadowing parent R4GM must reject R5_LEAF virtual dispatch");
            assert_eq!(err_mid.stata_rc(), 3499, "{engine:?}");
            // Caller .ado shadows R4GB only -> both R4_GI (Mid) and R5_LEAF (Leaf) fail r(3499)
            let err_base_mid = vm
                .run(
                    &mut host,
                    br#"
class R4GB {
    real scalar unrelated()
}
_ = r4_global_run()
"#,
                    &mk_scope("r5_p23_shad_base1.ado"),
                )
                .expect_err("shadowing parent R4GB must reject R4_GI virtual dispatch");
            assert_eq!(err_base_mid.stata_rc(), 3499, "{engine:?}");
            let err_base_leaf = vm
                .run(
                    &mut host,
                    br#"
class R4GB {
    real scalar unrelated()
}
_ = r5_leaf_go()
"#,
                    &mk_scope("r5_p23_shad_base2.ado"),
                )
                .expect_err("shadowing ancestor R4GB without redeclaring R4GM must reject R5_LEAF");
            assert_eq!(err_base_leaf.stata_rc(), 3499, "{engine:?}");
            // Caller .ado shadows R4GB AND redeclares compatible R4GM -> R5_LEAF succeeds (30)
            vm.run(
                &mut host,
                br#"
class R4GB {
    real scalar unrelated()
}
class R4GM extends R4GB {
    virtual real scalar m()
    real scalar helper()
}
st_numscalar("r5_p23_bm_redecl", r5_leaf_go())
"#,
                &mk_scope("r5_p23_bm_redecl.ado"),
            )
            .unwrap();
            assert_eq!(scalar(&host, "r5_p23_bm_redecl"), 30.0, "{engine:?}");

            // 7. M11 R6: deref-rooted arrow & parenthesized/this lvalue assigns,
            // non-scalar class vector/matrix & join/transpose slicing, and normalized
            // TypeSpec + vtable return type + inst-var owner in class_chains_compatible.
            let r6_src = r#"
class R6B {
    real scalar xb
    real scalar m()
}
real scalar R6B::m() return(10)
class R6M extends R6B {
    real scalar xm
    real scalar m()
}
real scalar R6M::m() return(20)
class R6L extends R6M {
    real scalar xl
    real scalar m()
    string scalar slice_this()
}
real scalar R6L::m() return(30)
string scalar R6L::slice_this() {
    class R6B scalar b
    b = this
    return(classname(b))
}
struct R6Wrap {
    pointer(class R6M scalar) scalar p
    pointer(class R6M scalar) rowvector pv
}
struct R6Outer {
    struct R6Wrap scalar w
    pointer(struct R6Wrap scalar) scalar q
}
class R6PtrHolder {
    pointer(class R6M scalar) scalar mp
    pointer(class R6M scalar) rowvector mpv
    real scalar c_this()
    real scalar c_this_p()
    real scalar c_this_op()
    real scalar c_this_i()
    real scalar c_this_ip()
}
real scalar R6PtrHolder::c_this() { class R6M scalar nm; class R6L scalar nl; mp = &nm; return((this.mp = &nl)->m()); }
real scalar R6PtrHolder::c_this_p() { class R6M scalar nm; class R6L scalar nl; mp = &nm; return(((this).mp = &nl)->m()); }
real scalar R6PtrHolder::c_this_op() { class R6M scalar nm; class R6L scalar nl; mp = &nm; return(((this.mp) = &nl)->m()); }
real scalar R6PtrHolder::c_this_i() { class R6M scalar nm; class R6L scalar nl; mpv = (&nm, &nm); return((this.mpv[2] = &nl)->m()); }
real scalar R6PtrHolder::c_this_ip() { class R6M scalar nm; class R6L scalar nl; mpv = (&nm, &nm); return(((this.mpv)[2] = &nl)->m()); }

class R6VecHolder {
    class R6M rowvector get_vec()
    class R6M matrix get_mat()
}
class R6M rowvector R6VecHolder::get_vec() {
    class R6L rowvector v
    v = R6L(2); v[1].xb = 71; v[2].xb = 72
    return(v)
}
class R6M matrix R6VecHolder::get_mat() {
    class R6L matrix m
    m = R6L(2, 2); m[1,1].xb = 11; m[2,2].xb = 22
    return(m)
}
class R6M rowvector r6_free_gv() { return(R6L(2)); }

void r6_run() {
    class R6M scalar nm
    class R6L scalar nl
    pointer(class R6M scalar) scalar pm
    struct R6Wrap scalar w, w2
    pointer(struct R6Wrap scalar) scalar pw, pw2
    pointer(struct R6Wrap scalar) rowvector pw_vec
    pointer(pointer(struct R6Wrap scalar) scalar) scalar ppw
    pointer(pointer(struct R6Wrap scalar) rowvector) scalar ppw_vec
    struct R6Outer scalar out
    pointer(struct R6Outer scalar) scalar pout
    pointer(pointer(struct R6Outer scalar) scalar) scalar ppout
    class R6PtrHolder scalar ph
    class R6VecHolder scalar vh
    class R6L rowvector lv
    class R6L colvector lcv
    class R6L matrix lm
    class R6M rowvector mv
    pointer(class R6M rowvector) scalar pmv
    pointer scalar uv
    class R6B rowvector bv_id, bv_call, bv_tern, bv_ass, bv_dass, bv_deref, bv_idx, bv_sub, bv_rjoin, bv_empty
    class R6B rowvector bv_free, bv_ctor, bv_uderef, bv_jctor
    class R6B colvector bcv_id, bcv_cjoin, bcv_tr, bcv_tctor
    class R6B matrix bm_id, bm_call
    class R6B scalar b_ifree, b_ictor, b_uvar

    pm = &nm; w.p = &nm; w.pv = (&nm, &nm); w2 = w; pw = &w; pw2 = &w2
    pw_vec = (&w, &w2); ppw = &pw; ppw_vec = &pw_vec
    out.w = w; out.q = &w; pout = &out; ppout = &pout

    st_numscalar("r6_ppwp", ((*ppw)->p = &nl)->m())
    st_numscalar("r6_ppoutqp", ((*ppout)->q->p = &nl)->m())
    st_numscalar("r6_ppwpv2p", (((*ppw)->pv)[2] = &nl)->m())
    st_numscalar("r6_ppwvec2p", ((*ppw_vec)[2]->p = &nl)->m())
    st_numscalar("r6_w_ass_p", ((w = w2).p = &nl)->m())
    st_numscalar("r6_pw_ass_p", ((*pw = w2).p = &nl)->m())
    st_numscalar("r6_pwpw_ass_p", ((pw = pw2)->p = &nl)->m())
    st_numscalar("r6_tern_p", ((1 ? pw : pw2)->p = &nl)->m())
    st_numscalar("r6_wpv2", (w.pv[2] = &nl)->m())
    st_numscalar("r6_wpv2_p", ((w.pv)[2] = &nl)->m())
    st_numscalar("r6_wp_op", ((w.p) = &nl)->m())
    st_numscalar("r6_wp_bp", ((w).p = &nl)->m())
    st_numscalar("r6_pwp_op", ((pw->p) = &nl)->m())
    st_numscalar("r6_pwp_bp", ((pw)->p = &nl)->m())
    st_numscalar("r6_outwp", (out.w.p = &nl)->m())
    st_numscalar("r6_outwp_bp", ((out.w).p = &nl)->m())
    st_numscalar("r6_poutqp", (pout->q->p = &nl)->m())
    st_numscalar("r6_poutqp_bp", ((pout->q)->p = &nl)->m())
    st_numscalar("r6_pm_op", (((pm)) = &nl)->m())
    st_numscalar("r6_this", ph.c_this())
    st_numscalar("r6_this_p", ph.c_this_p())
    st_numscalar("r6_this_op", ph.c_this_op())
    st_numscalar("r6_this_i", ph.c_this_i())
    st_numscalar("r6_this_ip", ph.c_this_ip())

    lv = R6L(2); lv[1].xb = 11; lv[2].xb = 12
    lcv = R6L(2, 1); lcv[1].xb = 21; lcv[2].xb = 22
    lm = R6L(2, 2); lm[1,1].xb = 31; lm[2,2].xb = 32
    mv = R6M(2); pmv = &mv; uv = &lv
    bv_id = lv; bv_call = vh.get_vec(); bv_tern = (1 ? lv : mv)
    bv_ass = (mv = lv); bv_dass = (*pmv = lv); bv_deref = *pmv
    bv_idx = lv[(1, 2)]; bv_sub = lv[|1 \ 2|]; bv_rjoin = (lv[1], lv[2])
    bv_empty = R6L(1, 0)
    bcv_id = lcv; bcv_cjoin = (lv[1] \ lv[2]); bcv_tr = lv'
    bm_id = lm; bm_call = vh.get_mat()
    bv_free = r6_free_gv(); bv_ctor = R6L(2); bv_uderef = *uv
    bv_jctor = (R6L(), R6L()); bcv_tctor = R6L(2)'
    b_ifree = r6_free_gv()[1]; b_ictor = R6L(2)[1]
    u = R6L(); b_uvar = u

    st_numscalar("r6_vslice_ok",
        (classname(bv_id[1])=="R6B") + (classname(bv_id[2])=="R6B") + (bv_id[2].xb==12) +
        (classname(bv_call[1])=="R6B") + (classname(bv_call[2])=="R6B") + (bv_call[2].xb==72) +
        (classname(bv_tern[1])=="R6B") + (classname(bv_ass[1])=="R6B") +
        (classname(bv_dass[1])=="R6B") + (classname(bv_deref[1])=="R6B") +
        (classname(bv_idx[1])=="R6B") + (classname(bv_sub[1])=="R6B") +
        (classname(bv_rjoin[1])=="R6B") + (classname(bv_rjoin[2])=="R6B") +
        (rows(bv_empty)==1) + (cols(bv_empty)==0) +
        (classname(bcv_id[2])=="R6B") + (bcv_id[2].xb==22) +
        (classname(bcv_cjoin[2])=="R6B") + (classname(bcv_tr[2])=="R6B") +
        (classname(bm_id[2,2])=="R6B") + (bm_id[2,2].xb==32) +
        (classname(bm_call[2,2])=="R6B") + (bm_call[2,2].xb==22) +
        (nl.slice_this()=="R6B"))
    st_numscalar("r6_vslice_keep",
        (classname(bv_free[1])=="R6L") + (classname(bv_ctor[1])=="R6L") +
        (classname(bv_uderef[1])=="R6L") + (classname(bv_jctor[1])=="R6L") +
        (classname(bcv_tctor[1])=="R6L") + (classname(b_ifree)=="R6L") +
        (classname(b_ictor)=="R6L") + (classname(b_uvar)=="R6L"))
}
r6_run()
"#;
            vm.run(&mut host, r6_src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} r6: {e:?}"));
            for (name, expected) in [
                ("r6_ppwp", 30.0),
                ("r6_ppoutqp", 30.0),
                ("r6_ppwpv2p", 30.0),
                ("r6_ppwvec2p", 30.0),
                ("r6_w_ass_p", 30.0),
                ("r6_pw_ass_p", 30.0),
                ("r6_pwpw_ass_p", 30.0),
                ("r6_tern_p", 30.0),
                ("r6_wpv2", 20.0),
                ("r6_wpv2_p", 30.0),
                ("r6_wp_op", 20.0),
                ("r6_wp_bp", 30.0),
                ("r6_pwp_op", 20.0),
                ("r6_pwp_bp", 30.0),
                ("r6_outwp", 20.0),
                ("r6_outwp_bp", 30.0),
                ("r6_poutqp", 20.0),
                ("r6_poutqp_bp", 30.0),
                ("r6_pm_op", 20.0),
                ("r6_this", 20.0),
                ("r6_this_p", 30.0),
                ("r6_this_op", 20.0),
                ("r6_this_i", 20.0),
                ("r6_this_ip", 30.0),
                ("r6_vslice_ok", 25.0),
                ("r6_vslice_keep", 8.0),
            ] {
                assert_eq!(scalar(&host, name), expected, "{engine:?} {name}");
            }

            // TypeSpec normalization, virtual return type, and instance-variable owning class
            vm.run(
                &mut host,
                br#"
class R6TB {
    real scalar x
    virtual real m()
}
real R6TB::m() return(10)
class R6TM extends R6TB {
    real v
    scalar s
    pointer p
    pointer(function) scalar fp
    real h()
    real m()
}
real R6TM::h() return(1)
real R6TM::m() return(20)
class R6TL extends R6TM {
    real m()
}
real R6TL::m() return(30)
R6_TINST = R6TL()
R6_TPTR = &R6_TINST
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            // Equivalent implicit defaults in .ado -> succeeds (30)
            vm.run(
                &mut host,
                br#"
class R6TB {
    real scalar x
    virtual real matrix m()
}
real matrix R6TB::m() return(100)
class R6TM extends R6TB {
    real matrix v
    transmorphic scalar s
    pointer(transmorphic matrix) matrix p
    pointer(transmorphic matrix function) scalar fp
    real matrix h()
    real matrix m()
}
real matrix R6TM::h() return(1)
real matrix R6TM::m() return(200)
void r6_ado_norm() {
    external pointer(class R6TB scalar) scalar R6_TPTR
    st_numscalar("r6_p23_norm", R6_TPTR->m())
}
r6_ado_norm()
"#,
                &mk_scope("r6_p23_norm.ado"),
            )
            .unwrap();
            assert_eq!(scalar(&host, "r6_p23_norm"), 30.0, "{engine:?}");
            // pointer(function) vs pointer(void function) -> r(3499)
            let err_pfn = vm
                .run(
                    &mut host,
                    br#"
class R6TM extends R6TB {
    real matrix v
    transmorphic scalar s
    pointer(transmorphic matrix) matrix p
    pointer(void function) scalar fp
    real matrix h()
    real matrix m()
}
void r6_ado_pfn() {
    external pointer(class R6TB scalar) scalar R6_TPTR
    _ = R6_TPTR->m()
}
r6_ado_pfn()
"#,
                    &mk_scope("r6_p23_pfn.ado"),
                )
                .expect_err("pointer(function) vs pointer(void function) must fail r(3499)");
            assert_eq!(err_pfn.stata_rc(), 3499, "{engine:?}");
            // Incompatible virtual method return type -> r(3499)
            let err_vret = vm
                .run(
                    &mut host,
                    br#"
class R6TB {
    real scalar x
    virtual string scalar m()
}
class R6TM extends R6TB {
    real v
    scalar s
    pointer p
    pointer(function) scalar fp
    real h()
    string scalar m()
}
void r6_ado_vret() {
    external pointer(class R6TB scalar) scalar R6_TPTR
    _ = R6_TPTR->m()
}
r6_ado_vret()
"#,
                    &mk_scope("r6_p23_vret.ado"),
                )
                .expect_err("virtual method return type mismatch must fail r(3499)");
            assert_eq!(err_vret.stata_rc(), 3499, "{engine:?}");
            // Instance variable moved from R6TB to R6TM -> r(3499)
            let err_mv = vm
                .run(
                    &mut host,
                    br#"
class R6TB {
    virtual real m()
}
class R6TM extends R6TB {
    real scalar x
    real v
    scalar s
    pointer p
    pointer(function) scalar fp
    real h()
    real m()
}
void r6_ado_mv() {
    external pointer(class R6TB scalar) scalar R6_TPTR
    _ = R6_TPTR->m()
}
r6_ado_mv()
"#,
                    &mk_scope("r6_p23_mv.ado"),
                )
                .expect_err("moved instance var from base to mid must fail r(3499)");
            assert_eq!(err_mv.stata_rc(), 3499, "{engine:?}");
        }
    }

    #[test]
    fn wave2e_m12_base_tokens_atan2_and_bare_method_shadowing() {
        for engine in [MataEngineMode::Bytecode, MataEngineMode::Ast] {
            let mut host = TestHost::default();
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let opts = RunOptions::abort();

            vm.run(
                &mut host,
                br#"
// 1. frombase / inbase round-trips, case sensitivity, error arg, edge cases
st_numscalar("fb_hex", frombase(16, "  ff.8  "))
st_numscalar("fb_b36", frombase(36, "Z"))
st_numscalar("fb_b37_a", frombase(37, "a"))
st_numscalar("fb_b37_A", frombase(37, "A"))
st_numscalar("fb_b37_B", missing(frombase(37, "B")))
st_numscalar("fb_b62_Z", frombase(62, "Z"))
st_numscalar("fb_neg", frombase(10, "-.5"))
st_numscalar("fb_bad_dot", missing(frombase(10, "+.")))
st_numscalar("fb_bad_base", missing(frombase(1, "10")))
st_numscalar("fb_empty_r", rows(frombase(1, J(0, 2, ""))))
st_numscalar("fb_empty_c", cols(frombase(1, J(0, 2, ""))))

err = 99
s1 = inbase(16, 1/3, 8, err)
st_numscalar("ib_s1_ok", s1 == "0.55555555")
st_numscalar("ib_err1", err)
s2 = inbase(16, (10, . \ -1e-20, 255.5), ., err)
st_numscalar("ib_mat_ok", s2[1,1] == "a" & s2[1,2] == "." & s2[2,1] == "-0" & s2[2,2] == "ff.8")
st_numscalar("ib_err_miss_zero", err[1,2] == 0 & err[2,1] > 0 & err[2,2] == 0)
s_bad_fd = inbase(16, 0.5, 1001, err)
st_numscalar("ib_bad_fd", s_bad_fd == "." & missing(err))
// Non-lvalue 4th arg is accepted silently.
st_numscalar("ib_nonlv", inbase(16, 1.5, 4, 0) == "1.8")

// 2. tokens(s [, parsechars]): space only splits when in parsechars; byte-oriented & NUL-terminated
t_comma = tokens("  228 26 28 ,  55 126 184  ", ",")
st_numscalar("tok_comma_c", cols(t_comma))
st_numscalar("tok_comma_ok", t_comma[1] == "228 26 28 " & t_comma[2] == "," & t_comma[3] == "55 126 184  ")
t_empty_p = tokens("  a  b  ", "")
st_numscalar("tok_ep_ok", cols(t_empty_p) == 1 & t_empty_p[1] == "a  b  ")
t_nul = tokens("a" + char(0) + "b c", " ")
st_numscalar("tok_nul_ok", cols(t_nul) == 1 & t_nul[1] == "a")
t_raw = tokens("a" + char(200) + "b", char(200))
st_numscalar("tok_raw_ok", cols(t_raw) == 3 & ascii(t_raw[2]) == 200)

// 3. atan2(x, y): Stata/Mata argument order (x, y) = atan(y / x)
st_numscalar("a2_12", atan2(1, 2))
st_numscalar("a2_m12", atan2(-1, 2))
st_numscalar("a2_1m2", atan2(1, -2))
st_numscalar("a2_m1m2", atan2(-1, -2))

// 4. Bare class method calls inside class methods with same-named local/param/member/funcptr
real scalar m12_g() return(777)
real scalar m12_priv() return(888)
class M12Sub {
    real scalar tag()
}
real scalar M12Sub::tag() return(42)
class M12SubDer extends M12Sub {
    real scalar tag()
}
real scalar M12SubDer::tag() return(999)
class M12Base {
    private real scalar m12_priv()
    protected real scalar inh()
}
real scalar M12Base::m12_priv() return(111)
real scalar M12Base::inh() return(222)
class M12Cls extends M12Base {
    real scalar mem
    class M12SubDer scalar sub_der
    real scalar mem()
    real scalar fp()
    real scalar m12_g()
    pointer(class M12Sub scalar) scalar mksub()
    real scalar run()
}
real scalar M12Cls::mem() return(333)
real scalar M12Cls::fp() return(555)
real scalar M12Cls::m12_g() return(444)
pointer(class M12Sub scalar) scalar M12Cls::mksub() {
    return(&sub_der)
}
real scalar M12Cls::run(string scalar m12_g, real scalar inh) {
    real scalar mksub, m12_priv
    pointer(function) scalar fp
    this.mem = 11
    mksub = 99
    m12_priv = 88
    fp = &m12_g()
    // Bare calls resolve to accessible methods despite local/param/member/funcptr of same name;
    // `(mksub())->tag()` preserves static nominal `M12Sub::tag()` (42, not 999);
    // inaccessible private ancestor falls through to global; `(::m12_g())` bypasses method.
    return(m12_g() + (::m12_g()) + inh() + mem + mem() + fp() + (*fp)() + m12_priv() + (mksub())->tag())
}
c = M12Cls()
st_numscalar("cls_sum", c.run("arg", 5))
"#,
                &opts,
            )
            .unwrap();

            assert_eq!(scalar(&host, "fb_hex"), 255.5, "{engine:?}");
            assert_eq!(scalar(&host, "fb_b36"), 35.0, "{engine:?}");
            assert_eq!(scalar(&host, "fb_b37_a"), 10.0, "{engine:?}");
            assert_eq!(scalar(&host, "fb_b37_A"), 36.0, "{engine:?}");
            assert_eq!(scalar(&host, "fb_b37_B"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "fb_b62_Z"), 61.0, "{engine:?}");
            assert_eq!(scalar(&host, "fb_neg"), -0.5, "{engine:?}");
            assert_eq!(scalar(&host, "fb_bad_dot"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "fb_bad_base"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "fb_empty_r"), 0.0, "{engine:?}");
            assert_eq!(scalar(&host, "fb_empty_c"), 2.0, "{engine:?}");
            assert_eq!(scalar(&host, "ib_s1_ok"), 1.0, "{engine:?}");
            assert!(
                (scalar(&host, "ib_err1") - 7.761_019_604_757_28e-11).abs() < 1e-22,
                "{engine:?}"
            );
            assert_eq!(scalar(&host, "ib_mat_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "ib_err_miss_zero"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "ib_bad_fd"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "ib_nonlv"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "tok_comma_c"), 3.0, "{engine:?}");
            assert_eq!(scalar(&host, "tok_comma_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "tok_ep_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "tok_nul_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "tok_raw_ok"), 1.0, "{engine:?}");
            assert!((scalar(&host, "a2_12") - 2.0_f64.atan2(1.0)).abs() < 1e-15);
            assert!((scalar(&host, "a2_m12") - 2.0_f64.atan2(-1.0)).abs() < 1e-15);
            assert!((scalar(&host, "a2_1m2") - (-2.0_f64).atan2(1.0)).abs() < 1e-15);
            assert!((scalar(&host, "a2_m1m2") - (-2.0_f64).atan2(-1.0)).abs() < 1e-15);
            // 444 + 777 + 222 + 11 + 333 + 555 + 777 + 888 + 42 = 4049
            assert_eq!(scalar(&host, "cls_sum"), 4049.0, "{engine:?}");
        }
    }

    #[test]
    fn wave2e_m13_frombase_inbase_p3_and_dir_both_engines() {
        for engine in [MataEngineMode::Bytecode, MataEngineMode::Ast] {
            let mut host = TestHost {
                column: vec![MataReal::new(16.0)],
                ..TestHost::default()
            };
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let opts = RunOptions::abort();
            vm.run(
                &mut host,
                br#"
// 1. Negative zero sign bit preservation in `frombase`
st_numscalar("neg0_a", atan2(frombase(10, "-0"), 0) > 3)
st_numscalar("neg0_b", atan2(frombase(10, "-0.0"), 0) > 3)
st_numscalar("pos0", atan2(frombase(10, "0"), 0) == 0)

// 2. `inbase` 4th-argument self-aliasing (X, b, fd, empty)
X = (10.3, 10.5)
sx = inbase(16, X, 1, X)
st_numscalar("alias_x_ok", sx == (".", ".") & X == (0, 0))
b = 16
sb = inbase(b, 10.3, 1, b)
st_numscalar("alias_b_ok", sb == "." & b == .)
fd = 1
sfd = inbase(16, 10.3, fd, fd)
ref_err = 99
sref = inbase(16, 10.3, ., ref_err)
st_numscalar("alias_fd_ok", sfd == sref & sfd == "a.4ccccccc" & fd == ref_err)
b2 = 16
se = inbase(b2, J(0, 2, .), 1, b2)
st_numscalar("alias_emp_ok", rows(se) == 0 & cols(se) == 2 & rows(b2) == 0 & cols(b2) == 2)

// 3. View error precedence: non-view argument type/shape errors beat arg-0 view r(3103)
vb = .
st_view(vb, 1, "x")
"#,
                &opts,
            )
            .unwrap();
            assert_eq!(scalar(&host, "neg0_a"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "neg0_b"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "pos0"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "alias_x_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "alias_b_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "alias_fd_ok"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "alias_emp_ok"), 1.0, "{engine:?}");

            for (code, expected_rc) in [
                ("frombase(vb, 123)", 3254),
                ("frombase(vb, \"a\")", 3103),
                ("inbase(vb, \"bad\")", 3253),
                ("inbase(vb, 10, (1, 2))", 3204),
                ("inbase(vb, 10)", 3103),
                ("b = 16; inbase(b, (1, 2), 1, b)", 3204),
                ("fd = 1; inbase(16, (1, 2), fd, fd)", 3204),
                ("dir()", 3000),
                ("dir(\".\", \"files\")", 3000),
                ("dir(\".\", \"files\", \"*\", 1, 2)", 3000),
                ("dir(1, \"files\", \"*\")", 3254),
                ("dir(\".\", 1, \"*\")", 3254),
                ("dir(\".\", \"files\", 1)", 3254),
                ("dir(\".\", \"files\", \"*\", \"a\")", 3253),
                ("dir((\".\", \".\"), \"files\", \"*\")", 3204),
                ("dir(vb, \"files\", \"*\")", 3103),
                ("dir(vb, 123, \"*\")", 3103),
                ("dir(vb, (\"files\", \"dirs\"), \"*\")", 3103),
                ("dir(\".\", vb, 123)", 3103),
                ("dir(\".\", \"files\", vb, \"bad\")", 3103),
                ("dir(123, vb, \"*\")", 3254),
                ("dir(\".\", \"files\", \"*\", vb)", 3103),
            ] {
                let err = vm
                    .run(&mut host, code.as_bytes(), &opts)
                    .expect_err(&format!("{engine:?}: {code}"));
                assert_eq!(err.stata_rc(), expected_rc, "{engine:?}: {code}");
            }
        }
    }

    #[test]
    fn aie279_m4_format_real_plain_matches_reference_exact() {
        let ref_fmt = |x: MataReal| -> String {
            match x.missing_tag() {
                Some(tag) => tag.as_str().to_string(),
                None => {
                    let v = x.to_stata_double();
                    if v == v.trunc() && v.abs() < 1e15 {
                        format!("{v:.0}")
                    } else {
                        let s = format!("{v}");
                        s.strip_prefix("0.").map_or_else(
                            || {
                                s.strip_prefix("-0.")
                                    .map_or(s.clone(), |r| format!("-.{r}"))
                            },
                            |r| format!(".{r}"),
                        )
                    }
                }
            }
        };
        let vals = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            9.0,
            -9.0,
            10.0,
            -10.0,
            99.0,
            100.0,
            -100.0,
            123_456_789.0,
            -987_654_321_012.0,
            999_999_999_999_999.0,
            -999_999_999_999_999.0,
            1e15,
            -1e15,
            1e18,
            -1e25,
            0.5,
            -0.5,
            0.000_000_125,
            -0.000_000_125,
            1e-50,
            -1e-50,
            1e50,
            -1e50,
            std::f64::consts::PI,
            -std::f64::consts::E,
            1_234.567_89,
        ];
        for v in vals {
            let x = MataReal::new(v);
            assert_eq!(format_real_plain(x), ref_fmt(x), "mismatch for {v:?}");
        }
        assert_eq!(format_real_plain(MataReal::MISSING), ".");
        assert_eq!(format_real_plain(MataReal::missing(MissingTag::A)), ".a");
        assert_eq!(format_real_plain(MataReal::missing(MissingTag::Z)), ".z");
    }

    #[test]
    fn aie279_m4_class_method_bytecode_matches_ast_across_all_oo_features() {
        let script = br#"
void mut_add(real matrix X, real scalar delta) {
    X[1, 1] = X[1, 1] + delta
}
real scalar free_tag() {
    return(700)
}
class Base {
    public:
        real scalar x, n
        real matrix M
        static real scalar s_cnt
        virtual real scalar tag()
        real scalar nonvirt()
        real scalar get_base_x()
        real scalar compute()
        real scalar call_tags()
        real scalar check_ext()
        void bump_static()
        void touch_via_ref()
    private:
        real scalar secret
        real scalar get_secret()
}
void Base::bump_static() {
    s_cnt = (missing(s_cnt) ? 0 : s_cnt) + 1
}
real scalar Base::tag() { return(10); }
real scalar Base::nonvirt() { return(100); }
real scalar Base::get_base_x() { return(x); }
real scalar Base::get_secret() { return(secret); }
real scalar Base::call_tags() {
    return(tag() + this.tag() + free_tag() + ::free_tag() + nonvirt())
}
real scalar Base::check_ext() {
    external real scalar x
    external real scalar ext_only
    ext_only = 42
    return(x + ext_only)
}
void Base::touch_via_ref() {
    pointer(real scalar) scalar p
    mut_add(M, 5)
    p = &x
    *p = *p + 3
}
real scalar Base::compute(real scalar k) {
    real scalar i, j, acc
    secret = 7
    x = 3
    M = J(n, n, 0)
    for (i = 1; i <= n; i++) {
        for (j = 1; j <= n; j++) {
            M[i, j] = i * 10 + j + k
        }
    }
    acc = 0
    for (i = 1; i <= n; i++) {
        acc = acc + M[i, i] + this.M[i, 1]
    }
    M[1, 1] = M[1, 1] + 2
    x++
    return(acc + M[1, 1] + x + get_secret())
}

class Derived extends Base {
    public:
        real scalar x
        virtual real scalar tag()
        real scalar nonvirt()
        real scalar both_x()
        real scalar via_super()
}
real scalar Derived::tag() { return(20); }
real scalar Derived::nonvirt() { return(200); }
real scalar Derived::both_x() { return(x * 1000 + get_base_x()); }
real scalar Derived::via_super() { return(super.tag() + super.nonvirt() + tag()); }

real scalar call_through_base(class Base scalar b) {
    return(b.tag() + b.nonvirt())
}
real scalar call_through_ptr(pointer(class Base scalar) scalar p) {
    return(p->tag() + p->nonvirt())
}

class Holder {
    public:
        class Base scalar inner
        real scalar run_nested()
}
real scalar Holder::run_nested() {
    class Derived scalar local_d
    local_d = Derived()
    local_d.n = 2
    inner = Derived()
    inner.n = 3
    return(inner.compute(1) + this.inner.tag() + this.inner.nonvirt() + local_d.compute(4))
}

x = 999
d = Derived()
d.n = 4
d.x = 9
r_comp = d.compute(2)
r_tags = d.call_tags()
r_super = d.via_super()
r_ext = d.check_ext()
d.touch_via_ref()
r_ref = d.M[1, 1]
r_both = d.both_x()
d.bump_static()
d.bump_static()
r_stat = d.s_cnt
r_base_call = call_through_base(d)
r_ptr_call = call_through_ptr(&d)
h = Holder()
r_nested = h.run_nested()
st_numscalar("r_comp", r_comp)
st_numscalar("r_tags", r_tags)
st_numscalar("r_super", r_super)
st_numscalar("r_ext", r_ext)
st_numscalar("r_ref", r_ref)
st_numscalar("r_both", r_both)
st_numscalar("r_stat", r_stat)
st_numscalar("r_base_call", r_base_call)
st_numscalar("r_ptr_call", r_ptr_call)
st_numscalar("r_nested", r_nested)
st_numscalar("g_x", x)
st_numscalar("g_ext_only", ext_only)
"#;
        let names = [
            "r_comp",
            "r_tags",
            "r_super",
            "r_ext",
            "r_ref",
            "r_both",
            "r_stat",
            "r_base_call",
            "r_ptr_call",
            "r_nested",
            "g_x",
            "g_ext_only",
        ];
        let mut results = Vec::new();
        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run(&mut host, script, &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} failed: {e}"));
            let vals: Vec<f64> = names.iter().map(|n| scalar(&host, n)).collect();
            if engine == MataEngineMode::Bytecode {
                let c = vm.exec_counters();
                assert!(
                    c.bytecode_calls >= 10 && c.ast_calls == 0,
                    "expected all class methods & class-param functions to execute in bytecode, got {c:?}"
                );
            }
            results.push(vals);
        }
        assert_eq!(results[0], results[1], "AST vs Bytecode class-method drift");
    }

    #[test]
    fn aie279_m4_r2_private_member_local_and_reentrant_scope_parity() {
        // 1. Undeclared register-held local colliding with an ancestor's
        //    `private` pointer / non-scalar class member must NOT inherit the ancestor's
        //    static nominal type in `static_nominal_of_ident`.
        let p1_src = br#"
void noop_ref(transmorphic x) {
    (void) x
}
class TagBase {
    public:
        real scalar nonvirt()
}
real scalar TagBase::nonvirt() return(100)
class TagDerived extends TagBase {
    public:
        real scalar nonvirt()
}
real scalar TagDerived::nonvirt() return(200)

class HolderBase {
    private:
        pointer(class TagBase scalar) scalar p
        class TagBase rowvector arr
}
class HolderDerived extends HolderBase {
    public:
        real scalar run_reg()
        real scalar run_slot()
        real scalar run_arr()
}
real scalar HolderDerived::run_reg() {
    class TagDerived scalar d
    p = &d
    return(p->nonvirt())
}
real scalar HolderDerived::run_slot() {
    class TagDerived scalar d
    p = &d
    noop_ref(p)
    return(p->nonvirt())
}
real scalar HolderDerived::run_arr() {
    arr = TagDerived(1, 2)
    return(arr[1].nonvirt())
}
h = HolderDerived()
st_numscalar("p1_reg", h.run_reg())
st_numscalar("p1_slot", h.run_slot())
st_numscalar("p1_arr", h.run_arr())
"#;

        // 2. Re-entrant cross-scope switch on a shared global method `fn_id`
        //    must neither clobber the suspended outer frame's `resolved_callees` nor mis-dispatch
        //    `CachedCallee::ThisNonVirtualMethod` across `(scope, class)` boundaries.
        let p2_global = br#"
class GlobHook {
    public:
        virtual real scalar call_scoped()
}
real scalar GlobHook::call_scoped() return(0)
class ReBox {
    public:
        real scalar helper()
        real scalar outer()
}
real scalar ReBox::helper() return(10)
real scalar ReBox::outer(real scalar recurse) {
    pointer(class GlobHook scalar) scalar hp
    real scalar inner_val
    inner_val = 0
    if (recurse) {
        hp = findexternal("REENT_OBJ")
        inner_val = hp->call_scoped()
    }
    return(inner_val * 1000 + helper())
}
*crexternal("GB_OBJ") = ReBox()
"#;
        let p2_ado = br#"
class ReBox {
    public:
        real scalar helper()
        real scalar outer()
}
real scalar ReBox::helper() return(200)
class ScopedCaller extends GlobHook {
    public:
        virtual real scalar call_scoped()
}
real scalar ScopedCaller::call_scoped() {
    class ReBox scalar sb
    return(sb.outer(0))
}
*crexternal("REENT_OBJ") = ScopedCaller()
real scalar run_reent_from_ado() {
    pointer(class ReBox scalar) scalar gp
    gp = findexternal("GB_OBJ")
    return(gp->outer(1))
}
"#;
        let p2_global_after = br#"
gb2 = ReBox()
st_numscalar("p2_glob_after", gb2.outer(0))
"#;

        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, p1_src, &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} p1: {e:?}"));
            assert_eq!(scalar(&host, "p1_reg"), 200.0, "{engine:?} p1_reg");
            assert_eq!(scalar(&host, "p1_slot"), 200.0, "{engine:?} p1_slot");
            assert_eq!(scalar(&host, "p1_arr"), 200.0, "{engine:?} p1_arr");

            let scope = RunOptions {
                scope: Some("reent_ado.ado".into()),
                ..RunOptions::abort()
            };
            vm.run(&mut host, p2_global, &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} p2_global: {e:?}"));
            vm.run(&mut host, p2_ado, &scope)
                .unwrap_or_else(|e| panic!("{engine:?} p2_ado: {e:?}"));
            vm.run(
                &mut host,
                b"st_numscalar(\"p2_ado_reent\", run_reent_from_ado())",
                &scope,
            )
            .unwrap_or_else(|e| panic!("{engine:?} p2_ado_reent: {e:?}"));
            vm.run(&mut host, p2_global_after, &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?} p2_global_after: {e:?}"));
            // Inside `reent_ado.ado`, `active_ado_scope` is `reent_ado.ado`, so both inner and
            // outer resolve `ReBox::helper` in active scope (200); back at global scope,
            // `gb2.outer(0)` must resolve global `ReBox::helper` (10), never stale cached 200.
            assert_eq!(
                scalar(&host, "p2_ado_reent"),
                200_200.0,
                "{engine:?} p2_ado_reent"
            );
            assert_eq!(
                scalar(&host, "p2_glob_after"),
                10.0,
                "{engine:?} p2_glob_after"
            );
        }
    }
}
