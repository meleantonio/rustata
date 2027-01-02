//! The bridge between the Mata VM and a live Stata session.
//!
//! The kernel implements [`MataHost`] for its `StataSession`. Every method is a short-lived
//! call: the VM never holds a Rust borrow of the dataset between calls, so a Mata function can
//! keep a [`ViewHandle`] in a variable, call `stata("...")` (re-entering the session through
//! [`MataHost::exec_stata`]), and use the view again afterwards. As in Stata, views are
//! index-based: a view holds variable and observation *numbers*, keeps reading whatever sits at
//! those positions across in-place and structural changes (`sort`, `drop`, `recast`, ...), and
//! fails only when a position no longer exists — `r(3213)` for a variable number past the last
//! variable, `r(3214)` for an observation past the last observation, `r(3212)` for both. A host
//! may still use [`MataError::InvalidatedView`] (`r(3498)`) for views it cannot honour; the
//! kernel never does.
//!
//! Conventions shared by all methods:
//!
//! - Observation and variable numbers in [`ObsSpec`], [`VarSpec`], [`VarRef`], and
//!   [`SelectVar::Index`] are Mata's **1-based** numbers, exactly as Mata code passes them; the
//!   host validates them and reports out-of-range numbers with `_rc = 3301`-family errors.
//! - Row and column selections passed to [`MataHost::view_read`] / [`MataHost::view_write`]
//!   are **0-based view-local** indices, already resolved by the VM (`None` = all).
//! - Errors carry the Stata return code the host wants reported (see
//!   [`MataError::stata_rc`]).
//!
//! [`MataError::stata_rc`]: crate::MataError::stata_rc

use std::io;
use std::path::{Path, PathBuf};

use crate::error::{MataError, MataResult};
use crate::sort_order::SortStream;
use crate::value::{MataReal, MataString, MataValue, RealMatrix, StringMatrix, ViewHandle};

/// Which observations `st_data`/`st_view`/`st_store` address (Mata's `i` argument), with
/// 1-based observation numbers. The VM decodes Mata's argument as Stata 19.5 does: `.` is
/// [`All`](Self::All); a scalar `k` is the range `(k, k)`; a column vector is a
/// [`List`](Self::List) in which a missing element stands for `1..N`; a `k×2` matrix is
/// [`Ranges`](Self::Ranges) in which a missing endpoint stands for `N`; any other shape is
/// `r(3203)`. Fractions truncate toward zero. The host reports an observation number of 0 or
/// past `N` as `r(3300)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObsSpec {
    /// `.`: every observation.
    All,
    /// Observation numbers, in order (repeats allowed).
    List(Vec<usize>),
    /// Inclusive `(first, last)` observation numbers; `(a, a - 1)` selects nothing and a more
    /// reversed range is `r(3300)`.
    Ranges(Vec<(usize, usize)>),
}

/// Which variables `st_data`/`st_view`/`st_store` address (Mata's `j` argument).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VarSpec {
    /// A string scalar or row vector. Each element is varlist text that the host expands like
    /// Stata does (abbreviations, wildcards, `a-b` ranges, time-series operators).
    Names(Vec<String>),
    /// A real scalar or row vector of 1-based variable numbers.
    Indices(Vec<usize>),
}

/// Mata's optional `selectvar` argument restricting the observations addressed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectVar {
    /// Real `0`: drop observations with a missing value in any of the addressed variables.
    ExcludeMissing,
    /// A variable name: keep observations where it is nonzero. Missing counts as nonzero, so
    /// observations where the variable is missing are kept (as in Stata).
    Name(String),
    /// A 1-based variable number: keep observations where it is nonzero (missing included).
    Index(usize),
    /// The active estimation sample (`e(sample)`).
    ESample,
}

/// One variable, by name or 1-based number (`st_isnumvar(var)`, `st_vartype(var)`, ...).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VarRef {
    Name(String),
    Index(usize),
}

/// Storage type requested from `st_addvar`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AddVarType {
    /// A type name: `byte`, `int`, `long`, `float`, `double`, `str#`, or `strL`.
    Named(String),
    /// A real type argument: `str#` of this width.
    StrWidth(usize),
}

/// Options of Mata's `stata(cmd [, nooutput [, nomacrolocal]])` and `_stata(...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExecStataOptions {
    /// Suppress the command's output.
    pub nooutput: bool,
    /// Run the command without access to the calling context's local macros.
    pub nomacrolocal: bool,
}

/// Row or column stripe of a Stata matrix: one `(equation, name)` pair per row or column
/// (`st_matrixrowstripe` returns it as a `k×2` string matrix).
pub type MatrixStripe = Vec<(String, String)>;

/// Services the Mata VM needs from the Stata session.
///
/// The required methods form the W3 contract. Methods with a default body are optional
/// extensions an implementation may override; their defaults report
/// [`MataError::NotImplemented`] (or, for [`is_interrupted`](Self::is_interrupted), "never
/// interrupted").
pub trait MataHost {
    // ----- Dataset revisions --------------------------------------------------------------

    /// Monotonic counter bumped by every change to the dataset (cell values, metadata, and
    /// structure). Never decreases, including across `clear`, `use`, and `restore`.
    fn dataset_revision(&self) -> u64;

    /// Monotonic counter bumped only by structural changes (`drop`, `keep`, `sort`, `clear`,
    /// `use`, `set obs`, `merge`, `append`, `collapse`, `reshape`, variable add/drop/rename/
    /// retype, `st_addobs`, `st_addvar`, replacing the dataset). A [`ViewHandle`] is valid only
    /// while this equals its [`ViewHandle::structural_revision`].
    fn structural_revision(&self) -> u64;

    // ----- Dataset access -----------------------------------------------------------------

    /// `st_nobs()`: number of observations.
    fn st_nobs(&self) -> usize;

    /// `st_nvar()`: number of variables.
    fn st_nvar(&self) -> usize;

    /// `st_data(i, j [, selectvar])`: copy numeric variables into a real matrix, preserving
    /// missing tags.
    fn st_data(
        &self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
    ) -> MataResult<RealMatrix>;

    /// `st_sdata(i, j [, selectvar])`: copy string variables into a string matrix.
    fn st_sdata(
        &self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
    ) -> MataResult<StringMatrix>;

    /// `st_store(i, j [, selectvar], X)`: write a real matrix into numeric variables, applying
    /// each variable's storage-type coercion. Bumps only the dataset revision.
    fn st_store(
        &mut self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
        values: &RealMatrix,
    ) -> MataResult<()>;

    /// `st_sstore(i, j [, selectvar], X)`: write a string matrix into string variables,
    /// applying `str#` truncation / `strL` storage. Bumps only the dataset revision.
    fn st_sstore(
        &mut self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
        values: &StringMatrix,
    ) -> MataResult<()>;

    /// `_st_data(i, j)`: read one numeric cell directly without allocating an `ObsSpec`/`VarSpec`
    /// or `RealMatrix`. Returns `.` (`MataReal::MISSING`) when `i` or `j` is missing or outside
    /// `[1, st_nobs()]` / `[1, st_nvar()]` (checked before truncation toward zero), or when
    /// variable `j` is a string variable.
    fn _st_data(&self, obs: MataReal, var: MataReal) -> MataResult<MataReal> {
        let _ = (obs, var);
        Err(MataError::NotImplemented("_st_data()".to_string()))
    }

    /// `_st_sdata(i, j)`: read one string cell directly without allocating an `ObsSpec`/`VarSpec`
    /// or `StringMatrix`. Returns `""` when `i` or `j` is missing or outside `[1, st_nobs()]` /
    /// `[1, st_nvar()]` (checked before truncation toward zero), or when variable `j` is numeric.
    fn _st_sdata(&self, obs: MataReal, var: MataReal) -> MataResult<MataString> {
        let _ = (obs, var);
        Err(MataError::NotImplemented("_st_sdata()".to_string()))
    }

    /// `_st_store(i, j, x)`: write one numeric cell directly, applying storage-type coercion and
    /// bumping only the dataset revision. Silently no-ops when `i` or `j` is missing or outside
    /// `[1, st_nobs()]` / `[1, st_nvar()]` (checked before truncation toward zero), or when
    /// variable `j` is a string variable.
    fn _st_store(&mut self, obs: MataReal, var: MataReal, value: MataReal) -> MataResult<()> {
        let _ = (obs, var, value);
        Err(MataError::NotImplemented("_st_store()".to_string()))
    }

    /// `_st_sstore(i, j, s)`: write one string cell directly, applying `str#` byte truncation or
    /// `strL` storage and bumping only the dataset revision. Silently no-ops when `i` or `j` is
    /// missing or outside `[1, st_nobs()]` / `[1, st_nvar()]` (checked before truncation toward
    /// zero), or when variable `j` is numeric.
    fn _st_sstore(&mut self, obs: MataReal, var: MataReal, value: &MataString) -> MataResult<()> {
        let _ = (obs, var, value);
        Err(MataError::NotImplemented("_st_sstore()".to_string()))
    }

    /// `st_view(V, i, j [, selectvar])`: a numeric [`ViewHandle`] stamped with the current
    /// structural revision (the VM stores it into `V`'s slot).
    fn st_view(
        &self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
    ) -> MataResult<ViewHandle>;

    /// `st_sview(V, i, j [, selectvar])`: a string [`ViewHandle`].
    fn st_sview(
        &self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
    ) -> MataResult<ViewHandle>;

    /// Read the live values under a view (`Y = V`, `V[i, j]`): a real matrix for a numeric
    /// view or a string matrix for a string view, of shape `rows.len() × cols.len()` (`None` =
    /// every view row / column). Fails with `r(3213)` / `r(3214)` / `r(3212)` when the view
    /// addresses a variable / observation / both past the end of the dataset.
    fn view_read(
        &self,
        view: &ViewHandle,
        rows: Option<&[usize]>,
        cols: Option<&[usize]>,
    ) -> MataResult<MataValue>;

    /// Mutable-host counterpart to [`view_read`](Self::view_read), allowing hosts that store
    /// non-active Stata frames behind `&mut` accessors to serve cross-frame views directly.
    /// Defaults to [`view_read`](Self::view_read).
    fn view_read_mut(
        &mut self,
        view: &ViewHandle,
        rows: Option<&[usize]>,
        cols: Option<&[usize]>,
    ) -> MataResult<MataValue> {
        self.view_read(view, rows, cols)
    }

    /// Write through a view (`V[., .] = X`, `V[i, j] = x`): `values` must already have the
    /// selection's exact shape and the view's element type (the VM performs any scalar
    /// expansion). Applies storage-type coercion, bumps only the dataset revision, and fails
    /// like [`view_read`](Self::view_read) (before any conformability check) when the view
    /// addresses positions past the end of the dataset.
    fn view_write(
        &mut self,
        view: &ViewHandle,
        rows: Option<&[usize]>,
        cols: Option<&[usize]>,
        values: &MataValue,
    ) -> MataResult<()>;

    // ----- Variables and observations -----------------------------------------------------

    /// `st_addvar(type, names [, nofill])`: add variables, returning their 1-based numbers.
    /// `types` holds one entry for all names or one per name. A structural change.
    fn st_addvar(
        &mut self,
        types: &[AddVarType],
        names: &[String],
        nofill: bool,
    ) -> MataResult<Vec<usize>>;

    /// `st_addobs(n [, nofill])`: append `n` observations. A structural change.
    fn st_addobs(&mut self, n: usize, nofill: bool) -> MataResult<()>;

    /// `st_varindex(name [, abbrev])`: 1-based number of variable `name`, or `None` (Mata's
    /// missing) when absent.
    fn st_varindex(&self, name: &str, allow_abbrev: bool) -> MataResult<Option<usize>>;

    /// `st_varname(index)`: name of the variable with 1-based number `index`.
    fn st_varname(&self, index: usize) -> MataResult<String>;

    /// `st_isnumvar(var)`.
    fn st_isnumvar(&self, var: &VarRef) -> MataResult<bool>;

    /// `st_isstrvar(var)`.
    fn st_isstrvar(&self, var: &VarRef) -> MataResult<bool>;

    // ----- Stata matrices -----------------------------------------------------------------

    /// `st_matrix(name)`: the Stata matrix `name` (including `r()`/`e()` matrices), or `None`
    /// (Mata's `J(0, 0, .)`) when it does not exist.
    fn st_matrix(&self, name: &str) -> MataResult<Option<RealMatrix>>;

    /// `st_matrix(name, X)`: create or replace a Stata matrix with default stripes; `None`
    /// (an empty `X`) drops it.
    fn st_matrix_set(&mut self, name: &str, value: Option<&RealMatrix>) -> MataResult<()>;

    /// `st_replacematrix(name, X)`: replace an existing matrix's values, keeping its stripes
    /// (`X` must be conformable).
    fn st_replacematrix(&mut self, name: &str, value: &RealMatrix) -> MataResult<()>;

    /// `st_matrixrowstripe(name)`: row stripe, or `None` when the matrix does not exist.
    fn st_matrixrowstripe(&self, name: &str) -> MataResult<Option<MatrixStripe>>;

    /// `st_matrixcolstripe(name)`: column stripe, or `None` when the matrix does not exist.
    fn st_matrixcolstripe(&self, name: &str) -> MataResult<Option<MatrixStripe>>;

    /// `st_matrixrowstripe(name, s)`: set the row stripe; `None` restores the default
    /// (`r1`, `r2`, ...).
    fn st_matrixrowstripe_set(
        &mut self,
        name: &str,
        stripe: Option<&[(String, String)]>,
    ) -> MataResult<()>;

    /// `st_matrixcolstripe(name, s)`: set the column stripe; `None` restores the default
    /// (`c1`, `c2`, ...).
    fn st_matrixcolstripe_set(
        &mut self,
        name: &str,
        stripe: Option<&[(String, String)]>,
    ) -> MataResult<()>;

    // ----- Scalars and macros -------------------------------------------------------------

    /// `st_numscalar(name)`: numeric scalar `name` (including `r()`/`e()`/`c()` scalars), or
    /// `None` when it does not exist.
    fn st_numscalar(&self, name: &str) -> MataResult<Option<MataReal>>;

    /// `st_numscalar(name, x)`: set a numeric scalar; `None` (an empty `x`) drops it.
    fn st_numscalar_set(&mut self, name: &str, value: Option<MataReal>) -> MataResult<()>;

    /// `st_strscalar(name)`: string scalar `name` with its exact bytes, or `None` when it does
    /// not exist.
    fn st_strscalar(&self, name: &str) -> MataResult<Option<Vec<u8>>>;

    /// `st_strscalar(name, s)`: set a string scalar to exactly these bytes; `None` drops it.
    fn st_strscalar_set(&mut self, name: &str, value: Option<&[u8]>) -> MataResult<()>;

    /// `st_local(name)`: local macro of the calling Stata context, byte for byte (`""` when
    /// undefined).
    fn st_local(&self, name: &str) -> MataResult<Vec<u8>>;

    /// `st_local(name, value)`: set (or, with `""`, clear) a local macro of the calling
    /// Stata context to exactly these bytes.
    fn st_local_set(&mut self, name: &str, value: &[u8]) -> MataResult<()>;

    /// `st_global(name)`: global macro, or an `r()`/`e()`/`s()`/`c()` macro or a
    /// characteristic (`var[char]`), as Stata resolves the name, byte for byte (`""` when
    /// undefined).
    fn st_global(&self, name: &str) -> MataResult<Vec<u8>>;

    /// `st_global(name, value)`: set (or, with `""`, clear) a global macro, `r()`/`e()`
    /// macro, or characteristic to exactly these bytes.
    fn st_global_set(&mut self, name: &str, value: &[u8]) -> MataResult<()>;

    // ----- Re-entrant Stata, output, trace, cancellation ----------------------------------

    /// `stata(cmd)` / `_stata(cmd)`: execute Stata code re-entrantly against the same
    /// session and return its return code. A nonzero code is `Ok(rc)`: `_stata()` returns it,
    /// `stata()` aborts with Mata's "Stata returned error" (`r(3598)`, whatever the command's
    /// own code). `Err` is reserved for failures that must unwind Mata regardless (for example
    /// [`MataError::Interrupted`]).
    fn exec_stata(&mut self, cmd: &str, options: ExecStataOptions) -> MataResult<i32>;

    /// Append Mata output (results of interactive expressions, messages) to the session output.
    fn write_output(&mut self, text: &str);

    /// Append the text of `printf()`, `errprintf()` or `display()`, whose SMCL directives the host
    /// renders unless it is to be printed `_as_is`. Defaults to [`write_output`](Self::write_output).
    fn write_smcl(&mut self, text: &str, _as_is: bool) {
        self.write_output(text);
    }

    /// The columns of a line for the value of an expression statement, or `None` while output is off.
    fn display_line_size(&mut self) -> MataResult<Option<usize>> {
        Ok(Some(80))
    }

    /// Append error messages. Defaults to [`write_output`](Self::write_output).
    fn write_error(&mut self, text: &str) {
        self.write_output(text);
    }

    /// Record that the Mata function `name`, defined by source text hashing to
    /// `source_sha256` (lowercase hex SHA-256), was executed.
    fn record_mata_fn_trace(&mut self, name: &str, source_sha256: &str);

    /// Polled on every loop back-edge and function entry; `true` makes the VM unwind with
    /// [`MataError::Interrupted`] (`_rc = 1`). Never interrupted by default.
    fn is_interrupted(&self) -> bool {
        false
    }

    // ----- Session services used by the standard library ----------------------------------

    /// Resolve a path the way the session does (relative to its working directory, subject to
    /// any confinement policy) for `fopen`, `fileexists`, `findfile`, `cat`, ...
    fn resolve_path(&self, path: &str) -> MataResult<PathBuf>;

    /// A file at the resolved `path` was opened for writing.
    fn opened_for_writing(&mut self, path: &Path) {
        let _ = path;
    }

    /// The random numbers of `sort` for a sort of `rows` rows. The stream moves behind them.
    /// `needed` says whether they decide the order of the result, which they do for equal rows.
    fn sort_numbers(&mut self, rows: usize, needed: bool) -> MataResult<SortStream> {
        let _ = (rows, needed);
        Ok(SortStream::default())
    }

    /// Next uniform `(0, 1)` variate from the session's shared random-number stream
    /// (`runiform()`).
    fn rng_uniform(&mut self) -> f64;

    /// Next standard-normal variate from the session's shared stream (`rnormal()`).
    fn rng_normal(&mut self) -> f64;

    /// `rseed(seed)`: reseed the session's shared stream.
    fn rng_set_seed(&mut self, seed: u64) -> MataResult<()>;

    /// `rseed()`: the shared stream's full state code (`c(rngstate)`). The default reads
    /// [`c_value("rngstate")`](Self::c_value).
    fn rng_state(&self) -> MataResult<String> {
        match self.c_value("rngstate")? {
            MataValue::StringMatrix(m) if m.is_scalar() => {
                Ok(m.as_slice()[0].to_str_lossy().into_owned())
            }
            _ => Err(MataError::NotImplemented("rseed()".to_string())),
        }
    }

    /// `rseed(state)`: restore a state code from [`rng_state`](Self::rng_state). The default
    /// runs `set rngstate <state>` through [`exec_stata`](Self::exec_stata).
    fn rng_set_state(&mut self, state: &str) -> MataResult<()> {
        let rc = self.exec_stata(
            &format!("set rngstate {state}"),
            ExecStataOptions {
                nooutput: true,
                ..ExecStataOptions::default()
            },
        )?;
        if rc != 0 {
            return Err(MataError::runtime(3300, "rseed(): invalid state code"));
        }
        Ok(())
    }

    // ----- Optional metadata --------------------------------------------------------------

    /// `st_vartype(var)`: storage type name (`"double"`, `"str12"`, `"strL"`, ...).
    fn st_vartype(&self, var: &VarRef) -> MataResult<String> {
        let _ = var;
        Err(MataError::NotImplemented("st_vartype()".to_string()))
    }

    /// `st_varformat(var)`: display format.
    fn st_varformat(&self, var: &VarRef) -> MataResult<String> {
        let _ = var;
        Err(MataError::NotImplemented("st_varformat()".to_string()))
    }

    /// `st_varformat(var, fmt)`: set display format without marking the dataset changed.
    fn st_varformat_set(&mut self, var: &VarRef, fmt: &str) -> MataResult<()> {
        let _ = (var, fmt);
        Err(MataError::NotImplemented("st_varformat()".to_string()))
    }

    /// `st_varlabel(var)`: variable label (`""` when unlabeled), preserving raw bytes.
    fn st_varlabel(&self, var: &VarRef) -> MataResult<MataString> {
        let _ = var;
        Err(MataError::NotImplemented("st_varlabel()".to_string()))
    }

    /// `st_varlabel(var, label)`: set or clear variable label without marking the dataset changed.
    fn st_varlabel_set(&mut self, var: &VarRef, label: &MataString) -> MataResult<()> {
        let _ = (var, label);
        Err(MataError::NotImplemented("st_varlabel()".to_string()))
    }

    /// `st_varvaluelabel(var)`: name of the attached value label (`""` when none).
    fn st_varvaluelabel(&self, var: &VarRef) -> MataResult<String> {
        let _ = var;
        Err(MataError::NotImplemented("st_varvaluelabel()".to_string()))
    }

    /// `st_varvaluelabel(var, vlabel)`: attach or detach a value label on a numeric variable.
    fn st_varvaluelabel_set(&mut self, var: &VarRef, vlabel: &str) -> MataResult<()> {
        let _ = (var, vlabel);
        Err(MataError::NotImplemented("st_varvaluelabel()".to_string()))
    }

    // ----- Optional: value labels ---------------------------------------------

    /// `st_vlexists(name)`: whether value label `name` is defined on the session dataset.
    fn st_vlexists(&self, name: &str) -> MataResult<bool> {
        let _ = name;
        Err(MataError::NotImplemented("st_vlexists()".to_string()))
    }

    /// `st_vldir()`: names of all defined value labels on the session dataset.
    fn st_vldir(&self) -> MataResult<Vec<String>> {
        Err(MataError::NotImplemented("st_vldir()".to_string()))
    }

    /// `st_dir(place, kind, ...)`: the names of that kind, `None` when there is no such place or
    /// kind.
    fn st_dir(&self, place: &str, kind: &str) -> MataResult<Option<Vec<String>>> {
        let _ = (place, kind);
        Err(MataError::NotImplemented("st_dir()".to_string()))
    }

    /// `st_vlmap(name, values)`: map each element of `values` through value label `name`
    /// (`""` when the label does not exist or an element has no mapping).
    fn st_vlmap(&self, name: &str, values: &RealMatrix) -> MataResult<StringMatrix> {
        let _ = (name, values);
        Err(MataError::NotImplemented("st_vlmap()".to_string()))
    }

    /// `st_vlload(name, values, text)`: return sorted `(values, text)` pairs for value label
    /// `name` (empty vectors when `name` does not exist).
    fn st_vlload(&self, name: &str) -> MataResult<(Vec<MataReal>, Vec<MataString>)> {
        let _ = name;
        Err(MataError::NotImplemented("st_vlload()".to_string()))
    }

    /// `st_vlsearch(name, text)`: map each label string in `text` back to its smallest matching
    /// value in value label `name` (`.` when absent or when `name` does not exist).
    fn st_vlsearch(&self, name: &str, text: &StringMatrix) -> MataResult<RealMatrix> {
        let _ = (name, text);
        Err(MataError::NotImplemented("st_vlsearch()".to_string()))
    }

    /// `st_vlmodify(name, values, text)`: create or modify value label `name` (`""` deletes an
    /// entry; deleting every entry drops the value label).
    fn st_vlmodify(
        &mut self,
        name: &str,
        values: &[MataReal],
        text: &[MataString],
    ) -> MataResult<()> {
        let _ = (name, values, text);
        Err(MataError::NotImplemented("st_vlmodify()".to_string()))
    }

    /// `st_vldrop(name)`: drop value label `name` if defined (no-op if absent).
    fn st_vldrop(&mut self, name: &str) -> MataResult<()> {
        let _ = name;
        Err(MataError::NotImplemented("st_vldrop()".to_string()))
    }

    /// `setmore()`: whether `more` pagination is enabled on the session. `Err(NotImplemented)`
    /// (the default) makes the VM track `setmore` state in its own runtime.
    fn setmore(&self) -> MataResult<bool> {
        Err(MataError::NotImplemented("setmore()".to_string()))
    }

    /// `setmore(on)`: enable or disable `more` pagination on the session. `Err(NotImplemented)`
    /// (the default) makes the VM track `setmore` state in its own runtime.
    fn setmore_set(&mut self, on: bool) -> MataResult<()> {
        let _ = on;
        Err(MataError::NotImplemented("setmore()".to_string()))
    }

    /// `st_tempname()`: a fresh temporary name owned by the calling Stata context.
    fn st_tempname(&mut self) -> MataResult<String> {
        Err(MataError::NotImplemented("st_tempname()".to_string()))
    }

    /// `st_tempfilename()`: a fresh temporary file path owned by the calling Stata context.
    fn st_tempfilename(&mut self) -> MataResult<PathBuf> {
        Err(MataError::NotImplemented("st_tempfilename()".to_string()))
    }

    /// `c(name)`: a `c()` value (real or string scalar).
    fn c_value(&self, name: &str) -> MataResult<MataValue> {
        Err(MataError::NotImplemented(format!("c(\"{name}\")")))
    }

    /// Re-entrant `stata(cmd)` issued by running Mata code. `vm` is the running VM; a host
    /// that persists Mata state across commands swaps it in for the duration of the call, so
    /// a nested `mata` command sees the same globals and functions. The default ignores `vm`.
    ///
    /// `cmd` is the Mata string's exact bytes; the default hands its text (invalid UTF-8
    /// replaced) to [`MataHost::exec_stata`].
    fn exec_stata_with_vm(
        &mut self,
        cmd: &[u8],
        options: ExecStataOptions,
        vm: &mut crate::vm::MataVm,
    ) -> MataResult<i32> {
        let _ = vm;
        self.exec_stata(&String::from_utf8_lossy(cmd), options)
    }

    /// Format a real with a Stata display format (`%9.0g`, `%10.4f`, ...), trimmed of
    /// padding, or `None` when the host has no formatter (the VM then uses its own).
    fn format_real(&self, value: MataReal, format: &str) -> Option<String> {
        let _ = (value, format);
        None
    }

    // ----- Optional: dataset mutation -----------------------------------------------------

    /// `st_dropvar(vars)`: drop the named variables.
    fn st_dropvar(&mut self, names: &[String]) -> MataResult<()> {
        let _ = names;
        Err(MataError::NotImplemented("st_dropvar()".to_string()))
    }

    /// `st_dropvar(.)`: drop everything except the value labels, also where there is no variable.
    fn st_dropvar_all(&mut self) -> MataResult<()> {
        Err(MataError::NotImplemented("st_dropvar(.)".to_string()))
    }

    /// `st_keepvar(vars)`: keep only the named variables.
    fn st_keepvar(&mut self, names: &[String]) -> MataResult<()> {
        let _ = names;
        Err(MataError::NotImplemented("st_keepvar()".to_string()))
    }

    /// `st_dropobsin()` / `st_dropobsif()` / `st_keepobs*()`: drop the given observations
    /// (1-based, ascending, distinct).
    fn st_dropobs(&mut self, obs: &[usize]) -> MataResult<()> {
        let _ = obs;
        Err(MataError::NotImplemented("st_dropobsin()".to_string()))
    }

    /// `st_varrename(var, newname)`.
    fn st_varrename(&mut self, old: &str, new: &str) -> MataResult<()> {
        let _ = (old, new);
        Err(MataError::NotImplemented("st_varrename()".to_string()))
    }

    /// `st_updata()`: whether the data have changed since last saved (`c(changed)`).
    fn st_updata(&self) -> MataResult<bool> {
        Err(MataError::NotImplemented("st_updata()".to_string()))
    }

    /// `st_updata(v)`: set or clear the data-changed flag.
    fn st_updata_set(&mut self, changed: bool) -> MataResult<()> {
        let _ = changed;
        Err(MataError::NotImplemented("st_updata(value)".to_string()))
    }

    // ----- Optional: files, timers, libraries ---------------------------------------------

    /// `findfile(name, path)`: where `name` is found along `path` (the ado-path when
    /// `None`), as the path Stata would report, or `None`. The default looks only in the
    /// working directory and reports `name` itself.
    fn find_file(&self, name: &str, path: Option<&str>) -> MataResult<Option<String>> {
        let _ = path;
        Ok(self
            .resolve_path(name)
            .ok()
            .filter(|p| self.fs_is_file(p))
            .map(|_| name.to_string()))
    }

    /// Read-only in-memory bytes for a host-provided built-in virtual file (e.g. clean-room
    /// virtual `color-*.style` definitions), when `path` addresses one.
    fn builtin_virtual_file(&self, _path: &Path) -> Option<&'static [u8]> {
        None
    }

    /// True if `path` lies inside a read-only host-provided virtual built-in namespace (file or
    /// directory) that must never fall through to host OS filesystem mutations.
    fn is_builtin_virtual_path(&self, _path: &Path) -> bool {
        false
    }

    /// Whether file I/O should use the host's virtual filesystem callbacks rather than direct
    /// OS `std::fs::File` handles (e.g. `MemoryFs` in Browser WASM).
    fn fs_uses_virtual(&self) -> bool {
        false
    }

    /// A host that keeps text back for files of its own writes it now. It came before what is about to
    /// happen in a file that Mata can write to, which counts from the end of the file, or reads it.
    fn write_waiting_text(&self) {}

    /// True if `path` exists as a regular file in the host's filesystem.
    fn fs_is_file(&self, path: &Path) -> bool {
        path.is_file()
    }

    /// True if `path` exists as a directory in the host's filesystem.
    fn fs_is_dir(&self, path: &Path) -> bool {
        path.is_dir()
    }

    /// True if `path` exists (file or directory) in the host's filesystem.
    fn fs_exists(&self, path: &Path) -> bool {
        path.exists()
    }

    /// Read all bytes of `path` from the host's filesystem.
    fn fs_read_bytes(&self, path: &Path) -> io::Result<Vec<u8>> {
        std::fs::read(path)
    }

    /// Write bytes to `path` in the host's filesystem.
    fn fs_write_bytes(
        &self,
        path: &Path,
        bytes: &[u8],
        replace: bool,
        append: bool,
    ) -> io::Result<()> {
        use std::io::Write;
        if append {
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            return f.write_all(bytes);
        }
        if !replace && path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("file {} already exists", path.display()),
            ));
        }
        std::fs::write(path, bytes)
    }

    /// List names of entries of `filetype` (`"files"`, `"dirs"`, `"other"`) directly inside
    /// `path` (excluding `.` and `..`), following symlinks and skipping dangling symlinks as
    /// StataNow/SE 19.5 does.
    fn fs_list_dir(&self, path: &Path, filetype: &str) -> io::Result<Vec<String>> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let Ok(entry) = entry else { continue };
            let ft = match entry.file_type() {
                Ok(ft) if ft.is_symlink() => match std::fs::metadata(entry.path()) {
                    Ok(meta) => meta.file_type(),
                    Err(_) => continue,
                },
                Ok(ft) => ft,
                Err(_) => continue,
            };
            let wanted = match filetype {
                "files" => ft.is_file(),
                "dirs" => ft.is_dir(),
                "other" => !ft.is_file() && !ft.is_dir(),
                _ => false,
            };
            if wanted {
                out.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
        Ok(out)
    }

    /// Remove a regular file at `path` in the host's filesystem.
    fn fs_remove_file(&self, path: &Path) -> io::Result<()> {
        std::fs::remove_file(path)
    }

    /// Create a single directory at `dir` (`mkdir()`, `_mkdir()`).
    ///
    /// Returns `Ok(0)` on success or a positive Stata return code (`693`) for ordinary OS failures
    /// (already exists, missing parent, etc.). Policy/confinement and clean-room rejections must
    /// return `Err(...)` so `_mkdir()` never masks them as `693`.
    fn mkdir(&self, dir: &str, public: bool) -> MataResult<i32> {
        let _ = (dir, public);
        Err(MataError::NotImplemented("mkdir".to_string()))
    }

    /// Remove an empty directory at `dir` (`rmdir()`, `_rmdir()`).
    ///
    /// Returns `Ok(0)` on success or a positive Stata return code (`693`) for ordinary OS failures
    /// (not found, not empty, current working directory, etc.). Policy/confinement and clean-room
    /// rejections must return `Err(...)` so `_rmdir()` never masks them as `693`.
    fn rmdir(&self, dir: &str) -> MataResult<i32> {
        let _ = dir;
        Err(MataError::NotImplemented("rmdir".to_string()))
    }

    /// Change the session working directory (`chdir()`, `_chdir()`).
    ///
    /// Returns `Ok(0)` on success or a positive Stata return code (`170` = unable to chdir) for
    /// ordinary OS failures (missing or non-directory target). Policy/confinement and clean-room
    /// rejections must return `Err(...)` so `_chdir()` never masks them as `170`.
    fn chdir(&mut self, dir: &str) -> MataResult<i32> {
        let _ = dir;
        Err(MataError::NotImplemented("chdir".to_string()))
    }

    /// `timer_on(t)` / `timer_off(t)` / `timer_clear(t)` / `timer_value(t)` against the
    /// session's timers (shared with Stata's `timer`). `Err(NotImplemented)` (the default)
    /// makes the VM keep its own timers.
    fn timer(&mut self, op: TimerOp) -> MataResult<Option<(f64, f64)>> {
        let _ = op;
        Err(MataError::NotImplemented("timer".to_string()))
    }

    /// The Mata source defining function `name` in a library the host persists (autoloaded
    /// when a call cannot be resolved). The default has no libraries.
    fn mata_library_lookup(&self, name: &str) -> MataResult<Option<String>> {
        let _ = name;
        Ok(None)
    }

    /// Persist the source of function `name` into library `library` (`mata mosave`,
    /// `mata mlib add`). Not available by default.
    fn mata_library_store(&mut self, library: &str, name: &str, source: &str) -> MataResult<()> {
        let _ = (library, name, source);
        Err(MataError::NotImplemented(
            "Mata library persistence".to_string(),
        ))
    }

    // ----- Multi-core auto-parallel pool seam ----------------------

    /// Logical worker count configured for parallel Mata execution (`set processors`).
    /// Defaults to `1` (serial).
    fn processors(&self) -> usize {
        1
    }

    /// Optional thread-safe cancellation poll shared with parallel Mata worker threads.
    fn cancel_poll(&self) -> Option<std::sync::Arc<dyn Fn() -> bool + Send + Sync>> {
        None
    }

    /// Run `worker(wid)` concurrently across up to `n_workers` threads in the host's bounded
    /// worker pool (`wid` in `0..actual_workers`, `actual_workers <= n_workers`). Returns `true`
    /// if the pool executed `worker` to completion, or `false` to fall back cleanly to serial
    /// (e.g., `processors <= 1`, WASM, or thread-pool creation failure under `RLIMIT_NPROC=1`).
    fn try_run_in_pool(&self, n_workers: usize, worker: &(dyn Fn(usize) + Sync)) -> bool {
        let _ = (n_workers, worker);
        false
    }

    /// Fast, non-reentrant `mt64` RNG snapshot used exclusively by parallel fixed-draw pre-draw
    /// rollback, leaving user-facing `rseed()` (`rng_state`/`rng_set_state`) untouched.
    /// Returns `None` when the host is on an unsupported RNG (e.g. `mt64s` / foreign state) or
    /// does not support parallel RNG snapshotting.
    fn parallel_rng_snapshot(&self) -> Option<String> {
        None
    }

    /// Restore a snapshot returned by [`Self::parallel_rng_snapshot`]. Returns `true` on success.
    fn parallel_rng_restore(&mut self, state: &str) -> bool {
        let _ = state;
        false
    }
}

/// A timer operation for [`MataHost::timer`] (timers are numbered 1-100).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimerOp {
    On(usize),
    Off(usize),
    /// `None` clears every timer.
    Clear(Option<usize>),
    /// `(total seconds, number of on/off cycles)`.
    Value(usize),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::{Matrix, ViewKind, ViewRows};

    /// Minimal in-memory host exercising the trait's object safety and default methods.
    #[derive(Default)]
    struct FakeHost {
        dataset_revision: u64,
        structural_revision: u64,
        column: Vec<MataReal>,
        output: String,
        trace: Vec<(String, String)>,
    }

    impl FakeHost {
        fn not_used<T>(what: &str) -> MataResult<T> {
            Err(MataError::NotImplemented(what.to_string()))
        }
    }

    impl MataHost for FakeHost {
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
            Self::not_used("st_sdata")
        }
        fn st_store(
            &mut self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
            _: &RealMatrix,
        ) -> MataResult<()> {
            Self::not_used("st_store")
        }
        fn st_sstore(
            &mut self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
            _: &StringMatrix,
        ) -> MataResult<()> {
            Self::not_used("st_sstore")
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
                vec![0],
                vec!["x".to_string()],
                ViewRows::All(self.column.len()),
            )
        }
        fn st_sview(
            &self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
        ) -> MataResult<ViewHandle> {
            Self::not_used("st_sview")
        }
        fn view_read(
            &self,
            view: &ViewHandle,
            rows: Option<&[usize]>,
            _: Option<&[usize]>,
        ) -> MataResult<MataValue> {
            view.ensure_valid(self.structural_revision)?;
            let all = Matrix::col_vector(self.column.clone());
            Ok(MataValue::RealMatrix(all.select(rows, None)?))
        }
        fn view_write(
            &mut self,
            view: &ViewHandle,
            rows: Option<&[usize]>,
            _: Option<&[usize]>,
            values: &MataValue,
        ) -> MataResult<()> {
            view.ensure_valid(self.structural_revision)?;
            let values = values
                .as_real()
                .ok_or_else(|| MataError::type_mismatch("string into numeric view"))?;
            let rows: Vec<usize> = rows.map_or_else(|| (0..view.rows()).collect(), <[_]>::to_vec);
            for (k, row) in rows.into_iter().enumerate() {
                self.column[row] = values.as_slice()[k];
            }
            self.dataset_revision += 1;
            Ok(())
        }
        fn st_addvar(&mut self, _: &[AddVarType], _: &[String], _: bool) -> MataResult<Vec<usize>> {
            Self::not_used("st_addvar")
        }
        fn st_addobs(&mut self, n: usize, _: bool) -> MataResult<()> {
            self.column
                .extend(std::iter::repeat_n(MataReal::MISSING, n));
            self.dataset_revision += 1;
            self.structural_revision += 1;
            Ok(())
        }
        fn st_varindex(&self, name: &str, _: bool) -> MataResult<Option<usize>> {
            Ok((name == "x").then_some(1))
        }
        fn st_varname(&self, _: usize) -> MataResult<String> {
            Ok("x".to_string())
        }
        fn st_isnumvar(&self, _: &VarRef) -> MataResult<bool> {
            Ok(true)
        }
        fn st_isstrvar(&self, _: &VarRef) -> MataResult<bool> {
            Ok(false)
        }
        fn st_matrix(&self, _: &str) -> MataResult<Option<RealMatrix>> {
            Ok(None)
        }
        fn st_matrix_set(&mut self, _: &str, _: Option<&RealMatrix>) -> MataResult<()> {
            Self::not_used("st_matrix")
        }
        fn st_replacematrix(&mut self, _: &str, _: &RealMatrix) -> MataResult<()> {
            Self::not_used("st_replacematrix")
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
            Self::not_used("st_matrixrowstripe")
        }
        fn st_matrixcolstripe_set(
            &mut self,
            _: &str,
            _: Option<&[(String, String)]>,
        ) -> MataResult<()> {
            Self::not_used("st_matrixcolstripe")
        }
        fn st_numscalar(&self, _: &str) -> MataResult<Option<MataReal>> {
            Ok(None)
        }
        fn st_numscalar_set(&mut self, _: &str, _: Option<MataReal>) -> MataResult<()> {
            Self::not_used("st_numscalar")
        }
        fn st_strscalar(&self, _: &str) -> MataResult<Option<Vec<u8>>> {
            Ok(None)
        }
        fn st_strscalar_set(&mut self, _: &str, _: Option<&[u8]>) -> MataResult<()> {
            Self::not_used("st_strscalar")
        }
        fn st_local(&self, _: &str) -> MataResult<Vec<u8>> {
            Ok(Vec::new())
        }
        fn st_local_set(&mut self, _: &str, _: &[u8]) -> MataResult<()> {
            Self::not_used("st_local")
        }
        fn st_global(&self, _: &str) -> MataResult<Vec<u8>> {
            Ok(Vec::new())
        }
        fn st_global_set(&mut self, _: &str, _: &[u8]) -> MataResult<()> {
            Self::not_used("st_global")
        }
        fn exec_stata(&mut self, cmd: &str, _: ExecStataOptions) -> MataResult<i32> {
            if cmd == "sort x" {
                self.dataset_revision += 1;
                self.structural_revision += 1;
                Ok(0)
            } else {
                Ok(199)
            }
        }
        fn write_output(&mut self, text: &str) {
            self.output.push_str(text);
        }
        fn record_mata_fn_trace(&mut self, name: &str, source_sha256: &str) {
            self.trace
                .push((name.to_string(), source_sha256.to_string()));
        }
        fn resolve_path(&self, path: &str) -> MataResult<PathBuf> {
            Ok(PathBuf::from(path))
        }
        fn rng_uniform(&mut self) -> f64 {
            0.5
        }
        fn rng_normal(&mut self) -> f64 {
            0.0
        }
        fn rng_set_seed(&mut self, _: u64) -> MataResult<()> {
            Ok(())
        }
    }

    fn host() -> FakeHost {
        FakeHost {
            column: vec![MataReal::new(1.0), MataReal::missing(crate::MissingTag::C)],
            ..FakeHost::default()
        }
    }

    #[test]
    fn defaults_never_interrupt_and_report_optional_methods_as_not_implemented() {
        let mut h = host();
        let host: &mut dyn MataHost = &mut h;
        assert!(!host.is_interrupted());
        let var = VarRef::Name("x".to_string());
        for err in [
            host.st_vartype(&var).unwrap_err(),
            host.st_varformat(&var).unwrap_err(),
            host.st_varformat_set(&var, "%9.0g").unwrap_err(),
            host.st_varlabel(&var).unwrap_err(),
            host.st_varlabel_set(&var, &MataString::from("lbl"))
                .unwrap_err(),
            host.st_varvaluelabel(&var).unwrap_err(),
            host.st_varvaluelabel_set(&var, "vl").unwrap_err(),
            host.st_vlexists("lbl").unwrap_err(),
            host.st_vldir().unwrap_err(),
            host.st_vlmap("lbl", &RealMatrix::scalar(MataReal::new(1.0)))
                .unwrap_err(),
            host.st_vlload("lbl").unwrap_err(),
            host.st_vlsearch("lbl", &StringMatrix::scalar(MataString::from("a")))
                .unwrap_err(),
            host.st_vlmodify("lbl", &[], &[]).unwrap_err(),
            host.st_vldrop("lbl").unwrap_err(),
            host.setmore().unwrap_err(),
            host.setmore_set(true).unwrap_err(),
            host.c_value("pwd").unwrap_err(),
            host.st_tempname().unwrap_err(),
            host.mkdir("d", false).unwrap_err(),
            host.rmdir("d").unwrap_err(),
            host.chdir("d").unwrap_err(),
        ] {
            assert_eq!(err.stata_rc(), 199, "{err}");
        }
        assert_eq!(host.st_tempfilename().unwrap_err().stata_rc(), 199);
        host.write_error("oops");
        assert_eq!(h.output, "oops");
    }
}
