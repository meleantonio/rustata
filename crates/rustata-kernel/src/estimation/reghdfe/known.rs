//! What one `reghdfe` leaves for the next: tables repeat the same fixed effects with another
//! outcome, more controls or other standard errors.
//!
//! [`Memory`] does the work. It recognises the design and the columns by their contents, so nothing
//! has to tell it what has happened to the data, and every result has the bits of a regression
//! without it. What is done here: a place in the session, a limit, and an end.
//!
//! `RUSTATA_KEEP_FITS=0` turns it off: every regression starts from nothing. If a result differs
//! with it, the fault is here.

use std::fmt;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use fixreg_core::api::{Ctx, Prep, Spec};
use fixreg_core::error::RfError;
use fixreg_core::memory::{Fit, Memory};

/// Held by the session. A copy of a session starts without anything.
#[derive(Default)]
pub(crate) struct KnownDesign {
    memory: Mutex<Memory>,
    /// Of the last regression: whether its design was known, and how many of its columns.
    #[cfg(test)]
    found: Mutex<(bool, usize)>,
}

impl Clone for KnownDesign {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for KnownDesign {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("KnownDesign")
    }
}

impl KnownDesign {
    /// [`Memory::regress`] with what the regressions before have left.
    pub(super) fn regress(
        &self,
        prep: Prep<'_>,
        columns: &[&[f64]],
        spec: &Spec,
        ctx: &Ctx<'_>,
    ) -> Result<Fit, RfError> {
        // Repetitions beside each other have data of their own, and would all need memory at once.
        if is_repetition() {
            return Memory::default().regress(prep, columns, spec, 0, ctx);
        }
        let fit = self
            .memory()
            .regress(prep, columns, spec, most_held_bytes(), ctx)?;
        #[cfg(test)]
        {
            *self.found.lock().unwrap() = (fit.known_design, fit.known_columns);
        }
        Ok(fit)
    }

    /// Gives all of it back.
    pub(crate) fn forget(&self) {
        self.memory().forget();
    }

    fn memory(&self) -> MutexGuard<'_, Memory> {
        // A regression takes the contents out and puts them back at its end. So after a panic there
        // are none.
        self.memory.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Whether this is a thread for the repetitions of a command.
#[cfg(not(target_arch = "wasm32"))]
fn is_repetition() -> bool {
    rayon::current_thread_index().is_some()
}

#[cfg(target_arch = "wasm32")]
const fn is_repetition() -> bool {
    false
}

/// An eighth of the memory. 64 MB in the browser, 512 MB where the system does not say how much
/// there is.
fn most_held_bytes() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        const MB: u64 = 1024 * 1024;
        let off = ["0", "off", "no", "false"];
        let value = std::env::var("RUSTATA_KEEP_FITS").unwrap_or_default();
        if off.iter().any(|off| value.eq_ignore_ascii_case(off)) {
            return 0;
        }
        let bytes = if cfg!(target_arch = "wasm32") {
            64 * MB
        } else {
            crate::session::kept_files::memory_of_machine().unwrap_or(4096 * MB) / 8
        };
        usize::try_from(bytes).unwrap_or(usize::MAX)
    })
}

#[cfg(test)]
mod tests {
    use crate::session::StataSession;

    /// Workers who change their firm, years, and a few columns that depend on them.
    const DATA: &str = "clear\nset obs 12000\nset seed 11\ngen long id = _n\n\
        gen firm = ceil(300 * runiform())\ngen worker = ceil(_n / 6)\ngen year = mod(_n, 6)\n\
        gen w = ceil(3 * runiform())\ngen x1 = rnormal() + firm / 90\ngen x2 = rnormal() + year\n\
        gen x3 = runiform() < .3\ngen y = x1 - x2 + firm / 50 + rnormal()\ngen z = y * x1\n";

    /// A session with [`DATA`] that computes each regression. It would take one that ran before from
    /// the fits that it keeps, and there would be nothing to see here.
    fn session(folder: &std::path::Path) -> StataSession {
        let mut session = StataSession::new(folder);
        session.keep_no_fits();
        run(&mut session, DATA);
        session
    }

    fn run(session: &mut StataSession, script: &str) {
        session.run_script(script).unwrap();
    }

    /// All numbers that a regression leaves behind. Every bit of a number shows in its text.
    fn results(session: &StataSession) -> String {
        let results = session.e_returns();
        let scalars: Vec<_> = results.scalars.iter_known().collect();
        let matrices = ["b", "V"].map(|name| &results.matrices[name].values);
        format!("{scalars:?} {matrices:?}")
    }

    #[test]
    fn a_table_uses_what_is_known_and_has_the_same_numbers() {
        let mut session = session(&std::env::temp_dir());
        // (the regression, what it finds)
        let table = [
            ("y x1 x2 x3, a(firm year) cl(firm)", (false, 0)),
            ("z x1 x2 x3, a(firm year) cl(firm)", (true, 3)),
            ("y x1 x2, a(firm year) cl(firm)", (true, 3)),
            ("y x1 x2 x3, a(firm year) cl(firm year)", (true, 4)),
            ("y x1 x2 x3, a(firm year)", (true, 4)),
            ("y x1 x2 x3 [aw=w], a(firm year)", (false, 0)),
            ("y x1 x2 z [aw=w], a(firm year)", (true, 3)),
            ("y x1 x2 x3, a(worker firm year)", (false, 0)),
            ("z x1 x2 x3, a(worker firm year) vce(robust)", (true, 3)),
            ("y x1 x2 x3 if x3, a(firm year)", (false, 0)),
            ("y x1 x2 x3 in 1/11000, a(firm year)", (false, 0)),
            ("y x1 x2 x3 in 1/11000, a(firm year) keepsin", (false, 0)),
            ("z x1 x2 x3 in 1/11000, a(firm year) keepsin", (true, 3)),
            // Other names for the same numbers.
            ("copy x1 x2 x3 in 1/11000, a(firm2 year) keepsin", (true, 4)),
        ];
        run(&mut session, "gen firm2 = firm\ngen copy = y\n");
        for (regression, found) in table {
            run(&mut session, &format!("quietly reghdfe {regression}\n"));
            assert_eq!(
                *session.known_design.found.lock().unwrap(),
                found,
                "{regression}"
            );
            let with = results(&session);
            let mut other = session.clone();
            run(&mut other, &format!("quietly reghdfe {regression}\n"));
            assert_eq!(*other.known_design.found.lock().unwrap(), (false, 0));
            assert_eq!(with, results(&other), "{regression}");
        }
    }

    #[test]
    fn it_goes_with_the_data_and_with_every_frame() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = session(folder.path());
        run(&mut session, "save one\nframe create other\n");
        let program = "program define of_a_program\ntempname f\nframe create `f'\nend\n";
        run(&mut session, program);
        let fit = "quietly reghdfe y x1 x2 x3, a(firm year)\n";
        for end in [
            "frame drop other",
            "of_a_program",
            "use one, clear",
            "drop _all",
            "clear",
        ] {
            run(&mut session, "use one, clear\n");
            run(&mut session, fit);
            assert!(session.known_design.memory().bytes() > 0);
            run(&mut session, &format!("{end}\n"));
            assert_eq!(session.known_design.memory().bytes(), 0, "{end}");
        }
        run(&mut session, "use one\n");
        run(&mut session, fit);
        let checkpoint = session.export_checkpoint();
        let before = session.clone();
        session
            .restore_checkpoint(checkpoint, |part| before.export_checkpoint_part(part))
            .unwrap();
        assert_eq!(session.known_design.memory().bytes(), 0);
    }

    /// Every change of the data that keeps the names, with a regression before and after it.
    #[test]
    fn changed_data_are_never_taken_for_the_ones_before() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = session(folder.path());
        let fit = "quietly reghdfe y x1 x2 x3 [aw=w], a(firm year) cl(firm)\n";
        let changes = [
            "replace x2 = x2 + 1e-9 in 7001",
            "replace y = -y in 12000",
            "replace firm = 3 in 5",
            "replace w = 2 in 77",
            "replace w = 3 - w in 78\nreplace w = 1 if w < 1",
            "replace x1 = . in 9",
            "replace year = . in 10",
            "gsort -y",
            "sort id",
            "drop in 40/50",
            "drop if firm == 7",
            "save one, replace\nreplace y = y + x1 in 1/3\nsave two, replace",
            "use one, clear",
            "use two, clear",
            "preserve\nreplace x3 = 1 - x3 in 100/300",
            "restore",
            "preserve\nkeep if mod(id, 50)",
            "restore",
            "frame copy default other\nframe other: replace y = y^2",
            "frame change other",
            "frame change default",
            "rename (x1 x2) (x2 x1)",
            "recast float x1 y, force",
            "replace x1 = round(x1, .25)",
            "merge 1:1 _n using one, update replace nogen",
            "bysort firm (id): replace y = y[_n - 1] if _n > 1 & id < 900",
            "mata: st_store(11, \"x1\", 5)",
            "replace x2 = -x2",
            "expand 2 in 1/5",
        ];
        run(&mut session, fit);
        for change in changes {
            run(&mut session, &format!("{change}\n{fit}"));
            let with = results(&session);
            let mut other = session.clone();
            run(&mut other, fit);
            assert_eq!(with, results(&other), "{change}");
            // Once more: now everything is known.
            run(&mut session, fit);
            assert_eq!(
                *session.known_design.found.lock().unwrap(),
                (true, 4),
                "{change}"
            );
            assert_eq!(with, results(&session), "{change}");
        }
    }

    #[test]
    fn a_regression_that_fails_leaves_nothing() {
        let mut session = session(&std::env::temp_dir());
        run(&mut session, "reghdfe y x1, a(firm year)\n");
        assert!(session.known_design.memory().bytes() > 0);
        run(
            &mut session,
            "gen e = _n\ncapture reghdfe y x1 if 0, a(firm year)\n",
        );
        // This one ends before the solver.
        assert!(session.known_design.memory().bytes() > 0);
        session.cancel_token().cancel();
        assert!(session.run_script("reghdfe y x2, a(firm year)\n").is_err());
        session.cancel_token().reset();
        run(&mut session, "reghdfe y x1 x2, a(firm year)\n");
        let with = results(&session);
        let mut other = session.clone();
        run(&mut other, "reghdfe y x1 x2, a(firm year)\n");
        assert_eq!(with, results(&other));
    }

    #[test]
    fn repetitions_on_other_threads_have_no_part_in_it() {
        let mut session = session(&std::env::temp_dir());
        run(&mut session, "quietly reghdfe y x1 x2, a(firm year)\n");
        let held = session.known_design.memory().bytes();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build();
        pool.unwrap().install(|| {
            let mut copy = session.copy_for_runs();
            run(&mut copy, "quietly reghdfe y x1 x2, a(firm year)\n");
            assert_eq!(copy.known_design.memory().bytes(), 0);
            run(&mut session, "quietly reghdfe z x1 x2, a(firm year)\n");
        });
        assert_eq!(session.known_design.memory().bytes(), held);
        let base = session.copy_for_runs();
        assert_eq!(base.known_design.memory().bytes(), 0);
        session.put_back(base);
        assert_eq!(session.known_design.memory().bytes(), held);
    }
}
