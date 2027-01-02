use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use clap::Args;
use rustata_kernel::ParserDiagnostic;
use rustata_kernel::runtime::validate::check_source;
use serde::Serialize;

use crate::output::{CliResult, OutputMode, emit_error, emit_success};

#[derive(Debug, Clone, Args)]
pub struct ValidateDoFileArgs {
    #[arg(value_name = "DO_FILE")]
    pub do_file_path: PathBuf,

    #[arg(
        long,
        alias = "cwd",
        value_name = "WORKING_DIRECTORY",
        default_value = "."
    )]
    pub working_directory: PathBuf,
}

#[derive(Debug, Serialize)]
struct ValidatePayload {
    do_file_path: PathBuf,
    statement_count: usize,
    program_count: usize,
    diagnostics: Vec<ParserDiagnostic>,
}

pub fn run(args: ValidateDoFileArgs, mode: OutputMode) -> CliResult {
    let resolved = if args.do_file_path.is_absolute() {
        args.do_file_path.clone()
    } else {
        args.working_directory.join(&args.do_file_path)
    };
    let contents = match fs::read(&resolved) {
        Ok(c) => c,
        Err(err) => {
            return emit_error(
                "validate",
                601,
                format!("file {} not found: {err}", resolved.display()),
                mode,
            );
        }
    };

    let source_name = resolved.display().to_string();
    let checked = match check_source(&source_name, &contents) {
        Ok(checked) => checked,
        Err(err) => return emit_error("validate", err.rc(), err.to_string(), mode),
    };
    if !checked.problems.is_empty() {
        let msg = checked
            .problems
            .iter()
            .map(|problem| format!("{}: {}", problem.code, problem.message))
            .collect::<Vec<_>>()
            .join("; ");
        return emit_error("validate", 198, msg, mode);
    }

    let payload = ValidatePayload {
        do_file_path: args.do_file_path,
        statement_count: checked.statements,
        program_count: checked.programs,
        diagnostics: Vec::new(),
    };

    emit_success("validate", 0, &payload, mode, |p| {
        let mut out = String::new();
        let _ = writeln!(out, "validate: ok ({})", p.do_file_path.display());
        let _ = writeln!(
            out,
            "statements: {}, programs: {}",
            p.statement_count, p.program_count
        );
        out.trim_end().to_string()
    })
}
