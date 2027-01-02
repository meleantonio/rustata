use std::fs;
use std::io::Read as _;
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::Value;
use tempfile::tempdir;

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustata-cli")
}

/// Without `--cwd` the working folder has no name, only `.`.
#[test]
fn sysuse_dir_lists_the_folder_that_the_command_line_starts_in() {
    let (folder, state_root) = (tempdir().unwrap(), tempdir().unwrap());
    fs::create_dir(folder.path().join("m")).unwrap();
    let script =
        "set obs 2\ngen x = 1\nquietly save here\nquietly save m/mine\nsysuse dir\nsysuse mine";
    let out = Command::new(cli_bin())
        .current_dir(folder.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args(["eval", script])
        .output()
        .unwrap();
    let shown = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{shown}");
    assert!(
        shown.contains("here.dta") && shown.contains("mine.dta"),
        "{shown}"
    );
}

#[test]
fn all_six_subcommands_work_from_empty_temp_dir_without_support_root_or_python() {
    let empty_cwd = tempdir().unwrap();
    let state_root = tempdir().unwrap();

    // 1. eval (and alias run-command) in JSON mode
    let eval_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args([
            "--json",
            "eval",
            "local x = 2 + 3\ndisplay \"sum=`x'\"",
            "--cwd",
            empty_cwd.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        eval_out.status.success(),
        "eval failed: {}",
        String::from_utf8_lossy(&eval_out.stderr)
    );
    let eval_json: Value = serde_json::from_slice(&eval_out.stdout).unwrap();
    assert_eq!(eval_json["ok"], true);
    assert_eq!(eval_json["operation"], "eval");
    assert_eq!(eval_json["rc"], 0);
    assert_eq!(eval_json["payload"]["output"], "sum=5\n");
    let session_id = eval_json["payload"]["session_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Alias `run-command` still works
    let alias_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args([
            "run-command",
            "display 42",
            "--session-id",
            &session_id,
            "--cwd",
            empty_cwd.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(alias_out.status.success());
    assert_eq!(String::from_utf8_lossy(&alias_out.stdout).trim(), "42");

    // 2. run (and alias run-do-file)
    let do_file = empty_cwd.path().join("analysis.do");
    fs::write(
        &do_file,
        "local greeting hi\nscalar ans = 7 * 6\ndisplay \"`greeting'=\" ans\n",
    )
    .unwrap();
    let run_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args([
            "run",
            do_file.to_str().unwrap(),
            "--cwd",
            empty_cwd.path().to_str().unwrap(),
            "--session-id",
            &session_id,
        ])
        .output()
        .unwrap();
    assert!(
        run_out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "hi=42");

    // 3. validate (parse/syntax dry-run without admission matrix)
    let validate_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .args(["--json", "validate", do_file.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(validate_out.status.success());
    let val_json: Value = serde_json::from_slice(&validate_out.stdout).unwrap();
    assert_eq!(val_json["ok"], true);
    assert_eq!(val_json["payload"]["statement_count"], 3);

    // 4. inspect (and alias inspect-project)
    let inspect_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .args(["--json", "inspect", empty_cwd.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect_out.status.success());
    let insp_json: Value = serde_json::from_slice(&inspect_out.stdout).unwrap();
    assert_eq!(insp_json["ok"], true);
    assert_eq!(
        insp_json["payload"]["candidate_entrypoints"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // 5. session-history (notes process-scoped live state vs persisted transcript)
    let hist_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args(["--json", "session-history", "--session-id", &session_id])
        .output()
        .unwrap();
    assert!(hist_out.status.success());
    let hist_json: Value = serde_json::from_slice(&hist_out.stdout).unwrap();
    assert_eq!(hist_json["ok"], true);
    assert!(
        hist_json["payload"]["lifetime_note"]
            .as_str()
            .unwrap()
            .contains("process-scoped")
    );
    assert_eq!(hist_json["payload"]["entries"].as_array().unwrap().len(), 6);

    // 6. session-script
    let script_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args(["session-script", "--session-id", &session_id])
        .output()
        .unwrap();
    assert!(script_out.status.success());
    let script_txt = String::from_utf8_lossy(&script_out.stdout);
    assert!(script_txt.contains("scalar ans = 7 * 6"));
}

#[test]
fn unimplemented_command_returns_rc_199_in_json_and_text_modes() {
    let empty_cwd = tempdir().unwrap();
    let state_root = tempdir().unwrap();

    let out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args(["--json", "eval", "gsem y x"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json["ok"], false);
    assert_eq!(json["rc"], 199);
    assert!(
        json["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not implemented")
    );
}

#[test]
fn serve_subcommand_exposes_its_flags_and_fails_fast_without_the_workbench_ui() {
    let help = Command::new(cli_bin()).arg("--help").output().unwrap();
    assert!(String::from_utf8_lossy(&help.stdout).contains("serve"));
    let serve_help = Command::new(cli_bin())
        .args(["serve", "--help"])
        .output()
        .unwrap();
    assert!(serve_help.status.success());
    let serve_help = String::from_utf8_lossy(&serve_help.stdout);
    for flag in [
        "--bind",
        "--assets-dir",
        "--workspace-root",
        "--auth-token",
        "--token-file",
        "--allow-remote",
        "--allowed-origin",
    ] {
        assert!(serve_help.contains(flag), "serve --help lists {flag}");
    }
    assert!(serve_help.contains("127.0.0.1:0"), "loopback default bind");

    // Without `--assets-dir` (and no installed `../share/rustata/ui`), startup fails fast.
    let empty_cwd = tempdir().unwrap();
    let empty_assets = tempdir().unwrap();
    let json_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .args(["--json", "serve", "--bind", "127.0.0.1:0", "--assets-dir"])
        .arg(empty_assets.path())
        .output()
        .unwrap();
    assert_eq!(json_out.status.code(), Some(1));
    let json: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(json["ok"], false);
    assert_eq!(json["operation"], "serve");
    assert_eq!(json["rc"], 601);
    assert!(
        json["error"]["message"]
            .as_str()
            .unwrap()
            .contains("workbench UI not found")
    );

    let text_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .args(["serve", "--assets-dir"])
        .arg(empty_assets.path())
        .output()
        .unwrap();
    assert_eq!(text_out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&text_out.stderr).contains("index.html"));

    // Flag constraints are enforced by the parser (usage errors exit 2).
    for bad in [
        &["serve", "--auth-token", "a", "--token-file", "t"][..],
        &["serve", "--allow-remote"][..],
    ] {
        let out = Command::new(cli_bin()).args(bad).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{bad:?} is a usage error");
    }
}

#[test]
fn corrupt_transcript_fails_closed_and_session_script_replays_programs_and_partial_output() {
    let empty_cwd = tempdir().unwrap();
    let state_root = tempdir().unwrap();

    // 1. Malformed existing transcript fails closed instead of overwriting.
    let sessions_dir = state_root.path().join("sessions");
    fs::create_dir_all(&sessions_dir).unwrap();
    let corrupt_path = sessions_dir.join("session-corrupt.json");
    fs::write(&corrupt_path, "{ not valid json").unwrap();

    let eval_corrupt = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args([
            "--json",
            "eval",
            "display 1",
            "--session-id",
            "session-corrupt",
        ])
        .output()
        .unwrap();
    assert!(!eval_corrupt.status.success());
    let json: Value = serde_json::from_slice(&eval_corrupt.stdout).unwrap();
    assert_eq!(json["rc"], 610);
    assert_eq!(
        fs::read_to_string(&corrupt_path).unwrap(),
        "{ not valid json"
    );

    // 2. Partial runtime error flushes earlier stdout and persists earlier commands.
    let fail_do = empty_cwd.path().join("partial.do");
    fs::write(&fail_do, "display \"before_err\"\nbogus_fail_cmd\n").unwrap();
    let fail_out = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args([
            "run",
            fail_do.to_str().unwrap(),
            "--session-id",
            "session-partial",
        ])
        .output()
        .unwrap();
    assert!(!fail_out.status.success());
    assert_eq!(String::from_utf8_lossy(&fail_out.stdout), "before_err\n");

    let hist = Command::new(cli_bin())
        .current_dir(empty_cwd.path())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args([
            "--json",
            "session-history",
            "--session-id",
            "session-partial",
        ])
        .output()
        .unwrap();
    assert!(hist.status.success());
    let hist_json: Value = serde_json::from_slice(&hist.stdout).unwrap();
    assert_eq!(hist_json["payload"]["entries"].as_array().unwrap().len(), 1);

    // 3. validate catches an unterminated string, and an open parenthesis inside a program.
    let bad_str_do = empty_cwd.path().join("bad_str.do");
    fs::write(&bad_str_do, "local a \"unterminated\n").unwrap();
    let val_bad_str = Command::new(cli_bin())
        .args(["validate", bad_str_do.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!val_bad_str.status.success());

    let bad_prog_do = empty_cwd.path().join("bad_prog.do");
    fs::write(
        &bad_prog_do,
        "program define f\n    summarize x, detail(\nend\n",
    )
    .unwrap();
    let val_bad_prog = Command::new(cli_bin())
        .args(["validate", bad_prog_do.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!val_bad_prog.status.success());
}

#[test]
fn cli_prefer_ado_and_prefer_native_flags_control_community_dispatch_with_provenance() {
    let dir = tempdir().unwrap();
    let root = fs::canonicalize(dir.path()).unwrap();
    let state_root = tempdir().unwrap();
    let ado_home = root.join("ado_home");
    let plus_iv = ado_home.join("plus").join("i").join("ivreg2.ado");
    fs::create_dir_all(plus_iv.parent().unwrap()).unwrap();
    fs::write(
        &plus_iv,
        "program define ivreg2, eclass\n    ereturn clear\n    display \"PLUS_IVREG2\"\nend\n",
    )
    .unwrap();

    let local_iv = root.join("proj_ado").join("i").join("ivreg2.ado");
    fs::create_dir_all(local_iv.parent().unwrap()).unwrap();
    fs::write(
        &local_iv,
        "program define ivreg2, eclass\n    ereturn clear\n    display \"LOCAL_IVREG2\"\nend\n",
    )
    .unwrap();

    // 1. `run --prefer-ado --json` executes `PLUS/i/ivreg2.ado` and records `execution_trace`.
    let do_plus = root.join("check_plus.do");
    fs::write(&do_plus, "ivreg2\n").unwrap();
    let out_plus = Command::new(cli_bin())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .env("RUSTATA_ADO_HOME", &ado_home)
        .args([
            "--json",
            "run",
            "--prefer-ado",
            "--cwd",
            root.to_str().unwrap(),
            do_plus.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_plus.status.success(),
        "run --prefer-ado failed: {}",
        String::from_utf8_lossy(&out_plus.stderr)
    );
    let json_plus: Value = serde_json::from_slice(&out_plus.stdout).unwrap();
    assert_eq!(json_plus["payload"]["output"], "PLUS_IVREG2\n");
    let trace = json_plus["payload"]["execution_trace"].as_array().unwrap();
    assert!(
        trace.iter().any(|t| {
            t["kind"] == "disk_ado"
                && t["name"] == "ivreg2"
                && t["source_path"]
                    .as_str()
                    .is_some_and(|p| p.ends_with("plus/i/ivreg2.ado"))
        }),
        "expected DiskAdo trace for PLUS ivreg2: {trace:?}"
    );

    // 2. `eval --prefer-native --json` forces native `ivreg2` over `adopath ++ "proj_ado"` and
    //    emits a diagnostic warning naming the shadowed local file.
    let eval_native = Command::new(cli_bin())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .env("RUSTATA_ADO_HOME", &ado_home)
        .args([
            "--json",
            "eval",
            "--prefer-native",
            "--cwd",
            root.to_str().unwrap(),
            "quietly adopath ++ \"proj_ado\"\nclear\nset obs 20\ngen z = _n\ngen x = z + mod(_n, 3)\ngen y = 1 + 2*x + mod(_n, 5)\nivreg2 y (x = z)\ndisplay \"cmd=\" e(cmd)",
        ])
        .output()
        .unwrap();
    assert!(
        eval_native.status.success(),
        "eval --prefer-native failed: {}",
        String::from_utf8_lossy(&eval_native.stderr)
    );
    let json_nat: Value = serde_json::from_slice(&eval_native.stdout).unwrap();
    let out_str = json_nat["payload"]["output"].as_str().unwrap();
    assert!(out_str.contains("cmd=ivreg2"), "{out_str}");
    assert!(
        out_str.contains("shadowing local ado") && out_str.contains("proj_ado/i/ivreg2.ado"),
        "expected shadowed local ado note: {out_str}"
    );

    // 3. `--prefer-ado` and `--prefer-native` are mutually exclusive.
    let conflict = Command::new(cli_bin())
        .args(["eval", "--prefer-ado", "--prefer-native", "display 1"])
        .output()
        .unwrap();
    assert!(!conflict.status.success());
}

#[test]
fn cli_threads_flag_and_env_precedence() {
    let dir = tempfile::tempdir().unwrap();
    let state_root = tempfile::tempdir().unwrap();
    let do_file = dir.path().join("threads.do");
    std::fs::write(&do_file, "display \"P=\" c(processors)\n").unwrap();

    // 1. `--threads 1` overrides `RUSTATA_THREADS=4` and `RAYON_NUM_THREADS=4`.
    let out1 = Command::new(cli_bin())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .env("RUSTATA_THREADS", "4")
        .env("RAYON_NUM_THREADS", "4")
        .args([
            "--json",
            "run",
            "--threads",
            "1",
            "--cwd",
            dir.path().to_str().unwrap(),
            do_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let j1: Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert_eq!(j1["payload"]["output"], "P=1\n");

    // 2. `RUSTATA_THREADS=1` overrides `RAYON_NUM_THREADS=4` when `--threads` is omitted.
    let out2 = Command::new(cli_bin())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .env("RUSTATA_THREADS", "1")
        .env("RAYON_NUM_THREADS", "4")
        .args([
            "--json",
            "eval",
            "--cwd",
            dir.path().to_str().unwrap(),
            "display \"P=\" c(processors)",
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let j2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(j2["payload"]["output"], "P=1\n");

    // 3. `RAYON_NUM_THREADS=1` applies when `RUSTATA_THREADS` is unset.
    let out3 = Command::new(cli_bin())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .env_remove("RUSTATA_THREADS")
        .env("RAYON_NUM_THREADS", "1")
        .args([
            "--json",
            "eval",
            "--cwd",
            dir.path().to_str().unwrap(),
            "display \"P=\" c(processors)",
        ])
        .output()
        .unwrap();
    assert!(
        out3.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let j3: Value = serde_json::from_slice(&out3.stdout).unwrap();
    assert_eq!(j3["payload"]["output"], "P=1\n");

    // 4. `--threads 0` is rejected cleanly with r(198).
    let out0 = Command::new(cli_bin())
        .env("RUSTATA_STATE_ROOT", state_root.path())
        .args(["--json", "eval", "--threads", "0", "display 1"])
        .output()
        .unwrap();
    assert!(!out0.status.success());
    let j0: Value = serde_json::from_slice(&out0.stdout).unwrap();
    assert_eq!(j0["rc"], 198);
}

fn text_run(dir: &std::path::Path, script: &str) -> Command {
    fs::write(dir.join("x.do"), script).unwrap();
    let mut command = Command::new(cli_bin());
    command
        .current_dir(dir)
        .env("RUSTATA_STATE_ROOT", dir.join("state"))
        .args(["run", "--offline", "x.do"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

/// `run` prints while the do-file runs: the lines are there although it has an hour to go.
#[test]
fn run_prints_its_output_while_the_do_file_runs() {
    let dir = tempdir().unwrap();
    let script = "display \"one\"\ndisplay \"two\"\nsleep 3600000\n";
    let mut child = text_run(dir.path(), script).spawn().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let (sender, lines) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut text = [0; 8];
        let _ = sender.send(stdout.read_exact(&mut text).map(|()| text));
    });
    let printed = lines.recv_timeout(Duration::from_secs(120));
    child.kill().unwrap();
    child.wait().unwrap();
    reader.join().unwrap();
    assert_eq!(&printed.expect("no output").unwrap(), b"one\ntwo\n");
}

/// The complete output is what one print at the end gave: one line end after a good run, the text
/// as it is after an error.
#[test]
fn run_ends_its_output_as_a_single_print_would() {
    let dir = tempdir().unwrap();
    for (script, out, err) in [
        ("display \"a\" _c\n", "a\n", ""),
        ("display _newline(2) \"a\" _newline(3)\n", "\n\na\n", ""),
        ("display _newline(2)\n", "", ""),
        ("display \"a\" _c\nerror 9\n", "a", "r(9)"),
        ("display \"a\" _newline(3)\nerror 9\n", "a\n\n\n\n", "r(9)"),
        ("display _newline(2)\nerror 9\n", "\n\n\n", "r(9)"),
        ("local a 1\n", "run: ok", ""),
    ] {
        let run = text_run(dir.path(), script).output().unwrap();
        let stdout = String::from_utf8(run.stdout).unwrap();
        if out.starts_with("run: ok") {
            assert!(stdout.starts_with(out) && stdout.ends_with(")\n"));
        } else {
            assert_eq!(stdout, out, "{script}");
        }
        let stderr = String::from_utf8(run.stderr).unwrap();
        assert_eq!(run.status.success(), err.is_empty(), "{script}: {stderr}");
        assert!(stderr.contains(err) && stderr.is_empty() == err.is_empty());
    }
}

/// `do`, `run` and `include` go up as many folders as the path says.
#[test]
fn run_finds_do_files_in_the_folders_above() {
    let dir = tempdir().unwrap();
    let below = dir.path().join("a/b/c/d");
    fs::create_dir_all(&below).unwrap();
    for folder in ["", "a", "a/b", "a/b/c"] {
        let script = format!("display \"in [{folder}]\"\n");
        fs::write(dir.path().join(folder).join("above.do"), script).unwrap();
    }
    for command in ["do", "run", "include"] {
        for (up, folder) in [
            ("..", "a/b/c"),
            ("../..", "a/b"),
            ("../../..", "a"),
            ("../../../..", ""),
            ("./../../../../a/../a", "a"),
        ] {
            let script = format!("{command} \"{up}/above.do\"\ndisplay \"after\"\n");
            let run = text_run(&below, &script).output().unwrap();
            let stdout = String::from_utf8_lossy(&run.stdout);
            let shown = command == "run" || stdout.contains(&format!("in [{folder}]"));
            assert!(run.status.success() && shown, "{command} {up}: {stdout}");
        }
    }
}

/// `rustata-cli run x.do | head`: no panic, and the do-file still does its other work.
#[test]
fn a_reader_that_goes_away_does_not_disturb_the_run() {
    let dir = tempdir().unwrap();
    let write = "file open f using done.txt, write replace\nfile write f \"done\"\nfile close f\n";
    let many = "forvalues i = 1/50000 {\n display \"a line that nobody reads `i'\"\n}\n";
    for script in [format!("{many}{write}"), write.to_string()] {
        let _ = fs::remove_file(dir.path().join("done.txt"));
        // Close the reading end before the start: a short script can end before a later close.
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let run = text_run(dir.path(), &script)
            .stdout(writer)
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stderr), "");
        // The shell's code for a closed pipe, as for output that is printed at the end.
        assert_eq!(run.status.code(), Some(141));
        assert!(dir.path().join("done.txt").exists());
    }
}
