use std::cell::RefCell;
use std::collections::BTreeMap;

use super::*;
use crate::vm::tests::TestHost;
use crate::vm::{MataVm, RunOptions};

/// The same number gives the same test on every machine.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = (self.0)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("rustata_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The line of `bytes` that begins at `at`, as `fgetnl()` has it, and without its end.
fn plain_line(bytes: &[u8], at: usize) -> Option<(&[u8], &[u8])> {
    let rest = &bytes[at.min(bytes.len())..];
    let text = rest.iter().position(|b| b"\r\n".contains(b));
    let text = text.unwrap_or(rest.len());
    let whole = match &rest[text..] {
        [b'\r', b'\n', ..] => text + 2,
        [] => text,
        _ => text + 1,
    };
    (!rest.is_empty()).then(|| (&rest[..whole], &rest[..text]))
}

/// Lines of all lengths, with all ends, now and then around the sizes of the reads.
fn text_of_lines(random: &mut Random) -> Vec<u8> {
    let mut text = Vec::new();
    for _ in 0..random.below(300) {
        let len = match random.below(40) {
            0 => 4_090 + random.below(12),
            1 => 65_530 + random.below(12),
            2 => random.below(150_000),
            3..8 => 0,
            _ => random.below(60),
        };
        text.resize(text.len() + len, b'a' + random.below(26) as u8);
        let ends: [&[u8]; 6] = [b"\n", b"\r\n", b"\r", b"\n\r", b"\n", b"\n"];
        text.extend_from_slice(ends[random.below(6)]);
    }
    if random.below(2) == 0 {
        text.extend_from_slice(b"no end");
    }
    text
}

#[test]
fn lines_are_those_of_the_file_whatever_happens_in_between() {
    let folder = Folder::new("lines");
    let path = folder.0.join("lines.txt");
    for seed in 0..40 {
        let mut random = Random(seed);
        let mut bytes = text_of_lines(&mut random);
        std::fs::write(&path, &bytes).unwrap();
        let is_writable = random.below(4) == 0;
        let mut options = std::fs::OpenOptions::new();
        let mut file = FileBacking::Native {
            file: options.read(true).write(is_writable).open(&path).unwrap(),
            ahead: Ahead::default(),
        };
        let mut at = 0;
        for step in 0..400 {
            match random.below(24) {
                0 => {
                    let to = random.below(bytes.len() + 20);
                    file.seek(SeekFrom::Start(to as u64)).unwrap();
                    at = to;
                }
                1 if at > 30 => {
                    let back = random.below(30);
                    file.seek(SeekFrom::Current(-(back as i64))).unwrap();
                    at -= back;
                }
                2 => {
                    let mut buffer = [0; 50];
                    let read = file.read(&mut buffer).unwrap();
                    let rest = &bytes[at.min(bytes.len())..];
                    assert_eq!(buffer[..read], rest[..rest.len().min(50)], "{seed} {step}");
                    at += read;
                }
                3 => others_ran(),
                // Another program writes into the lines that come next.
                4 if bytes.len() > at + 10 => {
                    let mut other = options.write(true).open(&path).unwrap();
                    other.seek(SeekFrom::Start(at as u64 + 3)).unwrap();
                    other.write_all(b"Z\nZ").unwrap();
                    bytes[at + 3..at + 6].copy_from_slice(b"Z\nZ");
                    others_ran();
                }
                5 if is_writable => {
                    assert!(matches!(
                        file.write_bytes_plan(b"new\n"),
                        Ok(WriteAction::Done)
                    ));
                    bytes.resize(bytes.len().max(at + 4), 0);
                    bytes[at..at + 4].copy_from_slice(b"new\n");
                    at += 4;
                }
                6 | 7 => assert_eq!(file.tell().unwrap(), at as u64, "{seed} {step}"),
                kind => {
                    let keep = kind % 2 == 0;
                    let line = read_line(&mut file, keep, is_writable).unwrap();
                    let plain = plain_line(&bytes, at);
                    at += plain.map_or(0, |(whole, _)| whole.len());
                    let plain = plain.map(|(whole, text)| if keep { whole } else { text });
                    assert!(line.as_deref() == plain, "{seed} {step} at {at}");
                    if let Some(line) = line {
                        assert_eq!(line.len(), line.capacity());
                    }
                }
            }
        }
    }
}

#[test]
fn lines_come_from_one_read_and_long_ones_are_not_kept() {
    let folder = Folder::new("ahead");
    let path = folder.0.join("ahead.txt");
    let mut text = vec![b'x'; 3_000_000];
    text.push(b'\n');
    text.extend_from_slice(&b"short\n".repeat(1_000));
    std::fs::write(&path, &text).unwrap();
    // Other tests run Stata commands at any time, on a busy machine during many attempts.
    let start = std::time::Instant::now();
    let mut attempts = std::iter::from_fn(|| (start.elapsed().as_secs() < 120).then_some(()));
    let is_met = attempts.any(|()| {
        let mut file = FileBacking::Native {
            file: std::fs::File::open(&path).unwrap(),
            ahead: Ahead::default(),
        };
        let long = read_line(&mut file, false, false).unwrap().unwrap();
        assert_eq!(long.len(), 3_000_000);
        let short = read_line(&mut file, false, false).unwrap().unwrap();
        assert_eq!(short, b"short");
        let FileBacking::Native { file, ahead } = &mut file else {
            unreachable!()
        };
        ahead.rest() == b"short\n".repeat(999)
            && file.stream_position().unwrap() == text.len() as u64
    });
    assert!(is_met);
    let mut file = FileBacking::Native {
        file: std::fs::File::open(&path).unwrap(),
        ahead: Ahead::default(),
    };
    while read_line(&mut file, false, false).unwrap().is_some() {}
    let FileBacking::Native { ahead, .. } = &file else {
        unreachable!()
    };
    assert!(ahead.bytes.capacity() <= 4 * Ahead::MOST);
}

fn run(vm: &mut MataVm, host: &mut TestHost, source: &str) {
    vm.run(host, source, &RunOptions::abort())
        .unwrap_or_else(|e| panic!("{e}\n{source}"));
}

#[test]
fn a_line_that_was_read_ahead_is_read_again_after_a_change() {
    let folder = Folder::new("changes");
    let path = folder.0.join("a.txt");
    let link = folder.0.join("b.txt");
    let reset = || std::fs::write(&path, "line 1\nline 2\nline 3\nline 4\n").unwrap();
    reset();
    #[cfg(unix)]
    std::fs::hard_link(&path, &link).unwrap();
    #[cfg(not(unix))]
    let link = link.parent().unwrap().join(".").join("a.txt");
    let mut vm = MataVm::new();
    let mut host = TestHost::default();
    let (path, link) = (path.display(), link.display());
    // Mata writes through another handle, also by another name.
    for name in [path.to_string(), link.to_string()] {
        reset();
        run(
            &mut vm,
            &mut host,
            &format!(
                r#"h = fopen("{path}", "r")
g = fopen("{name}", "rw")
fget(h) == "line 1" ? st_numscalar("one", 1) : st_numscalar("one", 0)
fseek(g, 7, -1)
fput(g, "LINE 2")
st_strscalar("two", fget(h))
fseek(g, 14, -1)
fwrite(g, "Line")
st_strscalar("three", fget(h))
fclose(g)
fclose(h)"#
            )
            .replace(
                r#"fget(h) == "line 1" ? st_numscalar("one", 1) : st_numscalar("one", 0)"#,
                r#"st_strscalar("one", fget(h))"#,
            ),
        );
        assert_eq!(host.strscalars["one"], "line 1");
        assert_eq!(host.strscalars["two"], "LINE 2", "{name}");
        assert_eq!(host.strscalars["three"], "Line 3", "{name}");
    }
    // A Stata command writes, and somebody does between two runs.
    reset();
    run(
        &mut vm,
        &mut host,
        &format!(
            r#"h = fopen("{path}", "r")
st_strscalar("one", fget(h))
stata("write {path}=line 1~line b~line 3~line 4~")
st_strscalar("two", fget(h))"#
        ),
    );
    assert_eq!(host.strscalars["two"], "line b");
    std::fs::write(path.to_string(), "line 1\nline b\nline c\nline 4\n").unwrap();
    run(
        &mut vm,
        &mut host,
        r#"st_strscalar("three", fget(h)); fclose(h)"#,
    );
    assert_eq!(host.strscalars["three"], "line c");
}

/// What a run on files in memory leaves: its texts and the files.
fn run_in_memory(source: &str) -> (BTreeMap<String, String>, BTreeMap<PathBuf, Vec<u8>>, usize) {
    let mut vm = MataVm::new();
    let mut host = TestHost {
        files: Some(RefCell::default()),
        ..TestHost::default()
    };
    run(&mut vm, &mut host, source);
    let files = host.files.take().unwrap().into_inner();
    (host.strscalars, files, host.written.get())
}

#[test]
fn files_in_memory_are_the_same_with_and_without_what_handles_know() {
    for seed in 0..300 {
        let mut random = Random(seed);
        let mut source = String::from("out = \"\"\n");
        let mut open: Vec<(usize, &str)> = Vec::new();
        for step in 0..120 {
            let name = ["a.txt", "b.txt"][random.below(2)];
            if open.len() < 3 || random.below(30) == 0 {
                let mode = ["w", "a", "rw", "r"][random.below(4)];
                let line = format!("h{step} = _fopen(\"{name}\", \"{mode}\")\n");
                source += &line;
                source += &format!("out = out + \"o\" + strofreal(h{step}) + \";\"\n");
                open.push((step, mode));
                continue;
            }
            let at = random.below(open.len());
            let (handle, mode) = open[at];
            let to = random.below(40);
            let action = match random.below(24) {
                0 => {
                    open.remove(at);
                    format!("fclose(h{handle})")
                }
                1 => format!("_unlink(\"{name}\")"),
                2 => format!("stata(\"write {name}=of stata {step}~\")"),
                3 | 4 => format!("out = out + strofreal(_fseek(h{handle}, {to}, -1)) + \";\""),
                5 | 6 => format!("out = out + strofreal(_fseek(h{handle}, 0, 1)) + \";\""),
                7 => format!("out = out + strofreal(ftell(h{handle})) + \";\""),
                8..12 if mode == "r" || mode == "rw" => {
                    format!("out = out + invtokens(_fget(h{handle})) + \";\"")
                }
                _ => format!("out = out + strofreal(_fput(h{handle}, \"step {step}\")) + \";\""),
            };
            source += &format!("if (h{handle} >= 0) {{\n    {action}\n}}\n");
        }
        source += "st_strscalar(\"out\", out)\n";
        KNOWS_NOTHING.set(true);
        let plain = run_in_memory(&source);
        KNOWS_NOTHING.set(false);
        let quick = run_in_memory(&source);
        assert_eq!(quick.0, plain.0, "{seed}\n{source}");
        assert_eq!(quick.1, plain.1, "{seed}\n{source}");
        assert!(quick.2 <= plain.2, "{seed}");
    }
}

#[test]
fn a_line_in_memory_does_not_cost_the_whole_file() {
    for mode in ["w", "a", "rw"] {
        let source = format!(
            "h = fopen(\"a.txt\", \"{mode}\")\ng = fopen(\"b.txt\", \"{mode}\")
for (i = 1; i <= 500; i++) {{\n    fput(h, \"ten bytes\")\n    fput(g, \"ten bytes\")\n}}
fclose(h)\nfclose(g)\n"
        );
        // Other tests run Stata commands at any time; then a line costs the file again.
        let least = (0..50).map(|_| {
            let (_, files, written) = run_in_memory(&source);
            for bytes in files.values() {
                assert_eq!(*bytes, b"ten bytes\n".repeat(500), "{mode}");
            }
            written
        });
        let least = least.min().unwrap();
        assert!(least < 200_000, "{mode}: {least} bytes for 10,000");
    }
}
