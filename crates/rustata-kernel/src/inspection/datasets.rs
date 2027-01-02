//! The data files that the do-files of a project read and write, as far as their text tells.

use std::path::{Component, Path};

use crate::commands::split_options;
use crate::runtime::control_flow::{find_outside_quotes, leading_word, split_condition};
use crate::runtime::macros::unquoted_elements;
use crate::runtime::source::{SourceCursor, SourceItem};
use crate::runtime::validate::{MACRO, behind_colon, mask_macros};
use crate::runtime::{peel_prefixes, split_by_prefix, split_command_word};

#[derive(Debug, Default)]
pub(super) struct NamedFiles {
    /// Names without macros, with the ending that the command adds.
    pub(super) read: Vec<String>,
    written: Vec<String>,
}

impl NamedFiles {
    /// Add the files that the do-file or program body `source` names.
    pub(super) fn add(&mut self, source: &str, semicolon: bool) {
        let mut cursor = SourceCursor::with_delimit("", source, semicolon);
        // What follows a syntax error isn't read.
        while let Ok(Some(item)) = cursor.next_item() {
            match item {
                SourceItem::Statement { text, .. } => {
                    let text = mask_macros(&text);
                    let command = without_prefixes(&text);
                    self.add_command(command);
                    if matches!(split_command_word(command).0, "inp" | "inpu" | "input") {
                        let rows = cursor.clone();
                        if cursor.skip_input_rows().is_err() {
                            cursor = rows;
                        }
                    }
                }
                SourceItem::DefineProgram(program) => {
                    let lines = program.lines.iter().map(|line| line.raw_source.as_str());
                    let body = lines.collect::<Vec<_>>().join("\n");
                    self.add(&body, program.delimit_semicolon);
                }
            }
        }
    }

    /// Add what `command`, without prefixes, names.
    fn add_command(&mut self, command: &str) {
        let (word, rest) = split_command_word(command);
        let ab = |full: &str, min: usize| word.len() >= min && full.starts_with(word);
        let (main, options) = split_options(rest);
        let names = elements(main);
        let behind_using = || {
            let at = find_outside_quotes(main, |at, byte| {
                byte == b'u'
                    && main[at..].starts_with("using")
                    && main[at + 5..].starts_with([' ', '\t', '\n', '"', '`'])
                    && (at == 0 || main.as_bytes()[at - 1].is_ascii_whitespace())
            })?;
            Some(elements(&main[at + 5..]))
        };
        // The name behind `using`, or the one behind `skip` other words.
        let one = |skip: usize| {
            let names = behind_using().unwrap_or_else(|| names[skip.min(names.len())..].to_vec());
            names.into_iter().take(1).collect::<Vec<_>>()
        };
        let many = || behind_using().unwrap_or_default();
        let sub = names.first().map_or("", String::as_str);
        let delimited = sub.len() > 4 && "delimited".starts_with(sub);
        let (is_read, files, ending) = match word {
            _ if ab("use", 1) => (true, one(0), "dta"),
            _ if ab("merge", 3) || ab("append", 3) || ab("describe", 1) => (true, many(), "dta"),
            "joinby" | "cross" => (true, many(), "dta"),
            "import" if delimited => (true, one(1), "csv"),
            "export" if delimited => (false, one(1), "csv"),
            "saveold" | "postfile" => (false, one(0), "dta"),
            _ if ab("save", 2) => (false, one(0), "dta"),
            "outsheet" | "outfile" | "esttab" | "estout" => (false, many(), ""),
            "file" if options.split_whitespace().any(|word| word.starts_with('w')) => {
                (false, many(), "")
            }
            // A file from the web may keep its name.
            "copy" if sub.contains("://") => (false, names.clone(), ""),
            "copy" => (false, names.iter().skip(1).cloned().collect(), ""),
            "bootstrap" | "jackknife" | "permute" | "rolling" | "simulate" | "statsby" => {
                let name = command.split_once("saving(").map_or("", |split| split.1);
                let name = name.split([',', ')']).next().unwrap_or("");
                (false, elements(name), "dta")
            }
            _ => return,
        };
        for name in files {
            // Windows authors write `\`.
            let mut name = name.replace('\\', "/");
            if !ending.is_empty() && Path::new(&name).extension().is_none() {
                name = format!("{name}.{ending}");
            }
            if !is_read {
                self.written.push(name);
            } else if !name.contains([':', '$', '~']) && !name.contains(MACRO) {
                self.read.push(name);
            }
        }
    }

    /// Whether some command writes a file of the name of `file`, in whatever folder. A macro in a
    /// name stands for any text; a name of nothing but macros says nothing.
    pub(super) fn writes(&self, file: &str) -> bool {
        let name = file.rsplit('/').next().unwrap_or("");
        self.written.iter().any(|written| {
            let written = written.rsplit('/').next().unwrap_or("");
            let text = written.rsplit_once('.').map_or(written, |(stem, _)| stem);
            let has_text = text.replace(MACRO, "").contains(char::is_alphanumeric);
            has_text && could_be(written, name)
        })
    }
}

/// `path` without the `..` and `.` at its start.
pub(super) fn inner_path(path: &Path) -> &Path {
    let mut parts = path.components();
    loop {
        let rest = parts.as_path();
        match parts.next() {
            Some(Component::ParentDir | Component::CurDir) => {}
            _ => return rest,
        }
    }
}

/// Whether `pattern` is `name` when each macro in it holds the right text.
fn could_be(pattern: &str, name: &str) -> bool {
    let Some((head, rest)) = pattern.split_once(MACRO) else {
        return pattern == name;
    };
    let (middle, tail) = rest.rsplit_once(MACRO).unwrap_or(("", rest));
    let Some(name) = name.strip_prefix(head) else {
        return false;
    };
    let Some(mut name) = name.strip_suffix(tail) else {
        return false;
    };
    // The first place that fits leaves the most for the parts behind it.
    middle.split(MACRO).all(|part| {
        let found = name.split_once(part);
        name = found.map_or(name, |(_, behind)| behind);
        found.is_some()
    })
}

fn elements(text: &str) -> Vec<String> {
    unquoted_elements(text).unwrap_or_default()
}

/// The command of a statement, behind its prefixes and conditions.
fn without_prefixes(mut text: &str) -> &str {
    loop {
        text = peel_prefixes(text.trim_start_matches(['{', '}', ' ']))
            .1
            .trim();
        let (word, tail) = leading_word(text);
        let command = match word {
            "if" => split_condition(tail.trim()).map(|split| split.1),
            "else" => Some(tail),
            "vers" | "versi" | "versio" | "version" | "frame" => behind_colon(word, tail),
            _ => split_by_prefix(text).ok().flatten().map(|split| split.1),
        };
        match command {
            Some(command) => text = command,
            None => return text,
        }
    }
}
