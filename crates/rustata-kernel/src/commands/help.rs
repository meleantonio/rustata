//! `help [topic]`: the help file of a package the user installed, or a short text of our own.
//!
//! Rustata has no help files of Stata and shows none: a command that comes with Stata gets our own
//! text whatever is on the ado path, and that path never leads into a Stata installation.
//!
//! Black-box Stata 19.5: `help`, its short forms, `chelp`, `whelp` and `man` return 0 whatever
//! follows, also for an unknown topic, and leave `r()` as it was. The dispatcher asks here last, so
//! a program or an `.ado` file of the user with one of these names runs instead, as it always did.
//! `ch` and `che` are on the list of built-in words and run such a file only once it is loaded.

use crate::commands::{split_options, unquote_stata_string};
use crate::runtime::ado_loader::{has_ado_on_path, read_text_on_ado_path};
use crate::runtime::ado_support::{KnownCommand, known_command};
use crate::session::StataSession;

const GUIDE: &str = "https://github.com/AIEconomist/rustata/blob/master/docs/coming-from-stata.md";
const PACKAGES: &str = "https://rustata.org/packages";
const STATA_HELP: &str = "https://www.stata.com/help.cgi";

/// Bytes of text and lines of `INCLUDE` that one help file may show. The longest are far shorter.
const MOST_TEXT: usize = 4 << 20;
const MOST_INCLUDES: usize = 100;

/// Whether `word` is `help`, one of its short forms or one of its other names.
pub(crate) fn handles(word: &str) -> bool {
    let names = "h he hel help ch che chel chelp whelp man";
    names.split(' ').any(|name| name == word)
}

/// Runs `word` if it is one of the names of `help`; `false` if it is not.
pub(crate) fn exec_help(session: &mut StataSession, word: &str, rest: &str) -> bool {
    if !handles(word) {
        return false;
    }
    let topic = topic(rest);
    let command = topic.split(' ').next().unwrap_or_default();
    let stem = command.len().saturating_sub("_postestimation".len());
    let command = match command.get(stem..) {
        Some(end) if end.eq_ignore_ascii_case("_postestimation") => &command[..stem],
        _ => command,
    };
    // Help files are found in lowercase too, so the lists are asked in lowercase.
    let lower = command.to_lowercase();
    let known = known_command(session, &lower);
    let from_stata = known.as_ref().is_some_and(|command| !command.community);
    if topic.is_empty() || from_stata || !show_help_file(session, &topic) {
        let text = own_text(session, &topic, command, known);
        session.write_output_text(&text);
    }
    true
}

/// The topic without quotes, options, the place in the file (`##marker`) and `.sthlp`.
fn topic(rest: &str) -> String {
    let main = split_options(rest).0.trim();
    let main = unquote_stata_string(main).unwrap_or_else(|_| main.to_string());
    let main = main.split(['#', '|']).next().unwrap_or_default().trim();
    let main = [".sthlp", ".hlp"]
        .iter()
        .find_map(|extension| main.strip_suffix(extension))
        .unwrap_or(main);
    main.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn own_text(
    session: &StataSession,
    topic: &str,
    command: &str,
    known: Option<KnownCommand<'_>>,
) -> String {
    if topic.is_empty() {
        return format!(
            "Rustata runs Stata do-files. It has no help files of its own.

  help regress      tells you whether Rustata has a command
  help <package>    shows the help file of a package you installed

Coming from Stata: {GUIDE}
Packages:          {PACKAGES}
Stata's own help:  {STATA_HELP}?contents
"
        );
    }
    let Some(KnownCommand {
        name,
        runs,
        community,
    }) = known
    else {
        if session.program(command).is_some() || has_ado_on_path(session, command) {
            return format!("{command} is a program without a help file.\n");
        }
        if topic.contains('(') {
            return format!(
                "Rustata has no help on functions. Stata's is here:\n  {STATA_HELP}?functions\n"
            );
        }
        return format!(
            "No help for \"{topic}\".
Rustata has no such command, and no help file has that name.
Is it in a package? Look here: {PACKAGES}
"
        );
    };
    match (runs, community) {
        (true, false) => format!(
            "{name} is available in Rustata.
Its syntax and options are Stata's, described here:
  {STATA_HELP}?{name}
An option that Rustata doesn't support stops with an error.
"
        ),
        (true, true) => format!(
            "{name} is available in Rustata, with nothing to install.
It comes from a community package, whose help file isn't included.
Packages: {PACKAGES}
"
        ),
        (false, false) => format!(
            "{name} is a Stata command that Rustata doesn't have yet.
How Rustata differs from Stata: {GUIDE}
"
        ),
        (false, true) => format!(
            "{name} comes from a community package. Rustata doesn't include it.
Packages: {PACKAGES}
"
        ),
    }
}

/// Shows `<topic>.sthlp` or `<topic>.hlp` from the ado path; `false` if there is neither.
fn show_help_file(session: &mut StataSession, topic: &str) -> bool {
    // `regress postestimation` is in `regress_postestimation.sthlp`. A folder is not a topic.
    let name = topic.replace(' ', "_");
    if name.starts_with('.') || name.contains(['/', '\\', ':', '\0']) {
        return false;
    }
    let lower = name.to_lowercase();
    let found = [&name, &lower].into_iter().find_map(|name| {
        ["sthlp", "hlp"]
            .iter()
            .find_map(|extension| read_text_on_ado_path(session, &format!("{name}.{extension}")))
    });
    let Some((path, bytes)) = found else {
        return false;
    };
    let Some(bytes) = bytes else {
        session.write_output_line(&format!("{} may not be read here.", path.display()));
        return true;
    };
    let text = decode(&bytes);
    if !text.contains("{smcl}") {
        let text = before_smcl(&text);
        session.write_output_text(&text);
        return true;
    }
    let mut smcl = String::with_capacity(text.len());
    let mut columns = Columns {
        second: 26,
        cut: false,
    };
    let mut includes = 0;
    for line in text.lines() {
        match line.strip_prefix("INCLUDE help ") {
            None => columns.push_line(line, &mut smcl),
            Some(_) if includes == MOST_INCLUDES => {}
            Some(part) => {
                includes += 1;
                let file = format!("{}.ihlp", part.trim());
                let included = (!file.contains(['/', '\\']))
                    .then(|| read_text_on_ado_path(session, &file)?.1)
                    .flatten();
                for line in decode(&included.unwrap_or_default()).lines() {
                    columns.push_line(line, &mut smcl);
                }
            }
        }
        if columns.cut {
            break;
        }
    }
    if columns.cut {
        smcl.push_str("{smcl}\n(This help file is too long to show in full.)\n");
    }
    // The last line ends what the file may have left open.
    smcl.push_str("{smcl}\n");
    session.write_smcl(&smcl, false);
    true
}

/// The text of a help file without what a terminal would obey. Old files are not in UTF-8.
fn decode(bytes: &[u8]) -> String {
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text.trim_start_matches('\u{FEFF}').to_string(),
        Err(_) => crate::dataset::dta_io::decode_cp1252(bytes),
    };
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    text.replace(|ch: char| ch.is_control() && !matches!(ch, '\n' | '\t'), "")
}

/// Help files older than SMCL: `^text^` is bold, and `.-` draws a line.
fn before_smcl(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        if line.trim_end() == ".-" {
            out.push_str(&"-".repeat(78));
        } else {
            out.push_str(&line.replace('^', ""));
        }
        out.push('\n');
    }
    out
}

/// Turns the directives that only the Viewer knows into the ones that `display` knows. They are
/// described in the Programming Reference Manual, under `smcl`.
struct Columns {
    /// Where the description in a table of options starts.
    second: usize,
    /// Whether the file was too long to show in full.
    cut: bool,
}

impl Columns {
    fn push_line(&mut self, line: &str, out: &mut String) {
        if out.len() + line.len() > MOST_TEXT {
            self.cut = true;
            return;
        }
        let shown = if is_nested_too_deep(line) {
            line.replace(['{', '}'], "")
        } else {
            without_control_codes(&self.translate(line))
        };
        // A line that held nothing but settings of the Viewer leaves none.
        if !shown.is_empty() || line.is_empty() {
            out.push_str(&shown);
            out.push('\n');
        }
    }

    fn translate(&mut self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(open) = rest.find('{') {
            out.push_str(&rest[..open]);
            let Some(close) = closing_brace(&rest[open..]) else {
                rest = &rest[open..];
                break;
            };
            let inner = &rest[open + 1..open + close];
            match self.directive(inner) {
                Some(shown) => out.push_str(&shown),
                None => {
                    let shown = self.translate(inner);
                    out.push_str(&format!("{{{shown}}}"));
                }
            }
            rest = &rest[open + close + 1..];
        }
        out.push_str(rest);
        out
    }

    /// What replaces `{inner}`; `None` leaves it to `display`.
    fn directive(&mut self, inner: &str) -> Option<String> {
        let inner = inner.trim_start_matches(' ');
        let end = inner.find([' ', ':']).unwrap_or(inner.len());
        let (name, rest) = inner.split_at(end);
        let (args, body) = rest.split_once(':').unwrap_or((rest, ""));
        let args = args.trim();
        let number = |at: usize| args.split_whitespace().nth(at)?.parse::<usize>().ok();
        let text = match name {
            "marker" | "viewerjumpto" | "vieweralsosee" | "viewerdialog" | "p2colreset"
            | "asis" => String::new(),
            "synoptset" => {
                self.second = number(0).unwrap_or(20).min(40) + 6;
                String::new()
            }
            "p2colset" => {
                self.second = number(2).map_or(self.second, |column| column.min(46));
                String::new()
            }
            "synopthdr" => {
                let title = if body.is_empty() { "options" } else { body };
                let gap = " ".repeat(self.second.saturating_sub(4 + title.len()).max(2));
                format!("    {title}{gap}Description\n{{hline}}")
            }
            "synoptline" | "p2line" => "{hline}".to_string(),
            "syntab" | "dlgtab" => format!("  {}", self.translate(body)),
            "synopt" | "p2col" | "p2coldent" => {
                let second = number(2).map_or(self.second, |column| column.min(46));
                let label = bare_text(&self.translate(body));
                let gap = second.saturating_sub(4 + label.chars().count()).max(2);
                format!("{{p 4 {second} 2}}{{bind:{label}}}{{space {gap}}}")
            }
            "opth" => {
                let option = rest.trim().trim_matches('"');
                let (option, value) = option.split_once('(').unwrap_or((option, ""));
                let value = value.split_once(':').map_or(value, |(_, shown)| shown);
                let open = if value.is_empty() { "" } else { "(" };
                format!("{}{open}{value}", option.replace(':', ""))
            }
            "manhelp" | "manhelpi" => {
                let (entry, manual) = args.split_once(' ')?;
                let shown = if body.is_empty() { entry } else { body };
                format!("[{}] {shown}", manual.trim())
            }
            "manlink" | "manlinki" => {
                let (manual, entry) = args.split_once(' ')?;
                format!("[{manual}] {entry}")
            }
            "mansection" | "manpage" | "findalias" if body.is_empty() => args.to_string(),
            "mansection" | "manpage" => self.translate(body),
            "ifin" => "[if] [in]".to_string(),
            "weight" => "[weight]".to_string(),
            "dtype" => "[type]".to_string(),
            _ if rest.is_empty() && (name.contains("var") || name == "anything") => {
                name.to_string()
            }
            _ => {
                name.strip_suffix("_d").filter(|_| !body.is_empty())?;
                self.translate(body)
            }
        };
        Some(text)
    }
}

/// Takes out `{c 27}` and the like, which would print a character that a terminal obeys.
/// Colons are passed over because `{opt}` and `{cmdab}` take them out later. `{it:}` shows nothing,
/// and keeps what stood on both sides from making a new code.
fn without_control_codes(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        rest = &rest[open + 1..];
        let end = rest.find(['{', '}']).unwrap_or(rest.len());
        let inner = rest[..end].replace(':', "");
        let code = inner.trim().strip_prefix('c').map(|code| {
            let code = code.strip_prefix("har").unwrap_or(code).trim();
            crate::session::smcl_character(code)
        });
        let shown = code.flatten();
        if rest[end..].starts_with('}') && shown.is_some_and(char::is_control) {
            rest = &rest[end + 1..];
            out.push_str("{it:}");
        } else {
            out.push('{');
        }
    }
    out + rest
}

/// Whether directives stand in one another deeper than a help file needs. Each level is a call.
fn is_nested_too_deep(line: &str) -> bool {
    let mut depth = 0usize;
    line.bytes().any(|byte| {
        match byte {
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        depth > 50
    })
}

/// The position of the brace that closes the one `text` starts with.
fn closing_brace(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    text.bytes().position(|byte| {
        match byte {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        depth == 0
    })
}

/// The text inside the directives that are left in the label of an option.
fn bare_text(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    let mut rest = label;
    while let Some(open) = rest.find('{') {
        let Some(close) = closing_brace(&rest[open..]) else {
            break;
        };
        let (directive, inner) = (&rest[open..=open + close], &rest[open + 1..open + close]);
        out.push_str(&rest[..open]);
        rest = &rest[open + close + 1..];
        let end = inner.find([' ', ':']).unwrap_or(inner.len());
        let (name, text) = inner.split_at(end);
        match name {
            "opt" => {
                let option = text.trim();
                let value = option.find('(').unwrap_or(option.len());
                out.push_str(&bare_text(&option[..value].replace(':', "")));
                out.push_str(&bare_text(&option[value..]));
            }
            "cmdab" => out.push_str(&bare_text(&text.replace(':', ""))),
            "c" | "char" => out.push_str(directive),
            _ => out.push_str(&bare_text(text.split_once(':').unwrap_or_default().1)),
        }
    }
    out + rest
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> (tempfile::TempDir, StataSession) {
        let folder = tempfile::tempdir().unwrap();
        let session = StataSession::new(folder.path());
        (folder, session)
    }

    fn help(session: &mut StataSession, line: &str) -> String {
        session.run_script(line).unwrap();
        session.take_output()
    }

    const PACKAGE: &str = "{smcl}\n{* *! version 1.0}{...}\n\
        {vieweralsosee \"x\" \"help x\"}{...}\n{viewerjumpto \"Syntax\" \"mypkg##syntax\"}\n\
        {title:Title}\n\n{phang}\n{bf:mypkg} {hline 2} Trims {it:values}\n\n{marker syntax}{...}\n\
        {p 8 17 2}\n{cmdab:my:pkg} {varlist} {ifin} {weight} [{cmd:,} {it:options}]\n\n\
        {synoptset 20 tabbed}{...}\n{synopthdr}\n{synoptline}\n{syntab:Main}\n\
        {synopt:{opt cut:s(# #)}}lowest and highest percentile{p_end}\n\
        {synopt:{opth by(varlist:groups)}}one group at a time{p_end}\n{synoptline}\n\n\
        {pstd}Try {stata \"erase precious.txt\":this}, or see {helpb regress} and {manhelp sort D}.\n";

    #[test]
    fn a_package_shows_its_help_file() {
        let (folder, mut session) = session();
        for (file, text) in [
            ("plus/m/mypkg.sthlp", PACKAGE),
            ("plus/m/mypkg.hlp", "the old file"),
            ("personal/mine.hlp", "^mine^ sorts\n.-\n"),
            (
                "here.sthlp",
                "{smcl}\n{it:{dlgtab:Here}}\nINCLUDE help part\n",
            ),
            ("part.ihlp", "{cmd:a part}\n"),
            ("zz_words.sthlp", "{smcl}\nseveral words\n"),
            ("precious.txt", "kept"),
        ] {
            let path = folder.path().join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        session
            .run_script("sysdir set PLUS plus\nsysdir set PERSONAL personal\n")
            .unwrap();
        session.take_output();

        let shown = help(&mut session, "help mypkg");
        for text in [
            "Title\n-----\n",
            "    mypkg -- Trims values\n",
            "        mypkg varlist [if] [in] [weight] [, options]\n",
            "    options               Description\n",
            "  Main\n",
            "    cuts(# #)             lowest and highest percentile\n",
            "    by(groups)            one group at a time\n",
            "    Try this, or see regress and [D] sort.\n",
        ] {
            assert!(shown.contains(text), "{text:?} in\n{shown}");
        }
        assert!(!shown.contains(['{', '}']), "{shown}");
        assert!(folder.path().join("precious.txt").is_file());
        let same = "h mypkg|help \"mypkg\"|help mypkg##syntax|chelp mypkg.sthlp|help MYPKG, nonew";
        for line in same.split('|') {
            assert_eq!(help(&mut session, line), shown, "{line}");
        }
        let line = "-".repeat(78);
        let mine = format!("mine sorts\n{line}\n");
        assert_eq!(help(&mut session, "help mine"), mine);
        assert_eq!(help(&mut session, "help here"), "  Here\na part\n");
        assert_eq!(help(&mut session, "help zz words"), "several words\n");
        // What the file left open does not reach the next command.
        assert_eq!(help(&mut session, "display \"{bf:x}\""), "x\n");
    }

    #[test]
    fn a_help_file_cannot_steer_the_terminal() {
        let (folder, mut session) = session();
        let text = b"{smcl}\r\ncaf\xe9 \x1b]0;title\x07 end\r\n";
        std::fs::write(folder.path().join("odd.sthlp"), text).unwrap();
        assert_eq!(help(&mut session, "help odd"), "caf\u{e9} ]0;title end\n");
        let codes = "{c 27}[1m|{ char 0x1b}|{bf:{c 7}|{opt {c :27}}|{c 1:44}|{c {opth 27}}|{c {c 7}27}|{c 0x9d}\
            |{findalias {c 27}}|{synopt:{c 27}}|{c 65}|{c 150}{c 0x80}|{char 129}";
        let text = format!("{{smcl}}\n{}\n", codes.replace('|', "\n"));
        std::fs::write(folder.path().join("codes.sthlp"), text).unwrap();
        let shown = help(&mut session, "help codes");
        assert!(!shown.contains(|ch: char| ch.is_control() && ch != '\n'));
        assert!(shown.contains("A –€\n"), "{shown}");
        std::fs::write(folder.path().join("part.ihlp"), "long ".repeat(100_000)).unwrap();
        let text = format!("{{smcl}}\n{}", "INCLUDE help part\n".repeat(1000));
        std::fs::write(folder.path().join("zzmore.sthlp"), text).unwrap();
        let shown = help(&mut session, "help zzmore");
        assert!(shown.len() < 5_000_000 && shown.ends_with("too long to show in full.)\n"));
        let text = "{smcl}\n{asis}\n{pstd}{opt a {b\n{synopt:x";
        std::fs::write(folder.path().join("open.sthlp"), text).unwrap();
        help(&mut session, "help open");
        let deep = "{synopt:".repeat(100_000) + "x" + &"}".repeat(100_000);
        let long = format!("{{synopt:{}}}", "{it:y}".repeat(100_000));
        let text = format!("{{smcl}}\n{deep}\n{long}\n");
        std::fs::write(folder.path().join("deep.sthlp"), text).unwrap();
        assert!(help(&mut session, "help deep").contains("yyyy"));
        assert_eq!(help(&mut session, "display \"{bf:x}\""), "x\n");
    }

    #[test]
    fn commands_get_a_text_of_our_own() {
        let (folder, mut session) = session();
        // Not even a file on the ado path stands in for the help of Stata.
        for file in ["regress.sthlp", "dsge.sthlp"] {
            std::fs::write(folder.path().join(file), "{smcl}\nnot ours\n").unwrap();
        }
        let topics = "\
            help = Rustata runs Stata do-files.
            help regress = regress is available in Rustata.
            help reg = regress is available in Rustata.
            help regress postestimation = regress is available in Rustata.
            help regress_postestimation = regress is available in Rustata.
            help REGRESS_POSTESTIMATION = regress is available in Rustata.
            help exp = export is available in Rustata.
            help impor = import is available in Rustata.
            help webuse = webuse is available in Rustata.
            help quietly = quietly is available in Rustata.
            help foreach = foreach is available in Rustata.
            help help = help is available in Rustata.
            help browse = browse is available in Rustata.
            help cp = cp is available in Rustata.
            help dsge = dsge is a Stata command that Rustata doesn't have yet.
            help adoupdate = adoupdate is a Stata command that Rustata doesn't have yet.
            help reghdfe = reghdfe is available in Rustata, with nothing to install.
            help csdid = csdid comes from a community package. Rustata doesn't include it.
            help gquantiles = gquantiles comes from a community package.
            help strlen() = Rustata has no help on functions.
            help REGHDFE = reghdfe is available in Rustata, with nothing to install.
            help GQUANTILES = gquantiles comes from a community package.
            help DSGE = dsge is a Stata command that Rustata doesn't have yet.
            help . = No help for \".\".
            help area = No help for \"area\".
            help nosuchtopic = No help for \"nosuchtopic\".
            help ../regress = No help for \"../regress\".
            help Stata Journal = No help for \"Stata Journal\".";
        for topic in topics.lines() {
            let (line, text) = topic.split_once(" = ").unwrap();
            let shown = help(&mut session, line);
            assert!(shown.starts_with(text), "{line}: {shown}");
        }
        assert_eq!(help(&mut session, "quietly help"), "");
        let program = "program mytool\nend\nhelp mytool";
        assert!(
            help(&mut session, program).starts_with("mytool is a program without a help file.")
        );
        // A package may bring the help of a community command that runs natively.
        std::fs::write(folder.path().join("reghdfe.sthlp"), "{smcl}\nthe package\n").unwrap();
        assert_eq!(help(&mut session, "help reghdfe"), "the package\n");
    }

    #[test]
    fn a_program_or_an_ado_file_of_that_name_runs_instead() {
        for word in ["help", "h", "man"] {
            let (folder, mut session) = session();
            let program = format!("program {word}\n display \"mine `0'\"\nend\n");
            session.run_script(&program).unwrap();
            assert_eq!(help(&mut session, &format!("{word} a b")), "mine a b\n");
            session.run_script(&format!("program drop {word}")).unwrap();
            std::fs::write(folder.path().join(format!("{word}.ado")), program).unwrap();
            assert_eq!(help(&mut session, &format!("{word} c")), "mine c\n");
        }
    }

    #[cfg(unix)]
    #[test]
    fn no_help_file_is_read_from_a_stata_installation() {
        let (folder, mut session) = session();
        let stata = folder.path().join("stata19");
        std::fs::create_dir_all(stata.join("ado/base/z")).unwrap();
        for file in ["stata.lic", "ado/base/z/zztopic.sthlp", "zztopic.sthlp"] {
            std::fs::write(stata.join(file), "{smcl}\nsecret\n").unwrap();
        }
        let link = folder.path().join("zztopic.sthlp");
        std::os::unix::fs::symlink(stata.join("zztopic.sthlp"), link).unwrap();
        std::os::unix::fs::symlink(stata.join("ado/base/z"), folder.path().join("z")).unwrap();
        let paths = "adopath + stata19\nadopath + stata19/ado/base\nadopath + stata19/ado/base/z";
        session.run_script(paths).unwrap();
        session.take_output();
        assert!(help(&mut session, "help zztopic").starts_with("No help for \"zztopic\"."));
    }

    #[test]
    fn the_browser_version_has_help_too() {
        let mut session = StataSession::with_memory_fs("test", crate::session::MemoryFs::new());
        assert!(help(&mut session, "help").starts_with("Rustata runs"));
        assert!(help(&mut session, "help nosuch").starts_with("No help for"));
        let file = "file open f using mine.sthlp, write text\nfile write f \"{smcl}\" _n \"{bf:my} file\" _n\nfile close f\nhelp mine";
        assert!(help(&mut session, file).ends_with("my file\n"));
    }
}
