//! `webuse`: datasets from a web address that the user has chosen.
//!
//! Stata starts with the address of StataCorp's example datasets. They belong to StataCorp, so
//! Rustata has no address until `webuse set <address>` gives one.
//!
//! Black-box Stata 19.5, with a local server: `webuse set` and `webuse query` leave only
//! `r(prefix)`, which a mistake in what follows `set` does not touch; `webuse <name>` keeps `r()`.
//! The address outlives `clear all`. The dispatcher asks here last, so a program or an `.ado` file
//! of the user with this name runs instead.

use crate::commands::{
    ParsedOption, parse_options, split_options, split_quoted_tokens, unquote_stata_string,
};
use crate::session::{SessionError, StataSession};

/// Runs `webuse`; `false` if `word` is another command.
pub(crate) fn exec_webuse(
    session: &mut StataSession,
    word: &str,
    rest: &str,
) -> Result<bool, SessionError> {
    if word != "webuse" {
        return Ok(false);
    }
    // What follows `set` is an address to its end, also with a comma in it.
    let address = (rest.trim().strip_prefix("set"))
        .filter(|text| !text.starts_with(|ch: char| !ch.is_whitespace() && ch != ','));
    if let Some(address) = address {
        set_address(session, address)?;
        return Ok(true);
    }
    let (main, options) = split_options(rest);
    let options = parse_options(options)?;
    let mut words = main.split_whitespace();
    if words.next() == Some("query") {
        session.r_returns_mut().clear();
        if let Some(word) = words.next() {
            return Err(SessionError::runtime(101, format!("{word} not allowed")));
        }
        if let Some(option) = options.first() {
            return Err(SessionError::option_not_allowed(&option.raw_name));
        }
        show_address(session);
    } else {
        load(session, main, options)?;
    }
    Ok(true)
}

fn set_address(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let words = split_quoted_tokens(text)?;
    if let Some(word) = words.get(1) {
        return Err(SessionError::syntax(format!("{word} not allowed")));
    }
    let mut address = unquote_stata_string(words.first().map_or("", String::as_str))?;
    if !address.is_empty() {
        let schemes = ["http://", "https://", "ftp://"];
        if !schemes.iter().any(|scheme| address.starts_with(scheme)) {
            address.insert_str(0, "http://");
        }
        address.truncate(address.strip_suffix('/').unwrap_or(&address).len());
        crate::commands::pkg_mirror::refuse_statacorp(&address)?;
    }
    session.set_webuse_address(Some(address).filter(|address| !address.is_empty()));
    session.r_returns_mut().clear();
    show_address(session);
    Ok(())
}

fn show_address(session: &mut StataSession) {
    let Some(address) = session.webuse_address().map(str::to_string) else {
        session.write_output_line("webuse has no address. Set one with: webuse set <address>");
        return;
    };
    session.write_output_line(&format!("webuse opens datasets from {address}"));
    session.r_returns_mut().set_macro("prefix", address);
}

fn load(
    session: &mut StataSession,
    main: &str,
    options: Vec<ParsedOption>,
) -> Result<(), SessionError> {
    let name = one_file_name(main)?;
    let (mut clear, mut nolabel) = (false, false);
    for option in options {
        match option.raw_name.as_str() {
            "clear" if option.arg.is_none() && !clear => clear = true,
            "nol" | "nola" | "nolab" | "nolabe" | "nolabel" if option.arg.is_none() && !nolabel => {
                nolabel = true
            }
            other => return Err(SessionError::option_not_allowed(other)),
        }
    }
    let Some(address) = session.webuse_address() else {
        return Err(SessionError::runtime(
            199,
            "webuse has no address to open datasets from. Stata's example datasets belong to \
             StataCorp and are not included. Set an address of your own with webuse set <address>, \
             or give use the full one: use \"https://...\"",
        ));
    };
    let path = format!("{address}/{name}");
    crate::commands::io::use_file(session, path, clear, nolabel)
}

/// The name in `main`, which may hold nothing else. Black-box Stata 19.5, `webuse` and `sysuse`:
/// r(101) for a qualifier, a weight or `= exp`, r(198) for a second word.
pub(crate) fn one_file_name(main: &str) -> Result<String, SessionError> {
    let words = split_quoted_tokens(main)?;
    let first = words.first().map_or("", String::as_str);
    if !first.starts_with(['"', '`']) && first.contains('=') {
        return Err(SessionError::runtime(101, "= not allowed"));
    }
    if let Some(next) = words.get(1) {
        let is_qualifier = matches!(next.as_str(), "if" | "in")
            || ["if(", "in(", "[", "="]
                .iter()
                .any(|start| next.starts_with(start));
        let rc = if is_qualifier { 101 } else { 198 };
        return Err(SessionError::runtime(rc, format!("{next} not allowed")));
    }
    let name = unquote_stata_string(first)?;
    if name.is_empty() {
        return Err(SessionError::syntax("filename required"));
    }
    Ok(name)
}
