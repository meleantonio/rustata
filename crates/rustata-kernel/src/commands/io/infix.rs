//! `infix`: fixed-format text whose columns the command or a dictionary names.

use super::{
    DictColumn, PathAccess, RawLayout, SessionError, StataDataset, StataSession, StataStorageType,
    new_range, parse_options, read_raw_file, split_options, split_quoted_tokens,
    unquote_stata_string,
};

/// `infix specifications using file [if] [in] [, clear using(file)]`, and with a dictionary
/// `infix using file ...`. The rules are those of black-box Stata 19.5.
pub fn exec_infix(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, raw_options) = split_options(rest);
    let options = parse_options(raw_options)?;
    let clear = options.iter().any(|opt| opt.raw_name == "clear");
    if clear {
        // The value labels stay.
        let mut empty = StataDataset::new();
        empty.set_value_labels(session.dataset().shared_value_labels());
        empty.mark_clean();
        session.exchange_dataset(empty);
    } else if session.dataset().n_obs() > 0 || session.dataset().n_vars() > 0 {
        let message = "you must start with an empty dataset";
        return Err(SessionError::runtime(18, message));
    }
    let mut data_file = None;
    for opt in &options {
        match (opt.raw_name.as_str(), opt.arg.as_deref()) {
            ("clear", None) => {}
            ("using", Some(file)) => data_file = Some(unquote_stata_string(file.trim())?),
            (other, _) => return Err(SessionError::option_not_allowed(other)),
        }
    }
    let (body, if_expr, in_range) = crate::commands::extract_if_in(main)?;
    let tokens = split_quoted_tokens(&body)?;
    let using = tokens.iter().position(|token| token == "using");
    let Some(using) = using.filter(|at| at + 1 < tokens.len()) else {
        let rc = if tokens.is_empty() { 614 } else { 100 };
        return Err(SessionError::runtime(rc, "using required"));
    };
    if let Some(extra) = tokens.get(using + 2) {
        let rc = if using > 0 { 198 } else { 101 };
        return Err(SessionError::runtime(rc, format!("{extra} not allowed")));
    }
    let named = unquote_stata_string(&tokens[using + 1])?;
    let mut layout = RawLayout {
        missing_rc: 601,
        is_dict_mode: true,
        ..RawLayout::default()
    };
    if using > 0 {
        parse_specifications(&tokens[..using].join(" "), &mut layout)?;
        layout.data_file = data_file.unwrap_or(named);
    } else {
        let mut path = session.lexical_path(&named);
        if path.extension().is_none() {
            path.set_extension("dct");
        }
        let path = session.authorize_path(&path, PathAccess::Read)?;
        let text = session.fs_read_bytes(&path).map_err(|_| {
            SessionError::runtime(601, format!("file {} not found", path.display()))
        })?;
        let (specifications, own_file, first_line) = parse_dictionary(&text)?;
        parse_specifications(&specifications, &mut layout)?;
        layout.dict_parent = path.parent().map(std::path::Path::to_path_buf);
        layout.missing_rc = 614;
        match data_file.or(own_file) {
            Some(file) => layout.data_file = file,
            // The data stand behind the dictionary.
            None => {
                layout.first_line = layout.first_line.max(1) + first_line;
                layout.data_file = path.display().to_string();
            }
        }
    }
    read_raw_file(session, layout, if_expr.as_deref(), in_range)
}

/// The specifications between the braces of `infix dictionary [using file] { ... }`, the file it
/// names, and the number of lines up to the closing brace.
fn parse_dictionary(text: &[u8]) -> Result<(String, Option<String>, usize), SessionError> {
    let invalid = || SessionError::runtime(613, "file does not contain dictionary");
    let text = String::from_utf8_lossy(text);
    let (header, body) = text.split_once('{').ok_or_else(invalid)?;
    let header_lines = header.matches('\n').count();
    let header = split_quoted_tokens(header)?;
    let own_file = match header.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["infix", "dictionary"] => None,
        ["infix", "dictionary", "using", file] => Some(unquote_stata_string(file)?),
        _ => return Err(invalid()),
    };
    let mut specifications = String::new();
    let mut read = Vec::new();
    for (at, line) in body.lines().enumerate() {
        // `*` starts a comment where a specification could start, but not within a list of names.
        let before = read.len();
        let comment = line.match_indices('*').find(|(at, _)| {
            read.truncate(before);
            read.extend(words(&line[..*at]));
            ends_specification(&read)
        });
        let has_comment = comment.is_some();
        let line = &line[..comment.map_or(line.len(), |(at, _)| at)];
        read.truncate(before);
        read.extend(words(line));
        let end = line.find('}');
        specifications += &line[..end.unwrap_or(line.len())];
        specifications.push(' ');
        if end.is_some() {
            return Ok((specifications, own_file, header_lines + at + 1));
        }
        // A comment also ends the specification before it.
        if has_comment {
            read.push(SPECIFICATION_END);
            specifications.push_str(SPECIFICATION_END);
            specifications.push(' ');
        }
    }
    Err(invalid())
}

/// Stands for a comment: no specification goes on behind it.
const SPECIFICATION_END: &str = "*";

/// Whether a new specification can start behind `words`: they end with a column, `/`, `:`, or a
/// number and `lines` or `first`, where that number is no column of a variable.
fn ends_specification(words: &[&str]) -> bool {
    let is_number = |word: &str| word.bytes().all(|b| b.is_ascii_digit());
    match words {
        [before @ .., count, word] if is_number(count) && is_line_word(word) => {
            ends_specification(before)
        }
        [.., word] => matches!(*word, "/" | ":" | SPECIFICATION_END) || is_number(word),
        [] => true,
    }
}

/// The words of a specification, with `-`, `/` and `:` as words of their own.
fn words(text: &str) -> Vec<&str> {
    let mut words = Vec::new();
    for mut chunk in text.split_whitespace() {
        while let Some(at) = chunk.find(['-', '/', ':']) {
            words.extend(
                [&chunk[..at], &chunk[at..=at]]
                    .into_iter()
                    .filter(|w| !w.is_empty()),
            );
            chunk = &chunk[at + 1..];
        }
        words.extend(Some(chunk).filter(|word| !word.is_empty()));
    }
    words
}

/// Whether `word` can follow a number of lines.
fn is_line_word(word: &str) -> bool {
    word == "lines" || word.len() >= 5 && "firstlineoffile".starts_with(word)
}

/// `# firstlineoffile`, `# lines`, `#:`, `/`, and `[type] names #[-#]`.
fn parse_specifications(text: &str, layout: &mut RawLayout) -> Result<(), SessionError> {
    let invalid = |what: &str| SessionError::runtime(614, format!("invalid specification {what}"));
    let count = |word: &str| {
        let is_number = !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit());
        is_number.then(|| word.parse::<usize>().ok().filter(|&n| n > 0))
    };
    let words = words(text);
    let word = |at: usize| words.get(at).copied().unwrap_or_default();
    let (mut lines, mut line, mut last_line) = (None, 0, 0);
    let mut at = 0;
    while at < words.len() {
        if word(at) == SPECIFICATION_END {
            at += 1;
        } else if word(at) == "/" {
            line += 1;
            last_line = last_line.max(line);
            at += 1;
        } else if let Some(n) = count(word(at)) {
            let n = n.ok_or_else(|| invalid(word(at)))?;
            match word(at + 1) {
                ":" => line = n - 1,
                "lines" => lines = Some(n),
                name if is_line_word(name) => layout.first_line = n,
                _ => return Err(invalid(word(at))),
            }
            // A line without a variable counts too.
            last_line = last_line.max(line);
            at += 2;
        } else {
            let storage = match word(at) {
                "str" => Some(StataStorageType::Str(1)),
                name => StataStorageType::parse(name)
                    .filter(|_| name == "strL" || name == name.to_lowercase()),
            };
            at += usize::from(storage.is_some());
            let mut names = Vec::new();
            while at < words.len() && count(word(at)).is_none() {
                let (first, last) = (word(at), word(at + 2));
                if !crate::commands::is_valid_stata_varname(first) {
                    return Err(SessionError::syntax(format!("invalid name {first}")));
                }
                if word(at + 1) == "-" {
                    let one = Some(vec![first.to_string()]);
                    let one = one.filter(|_| first == last && first.ends_with(char::is_numeric));
                    let range = one.or_else(|| new_range(&format!("{first}-{last}")));
                    names.extend(range.ok_or_else(|| invalid(first))?);
                    at += 3;
                } else {
                    names.push(first.to_string());
                    at += 1;
                }
            }
            if at == words.len() {
                return Err(SessionError::syntax("columns required"));
            }
            let from = count(word(at)).flatten().ok_or_else(|| invalid(word(at)))?;
            at += 1;
            let mut to = from;
            if word(at) == "-" {
                to = count(word(at + 1)).flatten().ok_or_else(|| invalid("-"))?;
                at += 2;
            }
            // Several names share the columns in equal parts.
            if names.is_empty() || to < from || !(to - from + 1).is_multiple_of(names.len()) {
                return Err(invalid(word(at - 1)));
            }
            let width = (to - from + 1) / names.len();
            let is_string = storage.is_some_and(|kind| kind.is_string());
            // A string is as wide as its columns, and a number of one digit is a byte.
            let storage = match storage {
                Some(StataStorageType::StrL) => StataStorageType::StrL,
                Some(_) if is_string && width > 2045 => StataStorageType::StrL,
                Some(_) if is_string => StataStorageType::Str(width as u16),
                _ if width == 1 => StataStorageType::Byte,
                Some(kind) => kind,
                None => StataStorageType::Float,
            };
            for (i, name) in names.into_iter().enumerate() {
                layout.cols.push(DictColumn {
                    start_col: Some(from + i * width),
                    skip_chars: 0,
                    width: Some(width),
                    decimals: None,
                    is_string,
                    storage,
                    name,
                    vallab: None,
                    label: None,
                    line,
                });
            }
        }
    }
    layout.lines_per_obs = lines.unwrap_or(last_line + 1);
    if last_line >= layout.lines_per_obs {
        return Err(invalid("lines"));
    }
    if layout.cols.is_empty() {
        return Err(invalid("without variables"));
    }
    Ok(())
}
