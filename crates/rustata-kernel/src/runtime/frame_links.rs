//! The keys behind `frlink` and `frget`: which row of the other frame belongs to a row of this one.
//!
//! A link remembers the key of every row of the other frame, as texts in a characteristic, and a
//! signature of these keys that does not depend on their order. `frget` learns from them whether the
//! other frame still has the same keys, and where their rows are now. As long as nobody has touched
//! the cells of the keys, their tokens say so, and no text is needed.

use std::cell::{OnceCell, RefCell};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write as _;

use crate::commands::{is_valid_stata_name_syntax, resolve_varlist};
use crate::dataset::{ColumnData, StataDataset, StataNum, StataVariable};
use crate::session::{SessionError, StataMissing};

/// The variables of the other frame that `frget` copies for `list`, and those of the list that it
/// leaves out.
///
/// Black-box Stata 19.5: left out are the ones in `exclude`, then the match variables `keys`, then all
/// names that start with `_`, whether the list names them or only a pattern does.
pub(super) fn wanted(
    other: &StataDataset,
    list: &str,
    exclude: &str,
    keys: &[String],
) -> Result<(Vec<String>, Vec<String>), SessionError> {
    let mut wanted = resolve_varlist(other, list, false)?;
    let asked_out = match exclude.is_empty() {
        true => Vec::new(),
        false => resolve_varlist(other, exclude, false)?,
    };
    let mut left_out = Vec::new();
    let reasons: [&dyn Fn(&String) -> bool; 3] = [
        &|name| asked_out.contains(name),
        &|name| keys.contains(name),
        &|name| name.starts_with('_'),
    ];
    for is_out in reasons {
        let (out, kept): (Vec<String>, _) = wanted.into_iter().partition(is_out);
        left_out.extend(out);
        wanted = kept;
    }
    Ok((wanted, left_out))
}

/// The pairs of `newvar = oldvar [...]` with the old names in full. Here nothing is left out.
pub(super) fn named_pairs(
    other: &StataDataset,
    items: Vec<(String, Option<String>)>,
) -> Result<Vec<(String, String)>, SessionError> {
    let pair = |(new, old): (String, Option<String>)| {
        let old = old.filter(|old| old != "_all" && is_valid_stata_name_syntax(old));
        let old = old.ok_or_else(|| {
            SessionError::syntax("frget expects a varlist, or only newvar = oldvar")
        })?;
        match resolve_varlist(other, &old, false)?.as_slice() {
            [name] => Ok((new, name.clone())),
            _ => Err(SessionError::runtime(111, format!("{old} not found"))),
        }
    };
    items.into_iter().map(pair).collect()
}

/// The keys of all rows of a frame, as a link remembers them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FrameKeys {
    /// The number of rows and a hash of their keys in the order of the texts: the same for the same
    /// keys in another order of the rows.
    pub(super) signature: String,
    /// For each row the texts of its key, as JSON.
    pub(super) texts: String,
}

/// The cells of one variable of a key, made ready to be compared and written as texts.
///
/// The text of a cell is `N:` with the bits of a number, `M:` with the name of a missing value, `S:`
/// with a text, or `B:` with the bytes of a text that is not UTF-8. All orders here are the orders
/// of these texts.
enum Part<'a> {
    /// The place of a missing value in the order of their names, or the bits of a number, which
    /// come behind them.
    Numbers(Vec<u64>),
    Texts(Vec<(bool, &'a [u8])>),
}

const FIRST_NUMBER: u64 = 32;

/// The texts of the missing values, in their order.
fn names_of_missing() -> [String; 27] {
    missing_by_name().map(|missing| format!("M:{missing:?}"))
}

/// The missing values in the order of their names.
fn missing_by_name() -> [StataMissing; 27] {
    let mut all = StataMissing::ALL;
    all.sort_by_key(|missing| format!("{missing:?}"));
    all
}

impl<'a> Part<'a> {
    fn new(data: &'a ColumnData, rows: usize) -> Self {
        if data.storage_type().is_string() {
            let text = |row| {
                let bytes = data.str_bytes_at(row).unwrap_or_default();
                (std::str::from_utf8(bytes).is_ok(), bytes)
            };
            return Self::Texts((0..rows).map(text).collect());
        }
        let mut places = [0; 27];
        for (place, missing) in (0..).zip(missing_by_name()) {
            places[missing.index()] = place;
        }
        let number = |row| match data.get_num(row) {
            // The sum turns -0 into 0.
            Some(StataNum::Finite(x)) => FIRST_NUMBER + (x + 0.0).to_bits(),
            Some(StataNum::Missing(missing)) => places[missing.index()],
            None => places[StataMissing::Dot.index()],
        };
        Self::Numbers((0..rows).map(number).collect())
    }

    /// The beginning of a cell as a number: cells with different ones are in the same order.
    fn beginning(&self, row: usize) -> u64 {
        match self {
            Self::Numbers(numbers) => numbers[row],
            Self::Texts(texts) => {
                let (is_utf8, bytes) = texts[row];
                let mut first = [0; 8];
                first[0] = u8::from(is_utf8);
                let taken = bytes.len().min(7);
                first[1..=taken].copy_from_slice(&bytes[..taken]);
                u64::from_be_bytes(first)
            }
        }
    }

    fn compare(&self, a: usize, b: usize) -> Ordering {
        match self {
            Self::Numbers(numbers) => numbers[a].cmp(&numbers[b]),
            Self::Texts(texts) => texts[a].cmp(&texts[b]),
        }
    }

    /// Writes the text of a cell into the empty `out`.
    fn write(&self, row: usize, names: &[String; 27], out: &mut String) {
        match self {
            Self::Numbers(numbers) => match numbers[row].checked_sub(FIRST_NUMBER) {
                Some(bits) => {
                    out.push_str("N:");
                    push_hex(&bits.to_be_bytes(), out);
                }
                None => out.push_str(&names[numbers[row] as usize]),
            },
            Self::Texts(texts) => match std::str::from_utf8(texts[row].1) {
                Ok(text) => {
                    out.push_str("S:");
                    out.push_str(text);
                }
                Err(_) => {
                    out.push_str("B:");
                    push_hex(texts[row].1, out);
                }
            },
        }
    }
}

fn push_hex(bytes: &[u8], out: &mut String) {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 15)]));
    }
}

/// Appends `text` as a JSON string.
fn push_json(text: &str, out: &mut String) {
    let is_plain = |byte: &u8| (b' '..=b'~').contains(byte) && !matches!(byte, b'"' | b'\\');
    if text.as_bytes().iter().all(is_plain) {
        out.push('"');
        out.push_str(text);
        out.push('"');
    } else {
        out.push_str(&serde_json::to_string(text).unwrap_or_default());
    }
}

/// Two hashes with 64 bits each, byte by byte.
struct Hash(u64, u64);

impl Hash {
    fn add(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
            self.1 = self.1.wrapping_mul(0x0000_0100_0000_01b3);
            self.1 ^= u64::from(byte).wrapping_add(0x9e);
        }
    }
}

/// The variables `names` of `data`.
fn columns_of<'a>(
    data: &'a StataDataset,
    names: &[String],
) -> Result<Vec<&'a StataVariable>, SessionError> {
    let find = |name: &String| {
        data.variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
    };
    names.iter().map(find).collect()
}

impl FrameKeys {
    /// The keys of `data`; `r(459)` if two rows have the same.
    pub(super) fn of(data: &StataDataset, names: &[String]) -> Result<Self, SessionError> {
        let rows = data.n_obs();
        // Without rows nobody looks for the variables.
        let columns = match rows {
            0 => Vec::new(),
            _ => columns_of(data, names)?,
        };
        let parts: Vec<Part<'_>> = columns.iter().map(|v| Part::new(v.data(), rows)).collect();
        let beginning = |row| parts.first().map_or(0, |part| part.beginning(row));
        let mut order: Vec<(u64, usize)> = (0..rows).map(|row| (beginning(row), row)).collect();
        let compare = |a: &(u64, usize), b: &(u64, usize)| {
            let cells = || parts.iter().map(|part| part.compare(a.1, b.1));
            a.0.cmp(&b.0)
                .then_with(|| cells().find(|o| o.is_ne()).unwrap_or(Ordering::Equal))
        };
        order.sort_unstable_by(compare);
        if order
            .windows(2)
            .any(|pair| compare(&pair[0], &pair[1]).is_eq())
        {
            return Err(SessionError::runtime(
                459,
                "variables do not uniquely identify observations in linked frame",
            ));
        }

        let names = names_of_missing();
        let mut text = String::new();
        let mut hash = Hash(0xcbf2_9ce4_8422_2325, 0x8422_2325_cbf2_9ce4);
        hash.add(&(rows as u64).to_le_bytes());
        for &(_, row) in &order {
            for part in &parts {
                text.clear();
                part.write(row, &names, &mut text);
                hash.add(text.as_bytes());
                hash.add(&[0x1f]);
            }
            hash.add(&[0x1e]);
        }
        let mut texts = String::with_capacity(2 + rows * (2 + 22 * parts.len()));
        texts.push('[');
        for row in 0..rows {
            texts.push_str(if row == 0 { "[" } else { ",[" });
            for (k, part) in parts.iter().enumerate() {
                if k > 0 {
                    texts.push(',');
                }
                text.clear();
                part.write(row, &names, &mut text);
                push_json(&text, &mut texts);
            }
            texts.push(']');
        }
        texts.push(']');
        let mut signature = String::new();
        let _ = write!(signature, "{rows}:{:016x}:{:016x}", hash.0, hash.1);
        let keys = Self { signature, texts };
        if rows > 0 {
            keep(columns, &keys);
        }
        Ok(keys)
    }
}

/// What was found out about some cells.
struct Known {
    /// The tokens of the exact cells of the keys, see [`StataVariable::cells_epoch`].
    cells: Vec<u64>,
    signature: String,
    texts: u128,
}

/// The number of frames whose keys are remembered.
const MOST_KNOWN: usize = 8;

thread_local! {
    /// The keys that were written last, the newest in front. Every change of a cell and every move
    /// of a row renews the tokens, and no other data have them.
    static KNOWN: RefCell<Vec<Known>> = const { RefCell::new(Vec::new()) };
}

/// A hash of a long text, eight bytes at a time.
fn mark(text: &str) -> u128 {
    let (mut a, mut b) = (0x9e37_79b9_7f4a_7c15_u64, 0xc2b2_ae3d_27d4_eb4f_u64);
    let mut add = |word: u64| {
        a = (a.rotate_left(29) ^ word).wrapping_mul(0x9fb2_1c65_1e98_df25);
        b = (b ^ word)
            .wrapping_mul(0x2545_f491_4f6c_dd1d)
            .rotate_left(31);
    };
    let (words, rest) = text.as_bytes().as_chunks::<8>();
    words.iter().for_each(|word| add(u64::from_le_bytes(*word)));
    let mut last = [0; 8];
    last[..rest.len()].copy_from_slice(rest);
    add(u64::from_le_bytes(last));
    add(text.len() as u64);
    u128::from(a) << 64 | u128::from(b)
}

fn keep(columns: Vec<&StataVariable>, keys: &FrameKeys) {
    let known = Known {
        cells: columns.iter().map(|v| v.cells_epoch()).collect(),
        signature: keys.signature.clone(),
        texts: mark(&keys.texts),
    };
    KNOWN.with_borrow_mut(|all| {
        all.retain(|other| other.cells != known.cells);
        all.truncate(MOST_KNOWN - 1);
        all.insert(0, known);
    });
}

/// Whether the cells of the keys `names` of `data` are known to have this signature and these texts.
/// `false` says nothing.
fn are_known(data: &StataDataset, names: &[String], signature: &str, texts: &str) -> bool {
    let Ok(columns) = columns_of(data, names) else {
        return false;
    };
    let cells = || columns.iter().map(|v| v.cells_epoch());
    KNOWN.with_borrow(|all| {
        let known = all.iter().find(|k| k.cells.iter().copied().eq(cells()));
        known.is_some_and(|k| k.signature == signature && k.texts == mark(texts))
    })
}

/// The row of the other frame that a link gave to each row, counted from 0.
pub(super) fn rows_at_the_link(link: &ColumnData) -> Vec<Option<usize>> {
    match link {
        ColumnData::Long(cells) => (cells.iter())
            .map(|cell| cell.to_stata_num().finite())
            .map(|number| number.map(|number| (number as usize).saturating_sub(1)))
            .collect(),
        _ => (0..link.len())
            .map(|row| link.get_num(row).and_then(StataNum::finite))
            .map(|number| number.map(|number| (number.round() as usize).saturating_sub(1)))
            .collect(),
    }
}

/// Where the rows are now that a link found in `there` at that time, `at_the_link`: the rows of
/// `there` may have been moved, and the keys of `here` changed. `signature` and `texts` are what the
/// link remembers ([`FrameKeys`]). `None` if `there` does not have the same keys any more.
pub(super) fn rows_now(
    at_the_link: Vec<Option<usize>>,
    (here, here_keys): (&StataDataset, &[String]),
    (there, there_keys): (&StataDataset, &[String]),
    signature: Option<&str>,
    texts: Option<&str>,
) -> Result<Option<Vec<Option<usize>>>, SessionError> {
    let are_rows = at_the_link.iter().flatten().all(|&r| r < there.n_obs());
    if let (true, Some(signature), Some(texts)) = (are_rows, signature, texts)
        && are_known(there, there_keys, signature, texts)
    {
        return Ok(Some(at_the_link));
    }
    let now = FrameKeys::of(there, there_keys)?;
    if signature != Some(&now.signature) {
        return Ok(None);
    }
    if are_rows && texts == Some(&now.texts) {
        return Ok(Some(at_the_link));
    }

    let read = |texts: &str| serde_json::from_str::<Vec<Vec<String>>>(texts).ok();
    let keys_now = read(&now.texts).unwrap_or_default();
    let place: HashMap<Vec<String>, usize> = keys_now.into_iter().zip(0..).collect();
    let moved: Vec<Option<usize>> = (texts.and_then(read).unwrap_or_default().iter())
        .map(|key| place.get(key).copied())
        .collect();
    let names = names_of_missing();
    let columns = OnceCell::new();
    let by_own_key = |row: usize| {
        let parts: &Vec<Part<'_>> = columns.get_or_init(|| {
            let columns = columns_of(here, here_keys).unwrap_or_default();
            (columns.iter().map(|v| Part::new(v.data(), here.n_obs()))).collect()
        });
        let text = |part: &Part<'_>| {
            let mut text = String::new();
            part.write(row, &names, &mut text);
            text
        };
        place
            .get(&parts.iter().map(text).collect::<Vec<_>>())
            .copied()
    };
    let mut rows = at_the_link;
    for (row, found) in rows.iter_mut().enumerate() {
        let Some(then) = *found else { continue };
        let now = moved.get(then).copied().flatten();
        *found = now.or_else(|| by_own_key(row));
        if found.is_none() {
            return Err(SessionError::runtime(
                459,
                "frame link is invalid; rebuild the link with frlink rebuild",
            ));
        }
    }
    Ok(Some(rows))
}

/// For each of `rows` of `here` the row of `there` whose key is the same. The keys of `there` are
/// all different. `None` if `unique` and two of `rows` have the same key.
pub(super) fn matches(
    (here, here_keys): (&StataDataset, &[usize]),
    rows: &[usize],
    unique: bool,
    (there, there_keys): (&StataDataset, &[usize]),
    threads: usize,
) -> Option<Vec<(usize, Option<usize>)>> {
    let groups = here.group_rows_sorted_with_threads(here_keys, rows, threads);
    if unique && groups.len() < rows.len() {
        return None;
    }
    let all: Vec<usize> = (0..there.n_obs()).collect();
    let others = there.group_rows_sorted_with_threads(there_keys, &all, threads);
    let compare = |group: usize, other: usize| {
        let (a, b) = (groups.first_row(group), others.first_row(other));
        let cells = here_keys.iter().zip(there_keys).map(|(&h, &t)| {
            let (h, t) = (&here.variables()[h], &there.variables()[t]);
            h.data().cmp_cross_rows(a, t.data(), b)
        });
        cells.fold(Ordering::Equal, Ordering::then)
    };
    let mut found = Vec::with_capacity(rows.len());
    let mut other = 0;
    for group in 0..groups.len() {
        while other < others.len() && compare(group, other).is_gt() {
            other += 1;
        }
        let is_there = other < others.len() && compare(group, other).is_eq();
        let row = is_there.then(|| others.first_row(other));
        found.extend((0..groups.group_len(group)).map(|k| (groups.group_nth(group, k), row)));
    }
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::StataValue;
    use crate::session::StataSession;

    /// The key of a row, cell by cell.
    fn plain_key(data: &StataDataset, names: &[&str], row: usize) -> Vec<String> {
        let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let text = |bytes: &[u8]| match std::str::from_utf8(bytes) {
            Ok(text) => format!("S:{text}"),
            Err(_) => format!("B:{}", hex(bytes)),
        };
        let cell = |name: &&str| match data.variable(name).unwrap().data().get(row).unwrap() {
            StataValue::Numeric(StataNum::Finite(0.0)) => format!("N:{:016x}", 0),
            StataValue::Numeric(StataNum::Finite(x)) => format!("N:{:016x}", x.to_bits()),
            StataValue::Numeric(StataNum::Missing(m)) => format!("M:{m:?}"),
            StataValue::Str(s) => format!("S:{s}"),
            StataValue::StrBytes(b) => format!("B:{}", hex(&b)),
            StataValue::StrL(l) => text(l.as_bytes()),
        };
        names.iter().map(cell).collect()
    }

    /// The signature of keys that are all different.
    fn plain_signature(keys: &[Vec<String>]) -> String {
        let mut sorted = keys.to_vec();
        sorted.sort();
        let mut hash = Hash(0xcbf2_9ce4_8422_2325, 0x8422_2325_cbf2_9ce4);
        hash.add(&(keys.len() as u64).to_le_bytes());
        for key in &sorted {
            for part in key {
                hash.add(part.as_bytes());
                hash.add(&[0x1f]);
            }
            hash.add(&[0x1e]);
        }
        format!("{}:{:016x}:{:016x}", keys.len(), hash.0, hash.1)
    }

    fn session(text: &str) -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        session.run_script(text).unwrap();
        session
    }

    const KEYS: &str = "quietly set obs 300
gen long i = _n - 40
gen double x = cond(mod(_n, 7) == 0, .c, cond(_n == 5, ., (_n - 150) / 3))
quietly replace x = .d in 12
quietly replace x = .e in 13
gen str9 s = cond(mod(_n, 3) == 0, char(233), \"a\" + char(34)) + string(mod(_n, 50))
quietly replace s = \"\" in 20
gen strL t = s + char(9) + \"\\\\\"
gen byte m = mod(_n, 10)
";

    #[test]
    fn keys_have_the_same_texts_and_signature_as_cell_by_cell() {
        let session = session(KEYS);
        let data = session.dataset();
        for names in [
            vec!["i"],
            vec!["x", "i"],
            vec!["s", "i"],
            vec!["m", "t", "x", "i"],
        ] {
            let plain: Vec<_> = (0..300).map(|r| plain_key(data, &names, r)).collect();
            let owned: Vec<String> = names.iter().map(ToString::to_string).collect();
            let keys = FrameKeys::of(data, &owned).unwrap();
            assert_eq!(
                keys.texts,
                serde_json::to_string(&plain).unwrap(),
                "{names:?}"
            );
            assert_eq!(keys.signature, plain_signature(&plain), "{names:?}");
        }
        for names in ["m", "s", "x"] {
            let error = FrameKeys::of(data, &[names.to_string()]).unwrap_err();
            assert_eq!(error.rc(), 459, "{names}");
        }
        let error = FrameKeys::of(data, &["nosuch".to_string()]).unwrap_err();
        assert_eq!(error.rc(), 111);
        let empty = StataDataset::with_obs(0);
        let keys = FrameKeys::of(&empty, &["nosuch".to_string()]).unwrap();
        assert_eq!(
            (keys.signature, keys.texts.as_str()),
            (plain_signature(&[]), "[]")
        );
    }

    #[test]
    fn rows_find_the_row_with_the_same_key() {
        let here = session(&format!(
            "{KEYS}gen float f = i\nquietly replace i = i + 100\n"
        ));
        let there = session(&format!("{KEYS}gen double f = i\ngsort -i\n"));
        let (here, there) = (here.dataset(), there.dataset());
        let column = |data: &StataDataset, name| data.variable_index(name).unwrap();
        for names in [vec!["i"], vec!["f"], vec!["s", "f"], vec!["t", "m", "f"]] {
            let ours: Vec<usize> = names.iter().map(|n| column(here, n)).collect();
            let theirs: Vec<usize> = names.iter().map(|n| column(there, n)).collect();
            for step in [1, 7] {
                let rows: Vec<usize> = (0..300).step_by(step).collect();
                let mut found = matches((here, &ours), &rows, true, (there, &theirs), 1).unwrap();
                found.sort_unstable();
                let plain = rows.iter().map(|&row| {
                    let key = plain_key(here, &names, row);
                    (row, (0..300).find(|&r| plain_key(there, &names, r) == key))
                });
                assert_eq!(found, plain.collect::<Vec<_>>(), "{names:?}, step {step}");
            }
        }
        let (ours, theirs) = (column(here, "m"), column(there, "i"));
        let rows: Vec<usize> = (0..300).collect();
        assert_eq!(
            matches((here, &[ours]), &rows, true, (there, &[theirs]), 1),
            None
        );
        let found = matches((here, &[ours]), &rows, false, (there, &[theirs]), 1).unwrap();
        assert_eq!(found.iter().filter(|(_, row)| row.is_none()).count(), 0);
    }

    #[test]
    fn a_link_is_known_only_as_long_as_its_cells_are_the_same() {
        let mut other = session(KEYS);
        let names = ["i".to_string()];
        let keys = FrameKeys::of(other.dataset(), &names).unwrap();
        let known = |session: &StataSession| {
            are_known(session.dataset(), &names, &keys.signature, &keys.texts)
        };
        assert!(known(&other));
        assert!(!are_known(other.dataset(), &names, "300:0:0", &keys.texts));
        assert!(!are_known(other.dataset(), &names, &keys.signature, "[]"));
        other.run_script("quietly replace m = 1").unwrap();
        assert!(known(&other), "another variable");
        other.run_script("gsort -i").unwrap();
        assert!(!known(&other), "the rows were moved");
        other.run_script("sort i").unwrap();
        assert!(
            !known(&other),
            "other cells, although with the same contents"
        );
        FrameKeys::of(other.dataset(), &names).unwrap();
        assert!(known(&other));
        other.run_script("quietly replace i = 1000 in 1").unwrap();
        assert!(!known(&other), "a changed cell");
        other.run_script("drop i\nrename m i").unwrap();
        assert!(!known(&other), "another variable of the same name");
    }
}
