//! The local macros of the call frames.
//!
//! A program that a loop calls fills a frame with a handful of short texts and drops it, thousands
//! of times. So a short name or text stands in the table itself, and the table of a frame that
//! ended serves the next one.

use std::borrow::{Borrow, Cow};
use std::cell::OnceCell;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::hash::{BuildHasherDefault, Hash, Hasher};

use super::StataSession;

/// So many bytes of a text stand in its own place.
const SHORT: usize = 30;

/// The name or the contents of a macro.
#[derive(Clone)]
pub struct MacroText(Place);

#[derive(Clone)]
enum Place {
    /// Made by [`MacroText::new`] alone: how many bytes, and the bytes.
    Short(u8, [u8; SHORT]),
    Long(String),
}

impl MacroText {
    fn new(text: &str) -> Self {
        let mut bytes = [0; SHORT];
        match bytes.get_mut(..text.len()) {
            Some(place) => {
                place.copy_from_slice(text.as_bytes());
                Self(Place::Short(text.len() as u8, bytes))
            }
            None => Self(Place::Long(text.to_string())),
        }
    }

    /// `number` in digits.
    fn of_number(mut number: usize) -> Self {
        let mut digits = [0; 20];
        let mut start = digits.len();
        loop {
            start -= 1;
            digits[start] = b'0' + (number % 10) as u8;
            number /= 10;
            if number == 0 {
                break;
            }
        }
        let mut bytes = [0; SHORT];
        let digits = &digits[start..];
        bytes[..digits.len()].copy_from_slice(digits);
        Self(Place::Short(digits.len() as u8, bytes))
    }

    pub(super) fn as_str(&self) -> &str {
        match &self.0 {
            // SAFETY: the two functions above are the only ones that make a short text, out of a
            // whole `&str` or of digits, and nobody changes its bytes or their number.
            Place::Short(len, bytes) => unsafe {
                std::str::from_utf8_unchecked(&bytes[..usize::from(*len)])
            },
            Place::Long(text) => text,
        }
    }

    /// Take over `text`, in the memory of the old one if that is of a usual size.
    fn set(&mut self, text: &str) {
        match &mut self.0 {
            Place::Long(old) if text.len() > SHORT && old.capacity() < StataSession::LONG_MACRO => {
                old.clear();
                old.push_str(text);
            }
            _ => *self = Self::new(text),
        }
    }

    fn len(&self) -> usize {
        match &self.0 {
            Place::Short(len, _) => usize::from(*len),
            Place::Long(text) => text.len(),
        }
    }
}

impl From<&str> for MacroText {
    fn from(text: &str) -> Self {
        Self::new(text)
    }
}

impl From<String> for MacroText {
    fn from(text: String) -> Self {
        if text.len() <= SHORT {
            Self::new(&text)
        } else {
            Self(Place::Long(text))
        }
    }
}

impl From<&String> for MacroText {
    fn from(text: &String) -> Self {
        Self::new(text)
    }
}

impl From<Cow<'_, str>> for MacroText {
    fn from(text: Cow<'_, str>) -> Self {
        match text {
            Cow::Borrowed(text) => Self::new(text),
            Cow::Owned(text) => text.into(),
        }
    }
}

impl From<MacroText> for String {
    fn from(text: MacroText) -> Self {
        match text.0 {
            Place::Long(text) => text,
            Place::Short(..) => text.as_str().to_string(),
        }
    }
}

impl PartialEq for MacroText {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for MacroText {}

// As `str` does it, whose place it takes in a table.
impl Hash for MacroText {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

impl Borrow<str> for MacroText {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Debug for MacroText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_str().fmt(f)
    }
}

/// Spreads names over a table. They come from the programs that run here, so nobody gains by names
/// that meet.
#[derive(Default)]
struct NameHasher(u64);

impl NameHasher {
    fn add(&mut self, word: u64) {
        const FACTOR: u128 = 0xf135_7aea_2e62_a9c5;
        // Every bit of a name reaches the high half or the low one.
        let product = u128::from(self.0 ^ word) * FACTOR;
        self.0 = product as u64 ^ (product >> 64) as u64;
    }
}

impl Hasher for NameHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.add(u64::from_le_bytes(*word));
        }
        let rest = rest
            .iter()
            .fold(0, |word, byte| word << 8 | u64::from(*byte));
        self.add(rest);
    }

    /// The end of a text, which two names in one table need not have.
    fn write_u8(&mut self, _: u8) {}

    fn finish(&self) -> u64 {
        self.0
    }
}

/// `true` for positive-integer positional local macro names (`"1"`, `"2"`, ...).
fn is_positional(name: &str) -> bool {
    let bytes = name.as_bytes();
    matches!(bytes.first(), Some(b'1'..=b'9')) && bytes.iter().all(u8::is_ascii_digit)
}

/// The local macros of one call frame (top level, do-file or program).
#[derive(Debug, Clone, Default)]
pub(super) struct LocalFrame {
    /// Every macro but `*`. None of them is empty: to Stata such a macro is not set.
    macros: HashMap<MacroText, MacroText, BuildHasherDefault<NameHasher>>,
    /// `*`: joined from `1`, `2`, ... when it is read, because joining it at every write to one
    /// of them makes a loop of `macro shift` cubic. Without text it is not set. Black-box Stata
    /// 19.5: it follows the contiguous non-empty ones (`local 1 " "` makes it `"  ..."`, `local 1`
    /// empties it), also after a `*` of its own.
    star: OnceCell<String>,
}

impl LocalFrame {
    fn star(&self) -> &str {
        self.star.get_or_init(|| {
            let mut star = String::new();
            for at in 1.. {
                let Some(text) = self.macros.get(&MacroText::of_number(at)) else {
                    break;
                };
                if at > 1 {
                    star.push(' ');
                }
                star.push_str(text.as_str());
            }
            star
        })
    }

    /// Forget a `*` that was set.
    pub(super) fn refresh_star(&mut self) {
        self.star = OnceCell::new();
    }

    pub(super) fn get(&self, name: &str) -> Option<&str> {
        if name == "*" {
            return Some(self.star()).filter(|star| !star.is_empty());
        }
        self.macros.get(name).map(MacroText::as_str)
    }

    /// Set the macro `name`, or take it away with an empty `text`. The result is the length of what
    /// it held.
    pub(super) fn set(&mut self, name: &str, text: MacroText) -> usize {
        if name == "*" {
            let old = self.star().len();
            self.star = OnceCell::from(String::from(text));
            return old;
        }
        if is_positional(name) {
            self.refresh_star();
        }
        if text.len() == 0 {
            return self.macros.remove(name).map_or(0, |old| old.len());
        }
        match self.macros.get_mut(name) {
            Some(place) => std::mem::replace(place, text).len(),
            None => {
                self.macros.insert(MacroText::new(name), text);
                0
            }
        }
    }

    /// [`Self::set`] in the memory of the old text.
    pub(super) fn put(&mut self, name: &str, text: &str) -> usize {
        match self.macros.get_mut(name) {
            Some(place) if !text.is_empty() && !is_positional(name) => {
                let old = place.len();
                place.set(text);
                old
            }
            _ => self.set(name, text.into()),
        }
    }

    /// Set the macro of the number `at`.
    pub(super) fn set_positional(&mut self, at: usize, text: MacroText) -> usize {
        self.set(MacroText::of_number(at).as_str(), text)
    }

    pub(super) fn positional(&self, at: usize) -> &str {
        let text = self.macros.get(&MacroText::of_number(at));
        text.map_or("", MacroText::as_str)
    }

    /// Take away every macro whose name is a number above `last`. Returns whether one of them was a
    /// [`StataSession::LONG_MACRO`].
    pub(super) fn end_positional(&mut self, last: usize) -> bool {
        self.refresh_star();
        let mut any_long = false;
        self.macros.retain(|name, text| {
            let name = name.as_str();
            let stays = !name.starts_with(|c: char| c.is_ascii_digit())
                || name.parse::<usize>().map_or(true, |at| at <= last);
            any_long |= !stays && text.len() >= StataSession::LONG_MACRO;
            stays
        });
        any_long
    }

    /// Move the text of `1`, `2`, ... `by` places down; the last ones go. Returns whether one of
    /// them was a [`StataSession::LONG_MACRO`].
    pub(super) fn shift_positional(&mut self, by: usize) -> bool {
        self.refresh_star();
        let mut any_long = false;
        // The first gap ends them.
        for at in 1.. {
            let name = MacroText::of_number(at);
            let len = if at <= by {
                self.macros.get(&name).map(MacroText::len)
            } else {
                self.macros.remove(&name).map(|text| {
                    let len = text.len();
                    self.macros.insert(MacroText::of_number(at - by), text);
                    len
                })
            };
            let Some(len) = len else {
                // What was moved down stands below; what was not makes place.
                for left in at.saturating_sub(by).max(1)..at.min(by + 1) {
                    self.macros.remove(&MacroText::of_number(left));
                }
                break;
            };
            any_long |= len >= StataSession::LONG_MACRO;
        }
        any_long
    }

    /// The names of all macros in order.
    pub(super) fn names(&self) -> Vec<String> {
        let names = self.macros.keys().map(|name| name.as_str().to_string());
        let star = Some("*".to_string()).filter(|_| !self.star().is_empty());
        let mut names: Vec<String> = names.chain(star).collect();
        names.sort_unstable();
        names
    }

    /// All macros, `*` among them when it is set.
    pub(super) fn into_macros(mut self) -> BTreeMap<String, String> {
        self.star();
        let star = self.star.take().filter(|star| !star.is_empty());
        let star = star.map(|star| ("*".to_string(), star));
        let macros = self.macros.into_iter();
        let macros = macros.map(|(name, text)| (name.into(), text.into()));
        macros.chain(star).collect()
    }

    pub(super) fn from_macros(mut macros: BTreeMap<String, String>) -> Self {
        let star = OnceCell::from(macros.remove("*").unwrap_or_default());
        let macros = macros.into_iter();
        let macros = macros.map(|(name, text)| (name.into(), text.into()));
        Self {
            macros: macros.collect(),
            star,
        }
    }

    /// Whether `other` has the same macros with the same texts.
    pub(super) fn is_same(&self, other: &Self) -> bool {
        self.macros == other.macros && self.star() == other.star()
    }

    /// Take all macros away. The table stays for the next frame, unless it is a large one.
    fn clear(&mut self) {
        const LARGE: usize = 128;
        if self.macros.capacity() > LARGE {
            self.macros = HashMap::default();
        } else {
            self.macros.clear();
        }
        self.refresh_star();
    }
}

/// The frames of all calls that are running: that of the outermost source, which always is there,
/// then one for each do-file and program.
#[derive(Debug)]
pub(super) struct LocalFrames {
    /// Those behind the first `count` are empty and wait for the next call.
    frames: Vec<LocalFrame>,
    count: usize,
}

impl Default for LocalFrames {
    fn default() -> Self {
        Self {
            frames: vec![LocalFrame::default()],
            count: 1,
        }
    }
}

impl Clone for LocalFrames {
    fn clone(&self) -> Self {
        Self {
            frames: self.all().to_vec(),
            count: self.count,
        }
    }
}

impl LocalFrames {
    fn all(&self) -> &[LocalFrame] {
        &self.frames[..self.count]
    }

    pub(super) const fn len(&self) -> usize {
        self.count
    }

    pub(super) fn outermost(&self) -> &LocalFrame {
        &self.frames[0]
    }

    pub(super) fn set_outermost(&mut self, frame: LocalFrame) {
        self.frames[0] = frame;
    }

    /// The frame of the innermost call.
    pub(super) fn current(&self) -> &LocalFrame {
        &self.frames[self.count - 1]
    }

    pub(super) fn current_mut(&mut self) -> &mut LocalFrame {
        &mut self.frames[self.count - 1]
    }

    /// The frame around that of the innermost call, or that one if it is the outermost.
    pub(super) fn caller_mut(&mut self) -> &mut LocalFrame {
        &mut self.frames[self.count.saturating_sub(2)]
    }

    /// An empty frame for a call.
    pub(super) fn push(&mut self) {
        if self.count == self.frames.len() {
            self.frames.push(LocalFrame::default());
        }
        self.count += 1;
    }

    /// Drop the frame of the innermost call. The outermost one stays.
    pub(super) fn pop(&mut self) {
        if self.count > 1 {
            self.count -= 1;
            self.frames[self.count].clear();
        }
    }

    pub(super) fn is_same(&self, other: &Self) -> bool {
        let (frames, others) = (self.all(), other.all());
        frames.len() == others.len() && frames.iter().zip(others).all(|(a, b)| a.is_same(b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_what_it_was_made_of() {
        assert_eq!(size_of::<MacroText>(), 32);
        let mut kept = MacroText::from("");
        for len in (0..70).chain([29, 0, 31, 30, 5000, 40, 5000, 2, 100]) {
            for part in ["a", "é", "日"] {
                let text = part.repeat(len / part.len());
                kept.set(&text);
                for made in [
                    MacroText::from(text.as_str()),
                    MacroText::from(text.clone()),
                    MacroText::from(Cow::Borrowed(text.as_str())),
                    kept.clone(),
                ] {
                    assert_eq!(made.as_str(), text);
                    assert_eq!(made.len(), text.len());
                    assert_eq!(String::from(made), text);
                }
            }
        }
        for number in [0, 1, 9, 10, 99, 100, 12_345, usize::MAX] {
            assert_eq!(MacroText::of_number(number).as_str(), number.to_string());
        }
    }

    /// Names that programs count up must not meet in the few places of a small table.
    #[test]
    fn similar_names_get_places_of_their_own() {
        let place = |name: String| {
            let mut hasher = NameHasher::default();
            MacroText::from(name).hash(&mut hasher);
            hasher.finish() % 1024
        };
        for name in ["", "x", "__0000", "_letters", "a_long_name_of_a_macro_"] {
            let mut places: Vec<u64> = (0..512).map(|i| place(format!("{name}{i}"))).collect();
            places.sort_unstable();
            places.dedup();
            // Of 512 random places among 1024, about 403 differ.
            assert!(places.len() > 370, "{name}: {}", places.len());
        }
    }

    /// The plain way to keep macros: a sorted map, with `*` joined at once.
    #[derive(Default, Clone)]
    struct Plain(BTreeMap<String, String>);

    impl Plain {
        fn set(&mut self, name: &str, text: &str) -> usize {
            let old = self.0.remove(name).map_or(0, |old| old.len());
            if !text.is_empty() {
                self.0.insert(name.to_string(), text.to_string());
            }
            let is_number = |name: &str| name.parse::<u32>().is_ok_and(|n| n > 0);
            if is_number(name) && !name.starts_with('0') {
                self.join();
            }
            old
        }

        fn join(&mut self) {
            let texts = (1..).map_while(|i: usize| self.0.get(&i.to_string()).cloned());
            let star = texts.collect::<Vec<_>>().join(" ");
            self.0.remove("*");
            if !star.is_empty() {
                self.0.insert("*".to_string(), star);
            }
        }

        fn end(&mut self, last: usize) {
            self.0
                .retain(|name, _| name.parse::<usize>().map_or(true, |at| at <= last));
            self.join();
        }

        fn shift(&mut self, by: usize) {
            let texts = (1..).map_while(|i: usize| self.0.remove(&i.to_string()));
            let texts: Vec<String> = texts.collect();
            for (i, text) in texts.into_iter().skip(by).enumerate() {
                self.0.insert((i + 1).to_string(), text);
            }
            self.join();
        }
    }

    #[test]
    fn frames_hold_what_sorted_maps_hold() {
        let names = [
            "1", "2", "3", "4", "5", "12", "0", "01", "a", "b", "*", "x_1", "é",
        ];
        let long = "long text ".repeat(600);
        let texts = [
            "",
            "x",
            " ",
            "a b",
            "0123456789012345678901234567890",
            &long,
        ];
        let mut frames = LocalFrames::default();
        let mut plain = vec![Plain::default()];
        let mut state = 1_u64;
        let mut draw = |below: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888);
            (state >> 33) as usize % below
        };
        for step in 0..40_000 {
            let (name, text) = (names[draw(names.len())], texts[draw(texts.len())]);
            let last = plain.len() - 1;
            match draw(12) {
                0 if last < 6 => {
                    frames.push();
                    plain.push(Plain::default());
                }
                1 => {
                    frames.pop();
                    if last > 0 {
                        plain.pop();
                    }
                }
                2 => {
                    let by = draw(7);
                    let is_long = |i: usize| {
                        let text = plain[last].0.get(&i.to_string())?;
                        Some(text.len() >= StataSession::LONG_MACRO)
                    };
                    let any_long = (1..).map_while(is_long).any(|is_long| is_long);
                    assert_eq!(frames.current_mut().shift_positional(by), any_long);
                    plain[last].shift(by);
                }
                3 => {
                    let caller = last.saturating_sub(1);
                    let old = frames.caller_mut().set(name, text.into());
                    assert_eq!(old, plain[caller].set(name, text));
                }
                4 | 5 => {
                    let old = frames.current_mut().put(name, text);
                    assert_eq!(old, plain[last].set(name, text));
                }
                6 => {
                    let at = draw(5) + 1;
                    let old = frames.current_mut().set_positional(at, text.into());
                    assert_eq!(old, plain[last].set(&at.to_string(), text));
                    assert_eq!(frames.current().positional(at), text);
                }
                7 => {
                    let end = draw(5);
                    let mut texts = plain[last].0.iter();
                    let any_long = texts.any(|(name, text)| {
                        text.len() >= StataSession::LONG_MACRO
                            && name.parse::<usize>().is_ok_and(|at| at > end)
                    });
                    assert_eq!(frames.current_mut().end_positional(end), any_long);
                    plain[last].end(end);
                }
                _ => {
                    let old = frames.current_mut().set(name, text.into());
                    assert_eq!(old, plain[last].set(name, text));
                }
            }
            let (frame, plain) = (frames.current(), plain.last().unwrap());
            for name in names {
                let text = plain.0.get(name).map(String::as_str);
                assert_eq!(frame.get(name), text, "step {step}: {name}");
            }
            assert!(frame.names().iter().eq(plain.0.keys()), "step {step}");
            if step % 50 == 0 {
                assert_eq!(frame.clone().into_macros(), plain.0);
                let again = LocalFrame::from_macros(plain.0.clone());
                assert!(again.is_same(frame) && frames.clone().is_same(&frames));
                assert!(!LocalFrame::default().is_same(frame) || plain.0.is_empty());
            }
        }
    }
}
