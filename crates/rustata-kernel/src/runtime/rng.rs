//! Stata-compatible random-number generators: `mt64`, and the `kiss32` of old `version`s
//! (`set seed`, `runiform()`, `runiformint()`, `rnormal()`).
//!
//! The behaviour was established by black-box differential execution against Stata 19.5.
//!
//! `mt64`, the generator from `version 14` on:
//!
//! - `set seed s` initializes a 64-bit Mersenne Twister (MT19937-64) with the scalar seed `s`.
//! - `runiform()` returns `((x >> 12) + 0.5) / 2^52` for the next 64-bit output `x` (the open
//!   interval `(0, 1)`).
//! - `rnormal()` is a rectangle-wedge-tail generator over cells of width `h = 1/8`
//!   driven by a 64-entry alias table: one draw supplies the sign, one draw selects the table entry
//!   (its top six bits) and one uniform `f` positions the variate (rectangle) or decides between
//!   the rectangle alias and a wedge/tail branch. Wedges and the tail beyond `31/8` are sampled by
//!   rejection with two further uniforms per attempt.
//! - Stata evaluates both table branches as affine maps of `f` with tabulated per-entry constants
//!   (`X = Y_j + f Z_j` above the threshold `P_j`, `X = (j-1)h + f D_j` below it on the rectangle
//!   entries). Those constants differ from a freshly computed alias table by up to ~1e-13
//!   relative, enough to move a variate by thousands of ulps, so [`STATA_NORMAL_TABLE`] holds the
//!   exact doubles recovered black-box from exported `%21x`-exact `rnormal()` draws:
//!   every constant reproduces every one of ~9,300 sampled draws bit-for-bit and was then
//!   validated out of sample (10,000 further draws on two fresh seeds, zero mismatches).
//!
//! `kiss32`, the generator below `version 14` (Marsaglia's published KISS: a congruential, a
//! shift-register and two multiply-with-carry sequences; checked against 140,000 exact draws):
//!
//! - `set rng default` means `kiss32` while `c(userversion)` is below 14 and `mt64` otherwise.
//!   Each generator keeps its own state while the other one is in use.
//! - `set seed s` puts `s` into the congruential word of Marsaglia's start state and discards
//!   100 steps; the default seed 123456789 is that start state itself, with no step discarded.
//! - `runiform()` is one 32-bit step `R / 2^32`, so it can be 0.
//! - `rnormal()` uses the table and the rejection rules of `mt64`. Seeds set under a version
//!   below 11.2 take the sign and the table entry from one step (bits 0 and 1 to 6). Later seeds
//!   use four steps: one is ignored, then the sign, the entry (both top bits), and `f`.
//! - `runiformint()` builds each 32-bit half of its integer from three steps: the top 30 bits of
//!   the first, then the top bit of the other two.
//! - The state remembers the version that set the seed (`c(version)`, not `c(userversion)`), as a
//!   digit in its state code: 1 up to 11.1, 2 at 11.2, 3 at 12, 4 above 12 and below 14, else 5.

use std::sync::OnceLock;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::stdlib::random;

const NN: usize = 312;
const MM: usize = 156;
const MATRIX_A: u64 = 0xB502_6F5A_A966_19E9;
const UPPER_MASK: u64 = 0xFFFF_FFFF_8000_0000;
const LOWER_MASK: u64 = 0x7FFF_FFFF;

/// Prefix of the `mt64` state codes, and the text between the state words and the position.
const STATE_CODE_PREFIX: &str = "XAA";
/// Prefix of the state codes of the stream generator `mt64s`.
const STREAM_CODE_PREFIX: &str = "XBA";
const STATE_CODE_MARK: &str = "0001";

/// The four hex digits that close a state code: the base-31 hash of the text before them, modulo
/// 20009.
fn state_code_check(text: &str) -> String {
    let hash = text.bytes().fold(0u32, |hash, byte| {
        hash.wrapping_mul(31).wrapping_add(u32::from(byte))
    });
    format!("{:04x}", hash % 20009)
}

/// Stata's default seed at startup.
pub const DEFAULT_SEED: u64 = 123_456_789;
/// Position in the state vector that marks a generator nobody has seeded yet.
const UNSEEDED: usize = NN + 1;

/// MT19937-64 state.
#[derive(Clone, PartialEq)]
pub struct Mt64 {
    mt: Box<[u64; NN]>,
    mti: usize,
}

impl std::fmt::Debug for Mt64 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mt64")
            .field("mti", &self.mti)
            .finish_non_exhaustive()
    }
}

impl Mt64 {
    /// `init_genrand64(seed)`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut mt = Box::new([0u64; NN]);
        mt[0] = seed;
        for i in 1..NN {
            mt[i] = 6_364_136_223_846_793_005u64
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 62))
                .wrapping_add(i as u64);
        }
        Self { mt, mti: NN }
    }

    /// The state of a fresh session: the first draw seeds it with [`DEFAULT_SEED`].
    fn unseeded() -> Self {
        Self {
            mt: Box::new([0; NN]),
            mti: UNSEEDED,
        }
    }

    /// The next `NN` words of the state.
    fn refill(&mut self) {
        self.renew();
    }

    /// [`Self::refill`], for the instruction set of the caller.
    #[inline(always)]
    fn renew(&mut self) {
        let next = |word: &mut u64, after: u64, far: u64| {
            let x = (*word & UPPER_MASK) | (after & LOWER_MASK);
            *word = far ^ (x >> 1) ^ ((x & 1).wrapping_neg() & MATRIX_A);
        };
        // The word after each, before it changes itself.
        let mut after = *self.mt;
        after.rotate_left(1);
        let (first, second) = self.mt.split_at_mut(NN - MM);
        for ((word, &after), &far) in first.iter_mut().zip(&after).zip(&*second) {
            next(word, after, far);
        }
        after[NN - 1] = first[0];
        for ((word, &after), &far) in second.iter_mut().zip(&after[NN - MM..]).zip(&*first) {
            next(word, after, far);
        }
        self.mti = 0;
    }

    /// Go on as after `count` more outputs.
    fn skip(&mut self, mut count: usize) {
        if self.mti == UNSEEDED && count > 0 {
            *self = Self::new(DEFAULT_SEED);
        }
        while count > NN - self.mti.min(NN) {
            count -= NN - self.mti;
            self.refill();
        }
        self.mti += count;
    }

    /// Next raw 64-bit output (`genrand64_int64`).
    pub fn next_u64(&mut self) -> u64 {
        if self.mti == UNSEEDED {
            *self = Self::new(DEFAULT_SEED);
        }
        if self.mti >= NN {
            self.refill();
        }
        let x = self.mt[self.mti];
        self.mti += 1;
        tempered(x)
    }

    /// [`real3`] of the next outputs, as many as `out` has places.
    fn fill_real3(&mut self, mut out: &mut [f64]) {
        if self.mti == UNSEEDED {
            *self = Self::new(DEFAULT_SEED);
        }
        while !out.is_empty() {
            if self.mti >= NN {
                self.refill();
            }
            let words = &self.mt[self.mti..];
            let (now, later) = out.split_at_mut(words.len().min(out.len()));
            for (place, &word) in now.iter_mut().zip(words) {
                *place = real3(tempered(word));
            }
            self.mti += now.len();
            out = later;
        }
    }

    /// Parse a [`StataRng::state_code`] of the `mt64` generator.
    fn from_state_code(code: &str) -> Option<Self> {
        let (text, check) = code.split_at_checked(code.len().checked_sub(4)?)?;
        let body = text.strip_prefix(STATE_CODE_PREFIX)?;
        let (words, tail) = body.split_at_checked(NN * 16)?;
        let position = tail.strip_prefix(STATE_CODE_MARK)?;
        if position.len() != 8 || state_code_check(text) != check || !words.is_ascii() {
            return None;
        }
        let mti = usize::from_str_radix(position, 16).ok()?;
        let mut mt = Box::new([0u64; NN]);
        for (i, word) in mt.iter_mut().enumerate() {
            *word = u64::from_str_radix(&words[i * 16..(i + 1) * 16], 16).ok()?;
        }
        Some(Self { mt, mti })
    }
}

/// The output that a word of the state gives.
#[inline]
const fn tempered(mut x: u64) -> u64 {
    x ^= (x >> 29) & 0x5555_5555_5555_5555;
    x ^= (x << 17) & 0x71D6_7FFF_EDA6_0000;
    x ^= (x << 37) & 0xFFF7_EEE0_0000_0000;
    x ^= x >> 43;
    x
}

/// The outputs of a generator, made from all words of its state at once.
struct Outputs<'a> {
    mt: &'a mut Mt64,
    /// The position in the state, which `mt` learns at the end.
    at: usize,
    /// Those of the words from the first position on.
    ready: [u64; NN],
}

impl<'a> Outputs<'a> {
    #[inline(always)]
    fn new(mt: &'a mut Mt64) -> Self {
        if mt.mti == UNSEEDED {
            *mt = Mt64::new(DEFAULT_SEED);
        }
        let (at, ready) = (mt.mti, [0; NN]);
        let mut outputs = Self { mt, at, ready };
        outputs.temper(at);
        outputs
    }

    #[inline(always)]
    fn temper(&mut self, from: usize) {
        for (ready, &word) in self.ready.iter_mut().zip(&*self.mt.mt).skip(from) {
            *ready = tempered(word);
        }
    }

    /// [`Mt64::next_u64`]
    #[inline(always)]
    fn next(&mut self) -> u64 {
        if self.at >= NN {
            self.mt.renew();
            self.at = 0;
            self.temper(0);
        }
        self.at += 1;
        self.ready[self.at - 1]
    }

    /// The next three.
    #[inline(always)]
    fn next_three(&mut self) -> [u64; 3] {
        let ready = self.ready.get(self.at..);
        if let Some(three) = ready.and_then(<[u64]>::first_chunk) {
            self.at += 3;
            return *three;
        }
        [self.next(), self.next(), self.next()]
    }
}

/// The next values of `rnormal()` from `mt64`, as [`StataRng::draw_normal`] draws them.
struct Normals<'a>(&'a mut Mt64, &'a mut [f64]);

/// `WithSimd` selects the instruction set that everything inlined here is compiled for.
impl WithSimd for Normals<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let mut outputs = Outputs::new(self.0);
        for place in self.1 {
            let [sign, entry, f] = outputs.next_three();
            let entry = (entry >> 58) as usize;
            let f = real3(f);
            // Nobody can guess the side of the threshold. So it is a place in a table, and one branch
            // finds the few draws that need more numbers.
            let at = entry + (usize::from(f < f64::from_bits(STATA_NORMAL_TABLE[entry][0])) << 6);
            let [start, slope] = NORMAL_LINES[at];
            let mut x = start + f * slope;
            if at > 64 + RECT_ENTRIES {
                x = outside_rectangles(entry, || real3(outputs.next()));
            }
            *place = f64::from_bits(x.to_bits() ^ (sign & (1 << 63)));
        }
        outputs.mt.mti = outputs.at;
    }
}

/// Uniform on the open interval `(0, 1)` from one raw output (`genrand64_real3`):
/// `((x >> 12) + 0.5) / 2^52`.
#[must_use]
#[inline]
pub fn real3(x: u64) -> f64 {
    // The 52 bits behind the exponent of 1, and so a number from 1 to 2. Both it and the difference
    // are exact, and several of them fit in one step of the processor.
    f64::from_bits((x >> 12) | 1f64.to_bits()) - (1.0 - f64::EPSILON / 2.0)
}

/// `kiss32` state: Marsaglia's KISS and the version digit of the seed.
#[derive(Debug, Clone, PartialEq)]
struct Kiss32 {
    /// The congruential word, the shift register, and the two multiply-with-carry words.
    words: [u32; 4],
    variant: u32,
}

impl Kiss32 {
    /// The start state for a seed set under `version`.
    fn new(seed: u64, version: f64) -> Self {
        let mut state = Self {
            words: [seed as u32, 521_288_629, 362_436_069, 2_262_615],
            variant: match version {
                v if v <= 11.1 => 1,
                11.2 => 2,
                12.0 => 3,
                v if v > 12.0 && v < 14.0 => 4,
                _ => 5,
            },
        };
        if seed != DEFAULT_SEED {
            for _ in 0..100 {
                state.next_u32();
            }
        }
        state
    }

    fn next_u32(&mut self) -> u32 {
        let [x, y, z, w] = &mut self.words;
        *x = x.wrapping_mul(69_069).wrapping_add(1_234_567);
        *y ^= *y << 13;
        *y ^= *y >> 17;
        *y ^= *y << 5;
        *z = 65_184 * (*z & 0xFFFF) + (*z >> 16);
        *w = 63_663 * (*w & 0xFFFF) + (*w >> 16);
        x.wrapping_add(*y).wrapping_add(*z).wrapping_add(*w << 16)
    }

    /// The 64-bit integer whose top bits `runiformint()` uses.
    fn next_u64(&mut self) -> u64 {
        let mut half = || {
            let first = self.next_u32() & !3;
            let second = self.next_u32() >> 31;
            let third = self.next_u32() >> 31;
            u64::from(first | (second << 1) | third)
        };
        let high = half();
        (high << 32) | half()
    }

    fn uniform(&mut self) -> f64 {
        f64::from(self.next_u32()) / 4_294_967_296.0
    }

    /// Whether a `rnormal()` draw is negative, and its table entry.
    fn sign_and_entry(&mut self) -> (bool, usize) {
        let first = self.next_u32();
        if self.variant == 1 {
            return (first & 1 == 1, ((first >> 1) & 63) as usize);
        }
        let negative = self.next_u32() >> 31 == 1;
        (negative, (self.next_u32() >> 26) as usize)
    }

    /// `X`, the four words, the version digit (as four digits), and four check digits.
    fn state_code(&self) -> String {
        let [x, y, z, w] = self.words;
        let mut out = format!("X{x:08x}{y:08x}{z:08x}{w:08x}{:04x}", self.variant);
        let check = state_code_check(&out);
        out.push_str(&check);
        out
    }

    fn from_state_code(code: &str) -> Option<Self> {
        if code.len() != 41 || !code.is_ascii() {
            return None;
        }
        let word = |at: usize| u32::from_str_radix(&code[1 + 8 * at..9 + 8 * at], 16).ok();
        let state = Self {
            words: [word(0)?, word(1)?, word(2)?, word(3)?],
            variant: u32::from_str_radix(&code[33..37], 16).ok()?,
        };
        ((1..=5).contains(&state.variant) && state.state_code() == code).then_some(state)
    }
}

/// The `set rng` setting, `c(rng)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RngSetting {
    /// `kiss32` or `mt64`, by `c(userversion)`.
    Default,
    Mt64,
    /// The stream generator (`set rngstream #`).
    Mt64s,
    Kiss32,
}

impl RngSetting {
    /// The setting a `set rng` name stands for (case-sensitive, no abbreviations).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Default, Self::Mt64, Self::Mt64s, Self::Kiss32]
            .into_iter()
            .find(|setting| setting.name() == name)
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Mt64 => "mt64",
            Self::Mt64s => "mt64s",
            Self::Kiss32 => "kiss32",
        }
    }
}

/// Generators Rustata cannot draw from bit-exactly. A draw returns NaN, which every caller turns
/// into a not-implemented error (fail closed instead of silently drawing a different stream).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedRng {
    /// `set rngstream #` or `set rng mt64s`.
    Mt64s,
    /// The generator of `version 3` and older.
    BeforeVersion4,
}

/// What a caller can draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Draw {
    Uniform,
    Raw,
    Normal,
    /// Those of [`Draws::variates`] at this place.
    Variates(usize),
}

/// Numbers of a random function that takes more draws for one number than for another.
#[derive(Debug, Clone, PartialEq)]
struct Variates {
    name: String,
    parameters: Vec<u64>,
    count: usize,
}

/// Which numbers were drawn after each other: what, and how often in a row.
#[derive(Debug, Clone, Default)]
pub(crate) struct Draws {
    runs: Vec<(Draw, usize)>,
    variates: Vec<Variates>,
    /// Something else than a draw moved the generator, or the list became too long.
    broken: bool,
}

impl Draws {
    /// Repeating a longer list would not be much faster than drawing the numbers.
    const LONGEST: usize = 1 << 18;

    #[inline]
    fn note(&mut self, draw: Draw, times: usize) {
        if let Some((last, count)) = self.runs.last_mut()
            && *last == draw
        {
            *count += times;
        } else if self.runs.len() == Self::LONGEST {
            self.broken = true;
        } else {
            self.runs.push((draw, times));
        }
    }

    fn note_variates(&mut self, variates: Variates) {
        if self.variates.last() != Some(&variates) {
            self.variates.push(variates);
        }
        self.note(Draw::Variates(self.variates.len() - 1), 1);
    }
}

/// Session random-number generator state.
#[derive(Debug, Clone)]
pub struct StataRng {
    mt: Mt64,
    kiss: Kiss32,
    setting: RngSetting,
    /// `c(userversion)`.
    user_version: f64,
    /// The draws since [`Self::note_draws`], which are not part of the state.
    noted: Option<Box<Draws>>,
}

impl PartialEq for StataRng {
    fn eq(&self, other: &Self) -> bool {
        self.mt == other.mt
            && self.kiss == other.kiss
            && self.setting == other.setting
            && self.user_version == other.user_version
    }
}

impl Default for StataRng {
    fn default() -> Self {
        let mt = Mt64::unseeded();
        Self { mt, ..Self::new(0) }
    }
}

impl StataRng {
    /// `mt64` with this seed, under the current version.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            mt: Mt64::new(seed),
            kiss: Kiss32::new(DEFAULT_SEED, f64::INFINITY),
            setting: RngSetting::Default,
            user_version: f64::INFINITY,
            noted: None,
        }
    }

    /// `set seed #` under `version` (`c(version)`): seeds the generator in use.
    pub fn reseed(&mut self, seed: u64, version: f64) {
        if let Some(noted) = &mut self.noted {
            noted.broken = true;
        }
        match self.current() {
            RngSetting::Kiss32 => self.kiss = Kiss32::new(seed, version),
            // Black-box Stata 19.5: the other generators go on where they were.
            RngSetting::Mt64s => {}
            RngSetting::Default | RngSetting::Mt64 => self.mt = Mt64::new(seed),
        }
    }

    /// `set rng`.
    pub fn select(&mut self, setting: RngSetting) {
        if self.setting == setting {
            return;
        }
        if let Some(noted) = &mut self.noted {
            noted.broken = true;
        }
        self.setting = setting;
    }

    /// Record a new `c(userversion)`.
    pub fn set_user_version(&mut self, version: f64) {
        self.user_version = version;
    }

    /// Whether a number was drawn from one of the generators, or one of them was seeded, since
    /// `before`. `set rng` alone moves none.
    pub(crate) fn has_moved_since(&self, before: &Self) -> bool {
        self.mt != before.mt || self.kiss != before.kiss
    }

    /// `c(rng)`.
    #[must_use]
    pub fn setting(&self) -> RngSetting {
        self.setting
    }

    /// The generator in use, `c(rng_current)`.
    #[must_use]
    pub fn current(&self) -> RngSetting {
        match self.setting {
            RngSetting::Default if self.user_version < 14.0 => RngSetting::Kiss32,
            RngSetting::Default => RngSetting::Mt64,
            chosen => chosen,
        }
    }

    fn uses_kiss32(&self) -> bool {
        self.current() == RngSetting::Kiss32
    }

    /// The generator in use, if Rustata cannot draw from it bit-exactly.
    #[must_use]
    pub fn unsupported(&self) -> Option<UnsupportedRng> {
        if self.setting == RngSetting::Mt64s {
            Some(UnsupportedRng::Mt64s)
        } else if self.user_version < 4.0 {
            Some(UnsupportedRng::BeforeVersion4)
        } else {
            None
        }
    }

    /// The state of the generator in use as Stata's `c(rngstate)` code. For `mt64` that is `XAA`,
    /// the 312 state words as sixteen hex digits each, `0001`, the position in the state vector
    /// as eight hex digits, and four check digits. The code for `mt64s` only names the generator.
    #[must_use]
    pub fn state_code(&self) -> String {
        use std::fmt::Write as _;
        if self.uses_kiss32() {
            return self.kiss.state_code();
        }
        let mut out = String::with_capacity(19 + NN * 16);
        out.push_str(if self.current() == RngSetting::Mt64s {
            STREAM_CODE_PREFIX
        } else {
            STATE_CODE_PREFIX
        });
        for word in self.mt.mt.iter() {
            let _ = write!(out, "{word:016x}");
        }
        let _ = write!(out, "{STATE_CODE_MARK}{:08x}", self.mt.mti);
        let check = state_code_check(&out);
        out.push_str(&check);
        out
    }

    /// This generator with the state of a `c(rngstate)` code; `None` unless the code is a valid
    /// one of the generator in use. An `mt64s` state is accepted but not read, because draws
    /// from that generator are refused anyway.
    #[must_use]
    pub fn with_state_code(&self, code: &str) -> Option<Self> {
        let mut state = self.clone();
        match self.current() {
            RngSetting::Kiss32 => state.kiss = Kiss32::from_state_code(code)?,
            RngSetting::Mt64s => {
                // Stata's codes also have the seed and the number of the stream (12 digits).
                let (text, check) = code.split_at_checked(code.len().checked_sub(4)?)?;
                let own = STREAM_CODE_PREFIX.len() + NN * 16 + STATE_CODE_MARK.len() + 8;
                let valid = text.starts_with(STREAM_CODE_PREFIX)
                    && [own, own + 12].contains(&text.len())
                    && state_code_check(text) == check;
                valid.then_some(())?;
            }
            RngSetting::Default | RngSetting::Mt64 => state.mt = Mt64::from_state_code(code)?,
        }
        Some(state)
    }

    /// Notes every draw from now on, for [`Self::repeat_draws`].
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn note_draws(&mut self) {
        self.noted = Some(Box::default());
    }

    /// The draws since [`Self::note_draws`]; `None` if they do not lead from the state of then to
    /// this one.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn take_noted_draws(&mut self) -> Option<Draws> {
        let noted = self.noted.take().filter(|noted| !noted.broken);
        noted.map(|noted| *noted)
    }

    /// Go on as after these draws. As fast as possible: nobody gets the numbers.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn repeat_draws(&mut self, draws: &Draws) {
        let slow = self.uses_kiss32() || self.unsupported().is_some();
        for &(draw, count) in &draws.runs {
            match draw {
                Draw::Variates(at) => {
                    let Variates {
                        name,
                        parameters,
                        count: size,
                    } = &draws.variates[at];
                    let parameters = parameters.iter().map(|x| f64::from_bits(*x));
                    let parameters: Vec<f64> = parameters.collect();
                    let mut numbers = vec![0.0; *size];
                    for _ in 0..count {
                        let Ok(()) = random::fill(name, &parameters, &mut numbers, self);
                    }
                }
                Draw::Uniform | Draw::Raw if !slow => self.mt.skip(count),
                Draw::Normal if !slow => (0..count).for_each(|_| self.skip_normal()),
                Draw::Uniform => (0..count).for_each(|_| _ = self.draw_uniform()),
                Draw::Raw => (0..count).for_each(|_| _ = self.draw_raw()),
                Draw::Normal => (0..count).for_each(|_| _ = self.draw_normal()),
            }
        }
    }

    #[inline]
    fn note(&mut self, draw: Draw) {
        if let Some(noted) = &mut self.noted {
            noted.note(draw, 1);
        }
    }

    /// `runiform()` (NaN from an [`UnsupportedRng`]).
    pub fn uniform(&mut self) -> f64 {
        self.note(Draw::Uniform);
        self.draw_uniform()
    }

    /// Fills `out` as [`random::fill`] does.
    pub(crate) fn fill_variates(&mut self, name: &str, parameters: &[f64], out: &mut [f64]) {
        let before = self.noted.take();
        self.noted = before.as_ref().map(|_| Box::default());
        let Ok(()) = random::fill(name, parameters, out, self);
        let own = std::mem::replace(&mut self.noted, before);
        let (Some(noted), Some(own)) = (&mut self.noted, own) else {
            return;
        };
        match own.runs[..] {
            [] => {}
            // One uniform for each number. A single number can be so by chance.
            [(Draw::Uniform, draws)] if draws == out.len() && draws > 8 => {
                noted.note(Draw::Uniform, draws);
            }
            _ => noted.note_variates(Variates {
                name: name.to_string(),
                parameters: parameters.iter().map(|x| x.to_bits()).collect(),
                count: out.len(),
            }),
        }
    }

    /// One number of [`random::fill`]; `None` from an [`UnsupportedRng`].
    pub(crate) fn variate(&mut self, name: &str, parameters: &[f64]) -> Option<f64> {
        let mut out = [f64::NAN];
        self.unsupported().is_none().then(|| {
            self.fill_variates(name, parameters, &mut out);
            out[0]
        })
    }

    /// Fills `out` with the next values of [`Self::uniform`].
    pub(crate) fn fill_uniform(&mut self, out: &mut [f64]) {
        if out.is_empty() {
            return;
        }
        if let Some(noted) = &mut self.noted {
            noted.note(Draw::Uniform, out.len());
        }
        if self.uses_kiss32() || self.unsupported().is_some() {
            out.fill_with(|| self.draw_uniform());
        } else {
            self.mt.fill_real3(out);
        }
    }

    fn draw_uniform(&mut self) -> f64 {
        if self.unsupported().is_some() {
            f64::NAN
        } else if self.uses_kiss32() {
            self.kiss.uniform()
        } else {
            real3(self.mt.next_u64())
        }
    }

    /// Next raw 64-bit integer (`None` from an [`UnsupportedRng`]); `runiformint()` reads its top
    /// bits.
    pub fn raw_u64(&mut self) -> Option<u64> {
        self.note(Draw::Raw);
        self.draw_raw()
    }

    fn draw_raw(&mut self) -> Option<u64> {
        if self.unsupported().is_some() {
            None
        } else if self.uses_kiss32() {
            Some(self.kiss.next_u64())
        } else {
            Some(self.mt.next_u64())
        }
    }

    /// `rnormal()` (standard normal; NaN from an [`UnsupportedRng`]).
    pub fn normal(&mut self) -> f64 {
        self.note(Draw::Normal);
        self.draw_normal()
    }

    /// Fills `out` with the next values of [`Self::normal`].
    pub(crate) fn fill_normal(&mut self, out: &mut [f64]) {
        // The outputs for a whole state are not worth it for a few numbers.
        if out.len() < 32 || self.uses_kiss32() || self.unsupported().is_some() {
            return out.fill_with(|| self.normal());
        }
        if let Some(noted) = &mut self.noted {
            noted.note(Draw::Normal, out.len());
        }
        Arch::new().dispatch(Normals(&mut self.mt, out));
    }

    fn draw_normal(&mut self) -> f64 {
        if self.unsupported().is_some() {
            return f64::NAN;
        }
        let (negative, entry) = if self.uses_kiss32() {
            self.kiss.sign_and_entry()
        } else {
            let sign = self.mt.next_u64();
            (sign >> 63 == 1, (self.mt.next_u64() >> 58) as usize)
        };
        let f = self.draw_uniform();
        let [p, y, z, d] = STATA_NORMAL_TABLE[entry].map(f64::from_bits);
        let x = if f >= p {
            y + f * z
        } else if entry <= RECT_ENTRIES {
            cell_left(entry) + f * d
        } else {
            self.draw_outside_rectangles(entry)
        };
        if negative { -x } else { x }
    }

    /// Goes on as [`Self::draw_normal`] of `mt64`.
    fn skip_normal(&mut self) {
        self.mt.skip(1);
        let entry = (self.mt.next_u64() >> 58) as usize;
        let f = real3(self.mt.next_u64());
        if entry > RECT_ENTRIES && f < f64::from_bits(STATA_NORMAL_TABLE[entry][0]) {
            self.draw_outside_rectangles(entry);
        }
    }

    fn draw_outside_rectangles(&mut self, entry: usize) -> f64 {
        outside_rectangles(entry, || self.draw_uniform())
    }
}

/// The rejection rules of the tail and of the wedges.
#[inline(always)]
fn outside_rectangles(entry: usize, mut uniform: impl FnMut() -> f64) -> f64 {
    if entry == TAIL_ENTRY {
        loop {
            let u = uniform();
            let v = uniform();
            let x = (TAIL_START * TAIL_START - 2.0 * v.ln()).sqrt();
            if u * x < TAIL_START {
                break x;
            }
        }
    } else {
        let wedge = entry - RECT_ENTRIES - 1;
        let a = wedge as f64 * CELL;
        let b = a + CELL;
        let e = wedge_scales()[wedge];
        loop {
            let mut u = uniform();
            let mut v = uniform();
            if u > v {
                std::mem::swap(&mut u, &mut v);
            }
            let x = a + u * CELL;
            if v <= u + e * (((b * b - x * x) / 2.0).exp() - 1.0) {
                break x;
            }
        }
    }
}

/// Cell width.
const CELL: f64 = 0.125;
/// Entries `1..=RECT_ENTRIES` are rectangles over cells `0..RECT_ENTRIES` (`[0, 31/8)`).
const RECT_ENTRIES: usize = 31;
/// Entry holding the tail beyond [`TAIL_START`].
const TAIL_ENTRY: usize = 63;
const TAIL_START: f64 = RECT_ENTRIES as f64 * CELL;
/// Entries whose rectangle mass exceeds one table slot (cells `0..LARGE_ENTRIES`).
#[cfg(test)]
const LARGE_ENTRIES: usize = 15;

/// Left edge of the rectangle cell of entry `e` (`1..=31`).
const fn cell_left(e: usize) -> f64 {
    (e as f64 - 1.0) * CELL
}

/// Start and slope of a draw by its table entry, 64 further on if `f` is below the threshold.
const NORMAL_LINES: [[f64; 2]; 128] = {
    let mut lines = [[0.0; 2]; 128];
    let mut entry = 0;
    while entry < 64 {
        let [_, y, z, d] = STATA_NORMAL_TABLE[entry];
        lines[entry] = [f64::from_bits(y), f64::from_bits(z)];
        lines[64 + entry] = [cell_left(entry), f64::from_bits(d)];
        entry += 1;
    }
    lines
};

/// Stata's tabulated `rnormal()` constants per alias-table entry, as IEEE-754 bit patterns:
/// `[P_j, Y_j, Z_j, D_j]` (threshold; alias-branch offset and slope; rectangle-branch slope).
/// Entry 0 has no mass (`P = 0`: always its alias, `X = f h`); entry 15 is the one full
/// rectangle (`P = 1`); wedge and tail entries (32..=63) have no rectangle branch (`D = 0`).
/// Recovered black-box (see the module docs); [`tests::recovered_table_matches_alias_construction`]
/// checks every constant against the alias construction it tabulates.
#[rustfmt::skip]
const STATA_NORMAL_TABLE: [[u64; 4]; 64] = [
    [0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x3fc0_0000_0000_0000, 0x0000_0000_0000_0000], // 0
    [0x3feb_07fa_e0e2_3834, 0xbfe1_c2b6_c161_3187, 0x3fe9_c2b6_c161_3187, 0x3fc2_f0eb_9dd1_0af6], // 1
    [0x3fe3_e4f9_77c1_a97e, 0x3fa6_d258_269c_00d0, 0x3fd5_25b4_fb2c_7fe6, 0x3fc9_bc60_5040_cf63], // 2
    [0x3fe8_3016_6540_b04a, 0xbf88_9f32_be3a_050f, 0x3fe0_627c_caf8_e814, 0x3fc5_2aeb_bd35_24ee], // 3
    [0x3fce_5507_039f_0e85, 0x3fdd_83f6_eee3_88bb, 0x3fc4_f812_2238_ee8a, 0x3fe0_e139_a612_64f9], // 4
    [0x3fee_165c_5dc5_07fb, 0xbff5_761c_9457_0db0, 0x4000_bb0e_4a2b_86d8, 0x3fc1_0461_fe0a_c69e], // 5
    [0x3fd3_07d7_0a13_3e62, 0x3fe6_4ea7_1358_200b, 0x3fc6_c563_b29f_7fd4, 0x3fda_e76c_c4cc_e6de], // 6
    [0x3fea_faaa_3be5_180e, 0x3fca_0668_63d7_17ef, 0x3fe9_7e65_e70a_3a04, 0x3fc2_fa44_b3ec_6438], // 7
    [0x3feb_0b3d_5b31_2143, 0x3fd4_58af_a7ef_ce0c, 0x3fe9_d3a8_2c08_18fa, 0x3fc2_eea3_298d_0891], // 8
    [0x3fd3_73f3_8cb8_6e42, 0x3ff1_206b_1e38_647a, 0x3fc6_fca7_0e3c_dc33, 0x3fda_51e7_4f37_39e5], // 9
    [0x3fcf_34ef_c33b_56f9, 0x3ff3_5aed_81a0_3b7a, 0x3fc5_2893_f2fe_2432, 0x3fe0_681c_c9d6_da38], // 10
    [0x3fe7_7447_73f6_1830, 0x3ff0_82cc_2791_46ea, 0x3fdd_f4cf_61ba_e457, 0x3fc5_d46b_74f2_9dc2], // 11
    [0x3fe9_f29f_f517_e78e, 0x3fee_d9cf_f191_eae9, 0x3fe5_2630_0e6e_1517, 0x3fc3_bb61_a80d_6e6d], // 12
    [0x3fe0_9b81_2854_1db3, 0x3ff7_d796_f626_d65e, 0x3fd0_a1a4_2764_a688, 0x3fce_d45d_d516_3429], // 13
    [0x3fec_c80b_95d2_4a0a, 0x3fe4_3b17_6217_3cd4, 0x3ff3_e274_4ef4_6196, 0x3fc1_ca0c_4be4_4c39], // 14
    [0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000, 0x3fc0_0000_0000_0000], // 15
    [0x3feb_a4b4_36e8_3ad4, 0xbfe5_616b_144c_97c3, 0x3fed_616b_144c_97c3, 0x3fc2_8588_b014_1e5d], // 16
    [0x3fe5_5c73_f677_3b10, 0xbfc0_201f_45db_9476, 0x3fd8_100f_a2ed_ca3b, 0x3fc7_f800_3624_38a6], // 17
    [0x3fe0_402d_fd3d_c1a1, 0xbf70_4ce1_b06b_714f, 0x3fd0_4133_86c1_adc5, 0x3fcf_819e_f4f1_ea76], // 18
    [0x3fd8_57a9_4283_500a, 0x3fc6_2dcf_fafa_9f06, 0x3fc9_d230_0505_60fa, 0x3fd5_0882_2752_7af1], // 19
    [0x3fd1_f2f0_557f_5256, 0x3fc9_c387_f75d_8460, 0x3fc6_3c78_08a2_7ba0, 0x3fdc_8679_f2c8_b8bb], // 20
    [0x3fca_0f22_be9d_3248, 0x3fd5_f478_5f7a_9e86, 0x3fc4_170f_410a_c2f5, 0x3fe3_a5cb_047c_a645], // 21
    [0x3fc2_9fa5_4c63_41e4, 0x3fd6_a349_01d8_8bdc, 0x3fc2_b96d_fc4e_e849, 0x3feb_7df2_1fd7_03dc], // 22
    [0x3fba_34ea_57d8_ce38, 0x3fe3_8b37_dfcd_fe15, 0x3fc1_d320_80c8_07ab, 0x3ff3_8978_0c5d_77fe], // 23
    [0x3fb2_2721_3fd7_7687, 0x3fe3_b1d8_c6db_d6f5, 0x3fc1_389c_e490_a42c, 0x3ffc_3476_ac6e_b2f5], // 24
    [0x3fa8_c222_6d7a_e52f, 0x3feb_cbf7_9bc4_97e3, 0x3fc0_d021_90ed_a073, 0x4004_ae0e_0ec9_7edb], // 25
    [0x3fa0_9f38_e18a_2820, 0x3fef_dda3_fecf_d930, 0x3fc0_8970_04c0_9b40, 0x400e_cd78_9ff0_fbb6], // 26
    [0x3f95_f90f_6ce8_7b40, 0x3fef_e98b_9748_4455, 0x3fc0_59d1_a2de_eeab, 0x4017_4d2b_1ff0_0fad], // 27
    [0x3f8c_9897_d147_e601, 0x3ff1_f8bf_ef87_3770, 0x3fc0_3a00_83c6_4481, 0x4021_e791_44c3_b0d3], // 28
    [0x3f82_51bf_7a2b_0fc0, 0x3ff3_fb60_fb1d_cbae, 0x3fc0_24f8_2711_a294, 0x402b_f2d8_fd6a_8459], // 29
    [0x3f77_1b92_ecaa_a781, 0x3ff5_fd18_5ba4_9534, 0x3fc0_173d_22db_5661, 0x4036_2838_1d9c_1e2b], // 30
    [0x3f6c_b220_72d2_0a01, 0x3ff7_fe33_40cc_cb50, 0x3fc0_0e65_f999_a580, 0x4041_d7a2_c7db_a690], // 31
    [0x3fa0_f125_032e_bb80, 0xbf71_8592_3889_9a87, 0x3fc0_8c2c_91c4_4cd4, 0x0000_0000_0000_0000], // 32
    [0x3fb4_cb4b_99b3_4a80, 0x3fbd_2bc2_9ea1_2871, 0x3fc1_6a1e_b0af_6bc7, 0x0000_0000_0000_0000], // 33
    [0x3fc0_14ef_db76_8420, 0x3fcd_b36f_b5da_5ab4, 0x3fc2_4c90_4a25_a54c, 0x0000_0000_0000_0000], // 34
    [0x3fc5_0bb4_3fca_5b60, 0x3fd6_6d02_4174_699b, 0x3fc3_25fb_7d17_2cca, 0x0000_0000_0000_0000], // 35
    [0x3fc9_1934_de5f_7960, 0xbf9f_385c_ebb0_d54c, 0x3fc3_e70b_9d76_1aa9, 0x0000_0000_0000_0000], // 36
    [0x3fcc_1d6a_7308_f660, 0x3fb6_fe2d_6b6d_5dac, 0x3fc4_80e9_4a49_512a, 0x0000_0000_0000_0000], // 37
    [0x3fce_0a5c_2f4c_7940, 0x3fdd_8bf4_c656_f3b5, 0x3fc4_e816_7352_1896, 0x0000_0000_0000_0000], // 38
    [0x3fce_e3c4_1ec7_e380, 0x3fca_e91b_8b64_adfe, 0x3fc5_16e4_749b_5202, 0x0000_0000_0000_0000], // 39
    [0x3fce_bd2b_3e5c_32a0, 0x3fe2_bc5e_82f6_4cbf, 0x3fc5_0e85_f426_cd03, 0x0000_0000_0000_0000], // 40
    [0x3fcd_b6d2_8b12_4480, 0x3fd5_94d7_4477_d11d, 0x3fc4_d651_7710_5dc6, 0x0000_0000_0000_0000], // 41
    [0x3fcb_f9d9_a288_3020, 0xbfa1_e67b_b5b9_20b8, 0x3fc4_799e_ed6e_482e, 0x0000_0000_0000_0000], // 42
    [0x3fc9_b41d_6470_9db0, 0x3fb7_f5a1_d583_37d6, 0x3fc4_052f_153e_6415, 0x0000_0000_0000_0000], // 43
    [0x3fc7_1441_e5cd_6588, 0x3fde_3d81_eef3_70e4, 0x3fc3_84fc_2219_1e38, 0x0000_0000_0000_0000], // 44
    [0x3fc4_4646_15fb_7898, 0x3fe7_3f47_1d3f_eaef, 0x3fc3_02e3_8b00_5445, 0x0000_0000_0000_0000], // 45
    [0x3fc1_70e1_9334_9d18, 0x3fcd_79d8_c25b_90ae, 0x3fc2_8627_3da4_6f52, 0x0000_0000_0000_0000], // 46
    [0x3fbd_6797_c901_ed50, 0x3fe3_7b1e_4998_5e7e, 0x3fc2_1386_d99e_860a, 0x0000_0000_0000_0000], // 47
    [0x3fb8_4dd9_a711_2d78, 0x3fd7_292b_fe31_ab42, 0x3fc1_ada8_039c_a97c, 0x0000_0000_0000_0000], // 48
    [0x3fb3_b4b7_f2ae_96f0, 0x3feb_aa9a_4ae4_3533, 0x3fc1_5596_d46f_2b34, 0x0000_0000_0000_0000], // 49
    [0x3faf_5c10_9c27_1398, 0xbf80_b3ee_1807_dc94, 0x3fc1_0b3e_e180_7dc9, 0x0000_0000_0000_0000], // 50
    [0x3fa8_7edb_6920_cd48, 0x3fbe_6460_d6f1_0c81, 0x3fc0_cdcf_9487_79bf, 0x0000_0000_0000_0000], // 51
    [0x3fa2_c9ee_7bf5_f2e0, 0x3fdf_b1fb_56f3_4a36, 0x3fc0_9c09_5219_6b94, 0x0000_0000_0000_0000], // 52
    [0x3f9c_4f6a_62b7_98e0, 0x3fe7_e2e2_8535_278d, 0x3fc0_7475_eb2b_61cc, 0x0000_0000_0000_0000], // 53
    [0x3f94_f409_02bb_8728, 0x3fcf_aa6f_a60d_2583, 0x3fc0_5590_59f2_da7d, 0x0000_0000_0000_0000], // 54
    [0x3f8e_79f8_3884_6bb8, 0x3fef_f088_1662_0d76, 0x3fc0_3ddf_a677_ca28, 0x0000_0000_0000_0000], // 55
    [0x3f85_c81b_8b68_db28, 0x3fe3_f4fd_f990_e054, 0x3fc0_2c08_19bc_7eb1, 0x0000_0000_0000_0000], // 56
    [0x3f7e_9a30_24b9_5ef8, 0x3fd7_f095_6b87_0864, 0x3fc0_1ed5_28f1_ef38, 0x0000_0000_0000_0000], // 57
    [0x3f75_21e0_a915_7320, 0x3feb_fab0_8444_d4de, 0x3fc0_153d_eeec_ac89, 0x0000_0000_0000_0000], // 58
    [0x3f6c_b17a_65bc_2780, 0x3ff1_fe33_4b40_529c, 0x3fc0_0e65_a5fd_6b22, 0x0000_0000_0000_0000], // 59
    [0x3f63_2726_cb86_c148, 0xbf33_32a4_5a1a_cc77, 0x3fc0_0999_522d_0d66, 0x0000_0000_0000_0000], // 60
    [0x3f59_2488_ead0_61bc, 0x3fbf_f368_c949_3a1d, 0x3fc0_064b_9b5b_62f2, 0x0000_0000_0000_0000], // 61
    [0x3f50_3a90_b160_6b8e, 0x3fdf_fdf8_2a18_a911, 0x3fc0_040f_abce_adde, 0x0000_0000_0000_0000], // 62
    [0x3f7b_f376_63a4_a43f, 0x3fe7_f8f6_d7e4_478b, 0x3fc0_1c24_a06e_e1d5, 0x0000_0000_0000_0000], // 63
];

/// Wedge acceptance scales `E_i = min(1/(b h), 1/(exp((b²-a²)/2)-1))` per wedge cell `[a, b)`.
fn wedge_scales() -> &'static [f64; RECT_ENTRIES] {
    static SCALES: OnceLock<[f64; RECT_ENTRIES]> = OnceLock::new();
    SCALES.get_or_init(|| {
        let mut scales = [0.0f64; RECT_ENTRIES];
        for (wedge, scale) in scales.iter_mut().enumerate() {
            let a = wedge as f64 * CELL;
            let b = a + CELL;
            *scale = (1.0 / (b * CELL)).min(1.0 / (((b * b - a * a) / 2.0).exp() - 1.0));
        }
        scales
    })
}

/// The alias construction Stata's table tabulates (thresholds and alias targets), computed in
/// double precision: the provenance check for [`STATA_NORMAL_TABLE`].
#[cfg(test)]
struct NormalTable {
    threshold: [f64; 64],
    alias: [usize; 64],
}

#[cfg(test)]
fn half_normal_density(x: f64) -> f64 {
    (2.0 / std::f64::consts::PI).sqrt() * (-x * x / 2.0).exp()
}

#[cfg(test)]
fn build_normal_table() -> NormalTable {
    use statrs::function::erf::{erf, erfc};
    let root2 = std::f64::consts::SQRT_2;
    // Mass of every entry in units of one table slot (1/64).
    let mut mass = [0.0f64; 64];
    for (e, m) in mass.iter_mut().enumerate().take(RECT_ENTRIES + 1).skip(1) {
        *m = 64.0 * CELL * half_normal_density(e as f64 * CELL);
    }
    for wedge in 0..RECT_ENTRIES {
        let a = wedge as f64 * CELL;
        let b = a + CELL;
        mass[RECT_ENTRIES + 1 + wedge] =
            64.0 * ((erf(b / root2) - erf(a / root2)) - CELL * half_normal_density(b));
    }
    mass[TAIL_ENTRY] = 64.0 * erfc(TAIL_START / root2);

    let mut remaining = mass;
    let mut threshold = [1.0f64; 64];
    let mut alias = [0usize; 64];
    let larges: Vec<usize> = (1..=LARGE_ENTRIES).collect();
    // Phase 1: every wedge and the tail takes the large entry with the most remaining mass.
    for small in RECT_ENTRIES + 1..64 {
        let mut best = larges[0];
        for &l in &larges[1..] {
            if remaining[l] > remaining[best] {
                best = l;
            }
        }
        threshold[small] = remaining[small];
        alias[small] = best;
        remaining[best] -= 1.0 - remaining[small];
    }
    // Phase 2: the empty entry 0 and the outer rectangles walk the large entries in order; a
    // large entry whose remaining mass drops below one slot is aliased to the next one.
    let mut current = 0usize;
    let smalls = std::iter::once(0).chain(LARGE_ENTRIES + 1..=RECT_ENTRIES);
    for first in smalls {
        let mut small = first;
        loop {
            let large = larges[current];
            threshold[small] = remaining[small];
            alias[small] = large;
            remaining[large] -= 1.0 - remaining[small];
            if remaining[large] < 1.0 && current + 1 < larges.len() {
                small = large;
                current += 1;
                continue;
            }
            break;
        }
    }
    threshold[larges[larges.len() - 1]] = 1.0;
    NormalTable { threshold, alias }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt64_matches_reference_first_outputs_for_seed_one() {
        // Stata 19.5: `set seed 1` then runiform() (hex-exact).
        let mut rng = StataRng::new(1);
        let expected = [
            "0x1.122deafddb434p-3",
            "0x1.175c928118c7cp-3",
            "0x1.ce0b479deb992p-2",
            "0x1.5876015e4d720p-6",
        ];
        for hex in expected {
            let got = rng.uniform();
            assert_eq!(got, parse_hex(hex), "{hex}");
        }
    }

    #[test]
    fn rnormal_matches_stata_for_seed_one() {
        // Stata 19.5: `set seed 1`, rnormal() = .94173812887872099 (bit-exact), then runiform()
        // is draw 4.
        let mut rng = StataRng::new(1);
        let z = rng.normal();
        assert_eq!(z.to_bits(), 0.941_738_128_878_721_f64.to_bits(), "{z}");
        assert_eq!(rng.uniform(), parse_hex("0x1.5876015e4d720p-6"));
    }

    #[test]
    fn rnormal_is_bit_exact_on_alias_and_rectangle_draws() {
        // Stata 19.5 `set seed 20261209`, rnormal() draws 1..=12 as exact IEEE-754 bits (alias
        // branches of wedge, tail and rectangle entries, and two rectangle-branch draws).
        let expected: [u64; 12] = [
            0xbfef_1019_6cb2_a6d9,
            0xbff1_ff2a_878f_516e,
            0x3fd0_fec8_b970_3e90,
            0x3ff8_7935_e815_3057,
            0xbfe9_1964_8cb0_9d77,
            0xbff0_8177_e324_c2aa,
            0x3fdd_21f9_b8a5_7dce,
            0xbfef_e29c_075c_53ad,
            0xbff3_d235_84ba_2773,
            0xbfd5_b2e1_1ca0_ffeb,
            0x3fd3_0776_108a_a8b6,
            0xc000_a9e3_5928_b5c7,
        ];
        let mut rng = StataRng::new(20_261_209);
        for (i, bits) in expected.into_iter().enumerate() {
            let z = rng.normal();
            assert_eq!(
                z.to_bits(),
                bits,
                "draw {}: {z} vs {}",
                i + 1,
                f64::from_bits(bits)
            );
        }
    }

    #[test]
    fn blocks_of_normals_are_the_single_ones() {
        // Starts at every position of the state, lengths around its size, and enough numbers for
        // each entry of the table with each of its branches.
        let mut lengths = vec![0, 1, 31, 32, 33, 103, 104, 105, 311, 312, 313, 1000];
        lengths.extend([200_000]);
        for (at, length) in (0..NN + 2).zip(lengths.iter().cycle()) {
            for seeded in [true, false] {
                let mut one = if seeded {
                    StataRng::new(at as u64)
                } else {
                    StataRng::default()
                };
                (0..at).for_each(|_| _ = one.uniform());
                let mut block = one.clone();
                one.note_draws();
                block.note_draws();
                let expected: Vec<u64> = (0..*length).map(|_| one.normal().to_bits()).collect();
                let mut found = vec![f64::NAN; *length];
                block.fill_normal(&mut found);
                let found: Vec<u64> = found.into_iter().map(f64::to_bits).collect();
                assert!(found == expected, "{length} normals from position {at}");
                assert!(block == one, "the state after {length} normals from {at}");
                let [one, block] = [one, block].map(|mut rng| rng.take_noted_draws());
                assert_eq!(one.map(|x| x.runs), block.map(|x| x.runs));
            }
        }
        // The other generators.
        for (version, setting) in [(10.0, RngSetting::Default), (18.0, RngSetting::Mt64s)] {
            let mut one = StataRng::new(5);
            one.set_user_version(version);
            one.select(setting);
            one.reseed(7, version);
            let mut block = one.clone();
            let expected: Vec<u64> = (0..100).map(|_| one.normal().to_bits()).collect();
            let mut found = vec![0.0; 100];
            block.fill_normal(&mut found);
            let found: Vec<u64> = found.into_iter().map(f64::to_bits).collect();
            assert!(found == expected && block == one);
        }
    }

    #[test]
    fn recovered_table_matches_alias_construction() {
        let t = build_normal_table();
        assert_eq!(t.alias[0], 1);
        assert_eq!(t.threshold[LARGE_ENTRIES], 1.0);
        assert!(t.threshold.iter().all(|p| (0.0..=1.0).contains(p)));
        for (entry, row) in STATA_NORMAL_TABLE.iter().enumerate() {
            let [p, y, z, d] = row.map(f64::from_bits);
            // The computed construction rides on `statrs`' erf, whose error accumulates along the
            // alias chain (~1e-9), so it only bounds the tabulated thresholds loosely; the affine
            // constants below are checked tightly against each other and the alias targets.
            let computed = t.threshold[entry];
            assert!((p - computed).abs() <= 1e-8, "P_{entry}: {p} vs {computed}");
            if entry != LARGE_ENTRIES {
                // Alias branch: f in [P, 1) maps onto the alias cell [left, left + h).
                let left = cell_left(t.alias[entry]);
                assert!((y + p * z - left).abs() < 1e-12, "Y_{entry}/Z_{entry}");
                assert!((y + z - (left + CELL)).abs() < 1e-12, "Y_{entry}/Z_{entry}");
            }
            if (1..=RECT_ENTRIES).contains(&entry) {
                // Rectangle branch: f in [0, P) spreads over the cell [(j-1)h, jh).
                assert!((p * d - CELL).abs() < 1e-12, "D_{entry}");
            } else {
                assert_eq!(d, 0.0, "D_{entry}");
            }
        }
    }

    #[test]
    fn state_codes_are_statas_own() {
        // Stata 19.5 `c(rngstate)` after `set seed 3`: 5011 characters with this start and end.
        let mut rng = StataRng::new(3);
        let code = rng.state_code();
        assert_eq!(code.len(), 5011);
        assert!(code.starts_with("XAA000000000000000308f5dc87e5c07d889170be13514488e"));
        assert!(code.ends_with("55731a41e0cd9db0001000001383c76"));
        rng.uniform();
        let code = rng.state_code();
        assert!(code.ends_with("477cc6b90001000000010ab9"));
        let mut copy = rng.with_state_code(&code).expect("own code");
        assert_eq!(copy.uniform().to_bits(), rng.uniform().to_bits());
        // One digit changed, dropped, or added; upper-case digits; another prefix; no code at all.
        let digit = if code[3..].starts_with('0') { "1" } else { "0" };
        for bad in [
            format!("{}{digit}{}", &code[..3], &code[4..]),
            code[..5010].to_string(),
            format!("{code}0"),
            code.to_ascii_uppercase(),
            code.replacen("XAA", "XAB", 1),
            "XAA".to_string(),
            "X\u{e9}\u{e9}".to_string(),
        ] {
            assert!(rng.with_state_code(&bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn first_draw_seeds_a_fresh_session() {
        // Stata 19.5 without `set seed`: no words yet, and position 313.
        let fresh = StataRng::default();
        let code = fresh.state_code();
        assert_eq!(code, format!("XAA{}0001000001391839", "0".repeat(NN * 16)));
        let mut rng = StataRng::new(1).with_state_code(&code).expect("fresh");
        assert_eq!(rng.state_code(), code);
        let first = StataRng::new(DEFAULT_SEED).uniform();
        assert_eq!(rng.uniform().to_bits(), first.to_bits());
        // Any other position past the end draws a new block from the words, like 312.
        let mut seeded = Mt64::new(5);
        seeded.mti = NN + 2;
        assert_eq!(seeded.next_u64(), Mt64::new(5).next_u64());
    }

    #[test]
    fn old_versions_draw_from_kiss32() {
        // Stata 19.5: `version 13` or `version 11`, `set seed 20131`, `c(rngstate)`, `rnormal()`.
        for (version, code, draws) in [
            (
                13.0,
                "X823fee47c43f462544a474abacbdd93d00041fe6",
                [
                    0x3fe7_a199_40f0_c7bc_u64,
                    0xbff5_1a40_156e_c37a,
                    0xbfed_464e_18bd_0361,
                    0x3ff2_fb65_ff37_b7fa,
                    0x3fb2_c81f_6f8a_1d24,
                ],
            ),
            (
                11.0,
                "X823fee47c43f462544a474abacbdd93d00011fe3",
                [
                    0x3ff8_1cb0_c50d_9e9d,
                    0x3fd6_fc66_51a0_0ea5,
                    0xbfef_4e3e_4fcd_53f6,
                    0x3fff_8793_22ad_ec81,
                    0x3fdd_3e38_d708_5d22,
                ],
            ),
        ] {
            let mut rng = StataRng::default();
            rng.set_user_version(version);
            rng.reseed(20_131, version);
            assert_eq!(rng.state_code(), code);
            for bits in draws {
                assert_eq!(rng.normal().to_bits(), bits, "version {version}");
            }
        }
        // The start state; the 52 bits of `runiformint(1, 2^52)` after `set seed 77`; a changed
        // digit; the version digits 0 and 6; the code of the other generator.
        let mut rng = StataRng::default();
        let mt64_code = rng.state_code();
        rng.set_user_version(12.0);
        assert_eq!(
            rng.state_code(),
            "X075bcd151f123bb5159a55e50022865700053e56"
        );
        rng.reseed(77, 13.0);
        assert_eq!(rng.raw_u64().map(|v| v >> 12), Some(2_364_458_552_688_869));
        assert_eq!(rng.raw_u64().map(|v| v >> 12), Some(460_391_052_097_584));
        // The version digit.
        for (digit, versions) in [
            ("1", vec![4.0, 9.2, 11.1]),
            ("2", vec![11.2]),
            ("3", vec![12.0]),
            ("4", vec![12.05, 12.1, 13.9]),
            ("5", vec![11.19, 11.3, 14.0, 19.0]),
        ] {
            for version in versions {
                rng.reseed(77, version);
                assert_eq!(&rng.state_code()[36..37], digit, "version {version}");
            }
        }
        let good = "X58a3adc9c43f462544a474abacbdd93d00042793";
        assert!(rng.with_state_code(good).is_some());
        for bad in [
            "X58a3adc9c43f462544a474abacbdd93d00042794",
            "X58a3adc9c43f462544a474abacbdd93d0000278f",
            "X58a3adc9c43f462544a474abacbdd93d00062795",
            "x58a3adc9c43f462544a474abacbdd93d00042793",
            &mt64_code,
        ] {
            assert!(rng.with_state_code(bad).is_none(), "{bad}");
        }
        rng.set_user_version(16.0);
        assert_eq!(rng.state_code(), mt64_code);
        assert!(rng.with_state_code(good).is_none());
        rng.set_user_version(3.0);
        assert!(rng.uniform().is_nan());
    }

    #[test]
    fn repeating_the_draws_ends_where_drawing_did() {
        let old = |version| {
            let mut rng = StataRng::new(1);
            rng.set_user_version(version);
            rng.reseed(77, version);
            rng
        };
        for start in [StataRng::default(), StataRng::new(7), old(13.0), old(10.0)] {
            for before in [0, 1, 311, 312, 313] {
                for (uniforms, normals, raws) in
                    [(0, 0, 0), (1, 0, 0), (312, 1, 1), (9, 40_000, 700)]
                {
                    let mut drawn = start.clone();
                    (0..before).for_each(|_| _ = drawn.uniform());
                    let mut repeated = drawn.clone();
                    drawn.note_draws();
                    (0..uniforms).for_each(|_| _ = drawn.uniform());
                    (0..normals).for_each(|_| _ = drawn.normal());
                    (0..raws).for_each(|_| _ = drawn.raw_u64());
                    (0..normals.min(20)).for_each(|_| _ = (drawn.uniform(), drawn.normal()));
                    let draws = drawn.take_noted_draws().unwrap();
                    repeated.repeat_draws(&draws);
                    assert!(repeated == drawn, "{before} {uniforms} {normals} {raws}");
                    assert_eq!(repeated.normal().to_bits(), drawn.normal().to_bits());
                }
            }
        }
    }

    #[test]
    fn repeating_variates_ends_where_drawing_did() {
        let functions: [(&str, &[f64]); 9] = [
            ("rgamma", &[2.5, 1.0]),
            ("rgamma", &[0.4, 3.0]),
            ("rchi2", &[7.0]),
            ("rbeta", &[2.0, 3.5]),
            ("rt", &[5.0]),
            ("rpoisson", &[40.0]),
            ("rbinomial", &[1.0, 0.3]),
            ("rexponential", &[2.0]),
            ("rgamma", &[-1.0, 1.0]),
        ];
        for (name, parameters) in functions {
            for count in [1, 2, 9, 1_000] {
                let mut plain = StataRng::new(5);
                let mut noted = plain.clone();
                noted.note_draws();
                let (mut expected, mut numbers) = (vec![0.0; count], vec![0.0; count]);
                for _ in 0..3 {
                    noted.uniform();
                    noted.fill_variates(name, parameters, &mut numbers);
                    plain.uniform();
                    let Ok(()) = random::fill(name, parameters, &mut expected, &mut plain);
                    let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&numbers), bits(&expected), "{name}");
                }
                // The next numbers of the same kind, which take other draws.
                let draws = noted.take_noted_draws().unwrap();
                noted.repeat_draws(&draws);
                for _ in 0..3 {
                    plain.uniform();
                    let Ok(()) = random::fill(name, parameters, &mut expected, &mut plain);
                }
                assert!(noted == plain, "{name} {count}");
            }
        }
    }

    #[test]
    fn uniforms_drawn_at_once_are_those_drawn_one_by_one() {
        let uniform = |x: u64| ((x >> 12) as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0);
        for x in [0, 1, 4095, 4096, 4097, 1 << 63, u64::MAX - 4096, u64::MAX] {
            assert_eq!(real3(x).to_bits(), uniform(x).to_bits(), "{x}");
        }
        for version in [17.0, 13.0] {
            for before in [0, 1, 311, 312, 313] {
                for count in [0, 1, 2, 310, 312, 313, 625, 5_000] {
                    let mut single = StataRng::default();
                    single.set_user_version(version);
                    (0..before).for_each(|_| _ = single.uniform());
                    let (mut at_once, mut repeated) = (single.clone(), single.clone());
                    let mut numbers = vec![0.0; count];
                    at_once.note_draws();
                    at_once.fill_uniform(&mut numbers);
                    let expected = numbers.iter().all(|u| *u == single.uniform());
                    assert!(expected, "{version} {before} {count}");
                    repeated.repeat_draws(&at_once.take_noted_draws().unwrap());
                    assert!(at_once == single && repeated == single);
                }
            }
        }
    }

    #[test]
    fn draws_are_not_repeated_after_a_new_seed() {
        let mut rng = StataRng::new(7);
        rng.note_draws();
        rng.uniform();
        rng.reseed(7, 17.0);
        assert!(rng.take_noted_draws().is_none());
    }

    fn parse_hex(s: &str) -> f64 {
        let s = s.trim_start_matches("0x1.");
        let (mant, exp) = s.split_once('p').unwrap();
        let m = u64::from_str_radix(mant, 16).unwrap();
        let e: i32 = exp.parse().unwrap();
        (1.0 + m as f64 / (1u64 << 52) as f64) * 2f64.powi(e)
    }
}
