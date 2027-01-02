//! Mata date, calendar, and clock built-ins.
//!
//! Pure, host-independent implementations verified via black-box differential probes against
//! StataNow/SE 19.5:
//! - `date(s, mask [, topyear])`
//! - `clock(s, mask [, topyear])`, `Clock(s, mask [, topyear])`
//! - `monthly(s, mask [, topyear])`, `quarterly(s, mask [, topyear])`,
//!   `weekly(s, mask [, topyear])`, `halfyearly(s, mask [, topyear])`,
//!   `yearly(s, mask [, topyear])`
//! - the date and clock functions of numbers, in [`MataReal::date_function`]
//!
//! Note: `daily()` is intentionally omitted because live StataNow/SE 19.5 Mata returns `r(3499)`
//! for `daily()` (it is a Stata expression-language alias only).

use super::old_date::OldMask;
use super::*;

/// Earliest valid Stata daily date (`01jan0100`).
const MIN_STATA_DATE: i64 = -679_350;
/// Latest valid Stata daily date (`31dec9999`).
const MAX_STATA_DATE: i64 = 2_936_549;
/// Milliseconds per day (`24 * 60 * 60 * 1000`).
const MS_PER_DAY: i64 = 86_400_000;
/// Earliest valid `%tc` timestamp (`01jan0100 00:00:00.000`).
const MIN_TC_MS: i64 = MIN_STATA_DATE * MS_PER_DAY;
/// Latest valid `%tc` timestamp (`31dec9999 23:59:59.999`).
const MAX_TC_MS: i64 = MAX_STATA_DATE * MS_PER_DAY + (MS_PER_DAY - 1);

const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

/// UTC leap-second transition dates (`YYYY, M, D` of the `00:00:00 UTC` instant immediately after
/// each inserted positive leap second, from `1972-06-30` through `2016-12-31`).
const LEAP_SECOND_EPOCHS: &[(i64, u32, u32)] = &[
    (1972, 7, 1),
    (1973, 1, 1),
    (1974, 1, 1),
    (1975, 1, 1),
    (1976, 1, 1),
    (1977, 1, 1),
    (1978, 1, 1),
    (1979, 1, 1),
    (1980, 1, 1),
    (1981, 7, 1),
    (1982, 7, 1),
    (1983, 7, 1),
    (1985, 7, 1),
    (1988, 1, 1),
    (1990, 1, 1),
    (1991, 1, 1),
    (1992, 7, 1),
    (1993, 7, 1),
    (1994, 7, 1),
    (1996, 1, 1),
    (1997, 7, 1),
    (1999, 1, 1),
    (2006, 1, 1),
    (2009, 1, 1),
    (2012, 7, 1),
    (2015, 7, 1),
    (2017, 1, 1),
];

pub(super) fn register(
    map: &mut std::collections::HashMap<&'static str, super::BuiltinEntry>,
    next_id: &mut u16,
) {
    use crate::effects::BuiltinMeta as M;
    super::register_builtins!(map, next_id,
        "date" [M::PURE_READONLY] => |c| b_date_or_clock(c, DateClockKind::Daily),
        "date below version 10" [M::PURE_READONLY] => |c| b_date_or_clock(c, DateClockKind::OldDaily),
        "clock" [M::PURE_READONLY] => |c| b_date_or_clock(c, DateClockKind::ClockTc),
        "Clock" [M::PURE_READONLY] => |c| b_date_or_clock(c, DateClockKind::ClockTC),
        "monthly" [M::PURE_READONLY] => |c| b_periodic_str(c, PeriodicKind::Monthly),
        "quarterly" [M::PURE_READONLY] => |c| b_periodic_str(c, PeriodicKind::Quarterly),
        "weekly" [M::PURE_READONLY] => |c| b_periodic_str(c, PeriodicKind::Weekly),
        "halfyearly" [M::PURE_READONLY] => |c| b_periodic_str(c, PeriodicKind::HalfYearly),
        "yearly" [M::PURE_READONLY] => |c| b_periodic_str(c, PeriodicKind::Yearly),
        "year" | "month" | "day" | "dow" | "doy" | "week" | "quarter" | "halfyear"
            | "datepart" | "daysinmonth" | "firstdayofmonth" | "lastdayofmonth" | "mdy" | "dmy"
            | "yw" | "ym" | "yq" | "yh" | "wofd" | "mofd" | "qofd" | "hofd" | "yofd" | "dofw"
            | "dofm" | "dofq" | "dofh" | "dofy" | "isleapyear" | "nextleapyear"
            | "previousleapyear" | "birthday" | "nextbirthday" | "previousbirthday" | "age"
            | "age_frac" | "datediff" | "datediff_frac" | "cofd" | "Cofd" | "Cofc" | "cofC"
            | "dofc" | "dofC" | "hh" | "mm" | "ss" | "hhC" | "mmC" | "ssC" | "clockpart"
            | "Clockpart" | "isleapsecond" | "hms" | "Chms" | "dhms" | "Cdhms" | "mdyhms"
            | "Cmdyhms" | "clockdiff" | "clockdiff_frac" | "hours" | "minutes" | "seconds"
            | "msofhours" | "msofminutes" | "msofseconds" | "nextdow" | "nextweekday"
            | "previousdow" | "previousweekday" | "dayssincedow" | "dayssinceweekday"
            | "daysuntildow" | "daysuntilweekday" | "firstdowofmonth" | "firstweekdayofmonth"
            | "lastdowofmonth" | "lastweekdayofmonth" | "Clockdiff"
            | "Clockdiff_frac" [M::PURE_READONLY] => b_date_fn,
    );
}

// ---------------------------------------------------------------------------------------------
// Civil calendar primitives (Howard Hinnant's proleptic Gregorian algorithm, Stata epoch 1960-01-01)
// ---------------------------------------------------------------------------------------------

#[inline]
const fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468 + 3653
}

#[inline]
const fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days - 3653 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    (year, month, day)
}

#[inline]
const fn is_leap(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

#[inline]
const fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => 0,
    }
}

#[inline]
pub(super) const fn stata_mdy(year: i64, month: i64, day: i64) -> Option<i64> {
    if year < 100 || year > 9999 || month < 1 || month > 12 || day < 1 {
        return None;
    }
    let m = month as u32;
    if day > days_in_month(year, m) as i64 {
        return None;
    }
    Some(days_from_civil(year, m, day as u32))
}

#[inline]
const fn day_of_year(days: i64) -> i64 {
    let (y, _, _) = civil_from_days(days);
    days - days_from_civil(y, 1, 1) + 1
}

#[inline]
const fn stata_week(days: i64) -> i64 {
    let w = (day_of_year(days) - 1) / 7 + 1;
    if w > 52 { 52 } else { w }
}

fn leap_seconds_at_tc(tc_ms: i64) -> i64 {
    LEAP_SECOND_EPOCHS
        .iter()
        .filter(|&&(y, m, d)| days_from_civil(y, m, d) * MS_PER_DAY <= tc_ms)
        .count() as i64
}

fn is_leap_second_day(days: i64) -> Option<i64> {
    // Returns number of leap seconds strictly BEFORE the leap second ending `days`
    // iff `days + 1` is a UTC leap-second transition epoch.
    LEAP_SECOND_EPOCHS
        .iter()
        .position(|&(y, m, d)| days_from_civil(y, m, d) == days + 1)
        .map(|idx| idx as i64)
}

#[inline]
fn floor_to_i64(v: f64) -> Option<i64> {
    let f = v.floor();
    if (-9e15..=9e15).contains(&f) {
        Some(f as i64)
    } else {
        None
    }
}

#[inline]
fn trunc_to_i64(v: f64) -> Option<i64> {
    let t = v.trunc();
    if (-9e15..=9e15).contains(&t) {
        Some(t as i64)
    } else {
        None
    }
}

/// Decode an optional `topyear` scalar element:
/// - absent or missing (`.`..`.z`) -> `Ok(None)`
/// - finite in `[1000.0, 9999.0]` -> `Ok(Some(v.trunc() as i64))`
/// - finite outside `[1000.0, 9999.0]` -> `Err(())` (produces missing `.` even for 4-digit years)
#[inline]
fn decode_topyear(val: Option<MataReal>) -> Result<Option<i64>, ()> {
    let Some(r) = val else {
        return Ok(None);
    };
    let Some(v) = r.value() else {
        return Ok(None);
    };
    if (1000.0..=9999.0).contains(&v) {
        Ok(Some(v.trunc() as i64))
    } else {
        Err(())
    }
}

// ---------------------------------------------------------------------------------------------
// date(), clock(), Clock() parser
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DateClockKind {
    Daily,
    /// Below version 10, see [`OldMask`].
    OldDaily,
    ClockTc,
    ClockTC,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClockField {
    Day,
    Month,
    Year(Option<i64>),
    Hour,
    Minute,
    Second,
    Skip,
}

/// A part of a date string, and where it starts and ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DateTok<'a> {
    Digits(&'a [u8], usize, usize),
    /// In lowercase, uppercase or both.
    Word(&'a [u8], usize, usize),
}

/// A mask of `date()`, `clock()` or `Clock()`, taken apart once for all the texts it reads.
#[derive(Debug, Clone)]
pub struct DateMask {
    fields: Vec<ClockField>,
    has_century: bool,
    /// Of `date()` below version 10, without the fields above.
    old: Option<OldMask>,
}

impl DateMask {
    /// `None` for a mask that no text fits.
    #[must_use]
    pub fn new(mask: &[u8]) -> Option<Self> {
        let fields = parse_clock_mask(before_nul(mask))?;
        let has_century = |f: &ClockField| matches!(f, ClockField::Year(Some(_)));
        Some(Self {
            has_century: fields.iter().any(has_century),
            fields,
            old: None,
        })
    }

    /// The same for the rule that `date()` has below version 10, see [`OldMask`].
    #[must_use]
    pub fn old(mask: &[u8]) -> Option<Self> {
        Some(Self {
            fields: Vec::new(),
            has_century: false,
            old: Some(OldMask::new(mask)?),
        })
    }

    /// `date(s, mask, topyear)` in Mata and in Stata expressions (`None` = missing).
    #[must_use]
    pub fn date(&self, s: &[u8], topyear: Option<f64>) -> Option<i64> {
        match &self.old {
            Some(old) => old.date(s, topyear),
            None => self.read(s, topyear, DateClockKind::Daily),
        }
    }

    /// `clock(s, mask, topyear)` in Mata and in Stata expressions (`None` = missing).
    #[must_use]
    pub fn clock(&self, s: &[u8], topyear: Option<f64>) -> Option<i64> {
        self.read(s, topyear, DateClockKind::ClockTc)
    }

    fn read(&self, s: &[u8], topyear: Option<f64>, kind: DateClockKind) -> Option<i64> {
        let topyear = decode_topyear(topyear.map(MataReal::new)).ok()?;
        parse_date_or_clock_elem(s, self, topyear, kind).map(|time| time as i64)
    }
}

fn parse_clock_mask(mask: &[u8]) -> Option<Vec<ClockField>> {
    let mut fields = Vec::new();
    let mut century = String::new();
    for &b in mask {
        match b {
            b'0'..=b'9' => century.push(char::from(b)),
            b'Y' => {
                let prefix = if century.is_empty() {
                    None
                } else if century.len() == 2 {
                    let c = century.parse::<i64>().ok()?;
                    if !(18..=21).contains(&c) {
                        return None;
                    }
                    Some(c)
                } else {
                    return None;
                };
                century.clear();
                fields.push(ClockField::Year(prefix));
            }
            _ if !century.is_empty() => return None,
            b'D' => fields.push(ClockField::Day),
            b'M' => fields.push(ClockField::Month),
            b'h' => fields.push(ClockField::Hour),
            b'm' => fields.push(ClockField::Minute),
            b's' => fields.push(ClockField::Second),
            b'#' => fields.push(ClockField::Skip),
            b' ' => {}
            _ => return None,
        }
    }
    if !century.is_empty() {
        return None;
    }
    let count = |pred: fn(&ClockField) -> bool| fields.iter().filter(|f| pred(f)).count();
    let d_cnt = count(|f| matches!(f, ClockField::Day));
    let mo_cnt = count(|f| matches!(f, ClockField::Month));
    let y_cnt = count(|f| matches!(f, ClockField::Year(_)));
    let h_cnt = count(|f| matches!(f, ClockField::Hour));
    let mi_cnt = count(|f| matches!(f, ClockField::Minute));
    let s_cnt = count(|f| matches!(f, ClockField::Second));
    if d_cnt > 1 || mo_cnt > 1 || y_cnt > 1 || h_cnt > 1 || mi_cnt > 1 || s_cnt > 1 {
        return None;
    }
    if d_cnt + mo_cnt + y_cnt + h_cnt + mi_cnt + s_cnt == 0 {
        return None;
    }
    Some(fields)
}

/// The numbers and words of a date string. Only the first am/pm marker is one: letters after it
/// (`pmx`) start a new word, and a second `p.m.` is the two words `p` and `m`.
struct DateToks<'a> {
    s: &'a [u8],
    at: usize,
    marker_seen: bool,
}

impl<'a> DateToks<'a> {
    const fn new(s: &'a [u8]) -> Self {
        Self {
            s,
            at: 0,
            marker_seen: false,
        }
    }
}

impl<'a> Iterator for DateToks<'a> {
    type Item = DateTok<'a>;

    fn next(&mut self) -> Option<DateTok<'a>> {
        let s = self.s;
        let run_end = |start: usize, belongs: fn(&u8) -> bool| {
            start + s[start..].iter().take_while(|b| belongs(b)).count()
        };
        let start = self.at
            + s.get(self.at..)?
                .iter()
                .position(u8::is_ascii_alphanumeric)?;
        let b = s[start];
        if b.is_ascii_digit() {
            self.at = run_end(start, u8::is_ascii_digit);
            return Some(DateTok::Digits(&s[start..self.at], start, self.at));
        }
        if !self.marker_seen
            && let Some(len) = ampm_marker_len(&s[start..])
        {
            self.marker_seen = true;
            self.at = start + len;
            let word: &[u8] = if b.eq_ignore_ascii_case(&b'a') {
                b"am"
            } else {
                b"pm"
            };
            return Some(DateTok::Word(word, start, self.at));
        }
        self.at = run_end(start, u8::is_ascii_alphabetic);
        Some(DateTok::Word(&s[start..self.at], start, self.at))
    }
}

/// Length of the `am`, `pm`, `a.m.` or `p.m.` that starts `s`; the dotted form needs both dots.
fn ampm_marker_len(s: &[u8]) -> Option<usize> {
    if !matches!(s.first()?, b'a' | b'A' | b'p' | b'P') {
        return None;
    }
    if s.get(1..4)
        .is_some_and(|rest| rest.eq_ignore_ascii_case(b".m."))
    {
        return Some(4);
    }
    matches!(s.get(1)?, b'm' | b'M').then_some(2)
}

pub(super) fn month_from_word(word: &[u8]) -> Option<i64> {
    if word.len() < 3 {
        return None;
    }
    let starts = |name: &&str| {
        let start = name.as_bytes().get(..word.len());
        start.is_some_and(|start| start.eq_ignore_ascii_case(word))
    };
    MONTHS.iter().position(starts).map(|idx| idx as i64 + 1)
}

/// The number that a few digits stand for.
fn small_number(digits: &[u8]) -> i64 {
    let digits = digits.iter().map(|digit| i64::from(digit - b'0'));
    digits.fold(0, |number, digit| number * 10 + digit)
}

fn natural_field_width(field: ClockField, topyear: Option<i64>) -> usize {
    match field {
        ClockField::Year(Some(_)) => 2,
        ClockField::Year(None) if topyear.is_some() => 2,
        ClockField::Year(None) => 4,
        _ => 2,
    }
}

fn resolve_year_digits(piece: &[u8], century: Option<i64>, topyear: Option<i64>) -> Option<i64> {
    if piece.len() < 2 || piece.len() > 4 {
        return None;
    }
    let value = small_number(piece);
    let y = if piece.len() == 2 {
        match (century, topyear) {
            (Some(c), _) => c * 100 + value,
            (None, Some(top)) => top - (top - value).rem_euclid(100),
            (None, None) => return None,
        }
    } else {
        value
    };
    (100..=9999).contains(&y).then_some(y)
}

/// The values of a date string.
struct DateValues<'a> {
    toks: DateToks<'a>,
    /// What was read and not used: the next value.
    back: Option<DateTok<'a>>,
    /// The first am/pm marker met so far (`Some(true)`: pm). It is no value.
    ampm: Option<bool>,
}

impl<'a> DateValues<'a> {
    fn next(&mut self) -> Option<DateTok<'a>> {
        loop {
            let tok = self.back.take().or_else(|| self.toks.next())?;
            match tok {
                DateTok::Word(word, _, _)
                    if self.ampm.is_none()
                        && (word.eq_ignore_ascii_case(b"am")
                            || word.eq_ignore_ascii_case(b"pm")) =>
                {
                    self.ampm = Some(word.eq_ignore_ascii_case(b"pm"));
                }
                _ => return Some(tok),
            }
        }
    }
}

fn parse_date_or_clock_elem(
    s: &[u8],
    mask: &DateMask,
    topyear: Option<i64>,
    kind: DateClockKind,
) -> Option<f64> {
    if mask.has_century && topyear.is_some() {
        return None;
    }
    let (s, fields) = (before_nul(s), &mask.fields);
    let mut values = DateValues {
        toks: DateToks::new(s),
        back: None,
        ampm: None,
    };

    let (mut day, mut month, mut year) = (None, None, None);
    let (mut hour, mut minute, mut second, mut millis) = (0i64, 0i64, 0i64, 0i64);
    for (idx, &field) in fields.iter().enumerate() {
        if matches!(field, ClockField::Skip) {
            if idx + 1 == fields.len() {
                // A final `#` discards the rest of the string unread, am/pm included.
                values.back = None;
                values.toks.at = s.len();
            } else {
                let _ = values.next();
            }
            continue;
        }
        match values.next()? {
            DateTok::Word(word, _, _) => {
                if field != ClockField::Month {
                    return None;
                }
                month = Some(month_from_word(word)?);
            }
            DateTok::Digits(digits, start, end) => {
                let width = natural_field_width(field, topyear);
                // A year keeps a run of up to four digits whole.
                let longest_whole = match field {
                    ClockField::Year(_) => 4,
                    _ => width,
                };
                // A longer run is cut: the rest is the next value of the string.
                let piece = if digits.len() > longest_whole {
                    let (head, tail) = digits.split_at(width);
                    values.back = Some(DateTok::Digits(tail, start + width, end));
                    head
                } else {
                    digits
                };
                match field {
                    ClockField::Day => {
                        if piece.len() > 2 {
                            return None;
                        }
                        day = Some(small_number(piece));
                    }
                    ClockField::Month => {
                        if piece.len() > 2 {
                            return None;
                        }
                        month = Some(small_number(piece));
                    }
                    ClockField::Year(century) => {
                        year = Some(resolve_year_digits(piece, century, topyear)?);
                    }
                    ClockField::Hour => {
                        if piece.len() > 2 {
                            return None;
                        }
                        hour = small_number(piece);
                    }
                    ClockField::Minute => {
                        if piece.len() > 2 {
                            return None;
                        }
                        minute = small_number(piece);
                    }
                    ClockField::Second => {
                        if piece.len() > 2 {
                            return None;
                        }
                        second = small_number(piece);
                        // A dot right after the run of digits makes the next number a fraction,
                        // also when the run was cut: `1230.` is 12.300 s. It takes three digits,
                        // the others are the next value.
                        if s.get(end) == Some(&b'.') {
                            match values.next() {
                                Some(DateTok::Digits(frac, fstart, fend)) => {
                                    let (frac, rest) = frac.split_at(frac.len().min(3));
                                    if !rest.is_empty() {
                                        values.back = Some(DateTok::Digits(rest, fstart + 3, fend));
                                    }
                                    millis = small_number(frac) * 10i64.pow(3 - frac.len() as u32);
                                }
                                other => values.back = other,
                            }
                        }
                    }
                    ClockField::Skip => {}
                }
            }
        }
    }

    if values.next().is_some() {
        return None;
    }

    match values.ampm {
        Some(false) => {
            if hour == 12 {
                hour = 0;
            }
        }
        Some(true) => {
            if hour < 12 {
                hour += 12;
            }
        }
        None => {}
    }

    let days = stata_mdy(year.unwrap_or(1960), month.unwrap_or(1), day.unwrap_or(1))?;
    if !(0..=23).contains(&hour) || !(0..=59).contains(&minute) {
        return None;
    }

    // Leap second `23:59:60.xxx` is valid ONLY for `Clock()` on a UTC leap-second day.
    if second == 60 {
        if kind == DateClockKind::ClockTC
            && hour == 23
            && minute == 59
            && let Some(prior_leaps) = is_leap_second_day(days)
        {
            let tc_base = days * MS_PER_DAY + 23 * 3_600_000 + 59 * 60_000 + 60_000 + millis;
            return Some((tc_base + prior_leaps * 1000) as f64);
        }
        return None;
    }
    if !(0..=59).contains(&second) {
        return None;
    }

    match kind {
        DateClockKind::Daily | DateClockKind::OldDaily => Some(days as f64),
        DateClockKind::ClockTc => {
            let tc_ms =
                days * MS_PER_DAY + hour * 3_600_000 + minute * 60_000 + second * 1000 + millis;
            Some(tc_ms as f64)
        }
        DateClockKind::ClockTC => {
            let tc_ms =
                days * MS_PER_DAY + hour * 3_600_000 + minute * 60_000 + second * 1000 + millis;
            let t_cap_c = tc_ms + leap_seconds_at_tc(tc_ms) * 1000;
            Some(t_cap_c as f64)
        }
    }
}

impl MataReal {
    /// `date(s, mask, topyear)` in Mata and in Stata expressions (`None` = missing).
    #[must_use]
    pub fn parse_date(s: &[u8], mask: &[u8], topyear: Option<f64>) -> Option<i64> {
        DateMask::new(mask)?.date(s, topyear)
    }

    /// Day and millisecond of the day of a `%tC` value; a leap second is the milliseconds from
    /// 86,400,000 on of its day. `None` outside the calendar.
    #[must_use]
    pub fn leap_clock(v: f64) -> Option<(i64, i64)> {
        let (day, hour, minute, ms) = clock(v, true)?;
        Some((day, ((hour * 60.0 + minute) * 60_000.0 + ms) as i64))
    }

    /// `clock(s, mask, topyear)` in Mata and in Stata expressions (`None` = missing).
    #[must_use]
    pub fn parse_clock(s: &[u8], mask: &[u8], topyear: Option<f64>) -> Option<i64> {
        DateMask::new(mask)?.clock(s, topyear)
    }
}

fn b_date_or_clock(c: &mut Call<'_>, kind: DateClockKind) -> MataResult<MataValue> {
    c.builtin_arity(2, 3)?;
    let s = c.string(0)?;
    let mask = c.string(1)?;
    let topyear = if c.has(2) { Some(c.real(2)?) } else { None };
    let shape = if let Some(ref ty) = topyear {
        fn_broadcast_shape(&[s.shape(), mask.shape(), ty.shape()])?
    } else {
        fn_broadcast_shape(&[s.shape(), mask.shape()])?
    };
    if shape.0 == 0 || shape.1 == 0 {
        return Ok(rv(Matrix::empty(shape.0, shape.1)?));
    }
    let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
    // The last mask, taken apart.
    let mut known: Option<(&[u8], Option<DateMask>)> = None;
    for i in 0..shape.0 {
        for j in 0..shape.1 {
            let ty_val = topyear.as_ref().map(|ty| *bcast(ty, i, j));
            let (sv, mv) = (bcast(&s, i, j).as_bytes(), bcast(&mask, i, j).as_bytes());
            if known.as_ref().is_none_or(|(bytes, _)| *bytes != mv) {
                let is_old = kind == DateClockKind::OldDaily;
                let new_mask = if is_old { DateMask::old } else { DateMask::new };
                known = Some((mv, new_mask(mv)));
            }
            let mask = known.as_ref().and_then(|(_, mask)| mask.as_ref());
            let time = mask.and_then(|mask| match kind {
                DateClockKind::OldDaily => {
                    let days = mask.date(sv, ty_val.and_then(MataReal::value))?;
                    Some(days as f64)
                }
                _ => parse_date_or_clock_elem(sv, mask, decode_topyear(ty_val).ok()?, kind),
            });
            let cell = time.map_or(MataReal::MISSING, MataReal::new);
            out.push(cell);
        }
    }
    Ok(rv(Matrix::from_vec(shape.0, shape.1, out)?))
}

// ---------------------------------------------------------------------------------------------
// Periodic string parsers: monthly(), quarterly(), weekly(), halfyearly(), yearly()
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeriodicKind {
    Monthly,
    Quarterly,
    Weekly,
    HalfYearly,
    Yearly,
}

impl PeriodicKind {
    const fn mask_char(self) -> Option<u8> {
        match self {
            Self::Monthly => Some(b'M'),
            Self::Quarterly => Some(b'Q'),
            Self::Weekly => Some(b'W'),
            Self::HalfYearly => Some(b'H'),
            Self::Yearly => None,
        }
    }

    const fn per_year(self) -> i64 {
        match self {
            Self::Monthly => 12,
            Self::Quarterly => 4,
            Self::Weekly => 52,
            Self::HalfYearly => 2,
            Self::Yearly => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeriodicField {
    Year(Option<i64>),
    Period,
}

fn parse_periodic_mask(mask: &[u8], kind: PeriodicKind) -> Option<Vec<PeriodicField>> {
    let mut fields = Vec::new();
    let mut century = String::new();
    for &b in mask {
        let ub = b.to_ascii_uppercase();
        match ub {
            b'0'..=b'9' => century.push(char::from(ub)),
            b'Y' => {
                let prefix = if century.is_empty() {
                    None
                } else if century.len() == 2 {
                    let c = century.parse::<i64>().ok()?;
                    if !(18..=21).contains(&c) {
                        return None;
                    }
                    Some(c)
                } else {
                    return None;
                };
                century.clear();
                fields.push(PeriodicField::Year(prefix));
            }
            _ if !century.is_empty() => return None,
            b' ' => {}
            other if Some(other) == kind.mask_char() => fields.push(PeriodicField::Period),
            _ => return None,
        }
    }
    if !century.is_empty() {
        return None;
    }
    let y_count = fields
        .iter()
        .filter(|f| matches!(f, PeriodicField::Year(_)))
        .count();
    let p_count = fields
        .iter()
        .filter(|f| matches!(f, PeriodicField::Period))
        .count();
    let expected_p = usize::from(kind.mask_char().is_some());
    if y_count == 1 && p_count == expected_p {
        Some(fields)
    } else {
        None
    }
}

fn parse_periodic_elem(
    s: &[u8],
    mask: &[u8],
    topyear: Option<i64>,
    kind: PeriodicKind,
) -> Option<f64> {
    let (s, mask) = (before_nul(s), before_nul(mask));
    let fields = parse_periodic_mask(mask, kind)?;
    let has_century = fields
        .iter()
        .any(|f| matches!(f, PeriodicField::Year(Some(_))));
    if has_century && topyear.is_some() {
        return None;
    }

    if s.trim_ascii_start().starts_with(b"-") {
        return None;
    }

    // Tokenize into digits and words; allow a single ASCII letter separator between the two
    // fields when attached to at least one neighbor (e.g., `2020m3`, `2020q3`, `2020 Q2`,
    // `4q2020`), while rejecting space-isolated letters (`2020 m 3`) and leading letters (`Q4 2020`).
    let raw_toks: Vec<DateTok<'_>> = DateToks::new(s).collect();
    if raw_toks.is_empty() {
        return None;
    }

    if kind == PeriodicKind::Yearly {
        if raw_toks.len() != 1 {
            return None;
        }
        let DateTok::Digits(digits, _, _) = raw_toks[0] else {
            return None;
        };
        let PeriodicField::Year(century) = fields[0] else {
            return None;
        };
        let y = resolve_year_digits(digits, century, topyear)?;
        return Some(y as f64);
    }

    let tok_span = |t: &DateTok| -> (usize, usize) {
        let (DateTok::Digits(_, a, b) | DateTok::Word(_, a, b)) = t;
        (*a, *b)
    };
    let toks: [&DateTok; 2] = match raw_toks.as_slice() {
        [a, b] => [a, b],
        [a, DateTok::Word(w, ws, we), b]
            if w.len() == 1 && (*ws == tok_span(a).1 || *we == tok_span(b).0) =>
        {
            [a, b]
        }
        _ => return None,
    };

    let mut year = None;
    let mut period = None;
    for (field, tok) in fields.iter().zip(toks.iter()) {
        match (field, tok) {
            (PeriodicField::Year(century), DateTok::Digits(digits, _, _)) => {
                year = Some(resolve_year_digits(digits, *century, topyear)?);
            }
            (PeriodicField::Period, DateTok::Digits(digits, _, _)) => {
                if digits.len() > 2 {
                    return None;
                }
                let p = small_number(digits);
                if !(1..=kind.per_year()).contains(&p) {
                    return None;
                }
                period = Some(p);
            }
            (PeriodicField::Period, DateTok::Word(word, _, _)) if kind == PeriodicKind::Monthly => {
                period = Some(month_from_word(word)?);
            }
            _ => return None,
        }
    }

    let (y, p) = (year?, period?);
    Some(((y - 1960) * kind.per_year() + p - 1) as f64)
}

fn b_periodic_str(c: &mut Call<'_>, kind: PeriodicKind) -> MataResult<MataValue> {
    c.builtin_arity(2, 3)?;
    let s = c.string(0)?;
    let mask = c.string(1)?;
    let topyear = if c.has(2) { Some(c.real(2)?) } else { None };
    let shape = if let Some(ref ty) = topyear {
        fn_broadcast_shape(&[s.shape(), mask.shape(), ty.shape()])?
    } else {
        fn_broadcast_shape(&[s.shape(), mask.shape()])?
    };
    if shape.0 == 0 || shape.1 == 0 {
        return Ok(rv(Matrix::empty(shape.0, shape.1)?));
    }
    let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
    for i in 0..shape.0 {
        for j in 0..shape.1 {
            let ty_val = topyear.as_ref().map(|ty| *bcast(ty, i, j));
            let cell = match decode_topyear(ty_val) {
                Ok(ty_opt) => {
                    let sv = bcast(&s, i, j).as_bytes();
                    let mv = bcast(&mask, i, j).as_bytes();
                    parse_periodic_elem(sv, mv, ty_opt, kind)
                        .map_or(MataReal::MISSING, MataReal::new)
                }
                Err(()) => MataReal::MISSING,
            };
            out.push(cell);
        }
    }
    Ok(rv(Matrix::from_vec(shape.0, shape.1, out)?))
}

// ---------------------------------------------------------------------------------------------
// Date and clock functions of numbers: one table for Mata and for Stata expressions.
// Black-box Stata 19.5 gives the same answers in both languages.
// ---------------------------------------------------------------------------------------------

/// Value of a date function from its numbers and its texts (`None` = missing).
type DateValue = fn(&[f64], &[&[u8]]) -> Option<f64>;

/// One date or clock function: it takes `numbers` real arguments and after them at least
/// `texts.0` and at most `texts.1` string arguments. With `weekday` the last number can also be the
/// text [`MataReal::weekday`] reads.
#[derive(Clone, Copy)]
pub struct DateFn {
    pub numbers: usize,
    pub weekday: bool,
    pub texts: (usize, usize),
    pub value: DateValue,
}

/// Most real arguments a [`DateFn`] takes (`mdyhms()`).
const MAX_NUMBERS: usize = 6;
/// First and last day `age()` and `datediff()` accept: `01jan0101` and `31dec9998`.
const AGE_DAYS: std::ops::RangeInclusive<f64> = -678_985.0..=2_936_184.0;

impl MataReal {
    /// The date or clock function called `name`. Case matters: `dofc()` reads `%tc`, `dofC()`
    /// reads `%tC`.
    #[must_use]
    pub fn date_function(name: &str) -> Option<DateFn> {
        let (numbers, texts, value): (usize, (usize, usize), DateValue) = match name {
            // ---- parts of a day ----
            "year" => (1, (0, 0), |x, _| Some(civil(x[0])?.0 as f64)),
            "month" => (1, (0, 0), |x, _| Some(f64::from(civil(x[0])?.1))),
            "day" => (1, (0, 0), |x, _| Some(f64::from(civil(x[0])?.2))),
            // Stata's `dow()` accepts one extra day past `31dec9999` (`2936550 -> 6`).
            "dow" => (1, (0, 0), |x, _| {
                let d = x[0].floor();
                (MIN_STATA_DATE as f64..=(MAX_STATA_DATE + 1) as f64)
                    .contains(&d)
                    .then(|| (d + 5.0).rem_euclid(7.0))
            }),
            "doy" => (1, (0, 0), |x, _| Some(day_of_year(day(x[0])?) as f64)),
            "week" => (1, (0, 0), |x, _| Some(stata_week(day(x[0])?) as f64)),
            "quarter" => (1, (0, 0), |x, _| {
                Some(f64::from(civil(x[0])?.1.div_ceil(3)))
            }),
            "halfyear" => (1, (0, 0), |x, _| {
                Some(f64::from(civil(x[0])?.1.div_ceil(6)))
            }),
            "datepart" => (1, (1, 1), |x, t| {
                let (y, m, d) = civil_from_days(whole_day(x[0])?);
                match unit(t[0])? {
                    "year" => Some(y as f64),
                    "month" | "m" => Some(f64::from(m)),
                    "day" => Some(f64::from(d)),
                    _ => None,
                }
            }),
            "daysinmonth" => (1, (0, 0), |x, _| {
                let (y, m, _) = civil_from_days(whole_day(x[0])?);
                Some(month_length(y, m) as f64)
            }),
            "firstdayofmonth" => (1, (0, 0), |x, _| {
                let d = whole_day(x[0])?;
                Some((d - i64::from(civil_from_days(d).2) + 1) as f64)
            }),
            "lastdayofmonth" => (1, (0, 0), |x, _| {
                let d = whole_day(x[0])?;
                let (y, m, dd) = civil_from_days(d);
                Some((d - i64::from(dd) + month_length(y, m)) as f64)
            }),
            // ---- weekdays: 0 is Sunday ----
            "nextdow" | "nextweekday" => (2, (0, 0), |x, _| {
                let to = x[0] + days_to_weekday(whole_day(x[0])?, x[1])?;
                whole_day(to).map(|_| to)
            }),
            "previousdow" | "previousweekday" => (2, (0, 0), |x, _| {
                let to = x[0] - days_from_weekday(whole_day(x[0])?, x[1])?;
                whole_day(to).map(|_| to)
            }),
            "daysuntildow" | "daysuntilweekday" => {
                (2, (0, 0), |x, _| days_to_weekday(whole_day(x[0])?, x[1]))
            }
            "dayssincedow" | "dayssinceweekday" => {
                (2, (0, 0), |x, _| days_from_weekday(whole_day(x[0])?, x[1]))
            }
            "firstdowofmonth" | "firstweekdayofmonth" => (3, (0, 0), |x, _| {
                let before = mdy(x[0], 1.0, year(x[1])? as f64)? - 1;
                Some(before as f64 + days_to_weekday(before, x[2])?)
            }),
            // Month 12.5 is December for all date functions but this one.
            "lastdowofmonth" | "lastweekdayofmonth" => (3, (0, 0), |x, _| {
                let first = mdy(x[0], 1.0, year(x[1])? as f64).filter(|_| x[0] <= 12.0)?;
                let after = first + month_length(year(x[1])?, civil_from_days(first).1);
                Some(after as f64 - days_from_weekday(after, x[2])?)
            }),
            // ---- a day from its parts ----
            "mdy" => (3, (0, 0), |x, _| Some(mdy(x[0], x[1], x[2])? as f64)),
            "dmy" => (3, (0, 0), |x, _| Some(mdy(x[1], x[0], x[2])? as f64)),
            // ---- weeks, months, quarters, half-years and years ----
            "yw" => (2, (0, 0), |x, _| period(x, 52.0)),
            "ym" => (2, (0, 0), |x, _| period(x, 12.0)),
            "yq" => (2, (0, 0), |x, _| period(x, 4.0)),
            "yh" => (2, (0, 0), |x, _| period(x, 2.0)),
            "wofd" => (1, (0, 0), |x, _| {
                Some(((civil(x[0])?.0 - 1960) * 52 + stata_week(day(x[0])?) - 1) as f64)
            }),
            "mofd" => (1, (0, 0), |x, _| period_of_day(x[0], 12)),
            "qofd" => (1, (0, 0), |x, _| period_of_day(x[0], 4)),
            "hofd" => (1, (0, 0), |x, _| period_of_day(x[0], 2)),
            "yofd" => (1, (0, 0), |x, _| Some(civil(x[0])?.0 as f64)),
            "dofw" => (1, (0, 0), |x, _| {
                let w = floor_to_i64(x[0])?;
                Some((stata_mdy(1960 + w.div_euclid(52), 1, 1)? + w.rem_euclid(52) * 7) as f64)
            }),
            "dofm" => (1, (0, 0), |x, _| day_of_period(x[0], 12)),
            "dofq" => (1, (0, 0), |x, _| day_of_period(x[0], 4)),
            "dofh" => (1, (0, 0), |x, _| day_of_period(x[0], 2)),
            "dofy" => (1, (0, 0), |x, _| Some(mdy(1.0, 1.0, x[0])? as f64)),
            // ---- years ----
            "isleapyear" => (1, (0, 0), |x, _| Some(f64::from(leap_year(year(x[0])?)))),
            "nextleapyear" => (1, (0, 0), |x, _| {
                (year(x[0])? + 1..=9999)
                    .find(|&y| leap_year(y))
                    .map(|y| y as f64)
            }),
            "previousleapyear" => (1, (0, 0), |x, _| {
                (100..year(x[0].floor())?)
                    .rev()
                    .take(8)
                    .find(|&y| leap_year(y))
                    .map(|y| y as f64)
            }),
            // ---- ages and differences ----
            "birthday" => (2, (0, 1), |x, t| {
                let (dob, y, feb) = (whole_day(x[0])?, year(x[1])?, on_28_february(t)?);
                let (born, m, d) = civil_from_days(dob);
                if (m, d) == (2, 29) && !leap_year(y) {
                    let (m, d) = if feb { (2, 28) } else { (3, 1) };
                    return stata_mdy(y, m, d).map(|day| day as f64);
                }
                Some(months_after(dob, (y - born) * 12, feb) as f64)
            }),
            "nextbirthday" => (2, (0, 1), |x, t| other_birthday(x, t, true)),
            "previousbirthday" => (2, (0, 1), |x, t| other_birthday(x, t, false)),
            "age" => (2, (0, 1), |x, t| {
                (x[0] <= x[1])
                    .then(|| elapsed(x, 12, on_28_february(t)?))?
                    .map(|(n, _)| n)
            }),
            "age_frac" => (2, (0, 1), |x, t| {
                (x[0] <= x[1])
                    .then(|| elapsed(x, 12, on_28_february(t)?))?
                    .map(|(n, part)| n + part)
            }),
            "datediff" => (2, (1, 2), |x, t| datediff(x, t).map(|(n, _)| n)),
            "datediff_frac" => (2, (1, 2), |x, t| datediff(x, t).map(|(n, part)| n + part)),
            // ---- clock values ----
            "cofd" => (1, (0, 0), |x, _| cofd(x[0])),
            "Cofd" => (1, (0, 0), |x, _| cofd(x[0]).map(add_leap_seconds)),
            "Cofc" => (1, (0, 0), |x, _| Some(add_leap_seconds(x[0]))),
            "cofC" => (1, (0, 0), |x, _| {
                let t = x[0].floor();
                let past =
                    (0..LEAP_SECOND_EPOCHS.len()).filter(|&i| (leap_second(i) + 1000) as f64 <= t);
                Some(t - (past.count() * 1000) as f64)
            }),
            "dofc" => (1, (0, 0), |x, _| Some(clock(x[0], false)?.0 as f64)),
            "dofC" => (1, (0, 0), |x, _| Some(clock(x[0], true)?.0 as f64)),
            "hh" => (1, (0, 0), |x, _| Some(clock(x[0], false)?.1)),
            "mm" => (1, (0, 0), |x, _| Some(clock(x[0], false)?.2)),
            "ss" => (1, (0, 0), |x, _| Some(seconds(clock(x[0], false)?.3))),
            "hhC" => (1, (0, 0), |x, _| Some(clock(x[0], true)?.1)),
            "mmC" => (1, (0, 0), |x, _| Some(clock(x[0], true)?.2)),
            "ssC" => (1, (0, 0), |x, _| Some(seconds(clock(x[0], true)?.3))),
            "clockpart" => (1, (1, 1), |x, t| clockpart(clock(x[0], false)?, t[0])),
            "Clockpart" => (1, (1, 1), |x, t| clockpart(clock(x[0], true)?, t[0])),
            "isleapsecond" => (1, (0, 0), |x, _| {
                Some(f64::from(clock(x[0], true)?.3 >= 60_000.0))
            }),
            "hms" => (3, (0, 0), |x, _| build_clock(0, x, false)),
            "Chms" => (3, (0, 0), |x, _| build_clock(0, x, true)),
            "dhms" => (4, (0, 0), |x, _| {
                build_clock(whole_day(x[0])?, &x[1..], false)
            }),
            "Cdhms" => (4, (0, 0), |x, _| {
                build_clock(whole_day(x[0])?, &x[1..], true)
            }),
            "mdyhms" => (6, (0, 0), |x, _| {
                build_clock(mdy(x[0], x[1], x[2])?, &x[3..], false)
            }),
            "Cmdyhms" => (6, (0, 0), |x, _| {
                build_clock(mdy(x[0], x[1], x[2])?, &x[3..], true)
            }),
            "clockdiff" => (2, (1, 1), |x, t| {
                let (diff, ms) = clockdiff(x, t[0])?;
                Some(if ms == 1.0 { diff } else { (diff / ms).floor() })
            }),
            "clockdiff_frac" => (2, (1, 1), |x, t| {
                clockdiff(x, t[0]).map(|(diff, ms)| diff / ms)
            }),
            "Clockdiff" => (2, (1, 1), |x, t| {
                let diff = leap_clockdiff(x, clock_unit(t[0])?)?;
                let whole = clock_unit(t[0]) != Some(1.0);
                Some(if whole { diff.trunc() + 0.0 } else { diff })
            }),
            "Clockdiff_frac" => (2, (1, 1), |x, t| leap_clockdiff(x, clock_unit(t[0])?)),
            // ---- durations ----
            "hours" => (1, (0, 0), |x, _| Some(x[0] / 3_600_000.0)),
            "minutes" => (1, (0, 0), |x, _| Some(x[0] / 60_000.0)),
            "seconds" => (1, (0, 0), |x, _| Some(x[0] / 1000.0)),
            "msofhours" => (1, (0, 0), |x, _| Some(x[0] * 3_600_000.0)),
            "msofminutes" => (1, (0, 0), |x, _| Some(x[0] * 60_000.0)),
            "msofseconds" => (1, (0, 0), |x, _| Some(x[0] * 1000.0)),
            _ => return None,
        };
        Some(DateFn {
            numbers,
            weekday: name.ends_with("dow") && name != "dow"
                || name.contains("weekday")
                || name.ends_with("dowofmonth"),
            texts,
            value,
        })
    }

    /// The number of the weekday `text` names in English, by its first two letters or more.
    #[must_use]
    pub fn weekday(text: &[u8]) -> Option<f64> {
        const DAYS: [&str; 7] = [
            "sunday",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
        ];
        let word = String::from_utf8_lossy(text).to_ascii_lowercase();
        let word = Some(word.trim_matches(' ')).filter(|word| word.len() >= 2)?;
        DAYS.iter()
            .position(|day| day.starts_with(word))
            .map(|k| k as f64)
    }

    /// The value of `text` in the function `name`: `Clock()`, `weekly()`, `halfyearly()` or
    /// `yearly()`.
    #[must_use]
    pub fn date_text(name: &str, text: &[u8], mask: &[u8], topyear: Option<Self>) -> Option<f64> {
        let topyear = decode_topyear(topyear).ok()?;
        let kind = match name {
            "Clock" => {
                let mask = DateMask::new(mask)?;
                return parse_date_or_clock_elem(text, &mask, topyear, DateClockKind::ClockTC);
            }
            "weekly" => PeriodicKind::Weekly,
            "halfyearly" => PeriodicKind::HalfYearly,
            "yearly" => PeriodicKind::Yearly,
            _ => return None,
        };
        parse_periodic_elem(text, mask, topyear, kind)
    }
}

/// The Mata call of a [`DateFn`], element by element.
fn b_date_fn(c: &mut Call<'_>) -> MataResult<MataValue> {
    let f = MataReal::date_function(c.name).expect("registered date function");
    c.builtin_arity(f.numbers + f.texts.0, f.numbers + f.texts.1)?;
    let or_missing = |v: Option<f64>| v.map_or(MataReal::MISSING, MataReal::new);
    if (f.numbers, c.n()) == (1, 1) {
        let m = c.real(0)?;
        return Ok(rv(m.try_map(|v| {
            or_missing(v.value().and_then(|v| (f.value)(&[v], &[])))
        })?));
    }
    let numbers = (0..f.numbers)
        .map(|i| match &*c.value(i)? {
            MataValue::StringMatrix(days) if f.weekday && i + 1 == f.numbers => {
                let day = |text: &MataString| or_missing(MataReal::weekday(text.as_bytes()));
                Ok(Cow::Owned(days.try_map(day)?))
            }
            _ => c.real(i),
        })
        .collect::<MataResult<Vec<_>>>()?;
    let texts = (f.numbers..c.n())
        .map(|i| c.string(i))
        .collect::<MataResult<Vec<_>>>()?;
    let shapes: Vec<_> = numbers
        .iter()
        .map(|m| m.shape())
        .chain(texts.iter().map(|m| m.shape()))
        .collect();
    let (rows, cols) = fn_broadcast_shape(&shapes)?;
    if rows == 0 || cols == 0 {
        return Ok(rv(Matrix::empty(rows, cols)?));
    }
    let mut out = crate::value::alloc_elements(rows, cols)?;
    let mut x = [0.0; MAX_NUMBERS];
    for i in 0..rows {
        for j in 0..cols {
            let known = numbers.iter().zip(&mut x).all(|(m, x)| {
                bcast(m, i, j).value().is_some_and(|v| {
                    *x = v;
                    true
                })
            });
            let t: Vec<&[u8]> = texts.iter().map(|m| bcast(m, i, j).as_bytes()).collect();
            out.push(or_missing(
                known.then(|| (f.value)(&x[..f.numbers], &t)).flatten(),
            ));
        }
    }
    Ok(rv(Matrix::from_vec(rows, cols, out)?))
}

/// The day of a `%td` value, missing outside `01jan0100`..`31dec9999`.
fn day(v: f64) -> Option<i64> {
    let d = v.floor();
    (MIN_STATA_DATE as f64..=MAX_STATA_DATE as f64)
        .contains(&d)
        .then_some(d as i64)
}

/// As [`day`]; these functions also refuse a fraction after `31dec9999`.
fn whole_day(v: f64) -> Option<i64> {
    (v <= MAX_STATA_DATE as f64).then(|| day(v))?
}

/// Days from `day` to the next weekday `k`, 1 to 7.
fn days_to_weekday(day: i64, k: f64) -> Option<f64> {
    let k = (0.0..7.0).contains(&k).then(|| k.floor())?;
    Some((k - (day + 5).rem_euclid(7) as f64 - 1.0).rem_euclid(7.0) + 1.0)
}

/// Days from the last weekday `k` before `day` to `day`, 1 to 7.
fn days_from_weekday(day: i64, k: f64) -> Option<f64> {
    days_to_weekday(day, k).map(|days| if days < 7.0 { 7.0 - days } else { days })
}

fn civil(v: f64) -> Option<(i64, u32, u32)> {
    day(v).map(civil_from_days)
}

fn mdy(m: f64, d: f64, y: f64) -> Option<i64> {
    stata_mdy(trunc_to_i64(y)?, trunc_to_i64(m)?, trunc_to_i64(d)?)
}

fn year(v: f64) -> Option<i64> {
    (100.0..=9999.0).contains(&v).then_some(v as i64)
}

/// `isleapyear()` knows no leap year before the Gregorian calendar, unlike `mdy()`.
const fn leap_year(y: i64) -> bool {
    y > 1582 && is_leap(y)
}

const fn month_length(y: i64, m: u32) -> i64 {
    if m == 2 && !leap_year(y) {
        28
    } else {
        days_in_month(y, m) as i64
    }
}

/// `yw()`, `ym()`, `yq()` and `yh()`, with `n` periods in a year.
fn period(x: &[f64], n: f64) -> Option<f64> {
    ((1000.0..=9999.0).contains(&x[0]) && (1.0..=n).contains(&x[1]))
        .then(|| (x[0] - 1960.0) * n + x[1] - 1.0)
}

fn period_of_day(v: f64, n: i64) -> Option<f64> {
    let (y, m, _) = civil(v)?;
    Some(((y - 1960) * n + (i64::from(m) - 1) * n / 12) as f64)
}

fn day_of_period(v: f64, n: i64) -> Option<f64> {
    let p = floor_to_i64(v)?;
    stata_mdy(1960 + p.div_euclid(n), p.rem_euclid(n) * (12 / n) + 1, 1).map(|d| d as f64)
}

/// The unit a text names; upper case and outer blanks do not matter. `m` is the month of a day,
/// the minute of a clock difference, and nothing in `clockpart()`.
fn unit(text: &[u8]) -> Option<&'static str> {
    let word = String::from_utf8_lossy(text).to_ascii_lowercase();
    Some(match word.trim_matches(' ') {
        "year" | "y" => "year",
        "month" | "mon" => "month",
        "m" => "m",
        "day" | "d" => "day",
        "hour" | "h" => "hour",
        "minute" | "min" => "minute",
        "second" | "sec" | "s" => "second",
        "millisecond" | "ms" => "ms",
        _ => return None,
    })
}

/// Whether someone born on 29 February has the birthday on 28 February in other years (`"28feb"`)
/// rather than on 1 March (`"01mar"`, the default). Any other text gives missing.
fn on_28_february(texts: &[&[u8]]) -> Option<bool> {
    // `birthday()` and `age()` have this text alone, `datediff()` after the unit.
    let Some(text) = texts.last() else {
        return Some(false);
    };
    let words = String::from_utf8_lossy(text).to_ascii_lowercase();
    let words: Vec<&str> = words.split(' ').filter(|w| !w.is_empty()).collect();
    match (words.len() <= 2).then(|| words.concat())?.as_str() {
        "01mar" | "1mar" | "mar01" | "mar1" => Some(false),
        "28feb" | "feb28" => Some(true),
        _ => None,
    }
}

/// The day `months` months after `from`. In a month without that day it is the first of the next
/// month; a 29 February becomes 28 February with `feb`.
fn months_after(from: i64, months: i64, feb: bool) -> i64 {
    let (y, m, d) = civil_from_days(from);
    let month = y * 12 + i64::from(m) - 1 + months;
    let (y, to) = (month.div_euclid(12), month.rem_euclid(12) as u32 + 1);
    let last = days_in_month(y, to);
    if d <= last {
        return days_from_civil(y, to, d);
    }
    days_from_civil(y, to, last) + i64::from(!(feb && m == 2))
}

/// Whole steps of `step` months from day `x[0]` to day `x[1]`, and the part of the next step. Only
/// the later of the two days keeps its fraction.
fn elapsed(x: &[f64], step: i64, feb: bool) -> Option<(f64, f64)> {
    if x[..2].iter().any(|v| !AGE_DAYS.contains(v)) {
        return None;
    }
    if x[0] > x[1] {
        return elapsed(&[x[1], x[0]], step, feb).map(|(n, part)| (0.0 - n, 0.0 - part));
    }
    let (a, b) = (x[0].floor() as i64, x[1].floor() as i64);
    let ((ya, ma, _), (yb, mb, _)) = (civil_from_days(a), civil_from_days(b));
    let mut n = ((yb - ya) * 12 + i64::from(mb) - i64::from(ma)).div_euclid(step);
    if months_after(a, n * step, feb) > b {
        n -= 1;
    }
    let from = months_after(a, n * step, feb);
    let to = months_after(a, (n + 1) * step, feb);
    Some((n as f64, (x[1] - from as f64) / (to - from) as f64))
}

/// `datediff()` as [`elapsed`]; a difference in days is one number, with its fraction.
fn datediff(x: &[f64], t: &[&[u8]]) -> Option<(f64, f64)> {
    let feb = on_28_february(&t[1..])?;
    match unit(t[0])? {
        "year" => elapsed(x, 12, feb),
        "month" | "m" => elapsed(x, 1, feb),
        "day" => elapsed(x, 1, feb).map(|_| (x[1] - x[0], 0.0)),
        _ => None,
    }
}

/// `nextbirthday()` and `previousbirthday()`.
fn other_birthday(x: &[f64], t: &[&[u8]], next: bool) -> Option<f64> {
    let (dob, today, feb) = (whole_day(x[0])?, whole_day(x[1])?, on_28_february(t)?);
    let years = civil_from_days(today).0 - civil_from_days(dob).0;
    let mut near = [-1, 0, 1]
        .map(|k| months_after(dob, (years + k) * 12, feb))
        .into_iter();
    let found = if next {
        near.find(|&d| d as f64 > x[1])
    } else {
        near.rfind(|&d| (d as f64) < x[1])
    }?;
    day(found as f64).map(|d| d as f64)
}

fn cofd(v: f64) -> Option<f64> {
    (MIN_STATA_DATE as f64..=MAX_STATA_DATE as f64)
        .contains(&v)
        .then_some(v * MS_PER_DAY as f64)
}

/// `Cofc()`: any number of milliseconds, in or out of the calendar.
fn add_leap_seconds(v: f64) -> f64 {
    let t = v.floor();
    // Every leap second lies far inside the range of `i64`, so the clamp of `as` is harmless.
    t + (leap_seconds_at_tc(t as i64) * 1000) as f64
}

/// The `%tC` value at which leap second number `i` begins.
fn leap_second(i: usize) -> i64 {
    let (y, m, d) = LEAP_SECOND_EPOCHS[i];
    days_from_civil(y, m, d) * MS_PER_DAY + i as i64 * 1000
}

/// Day, hour, minute and milliseconds in the minute of a `%tc` value, or with `leap` of a `%tC`
/// value, whose leap seconds are milliseconds 60000 to 60999 of the last minute of their day.
fn clock(v: f64, leap: bool) -> Option<(i64, f64, f64, f64)> {
    let t = v.floor();
    let leaps = if leap { LEAP_SECOND_EPOCHS.len() } else { 0 };
    if !(MIN_TC_MS as f64..=(MAX_TC_MS + leaps as i64 * 1000) as f64).contains(&t) {
        return None;
    }
    let mut t = t as i64;
    let begun = (0..leaps).filter(|&i| leap_second(i) <= t).count();
    let in_leap_second = begun > 0 && t < leap_second(begun - 1) + 1000;
    t -= begun as i64 * 1000;
    let (d, ms) = (t.div_euclid(MS_PER_DAY), t.rem_euclid(MS_PER_DAY));
    let extra = if in_leap_second { 1000.0 } else { 0.0 };
    let (hour, minute) = (ms / 3_600_000, ms / 60_000 % 60);
    Some((d, hour as f64, minute as f64, (ms % 60_000) as f64 + extra))
}

/// `ss()`; not `ms / 1000`, which differs in the last bit for one value in sixty.
fn seconds(ms: f64) -> f64 {
    (ms / 1000.0).floor() + ms % 1000.0 / 1000.0
}

fn clockpart((d, hour, minute, ms): (i64, f64, f64, f64), text: &[u8]) -> Option<f64> {
    let (y, m, dd) = civil_from_days(d);
    Some(match unit(text)? {
        "year" => y as f64,
        "month" => f64::from(m),
        "day" => f64::from(dd),
        "hour" => hour,
        "minute" => minute,
        "second" => (ms / 1000.0).floor(),
        // One millisecond short where `ss()` lies just below its decimal value, as in Stata.
        "ms" => (seconds(ms) * 1000.0).floor() % 1000.0,
        _ => return None,
    })
}

/// The milliseconds of a unit of `clockdiff()`.
fn clock_unit(text: &[u8]) -> Option<f64> {
    Some(match unit(text)? {
        "day" => 86_400_000.0,
        "hour" => 3_600_000.0,
        "minute" | "m" => 60_000.0,
        "second" => 1000.0,
        "ms" => 1.0,
        _ => return None,
    })
}

/// Difference of two `%tc` values in milliseconds, and the milliseconds of the unit.
fn clockdiff(x: &[f64], text: &[u8]) -> Option<(f64, f64)> {
    let ms = clock_unit(text)?;
    let in_range = |v: &f64| (MIN_TC_MS as f64..=MAX_TC_MS as f64).contains(v);
    x.iter().all(in_range).then(|| (x[1] - x[0], ms))
}

/// `Clockdiff_frac()` of two `%tC` values in units of `ms` milliseconds: the units between those of
/// the two times, and the part of each of these two. Black-box Stata 19.5: a day, hour or minute
/// with a leap second is a second longer.
fn leap_clockdiff(x: &[f64], ms: f64) -> Option<f64> {
    if x[0] > x[1] {
        return leap_clockdiff(&[x[1], x[0]], ms).map(|diff| 0.0 - diff);
    }
    // Number of the unit, milliseconds since it began, and its length.
    let place = |v: f64| {
        let (day, hour, minute, rest) = clock(v, true)?;
        let time = hour * 3_600_000.0 + minute * 60_000.0;
        let number = ((day * MS_PER_DAY) as f64 + time).div_euclid(ms);
        let leap = is_leap_second_day(day).is_some()
            && (number + 1.0) * ms == ((day + 1) * MS_PER_DAY) as f64;
        Some((
            number,
            time.rem_euclid(ms) + rest,
            ms + if leap { 1000.0 } else { 0.0 },
        ))
    };
    let (from, to) = (place(x[0])?, place(x[1])?);
    if ms <= 1000.0 || from.0 == to.0 {
        return Some((x[1] - x[0]) / if ms <= 1000.0 { ms } else { to.2 });
    }
    // The later time keeps its part of a millisecond for days and hours only.
    let part = x[1].rem_euclid(1.0);
    let later = to.1 + if ms > 60_000.0 { part } else { 0.0 };
    Some(to.0 - from.0 - 1.0 + (from.2 - from.1 - x[0].rem_euclid(1.0)) / from.2 + later / to.2)
}

/// The clock value of hour, minute and second `x` on `day`; with `leap` in `%tC`, where
/// `23:59:60` exists on the days with a leap second.
fn build_clock(day: i64, x: &[f64], leap: bool) -> Option<f64> {
    let (h, m, s) = (x[0], x[1], x[2]);
    if !(0.0..24.0).contains(&h) || !(0.0..60.0).contains(&m) || !(0.0..61.0).contains(&s) {
        return None;
    }
    let minute = day * MS_PER_DAY + h as i64 * 3_600_000 + m as i64 * 60_000;
    if !leap {
        return (s < 60.0).then(|| minute as f64 + (s * 1000.0).floor());
    }
    // Here Stata adds a rounding error for each whole second: 1.001 seconds are 1001 ms, but
    // 1000 ms in the `%tc` functions.
    let whole = s.floor();
    let ms = whole * 1000.0 + ((s + whole * f64::EPSILON - whole) * 1000.0).floor();
    let t = minute + ms as i64;
    let mut leaps = leap_seconds_at_tc(t);
    if s >= 60.0 {
        is_leap_second_day(day).filter(|_| h >= 23.0 && m >= 59.0)?;
        // Inside the leap second, which `t` counts already.
        leaps -= i64::from(ms < 61_000.0);
    }
    Some((t + leaps * 1000) as f64)
}
