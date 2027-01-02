//! The statements that a repetition on another thread may consist of, and what is known of them.
//!
//! Only the plainest spelling of a statement is understood here. Whatever looks different is
//! refused ([`may_run`]) or taken to read all data ([`columns_of`]), also if it is right: the
//! repetitions then run one by one, or need their order, which only costs time. To guess what a
//! statement means would cost right results.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use crate::runtime::{
    all_spellings, is_builtin_command, is_native_community_command, visible_program,
};
use crate::session::StataSession;

/// How the rest of a statement may look.
#[derive(Debug, Clone, Copy)]
pub(super) enum Form {
    /// Any text: other statements, which are looked at when they run, or the names of macros.
    Any,
    /// Nothing.
    Bare,
    /// `... [, options]` with these options. `*` ends the shortest abbreviation. An option takes
    /// names if `(n)` follows here, a number for `(#)`, a kind of standard errors for `(v)`.
    With(&'static str),
    /// Like `With`, and for what stands in parentheses any text will do: terms with functions, such
    /// as `at(x = (1 2))`. A `(v)` still needs its kind of standard errors.
    Named(&'static str),
    Like(fn(&str) -> bool),
}

/// The commands that a repetition may use beside programs; `*` ends the shortest abbreviation. They
/// are what simulations are made of. Not here is whatever writes something, keeps something in a
/// place of its own (`mata`, `estimates`, `frame`, `postfile`, `label`, ...), or is rare.
pub(super) const COMMANDS: &[(&str, Form)] = &[
    ("if", Form::Any),
    ("else", Form::Any),
    ("foreach", Form::Any),
    ("forv*alues", Form::Any),
    ("whil*e", Form::Any),
    ("continue", Form::Like(is_continue)),
    ("e*xit", Form::Like(is_code)),
    ("err*or", Form::Like(is_code)),
    ("vers*ion", Form::Like(is_number)),
    ("args", Form::Like(are_names)),
    ("syntax", Form::Any),
    ("tempvar", Form::Like(are_names)),
    ("tempname", Form::Like(are_names)),
    ("marksample", Form::With("novarlist strok zeroweight noby")),
    ("markout", Form::With("strok sysmissok")),
    ("loc*al", Form::Like(is_plain_macro)),
    ("gl*obal", Form::Like(is_plain_macro)),
    ("sca*lar", Form::Like(is_plain_scalar)),
    ("mat*rix", Form::Like(is_plain_matrix)),
    ("ret*urn", Form::Like(is_plain_result)),
    ("eret*urn", Form::Like(is_plain_result)),
    ("clear", Form::Bare),
    ("set", Form::Like(sets_obs)),
    ("drop", Form::With("")),
    ("keep", Form::With("")),
    ("g*enerate", Form::With("")),
    ("replace", Form::With("")),
    ("so*rt", Form::With("stable")),
    ("expand", Form::With("gen*erate(n)")),
    ("xtset", Form::Like(is_panel)),
    ("preserve", Form::Bare),
    ("restore", Form::Bare),
    (
        "bsample",
        Form::With("cl*uster(n) str*ata(n) id*cluster(n)"),
    ),
    ("cou*nt", Form::With("")),
    ("su*mmarize", Form::With("d*etail mean*only")),
    (
        "reg*ress",
        Form::With("r*obust cl*uster(n) vce(v) nocons*tant l*evel(#)"),
    ),
    (
        "areg",
        Form::With("a*bsorb(n) r*obust cl*uster(n) vce(v) l*evel(#)"),
    ),
    (
        "reghdfe",
        Form::With("a*bsorb(n) cl*uster(n) vce(v) nocons*tant keepsin*gletons l*evel(#)"),
    ),
    (
        "xtreg",
        Form::With("fe re be r*obust cl*uster(n) vce(v) l*evel(#)"),
    ),
    (
        "ivregress",
        Form::With("r*obust cl*uster(n) vce(v) nocons*tant small l*evel(#)"),
    ),
    ("logit", Form::With(MODEL_OF_COUNTS)),
    ("logistic", Form::With(MODEL_OF_COUNTS)),
    ("probit", Form::With(MODEL_OF_COUNTS)),
    ("cloglog", Form::With(MODEL_OF_COUNTS)),
    ("ologit", Form::With(MODEL_OF_COUNTS)),
    ("oprobit", Form::With(MODEL_OF_COUNTS)),
    ("poisson", Form::With(MODEL_OF_COUNTS)),
    ("nbreg", Form::With(MODEL_OF_COUNTS)),
    (
        "mlogit",
        Form::With("b*aseoutcome(#) r*obust cl*uster(n) vce(v) nocons*tant nolog l*evel(#)"),
    ),
    (
        "glm",
        Form::With("f*amily(n) l*ink(n) r*obust cl*uster(n) vce(v) nocons*tant nolog l*evel(#)"),
    ),
    ("qreg", Form::With("q*uantile(#) vce(v) l*evel(#)")),
    (
        "tobit",
        Form::With("ll ll(#) ul ul(#) r*obust cl*uster(n) vce(v) nocons*tant nolog l*evel(#)"),
    ),
    (
        "clogit",
        Form::With("gr*oup(n) r*obust cl*uster(n) vce(v) nolog l*evel(#)"),
    ),
    (
        "stcox",
        Form::With("bre*slow efr*on str*ata(n) r*obust cl*uster(n) vce(v) nohr nolog l*evel(#)"),
    ),
    (
        "ppmlhdfe",
        Form::With("a*bsorb(n) cl*uster(n) vce(v) exp*osure(n) off*set(n) l*evel(#)"),
    ),
    (
        "mixed",
        Form::With("reml mle var*iance cov*ariance(n) r*obust cl*uster(n) vce(v) nolog l*evel(#)"),
    ),
    ("mean", Form::With("over(n) vce(v) l*evel(#)")),
    ("cor*relate", Form::With("c*ovariance")),
    (
        "ttest",
        Form::With("by(n) une*qual w*elch unp*aired l*evel(#)"),
    ),
    ("test", Form::With("")),
    ("lincom", Form::With("l*evel(#)")),
    ("predict", Form::With("xb r*esiduals stdp pr n e u ue xbu")),
    (
        "margins",
        Form::Named(
            "dydx(n) dyex(n) eydx(n) eyex(n) at(n) over(n) by(n) predict(n) exp*ression(n) \
             subpop(n) vce(n) atmeans noe*sample post nose l*evel(#)",
        ),
    ),
    ("nlcom", Form::With("post l*evel(#)")),
    ("testparm", Form::With("eq*ual")),
    (
        "egen",
        Form::Named(
            "by(n) p(#) at(n) group(#) icodes mean(#) sd(#) m*issing u*nique f*ield tr*ack \
             minm*ode maxm*ode",
        ),
    ),
    ("xtile", Form::With("n*quantiles(#) c*utpoints(n)")),
    ("_pctile", Form::With("n*quantiles(#) p*ercentiles(n)")),
    (
        "centile",
        Form::With("c*entile(n) cc*i n*ormal m*eansd l*evel(#)"),
    ),
    (
        "ta*bulate",
        Form::With(
            "ch*i2 e*xact lr*chi2 v g*enerate(n) matcell(n) matrow(n) matcol(n) m*issing nol*abel \
             nof*req r*ow co*lumn ce*ll",
        ),
    ),
    ("levelsof", Form::With("l*ocal(n) c*lean miss*ing")),
    ("gsort", Form::With("g*enerate(n) m*first")),
    ("collapse", Form::With("by(n) cw fast")),
    ("contract", Form::With("f*req(n) z*ero nom*iss")),
    ("reshape", Form::With("i(n) j(n) s*tring")),
    ("ren*ame", Form::With("")),
    (
        "order",
        Form::With("first last b*efore(n) a*fter(n) alpha*betic seq*uential"),
    ),
    ("recode", Form::With("g*enerate(n) pre*fix(n)")),
    ("duplicates", Form::With("force g*enerate(n)")),
    ("as*sert", Form::With("fast")),
    ("conf*irm", Form::Like(asks_for_names)),
    ("di*splay", Form::Like(shows_values)),
    (
        "esize",
        Form::With("by(n) all coh*ensd hed*gesg glas*sdelta pb*corr une*qual w*elch l*evel(#)"),
    ),
    (
        "drawnorm",
        Form::With("n(#) m*eans(n) sd*s(n) cov(n) corr(n) cs*torage(n) clear d*ouble"),
    ),
    ("ranksum", Form::With("by(n) por*der")),
    ("signrank", Form::With("")),
    ("prtest", Form::With("by(n) l*evel(#)")),
    ("sdtest", Form::With("by(n) l*evel(#)")),
    ("pwcorr", Form::With("o*bs sig li*stwise")),
    ("spearman", Form::With("st*ats(n) pw")),
    (
        "tabstat",
        Form::With("s*tatistics(n) by(n) c*olumns(n) save not*otal m*issing"),
    ),
    (
        "ivreg2",
        Form::With(
            "r*obust cl*uster(n) gmm2s liml small noc*onstant partial(n) endog(n) orthog(n) bw(#) \
             first ffirst noid l*evel(#)",
        ),
    ),
    (
        "ivreghdfe",
        Form::With("a*bsorb(n) r*obust cl*uster(n) gmm2s liml small first ffirst l*evel(#)"),
    ),
    ("xtivreg", Form::With("fe re be fd small vce(v) l*evel(#)")),
    (
        "xtlogit",
        Form::With("fe re vce(v) noc*onstant nolog l*evel(#)"),
    ),
    (
        "xtpoisson",
        Form::With("fe re vce(v) exp*osure(n) off*set(n) noc*onstant nolog l*evel(#)"),
    ),
    ("newey", Form::With("lag(#) force noc*onstant l*evel(#)")),
    (
        "sureg",
        Form::With("is*ure sm*all df*k cor*r noc*onstant nolog l*evel(#)"),
    ),
    (
        "heckman",
        Form::Named(
            "sel*ect(n) two*step r*obust cl*uster(n) vce(v) noc*onstant nolog iter*ate(#) l*evel(#)",
        ),
    ),
    (
        "ivprobit",
        Form::With("two*step r*obust cl*uster(n) vce(v) nolog iter*ate(#) l*evel(#)"),
    ),
    (
        "biprobit",
        Form::With("r*obust cl*uster(n) vce(v) nolog iter*ate(#) l*evel(#)"),
    ),
    (
        "truncreg",
        Form::With(
            "ll(#) ul(#) r*obust cl*uster(n) vce(v) noc*onstant nolog iter*ate(#) l*evel(#)",
        ),
    ),
    (
        "intreg",
        Form::With("r*obust cl*uster(n) vce(v) noc*onstant nolog iter*ate(#) l*evel(#)"),
    ),
    (
        "fracreg",
        Form::With("r*obust cl*uster(n) vce(v) noc*onstant nolog iter*ate(#) l*evel(#)"),
    ),
    (
        "zip",
        Form::With("inf*late(n) r*obust cl*uster(n) vce(v) nolog iter*ate(#) l*evel(#)"),
    ),
    (
        "zinb",
        Form::With("inf*late(n) r*obust cl*uster(n) vce(v) nolog iter*ate(#) l*evel(#)"),
    ),
];

/// Whether `word` is a command in the list that fits a model.
pub(super) fn is_estimator(word: &str) -> bool {
    static WORDS: LazyLock<HashSet<String>> = LazyLock::new(|| {
        all_spellings(
            "reg*ress areg reghdfe xtreg ivregress logit logistic probit cloglog ologit oprobit \
             poisson nbreg mlogit glm qreg tobit clogit stcox ppmlhdfe mean ivreg2 ivreghdfe \
             heckman ivprobit biprobit truncreg intreg fracreg zip zinb",
        )
    });
    WORDS.contains(word)
}

const MODEL_OF_COUNTS: &str = "r*obust cl*uster(n) vce(v) nocons*tant off*set(n) exp*osure(n) \
    asis or irr nolog iter*ate(#) l*evel(#)";

/// The first word in `vce()`. `bootstrap` and `jackknife` run the command many times.
const ERRORS: &str = "r*obust cl*uster ols oim hc2 hc3 un*adjusted conventional";

/// What may stand behind the `:` of a macro.
const MACRO_FUNCTIONS: &str =
    "word list length subinstr rownames colnames type format variable value label display di";

/// Whether a repetition may run this statement.
pub(super) fn may_run(session: &StataSession, word: &str, rest: &str) -> bool {
    static FORMS: LazyLock<HashMap<String, Form>> = LazyLock::new(|| {
        let forms = COMMANDS.iter().flat_map(|(command, form)| {
            let words = all_spellings(command).into_iter();
            words.map(|word| (word, *form))
        });
        forms.collect()
    });
    let rest = rest.trim();
    match FORMS.get(word) {
        Some(Form::Any) => true,
        Some(Form::Bare) => rest.is_empty(),
        Some(Form::Like(is_like)) => rest.is_ascii() && is_like(rest),
        Some(Form::With(known)) => {
            in_two(rest).is_some_and(|(_, options)| are_options(options, known))
        }
        Some(Form::Named(known)) => {
            in_two(rest).is_some_and(|(_, options)| are_options_by_name(options, known))
        }
        None => runs_program(session, word) && !is_native_community_command(word),
    }
}

/// Whether this runs a program of the user, whatever Stata has under this name.
pub(super) fn runs_program(session: &StataSession, word: &str) -> bool {
    visible_program(session, word).is_some() && !is_builtin_command(word)
}

const fn is_part_of_name(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn is_name(text: &str) -> bool {
    text.bytes().all(is_part_of_name) && !text.is_empty() && !text.as_bytes()[0].is_ascii_digit()
}

fn are_names(rest: &str) -> bool {
    rest.split_whitespace().all(is_name)
}

/// Not empty: `xtset` alone only tells what is set.
fn is_panel(rest: &str) -> bool {
    !rest.is_empty() && are_names(rest)
}

fn is_number(rest: &str) -> bool {
    let is_part = |byte: u8| byte.is_ascii_digit() || byte == b'.';
    rest.bytes().all(is_part) && rest.parse::<f64>().is_ok()
}

/// A whole number, or nothing.
fn is_code(rest: &str) -> bool {
    rest.len() < 9 && rest.bytes().all(|byte| byte.is_ascii_digit())
}

fn is_continue(rest: &str) -> bool {
    let option = rest.strip_prefix(',').map(str::trim);
    rest.is_empty() || option == Some("break")
}

/// `confirm`, but not of a file or a frame.
fn asks_for_names(rest: &str) -> bool {
    let outside = |word: &str| is_short_for(word, "f*ile") || is_short_for(word, "fr*ame");
    !rest.split_whitespace().any(outside)
}

/// `display`, but not one that waits for an answer.
fn shows_values(rest: &str) -> bool {
    !rest.contains("_r")
}

fn sets_obs(rest: &str) -> bool {
    let words: Vec<&str> = rest.split_whitespace().collect();
    matches!(words[..], ["obs", number] if is_code(number))
}

/// Whether `word` is a spelling of `command`, which is written like those in [`COMMANDS`].
fn is_short_for(word: &str, command: &str) -> bool {
    let (shortest, tail) = command.split_once('*').unwrap_or((command, ""));
    let more = word.strip_prefix(shortest);
    more.is_some_and(|more| tail.starts_with(more))
}

/// The letters, digits and `_` at the start of a text, and what follows behind blanks.
fn word_and_rest(text: &str) -> (&str, &str) {
    let end = text.bytes().position(|byte| !is_part_of_name(byte));
    let (word, rest) = text.split_at(end.unwrap_or(text.len()));
    (word, rest.trim_start())
}

/// `name ...`, `name = ...`, `name : function ...`, `++name`.
fn is_plain_macro(rest: &str) -> bool {
    let (name, value) = word_and_rest(rest.trim_start_matches(['+', '-']));
    let function = value.strip_prefix(':').map(str::split_whitespace);
    !name.is_empty()
        && function.is_none_or(|mut words| {
            let is_known = |word| MACRO_FUNCTIONS.split(' ').any(|known| known == word);
            words.next().is_some_and(is_known)
        })
}

/// `= ...`
fn is_value(rest: &str) -> bool {
    rest.starts_with('=') && !rest.starts_with("==")
}

/// `name = ...`
fn is_assignment(rest: &str) -> bool {
    let (name, rest) = word_and_rest(rest);
    is_name(name) && is_value(rest)
}

/// What follows the `define` that a scalar or a matrix may have.
fn without_define(rest: &str) -> &str {
    let (word, tail) = word_and_rest(rest);
    if is_short_for(word, "def*ine")
        && tail.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
    {
        tail
    } else {
        rest
    }
}

fn drops_names(rest: &str) -> bool {
    let (word, names) = word_and_rest(rest);
    word == "drop" && are_names(names) && names.split_whitespace().all(|name| name != "_all")
}

fn is_plain_scalar(rest: &str) -> bool {
    drops_names(rest) || is_assignment(without_define(rest))
}

fn is_plain_matrix(rest: &str) -> bool {
    let (word, tail) = word_and_rest(rest);
    if matches!(word, "rownames" | "colnames") {
        return is_assignment(tail);
    }
    // `score [type] name = M [if] [in] [, equation(#1)]`
    if word == "score" && !is_value(tail) {
        let is_plain = |(main, options): (&str, &str)| {
            main.contains('=') && are_options(options, "eq*uation(n) forcezero")
        };
        return in_two(tail).is_some_and(is_plain);
    }
    let (name, tail) = word_and_rest(without_define(rest));
    // `M[1, 2] = ...`
    let element = tail.strip_prefix('[').and_then(|tail| tail.split_once(']'));
    drops_names(rest) || is_name(name) && is_value(element.map_or(tail, |(_, tail)| tail.trim()))
}

fn is_plain_result(rest: &str) -> bool {
    let (word, tail) = word_and_rest(rest);
    match word {
        "scalar" | "sca" | "matrix" | "mat" => is_assignment(tail),
        "local" | "loc" => is_plain_macro(tail),
        "clear" | "add" => tail.is_empty(),
        "post" => in_two(tail).is_some_and(|(names, options)| {
            are_names(names) && are_options(options, "o*bs(#) d*of(#) e*sample(n) dep*name(n)")
        }),
        _ => false,
    }
}

/// What stands before the only comma of a statement, and what behind it. `None` if there are more
/// commas outside of parentheses, or anything else that needs a closer look.
pub(in crate::runtime) fn in_two(rest: &str) -> Option<(&str, &str)> {
    let (mut depth, mut is_text, mut comma) = (0usize, false, None);
    let bytes = rest.as_bytes();
    for (at, byte) in bytes.iter().enumerate() {
        match byte {
            b'`' | b'\'' | b'$' | b'\\' | b'{' | b'}' | b';' | 0x7f.. => return None,
            b'\t' => {}
            0..b' ' => return None,
            b'"' => is_text = !is_text,
            _ if is_text => {}
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth = depth.checked_sub(1)?,
            b'/' if matches!(bytes.get(at + 1), Some(b'/' | b'*')) => return None,
            b',' if depth == 0 => {
                if comma.replace(at).is_some() {
                    return None;
                }
            }
            _ => {}
        }
    }
    if is_text || depth > 0 || rest.split_whitespace().any(|word| word == "using") {
        return None;
    }
    Some(comma.map_or((rest, ""), |at| (&rest[..at], &rest[at + 1..])))
}

/// An option, and what stands in its parentheses.
type Known<'a> = (&'a str, Option<&'a str>);

/// The options of a statement. `None` if the text is not made of these alone.
fn options_of(text: &str) -> Option<Vec<Known<'_>>> {
    let (mut options, mut rest) = (Vec::new(), text.trim_start());
    while !rest.is_empty() {
        let end = rest.bytes().position(|byte| !is_part_of_name(byte));
        let (name, tail) = rest.split_at(end.unwrap_or(rest.len()));
        let (inner, tail) = match tail.strip_prefix('(') {
            Some(tail) => tail
                .split_once(')')
                .map(|(inner, tail)| (Some(inner), tail))?,
            None => (None, tail),
        };
        if !is_name(name) || inner.is_some_and(|inner| inner.contains('(')) {
            return None;
        }
        options.push((name, inner.map(str::trim)));
        rest = tail.trim_start();
    }
    Some(options)
}

/// [`options_of`], also with blanks in front of parentheses, and with others in them.
fn options_with_any_text(text: &str) -> Option<Vec<Known<'_>>> {
    let (mut options, mut rest) = (Vec::new(), text.trim_start());
    while !rest.is_empty() {
        let (name, tail) = word_and_rest(rest);
        if !is_name(name) {
            return None;
        }
        let (inner, tail) = match tail.strip_prefix('(') {
            Some(inside) => {
                let mut depth = 1usize;
                let end = inside.bytes().position(|byte| {
                    depth = match byte {
                        b'(' => depth + 1,
                        b')' => depth - 1,
                        _ => depth,
                    };
                    depth == 0
                })?;
                (Some(inside[..end].trim()), &inside[end + 1..])
            }
            None => (None, tail),
        };
        options.push((name, inner));
        rest = tail.trim_start();
    }
    Some(options)
}

/// Whether the option is one of those in `known`, which are written like those in [`COMMANDS`], and
/// `fits` allows the kind of its parentheses with what stands there.
fn is_one_of(option: &Known, known: &str, fits: impl Fn(&str, &str) -> bool) -> bool {
    let (name, inner) = option;
    known.split_whitespace().any(|known| {
        let (known, takes) = known.split_once('(').unwrap_or((known, ""));
        is_short_for(name, known)
            && match inner {
                None => takes.is_empty(),
                Some(inner) => !takes.is_empty() && fits(takes, inner),
            }
    })
}

/// The names behind a kind of standard errors that is one of [`ERRORS`].
fn names_of_errors(inner: &str) -> Option<&str> {
    let (word, names) = word_and_rest(inner);
    let mut errors = ERRORS.split(' ');
    errors
        .any(|known| is_short_for(word, known))
        .then_some(names)
}

/// Whether these options are all `known`.
fn are_options(options: &str, known: &str) -> bool {
    let fits = |takes: &str, inner: &str| match takes {
        "n)" => are_terms(inner),
        "#)" => is_number(inner),
        "v)" => names_of_errors(inner).is_some_and(are_names),
        _ => false,
    };
    let options = options_of(options);
    options.is_some_and(|options| options.iter().all(|option| is_one_of(option, known, fits)))
}

/// Whether these options are all `known`, whatever stands in their parentheses, but for the kinds of
/// standard errors that run the command many times. For whoever does not go by what they mean.
pub(in crate::runtime) fn are_options_by_name(options: &str, known: &str) -> bool {
    let fits = |takes: &str, inner: &str| takes != "v)" || names_of_errors(inner).is_some();
    let options = options_with_any_text(options);
    options.is_some_and(|options| options.iter().all(|option| is_one_of(option, known, fits)))
}

/// Names, also of factor variables and their products.
fn are_terms(text: &str) -> bool {
    let is_part = |byte: u8| is_part_of_name(byte) || matches!(byte, b'.' | b'#' | b' ');
    !text.is_empty() && text.bytes().all(is_part)
}

/// Whether this is a `clear` or `drop _all`.
pub(super) fn gives_up_the_data(word: &str, rest: &str) -> bool {
    word == "drop" && rest.trim() == "_all" || word == "clear" && rest.trim().is_empty()
}

/// Whether nothing in the data can change what a statement does, although it looks at them.
pub(super) fn is_blind(word: &str, rest: &str) -> bool {
    // `name`, `name(string)`, `name(integer 5)`, `name(real -.5)`
    let is_plain = |(_, inner): &Known| {
        inner.is_none_or(|inner| {
            let (kind, default) = inner.split_once(' ').unwrap_or((inner, ""));
            let default = default.trim();
            match kind {
                "integer" | "real" => is_number(default.strip_prefix('-').unwrap_or(default)),
                "string" => matches!(default, "" | "asis"),
                _ => false,
            }
        })
    };
    let rest = rest.trim();
    match word {
        "args" => are_names(rest),
        "version" => is_number(rest),
        "syntax" => {
            let inner = rest
                .strip_prefix('[')
                .and_then(|rest| rest.strip_suffix(']'));
            let options = inner.unwrap_or(rest).trim_start().strip_prefix(',');
            let options = options.and_then(options_of);
            options.is_some_and(|options| options.iter().all(is_plain))
        }
        _ => false,
    }
}

/// The variables whose values `generate`, `replace` or `drop` reads, and those whose values it
/// replaces, drops or adds. `None`: that is not known, or it is another command.
///
/// Programs often make their outcome anew each time (`capture drop y`, `generate y = ...`). The one
/// of the last repetition is then still there, and it matters that nobody reads it.
///
/// This knows `drop name ...`, `replace name = ...` and `generate [type] name = ...`, and nothing
/// that has more in front of the `=`, such as `replace y if z == 1 = 2`.
pub(super) fn columns_of(
    session: &StataSession,
    word: &str,
    rest: &str,
) -> Option<(Vec<String>, Vec<String>)> {
    let generates = is_short_for(word, "g*enerate");
    if !generates && !matches!(word, "replace" | "drop") {
        return None;
    }
    let (rest, "") = in_two(rest)? else {
        return None;
    };
    let data = session.dataset_unwatched();
    let is_there = |name: &str| data.variable_index(name).is_some();
    if word == "drop" {
        let names: Vec<String> = rest.split_whitespace().map(str::to_string).collect();
        let known = names.iter().all(|name| is_name(name) && is_there(name));
        return known.then_some((Vec::new(), names));
    }
    let (target, exp) = rest.split_once('=')?;
    let words: Vec<&str> = target.split_whitespace().collect();
    let target = match words[..] {
        [name] => name,
        [kind, name] if generates && is_storage_type(kind) => name,
        _ => return None,
    };
    let is_reserved = matches!(target, "if" | "in" | "using" | "with") || is_storage_type(target);
    if exp.starts_with('=') || !is_name(target) || is_reserved || is_there(target) == generates {
        return None;
    }
    // Every word can be the short form of a name.
    let (mut reads, mut partly, mut left) = (Vec::new(), false, exp);
    while let Some(start) = left.bytes().position(is_part_of_name) {
        let token = &left[start..];
        let end = token.bytes().position(|byte| !is_part_of_name(byte));
        let (token, tail) = token.split_at(end.unwrap_or(token.len()));
        left = tail;
        let short = token.trim_start_matches(|c: char| c.is_ascii_digit());
        if short.is_empty() {
            continue;
        }
        if tail.starts_with('.') {
            // `L.y` also reads the variables of `xtset`.
            return None;
        }
        partly |= matches!(short, "if" | "in");
        let names = data.variables().iter().map(|variable| &variable.name);
        reads.extend(names.filter(|name| name.starts_with(short)).cloned());
    }
    if partly && !generates {
        reads.push(target.to_string());
    }
    Some((reads, vec![target.to_string()]))
}

fn is_storage_type(word: &str) -> bool {
    matches!(word, "byte" | "int" | "long" | "float" | "double" | "strL")
        || word.strip_prefix("str").is_some_and(is_code)
}

#[cfg(test)]
mod tests {
    use super::{
        are_options, are_options_by_name, columns_of, gives_up_the_data, is_blind, may_run,
    };
    use crate::runtime::{execute_source, split_command_word};
    use crate::session::StataSession;

    fn session() -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        let source = "set obs 9\nforeach v in x y ys z g lo {\ngenerate `v' = _n\n}\n\
            program own\nend\n";
        execute_source(&mut session, "test.do", source, None).unwrap();
        session
    }

    #[test]
    fn plain_statements_may_run() {
        let session = session();
        for statement in "\
            continue|continue, break|exit|error 459|version 17|version 17.0|args a b|args|\
            syntax varlist [if] [, a(string)]|tempvar a b|local a|local a = 1 + 2|local 0 x, y|\
            marksample a, novarlist|markout a x y|count if x == 1|local ++i|\
            local a: word 1 of b c|local a : list b - c|global A 1|scalar a = 1|\
            scalar def a = 1|scalar define a=1|scalar def = 3|scalar drop a|matrix A = (1, 2)|\
            matrix A[1, 2] = 3|matrix define A = B'|mat drop A B|matrix rownames A = a b|\
            return scalar a = 1|return local a b|return matrix A = B, copy|return clear|\
            ereturn post b V, obs(9) esample(t)|ereturn local cmd \"own\"|clear|set obs 50|\
            drop _all|drop x if y == 1|keep in 1/5|gen double a = x * (1, 2)|g a if x = 1|\
            replace x in 1 = 2|sort x y, stable|expand 2, gen(a)|xtset x y|preserve|restore|\
            bsample, cluster(x) idcluster(a)|summarize x [aw = y], detail|\
            regress y i.g##c.x if x > 1, vce(cluster g) noconstant level(90)|reg y x, r|\
            areg y x, a(g) cl(g)|qreg y x, q(.25)|mean y, over(g)|corr y x|glm c x, family(poisson)|\
            mlogit g x, baseoutcome(1)|reghdfe y x, absorb(g#z x) vce(robust)|xtreg y x, fe|\
            ivregress 2sls y (x = z), small|logit y x, nolog iterate(5)|probit y x, asis|poisson y x, irr|poisson y x, exposure(z)|\
            ttest y, by(g) unequal|ttest y == 1|test x = z|lincom x + z|predict double e, resid|\
            own anything `goes', here|if x[1] mata: a = 1|\
            margins|margins g, post|margins, dydx(*) at(x = (1(1)3) z = 2) vce(unconditional)|\
            margins, expression(exp(predict(xb))) over(g)|nlcom (a: _b[x] / _b[z]), post|\
            testparm x z, equal|egen a = mean(x)|egen double a = rowtotal(x y), missing|\
            egen a = pctile(x) if z > 1, p(90) by(g)|xtile q = x [aw = z], nq(4)|\
            _pctile x, p(25 50.5)|centile x, centile(10 90)|tab g|tabulate g s, matcell(M) chi2|\
            levelsof g if x > 1, local(l)|gsort g -x|collapse (mean) x (sum) a = y [aw = z], by(g)|\
            contract g, freq(n)|reshape wide y, i(g) j(x)|rename (x y) (a b)|order x, first|\
            recode x (1 2 = 3) (else = .), generate(k)|duplicates drop x, force|assert x > 1|\
            confirm numeric variable x|display \"a\" %9.2f x[1]|ranksum x, by(g)|signrank x = y|\
            pwcorr x y, obs|spearman x y, stats(rho)|tabstat x, statistics(mean sd) by(g) save|\
            ivreg2 y (x = z), cluster(g) small|ivreghdfe y (x = z), absorb(g)|\
            heckman y x, select(d = x z) twostep|ivprobit d (x = z), nolog|biprobit (d = x) (e = z)|\
            truncreg y x, ll(0)|zip y x, inflate(z _cons)|sureg (y x) (z x), small|\
            local a : display %9.2f x[1]|local a : variable label x|local a : type x"
            .split('|')
        {
            let (word, rest) = split_command_word(statement);
            assert!(may_run(&session, word, rest), "{statement}");
        }
    }

    #[test]
    fn everything_else_may_not_run() {
        let session = session();
        for statement in "\
            continue, brea|exit, clear|exit 1 + 1|version 17: regress y x|args a.b|\
            local a : all scalars|local a : dir . files \"*\"|local|global a:environment b|\
            scalar list|scalar dir|scalar drop _all|scalar drop a _all|scalar a|matrix list A|matrix dir|\
            matrix accum A = x|matrix A|matrix post A|matrix drop _all|matrix drop A _all|return list|\
            ereturn display|ereturn post b V, properties(b)|ereturn repost b|ereturn list|\
            clear all|clear mata|clear, noresult|set seed 1|set obs 5 6|set more off|set obs _N|\
            drop x, y|gen a = 1, before(x)|gen a = \"b|gen a = {x}|generate a = 1 // b|\
            replace x = `y'|replace x = 1, nopromote|sort x, stab|expand 2, generate|xtset|\
            count, by(x)|marksample a, b|markout `a' x|\
            restore, not|restore, preserve|preserve, changed|bsample 5, weight(x)|\
            summarize x, format|summarize x, separator(0)|regress y x, vce(bootstrap)|\
            regress y x, vce(jackknife, reps(4))|regress y x, beta|regress y x, eform(a)|\
            regress using x|regress y x, level(cilevel)|reghdfe y x, absorb(g, savefe)|\
            reghdfe y x, absorb(a = g)|reghdfe y x, absorb(g) residuals(e)|xtreg y x, mle|\
            logit y x, from(b)|logit y x, coeflegend|test x, mtest|test x, accumulate|lincom x, or|\
            predict e, residuals dynamic(5)|predict e, equation(#1)|\
            label save using a|label define a 1 \"b\"|mata: a = 1|mata|file open a using b|\
            postfile a b using c|post a (1)|save a|use a, clear|estimates store a|\
            estimates restore a|frame create a|timer on 1|log on|log using a|cmdlog on|\
            simulate a = 1: own|bootstrap: own|graph twoway scatter y x|putexcel A1 = 1|\
            shell ls|!ls|cd ..|mkdir a|erase a|copy a b|program drop own|program define a|\
            collect clear|table g|merge 1:1 x using a|sleep 9|\
            margins, saving(a)|margins, dydx(x) plot|margins, vce(unconditional) at((mean) x|\
            egen a = group(x), label|tabulate g, summarize(x)|tabulate g, plot|xtile q = `x'|\
            levelsof x, separate(,)|collapse x using a|confirm file a.dta|confirm new file a.dta|\
            confirm frame a|display _request(a)|tabstat x, format(%9.2f)|\
            ivreg2 y (x = z), savefirst|heckman y x, select(d = z) vce(bootstrap)|\
            constraint 1 x = 1|ml model lf own (y = x)|quietly own|capture own|by g: own|\
            Generate a = 1|nosuch|do a|run a|include a|which own|query|sysuse auto|ssc install a|\
            webuse auto|set level 90|sreturn local a b|discard|macro drop A|_estimates hold a|\
            gen a = \u{e9}|label values x a|format x %9.0g|encode x, gen(a)"
            .split('|')
        {
            let (word, rest) = split_command_word(statement);
            assert!(!may_run(&session, word, rest), "{statement}");
        }
    }

    /// Whoever only asks for the names gets an answer for more spellings, and never for fewer.
    #[test]
    fn options_are_known_by_name() {
        let known = "r*obust cl*uster(n) vce(v) bw(#) l*evel(#) partial(n)";
        for (options, is_plain) in [
            ("", true),
            ("r cl(a b) vce(cluster g) level(90)", true),
            ("cluster (id)", false),
            ("robust cluster (id) l (90)", false),
            ("vce (cluster id)", false),
            ("vce(cluster (id))", false),
            ("partial(year*) bw(auto)", false),
            ("partial(a-c) cl((id))", false),
            ("cl(i.a##(b c)) r", false),
        ] {
            assert_eq!(are_options(options, known), is_plain, "{options}");
            assert!(are_options_by_name(options, known), "{options}");
        }
        for options in [
            "robust(a)",
            "cluster",
            "cl r(id)",
            "vce(bootstrap)",
            "vce (jackknife, reps(3))",
            "vce()",
            "other",
            "other(a)",
            "cluster(id",
            "cluster(id))",
            "(id)",
            "r, l(90)",
            "2sls",
        ] {
            assert!(!are_options(options, known), "{options}");
            assert!(!are_options_by_name(options, known), "{options}");
        }
    }

    #[test]
    fn columns_are_told_from_the_text() {
        let session = session();
        let known = |statement: &str| {
            let (word, rest) = split_command_word(statement);
            let (mut reads, sets) = columns_of(&session, word, rest)?;
            reads.sort_unstable();
            Some(format!("{} > {}", reads.join(" "), sets.join(" ")))
        };
        for (statement, expected) in [
            ("drop y", " > y"),
            ("drop y x", " > y x"),
            ("generate double new = x + rnormal()", "x > new"),
            ("g new=1e5 + (3 == z)", "z > new"),
            ("gen str5 new = l * 1.x if g == 2", "g lo x > new"),
            ("replace y = x * 2", "x > y"),
            ("replace y = y + 1", "y ys > y"),
            ("replace y = 1 if x > 0", "x y > y"),
            ("replace y = (1)if(x)", "x y > y"),
            ("replace y = 1 in 3", "y > y"),
        ] {
            assert_eq!(known(statement).as_deref(), Some(expected), "{statement}");
        }
        for statement in [
            "drop y*",
            "drop nosuch",
            "drop if x > 0",
            "drop x - y",
            "drop _all",
            "drop ys lo y in 1",
            "generate new:g = 1",
            "generate new = L.y",
            "generate if x == 1 new = 2",
            "generate new if x == 1 = 2",
            "generate new if x = 2",
            "generate new in 1 = 2",
            "generate double new in 1 = 2",
            "generate double = 2",
            "generate x = 2",
            "generate new == 2",
            "generate new = 2, before(x)",
            "generate double(new) = 2",
            "gener8 new = 2",
            "replace nosuch = 1",
            "replace y if x == 1 = 2",
            "replace y in 1/5 = 2",
            "replace if x == 1 = 2",
            "replace double y = 2",
            "replace y == 2",
            "replace y",
            "replace y = 1, nopromote",
            "replace \u{e9} = 1",
            "egen new = mean(y)",
        ] {
            assert_eq!(known(statement), None, "{statement}");
        }
    }

    #[test]
    fn only_plain_statements_are_blind_or_give_up_the_data() {
        let is_blind = |statement: &str| {
            let (word, rest) = split_command_word(statement);
            is_blind(word, rest)
        };
        for statement in [
            "args a b",
            "version 17",
            "syntax [, a(integer 5) B(real -.5) c(string) d(string asis) e]",
            "syntax , a(real 1)",
        ] {
            assert!(is_blind(statement), "{statement}");
        }
        for statement in [
            "version 17: summarize y",
            "version",
            "syntax varlist",
            "syntax [varlist], a(real 1)",
            "syntax [if] [, a]",
            "syntax [, a(varname)]",
            "syntax [, a(varlist numeric)]",
            "syntax [, a(integer _N)]",
            "syntax [, *]",
            "syntax [, a(numlist)]",
            "summarize y",
        ] {
            assert!(!is_blind(statement), "{statement}");
        }
        assert!(gives_up_the_data("drop", " _all") && gives_up_the_data("clear", " "));
        assert!(!gives_up_the_data("drop", " _all x") && !gives_up_the_data("clear", " mata"));
    }
}
