//! `nlcom` — nonlinear combinations of estimators via the delta method.
//!
//! Every `_b[eq:name]` / `[eq]_b[name]` / `_coef[...]` / `[eq]name` reference is resolved against
//! the `e(b)` column stripes and replaced by a temporary scalar, so the full expression language
//! (every math function) evaluates the combination. The gradient is taken numerically with
//! Richardson-extrapolated central differences; `V = G e(V) G'`.
//!
//! Black-box Stata 19.5 posting: `r(b)`, `r(V)`, `r(table)` (z statistics unless `df()` is given or
//! the version is below 13 and the model has `e(df_r)`), `r(N)` and `r(level)`; unnamed expressions are `_nl_1`, `_nl_2`, ...; `post` replaces `e()` with
//! `e(cmd) = "nlcom"` (`e(b)`, `e(V)`, `e(N)`, `e(rank)`, `e(depvar)`, `e(predict)`).

use std::collections::BTreeMap;

use crate::commands::{parse_options, split_options};
use crate::estimation::factor::FittedDesignSpec;
use crate::estimation::result::{
    DisplayOptions, EstimationResult, PredictionLink, is_level_option, parse_level_option,
};
use crate::session::{MatrixCell, SessionError, StataMatrix, StataScalar, StataSession};

/// One parsed `(name: expression)` element.
#[derive(Debug, Clone, PartialEq)]
struct NlTerm {
    name: String,
    /// Expression as written (for display).
    text: String,
    /// Expression with coefficient references replaced by `scalar(<temp>)`.
    rewritten: String,
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Index of the matching `]` for the `[` at `open`.
fn closing_bracket(text: &str, open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, ch) in text[open..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Coefficient index of `eq:name` (`eq` empty: first equation only, matching Stata 19.5 `nlcom`;
/// shares canonical TS/factor/interaction/omit/abbreviation matching with `postest`).
fn find_coef(stripes: &[(String, String)], eq: Option<&str>, name: &str) -> Option<usize> {
    crate::estimation::postest::find_coef_in_stripes(
        stripes,
        eq,
        name,
        crate::estimation::postest::CoefLookupOpts {
            default_first_eq_only: true,
            allow_abbrev: true,
            strict_omit: true,
        },
    )
}

/// Replace coefficient references in `text` by `scalar(<prefix><j>)`, recording every index.
fn rewrite_refs(
    text: &str,
    stripes: &[(String, String)],
    se: &[f64],
    prefix: &str,
    used: &mut Vec<usize>,
) -> Result<String, SessionError> {
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let bytes = text.as_bytes();
    let not_found = |r: &str| SessionError::runtime(111, format!("{r} not found"));
    while i < text.len() {
        let rest = &text[i..];
        let prev_ident = i > 0 && is_ident_char(bytes[i - 1] as char);
        // `[eq]_b[name]`, `[eq]_coef[name]`, `[eq]name`.
        if rest.starts_with('[') && !prev_ident {
            let close = closing_bracket(text, i).ok_or_else(|| not_found(rest))?;
            let eq = text[i + 1..close].trim().to_string();
            let tail = &text[close + 1..];
            let (kind_len, inner) = if let Some(t) = tail.strip_prefix("_b[") {
                let end = t.find(']').ok_or_else(|| not_found(rest))?;
                (3 + end + 1, Some(t[..end].trim().to_string()))
            } else if let Some(t) = tail.strip_prefix("_coef[") {
                let end = t.find(']').ok_or_else(|| not_found(rest))?;
                (6 + end + 1, Some(t[..end].trim().to_string()))
            } else {
                let len = tail
                    .char_indices()
                    .take_while(|(_, c)| is_ident_char(*c) || matches!(*c, '.' | '#' | '@'))
                    .map(|(k, c)| k + c.len_utf8())
                    .last()
                    .unwrap_or(0);
                (len, (len > 0).then(|| tail[..len].to_string()))
            };
            if let Some(name) = inner {
                let j = find_coef(stripes, Some(&eq), &name)
                    .ok_or_else(|| not_found(&format!("[{eq}]{name}")))?;
                if !used.contains(&j) {
                    used.push(j);
                }
                out.push_str(&format!("scalar({prefix}{j})"));
                i = close + 1 + kind_len;
                continue;
            }
        }
        let mut consumed = false;
        for (key, is_se) in [("_b[", false), ("_coef[", false), ("_se[", true)] {
            if rest.starts_with(key) && !prev_ident {
                let open = i + key.len() - 1;
                let close = closing_bracket(text, open).ok_or_else(|| not_found(rest))?;
                let inner = text[open + 1..close].trim();
                let (eq, name) = match inner.split_once(':') {
                    Some((e, n)) => (Some(e.trim()), n.trim()),
                    None => (None, inner),
                };
                let j =
                    find_coef(stripes, eq, name).ok_or_else(|| not_found(&format!("[{inner}]")))?;
                if is_se {
                    out.push_str(&format!("({:e})", se[j]));
                } else {
                    if !used.contains(&j) {
                        used.push(j);
                    }
                    out.push_str(&format!("scalar({prefix}{j})"));
                }
                i = close + 1;
                consumed = true;
                break;
            }
        }
        if !consumed {
            let ch = rest.chars().next().expect("non-empty");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

/// Split the `nlcom` argument into `(name, expression)` elements.
fn parse_terms(main: &str) -> Result<Vec<(Option<String>, String)>, SessionError> {
    let text = main.trim();
    if text.is_empty() {
        return Err(SessionError::syntax("nlcom requires an expression"));
    }
    let named = |inner: &str| -> (Option<String>, String) {
        if let Some(colon) = top_level_colon(inner) {
            let name = inner[..colon].trim();
            if !name.is_empty() && name.chars().all(is_ident_char) {
                return (
                    Some(name.to_string()),
                    inner[colon + 1..].trim().to_string(),
                );
            }
        }
        (None, inner.trim().to_string())
    };
    // `(name: exp) (name: exp) ...` — every element parenthesized.
    let mut elements = Vec::new();
    let mut depth = 0i32;
    let mut start = None;
    let mut all_groups = true;
    for (i, ch) in text.char_indices() {
        match ch {
            '(' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            ')' => {
                depth -= 1;
                if depth == 0
                    && let Some(s) = start.take()
                {
                    elements.push(&text[s + 1..i]);
                }
            }
            c if depth == 0 && !c.is_whitespace() => {
                all_groups = false;
                break;
            }
            _ => {}
        }
    }
    if all_groups && depth == 0 && !elements.is_empty() {
        let parsed: Vec<_> = elements.iter().map(|e| named(e)).collect();
        // A single parenthesized expression without a name, e.g. `nlcom (_b[x]/_b[z])`.
        return Ok(parsed);
    }
    Ok(vec![named(text)])
}

fn top_level_colon(text: &str) -> Option<usize> {
    let mut depth = 0i32;
    for (i, ch) in text.char_indices() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ':' if depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn eval_at(
    session: &mut StataSession,
    term: &NlTerm,
    prefix: &str,
    b: &[f64],
    used: &[usize],
) -> Result<f64, SessionError> {
    for &j in used {
        session.set_scalar(format!("{prefix}{j}"), StataScalar::from_f64(b[j]));
    }
    match crate::runtime::expr::eval_scalar_expr(session, &term.rewritten)? {
        StataScalar::Float(v) if v.is_finite() => Ok(v),
        StataScalar::String(_) => Err(SessionError::type_mismatch("type mismatch")),
        _ => Ok(f64::NAN),
    }
}

/// Derivative of `term` with respect to `b[j]` (Richardson-extrapolated central differences).
fn derivative(
    session: &mut StataSession,
    term: &NlTerm,
    prefix: &str,
    b: &[f64],
    used: &[usize],
    j: usize,
) -> Result<f64, SessionError> {
    let h = 1e-3 * b[j].abs().max(1e-2);
    let mut central = |step: f64| -> Result<f64, SessionError> {
        let mut up = b.to_vec();
        let mut dn = b.to_vec();
        up[j] += step;
        dn[j] -= step;
        let fu = eval_at(session, term, prefix, &up, used)?;
        let fd = eval_at(session, term, prefix, &dn, used)?;
        Ok((fu - fd) / (2.0 * step))
    };
    let d1 = central(h)?;
    let d2 = central(h / 2.0)?;
    let d3 = central(h / 4.0)?;
    // Two Richardson levels: O(h^6).
    let r1 = (4.0 * d2 - d1) / 3.0;
    let r2 = (4.0 * d3 - d2) / 3.0;
    Ok((16.0 * r2 - r1) / 15.0)
}

/// Expand `invlogit(a)` to `(1/(1+exp(-(a))))` and `logit(a)` to `ln((a)/(1-(a)))`, which the
/// shared expression evaluator does not provide.
fn expand_logit_functions(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < text.len() {
        let prev_ident = i > 0 && is_ident_char(bytes[i - 1] as char);
        let rest = &text[i..];
        let hit = if prev_ident {
            None
        } else if rest.starts_with("invlogit(") {
            Some(("invlogit(", true))
        } else if rest.starts_with("logit(") {
            Some(("logit(", false))
        } else {
            None
        };
        if let Some((key, inverse)) = hit {
            let open = i + key.len() - 1;
            let mut depth = 0i32;
            let mut close = None;
            for (k, ch) in text[open..].char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(open + k);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(close) = close {
                let arg = expand_logit_functions(&text[open + 1..close]);
                if inverse {
                    out.push_str(&format!("(1/(1+exp(-({arg}))))"));
                } else {
                    out.push_str(&format!("ln(({arg})/(1-({arg})))"));
                }
                i = close + 1;
                continue;
            }
        }
        let ch = rest.chars().next().expect("non-empty");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// `e(df_r)` as `nlcom` and `predictnl` use it below version 13. Black-box Stata 19.5: from version
/// 13 on they are based on the normal distribution after every model.
pub(crate) fn old_model_df(session: &StataSession) -> Option<&StataScalar> {
    let df = session.e_returns().get_scalar("df_r");
    df.filter(|_| session.version_num() < 13.0)
}

/// The degrees of freedom of a t distribution. Black-box Stata 19.5: a missing or negative
/// `e(df_r)` leaves the normal one, and with zero there are no p-values and limits.
pub(crate) fn usable_df(df: &StataScalar) -> Option<f64> {
    match df {
        StataScalar::Float(df) if *df >= 0.0 => Some(*df),
        _ => None,
    }
}

/// Execute `nlcom (name: exp) ... [, post level(#) iterate(#) noheader]`.
pub fn exec_nlcom(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_text) = split_options(rest);
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut post = false;
    let mut df = None;
    let mut uses_model_df = true;
    let mut display = DisplayOptions::default();
    for opt in parse_options(opts_text)? {
        let lower = opt.name.to_ascii_lowercase();
        if is_level_option(&lower) {
            // `level()` is the default.
            if opt.arg.as_deref().is_none_or(|arg| !arg.trim().is_empty()) {
                level = parse_level_option(opt.arg.as_deref())?;
            }
            continue;
        }
        match lower.as_str() {
            "post" => post = true,
            "noheader" => display.noheader = true,
            "iterate" | "iter" | "itera" | "iterat" => {}
            // Black-box Stata 19.5: `df()` and `df(.)` keep the normal distribution.
            "df" => {
                let arg = opt.arg.as_deref().map(str::trim);
                let arg = arg.ok_or_else(|| SessionError::option_not_allowed("df"))?;
                uses_model_df &= arg.is_empty();
                if !matches!(arg, "" | ".") {
                    let number = arg.parse::<f64>().ok().filter(|v| v.is_finite());
                    let number =
                        number.ok_or_else(|| SessionError::runtime(121, "invalid numlist"))?;
                    if number <= 0.0 {
                        return Err(SessionError::runtime(125, "df() must be positive"));
                    }
                    df = Some(number);
                }
            }
            other => {
                return Err(SessionError::option_not_allowed(other));
            }
        }
    }
    let e = session.e_returns().clone();
    // `r(df_r)`: that of `df()`, or with an old version that of the model.
    let mut shown_df = df.map(StataScalar::from_f64);
    if uses_model_df {
        shown_df = old_model_df(session).cloned();
        df = shown_df.as_ref().and_then(usable_df);
    }
    let bmat = e
        .get_matrix("b")
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let vmat = e
        .get_matrix("V")
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let stripes = bmat.col_stripes.clone();
    let k = stripes.len();
    let cell = |c: &MatrixCell| match c {
        MatrixCell::Finite(v) => *v,
        MatrixCell::Missing(_) => 0.0,
    };
    let b: Vec<f64> = bmat.values.iter().map(cell).collect();
    let v: Vec<f64> = vmat.values.iter().map(cell).collect();
    if v.len() != k * k {
        return Err(SessionError::runtime(503, "conformability error"));
    }
    let se: Vec<f64> = (0..k).map(|j| v[j * k + j].max(0.0).sqrt()).collect();

    let prefix = "__nlcom_b";
    let mut terms = Vec::new();
    let mut useds = Vec::new();
    let mut n_unnamed = 0usize;
    for (name, text) in parse_terms(main)? {
        let mut used = Vec::new();
        let rewritten =
            expand_logit_functions(&rewrite_refs(&text, &stripes, &se, prefix, &mut used)?);
        let name = match name {
            Some(n) => n,
            None => {
                n_unnamed += 1;
                format!("_nl_{n_unnamed}")
            }
        };
        terms.push(NlTerm {
            name,
            text,
            rewritten,
        });
        useds.push(used);
    }

    // Evaluate values and gradients; always drop the temporary scalars afterwards.
    let mut values = Vec::with_capacity(terms.len());
    let mut grads = Vec::with_capacity(terms.len());
    let outcome = (|| -> Result<(), SessionError> {
        for (term, used) in terms.iter().zip(&useds) {
            let value = eval_at(session, term, prefix, &b, used)?;
            if !value.is_finite() {
                return Err(SessionError::runtime(
                    498,
                    format!("expression ({}) evaluates to missing", term.text),
                ));
            }
            let mut g = vec![0.0; k];
            for &j in used {
                g[j] = derivative(session, term, prefix, &b, used, j)?;
            }
            values.push(value);
            grads.push(g);
        }
        Ok(())
    })();
    for used in &useds {
        for &j in used {
            session.remove_scalar(&format!("{prefix}{j}"));
        }
    }
    outcome?;

    let m = terms.len();
    let mut vout = vec![0.0; m * m];
    for a in 0..m {
        for c in 0..m {
            let mut acc = 0.0;
            for r in 0..k {
                if grads[a][r] == 0.0 {
                    continue;
                }
                for s in 0..k {
                    acc += grads[a][r] * v[r * k + s] * grads[c][s];
                }
            }
            vout[a * m + c] = acc;
        }
    }
    let out_stripes: Vec<(String, String)> = terms
        .iter()
        .map(|t| (String::new(), t.name.clone()))
        .collect();
    let n_obs = match e.get_scalar("N") {
        Some(StataScalar::Float(v)) => *v,
        _ => f64::NAN,
    };
    let mut scalars = BTreeMap::new();
    scalars.insert("N".to_string(), StataScalar::from_f64(n_obs));
    scalars.insert(
        "rank".to_string(),
        StataScalar::from_f64((0..m).filter(|&j| vout[j * m + j] > 0.0).count() as f64),
    );
    if let Some(df) = df {
        scalars.insert("df_r".to_string(), StataScalar::from_f64(df));
    }
    let mut macros = BTreeMap::new();
    macros.insert("cmd".to_string(), "nlcom".to_string());
    macros.insert("predict".to_string(), "_no_predict".to_string());
    macros.insert("properties".to_string(), "b V".to_string());
    if let Some(dv) = e.get_macro("depvar").filter(|d| !d.is_empty()) {
        macros.insert("depvar".to_string(), dv.to_string());
    }
    let n_rows = session.dataset().n_obs();
    let esample = session
        .e_sample()
        .filter(|s| s.len() == n_rows)
        .map_or_else(|| vec![false; n_rows], <[bool]>::to_vec);
    let result = EstimationResult {
        cmd: "nlcom".to_string(),
        depvar: e.get_macro("depvar").unwrap_or_default().to_string(),
        title: String::new(),
        stripes: out_stripes.clone(),
        b: values.clone(),
        v: vout.clone(),
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample,
        design: FittedDesignSpec {
            equation: String::new(),
            columns: Vec::new(),
            factor_levels: BTreeMap::new(),
            include_constant: false,
            aliases: None,
            alias_snapshot: None,
        },
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: df.is_some(),
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };

    if session.output_enabled() {
        session.write_output_line("");
        if !display.noheader {
            for t in &terms {
                session.write_output_line(&format!("{:>12}: {}", t.name, t.text));
            }
            session.write_output_line("");
        }
    }
    if post {
        let shown = session.output_enabled();
        session.set_output_enabled(false);
        let published = result.publish_with_display(session, level, display);
        session.set_output_enabled(shown);
        published?;
    }
    if session.output_enabled() {
        for line in result.table_lines(session, level) {
            session.write_output_line(&line);
        }
    }
    let table = result.coefficient_table(level);
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("level", StataScalar::from_f64(level));
    r.set_scalar("N", StataScalar::from_f64(n_obs));
    if let Some(df) = shown_df {
        r.set_scalar("df_r", df);
    }
    r.set_matrix("table", table);
    r.set_matrix(
        "b",
        StataMatrix {
            rows: 1,
            cols: m,
            row_stripes: vec![(String::new(), "c1".to_string())],
            col_stripes: out_stripes.clone(),
            values: values.iter().map(|&x| MatrixCell::Finite(x)).collect(),
            notes: Default::default(),
        },
    );
    r.set_matrix(
        "V",
        StataMatrix {
            rows: m,
            cols: m,
            row_stripes: out_stripes.clone(),
            col_stripes: out_stripes,
            values: vout.iter().map(|&x| MatrixCell::Finite(x)).collect(),
            notes: Default::default(),
        },
    );
    Ok(())
}
