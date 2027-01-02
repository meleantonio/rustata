//! `graph export` to PDF, EPS / PostScript, and PNG.
//!
//! Every graph is kernel-rendered as SVG ([`PlotSpec::svg`]); the other formats are produced
//! from that SVG, so every format draws the same figure. The exporter parses the SVG subset the
//! graphics writer emits (`svg`, `g`, `rect`, `line`, `path` with `M`/`L`/`H`/`V`/`Z`,
//! `polygon`, `polyline`, `circle`, `text`, `tspan`; any other element is an error, never an
//! incomplete figure; `translate` / `scale` / `rotate` transforms; inherited `fill`, `stroke`,
//! opacities, `stroke-width`, `stroke-dasharray`, `stroke-linecap`, `font-size`,
//! `font-weight`, `text-anchor`) into a display list, then writes:
//!
//! - **PDF 1.4**: one page whose MediaBox is the SVG size in points, vector paths, opacity
//!   through `ExtGState` (`/ca`, `/CA`), Helvetica / Helvetica-Bold text (WinAnsi) with Greek
//!   letters and mathematical operators (`−`, `≤`, `≈`, ...) in runs of the standard Symbol
//!   font, and a byte-exact cross-reference table. Repeated markers are form objects, and a
//!   large content stream is compressed.
//! - **EPS** (`%!PS-Adobe-3.0 EPSF-3.0` with a `%%BoundingBox`) and **PS**: the same paths in
//!   PostScript (opacity blended over the white canvas), Helvetica re-encoded as ISO Latin-1
//!   plus the WinAnsi euro / dashes / quotes, and the same Symbol runs.
//! - **PNG**: an RGBA image rasterized with exact-area anti-aliasing (signed-area coverage
//!   accumulation), `width()` / `height()` pixels (twice the SVG size by default); text uses a
//!   built-in 5x7 bitmap face on Helvetica advance widths, with distinct glyphs for the
//!   typographic, currency, mathematical and Greek characters of econometrics figures (`×`,
//!   `±`, `≤`, `²`, `€`, `α`, `Δ`, `σ`, ...), with per-row PNG filters.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::OnceLock;

/// A `graph export` file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ExportFormat {
    Svg,
    Pdf,
    Eps,
    Ps,
    Png,
    Jpg,
}

impl ExportFormat {
    /// `as()` word or file extension.
    pub(super) fn parse(word: &str) -> Option<Self> {
        Some(match word.trim().to_ascii_lowercase().as_str() {
            "svg" => Self::Svg,
            "pdf" => Self::Pdf,
            "eps" => Self::Eps,
            "ps" => Self::Ps,
            "png" => Self::Png,
            "jpg" => Self::Jpg,
            _ => return None,
        })
    }

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Svg => "SVG",
            Self::Pdf => "PDF",
            Self::Eps => "EPS",
            Self::Ps => "PS",
            Self::Png => "PNG",
            Self::Jpg => "JPEG",
        }
    }
}

/// Optional PostScript page geometry (`pagesize()`, `tmargin()`, `lmargin()`, `orientation()`).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PsPageOptions {
    pub(super) page_width_pt: Option<f64>,
    pub(super) page_height_pt: Option<f64>,
    pub(super) tmargin_in: Option<f64>,
    pub(super) lmargin_in: Option<f64>,
    pub(super) landscape: bool,
}

/// The bytes of `svg` exported as `fmt` (`width` / `height` in pixels for PNG/JPG/SVG).
pub(super) fn export_svg(
    svg: &str,
    fmt: ExportFormat,
    width: Option<u32>,
    height: Option<u32>,
    quality: Option<u8>,
    ps_page: PsPageOptions,
) -> Result<Vec<u8>, String> {
    if fmt == ExportFormat::Svg {
        return Ok(resize_svg_root(svg, width, height).into_bytes());
    }
    let doc = parse_svg(svg)?;
    Ok(match fmt {
        ExportFormat::Svg => unreachable!(),
        ExportFormat::Pdf => write_pdf(&doc),
        ExportFormat::Eps => write_ps(&doc, true, PsPageOptions::default()).into_bytes(),
        ExportFormat::Ps => write_ps(&doc, false, ps_page).into_bytes(),
        ExportFormat::Png => write_png(&doc, width, height),
        ExportFormat::Jpg => write_jpg(&doc, width, height, quality.unwrap_or(90)),
    })
}

/// Apply `graph export ..., width(#) height(#)` to the root `<svg ...>` dimensions.
/// Uses explicit `data-aspect` (recorded from graph `xsize()`/`ysize()`) when present, and
/// falls back to Stata's default 5:3 (`7.5in x 4.5in`) aspect ratio when only one dimension
/// is supplied.
pub(super) fn resize_svg_root(svg: &str, width: Option<u32>, height: Option<u32>) -> String {
    if width.is_none() && height.is_none() {
        return svg.to_string();
    }
    let Some(svg_start) = svg.find("<svg ") else {
        return svg.to_string();
    };
    let Some(rel_end) = svg[svg_start..].find('>') else {
        return svg.to_string();
    };
    let tag_end = svg_start + rel_end;
    let mut tag = svg[svg_start..tag_end].to_string();
    let aspect = tag
        .find("data-aspect=\"")
        .and_then(|pos| {
            let start = pos + "data-aspect=\"".len();
            let end = tag[start..].find('"')?;
            tag[start..start + end].parse::<f64>().ok()
        })
        .filter(|a| a.is_finite() && *a > 0.0)
        .unwrap_or(5.0 / 3.0);
    // Black-box Stata 19.5: explicit `width(0)` -> `0px x 0px`, `width(0) height(300)` ->
    // `0px x 300px`, `width(300) height(0)` -> `300px x 0px`, `height(0)` -> `0px x 0px`.
    let (w, h) = match (width, height) {
        (None, None) => unreachable!(),
        (Some(w), Some(h)) => (w, h),
        (Some(0), None) | (None, Some(0)) => (0, 0),
        (Some(w), None) => (w, ((w as f64) / aspect).round().max(1.0) as u32),
        (None, Some(h)) => (((h as f64) * aspect).round().max(1.0) as u32, h),
    };
    let replace_attr = |t: &mut String, attr: &str, val: &str| {
        let needle = format!("{attr}=\"");
        if let Some(pos) = t.find(&needle) {
            let val_start = pos + needle.len();
            if let Some(rel_close) = t[val_start..].find('"') {
                t.replace_range(val_start..val_start + rel_close, val);
                return;
            }
        }
        t.push_str(&format!(" {attr}=\"{val}\""));
    };
    replace_attr(&mut tag, "width", &format!("{w}px"));
    replace_attr(&mut tag, "height", &format!("{h}px"));
    let mut out = String::with_capacity(svg.len() + 16);
    out.push_str(&svg[..svg_start]);
    out.push_str(&tag);
    out.push_str(&svg[tag_end..]);
    out
}

// =============================================================================================
// SVG subset -> display list
// =============================================================================================

type Rgb = [f64; 3];
type Pt = (f64, f64);

/// One drawing operation in SVG user units (y down).
#[derive(Debug, Clone)]
pub(super) enum Item {
    /// Filled polygons (nonzero rule).
    Fill {
        polys: Vec<Vec<Pt>>,
        color: Rgb,
        alpha: f64,
    },
    /// Stroked polylines `(points, closed)`.
    Stroke {
        lines: Vec<(Vec<Pt>, bool)>,
        color: Rgb,
        alpha: f64,
        width: f64,
        dash: Vec<f64>,
        round: bool,
    },
    Circle {
        cx: f64,
        cy: f64,
        r: f64,
        fill: Option<(Rgb, f64)>,
        stroke: Option<(Rgb, f64, f64)>,
    },
    Text {
        x: f64,
        y: f64,
        text: String,
        size: f64,
        bold: bool,
        /// 0 start, 0.5 middle, 1 end.
        anchor: f64,
        /// Clockwise degrees (SVG `rotate()`).
        angle: f64,
        color: Rgb,
        alpha: f64,
    },
}

/// A parsed SVG document.
#[derive(Debug, Clone)]
pub(super) struct Doc {
    pub(super) width: f64,
    pub(super) height: f64,
    pub(super) title: String,
    pub(super) items: Vec<Item>,
}

#[derive(Debug, Clone, Copy)]
struct Affine {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
}

impl Affine {
    const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    /// `self * other` (apply `other` first).
    fn then(self, o: Self) -> Self {
        Self {
            a: self.a * o.a + self.c * o.b,
            b: self.b * o.a + self.d * o.b,
            c: self.a * o.c + self.c * o.d,
            d: self.b * o.c + self.d * o.d,
            e: self.a * o.e + self.c * o.f + self.e,
            f: self.b * o.e + self.d * o.f + self.f,
        }
    }

    fn apply(&self, (x, y): Pt) -> Pt {
        (
            self.a * x + self.c * y + self.e,
            self.b * x + self.d * y + self.f,
        )
    }

    fn scale(&self) -> f64 {
        (self.a * self.d - self.b * self.c).abs().sqrt()
    }

    fn translate(x: f64, y: f64) -> Self {
        Self {
            e: x,
            f: y,
            ..Self::IDENTITY
        }
    }

    fn rotate(deg: f64, cx: f64, cy: f64) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        let r = Self {
            a: c,
            b: s,
            c: -s,
            d: c,
            e: 0.0,
            f: 0.0,
        };
        Self::translate(cx, cy)
            .then(r)
            .then(Self::translate(-cx, -cy))
    }
}

/// Parse a `transform` attribute (`translate()`, `scale()`, `rotate()`, `matrix()`).
fn parse_transform(text: &str) -> Affine {
    let mut out = Affine::IDENTITY;
    let mut rest = text.trim();
    while let Some(open) = rest.find('(') {
        let name = rest[..open].trim().trim_start_matches(',').trim();
        let Some(close) = rest[open..].find(')').map(|c| open + c) else {
            break;
        };
        let args: Vec<f64> = rest[open + 1..close]
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse().ok())
            .collect();
        let t = match (name, args.as_slice()) {
            ("translate", [x]) => Affine::translate(*x, 0.0),
            ("translate", [x, y, ..]) => Affine::translate(*x, *y),
            ("scale", [s]) => Affine {
                a: *s,
                d: *s,
                ..Affine::IDENTITY
            },
            ("scale", [sx, sy, ..]) => Affine {
                a: *sx,
                d: *sy,
                ..Affine::IDENTITY
            },
            ("rotate", [deg]) => Affine::rotate(*deg, 0.0, 0.0),
            ("rotate", [deg, cx, cy, ..]) => Affine::rotate(*deg, *cx, *cy),
            ("matrix", [a, b, c, d, e, f]) => Affine {
                a: *a,
                b: *b,
                c: *c,
                d: *d,
                e: *e,
                f: *f,
            },
            _ => Affine::IDENTITY,
        };
        out = out.then(t);
        rest = &rest[close + 1..];
    }
    out
}

/// Inherited presentation state.
#[derive(Debug, Clone)]
struct Paint {
    fill: Option<Rgb>,
    fill_opacity: f64,
    stroke: Option<Rgb>,
    stroke_opacity: f64,
    opacity: f64,
    stroke_width: f64,
    dash: Vec<f64>,
    round_cap: bool,
    font_size: f64,
    bold: bool,
    anchor: f64,
    ctm: Affine,
}

impl Default for Paint {
    fn default() -> Self {
        Self {
            fill: Some([0.0, 0.0, 0.0]),
            fill_opacity: 1.0,
            stroke: None,
            stroke_opacity: 1.0,
            opacity: 1.0,
            stroke_width: 1.0,
            dash: Vec::new(),
            round_cap: false,
            font_size: 16.0,
            bold: false,
            anchor: 0.0,
            ctm: Affine::IDENTITY,
        }
    }
}

/// `#RRGGBB` / `#RGB` / a few names; `None` for `none`.
fn parse_color(text: &str) -> Option<Option<Rgb>> {
    let t = text.trim().to_ascii_lowercase();
    let hex = |s: &str| u8::from_str_radix(s, 16).ok().map(|v| f64::from(v) / 255.0);
    Some(match t.as_str() {
        "none" | "transparent" => None,
        "black" => Some([0.0, 0.0, 0.0]),
        "white" => Some([1.0, 1.0, 1.0]),
        s if s.starts_with('#') && s.len() == 7 => {
            Some([hex(&s[1..3])?, hex(&s[3..5])?, hex(&s[5..7])?])
        }
        s if s.starts_with('#') && s.len() == 4 => {
            let d = |i: usize| hex(&s[i..=i].repeat(2));
            Some([d(1)?, d(2)?, d(3)?])
        }
        _ => return None,
    })
}

fn num(text: &str) -> f64 {
    text.trim().trim_end_matches("px").parse().unwrap_or(0.0)
}

/// Decode XML entities.
fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let Some(end) = tail.find(';') else {
            out.push_str(tail);
            return out;
        };
        let ent = &tail[1..end];
        let ch = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            e if e.starts_with("#x") => u32::from_str_radix(&e[2..], 16)
                .ok()
                .and_then(char::from_u32),
            e if e.starts_with('#') => e[1..].parse().ok().and_then(char::from_u32),
            _ => None,
        };
        match ch {
            Some(c) => out.push(c),
            None => out.push_str(&tail[..=end]),
        }
        rest = &tail[end + 1..];
    }
    out.push_str(rest);
    out
}

/// Attributes of a start tag body (`name a="v" b="w"`).
fn parse_attrs(body: &str) -> (String, Vec<(String, String)>) {
    let body = body.trim();
    let name_end = body.find(|c: char| c.is_whitespace()).unwrap_or(body.len());
    let name = body[..name_end].to_string();
    let mut attrs = Vec::new();
    let b = body.as_bytes();
    let mut i = name_end;
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        let key_start = i;
        while i < b.len() && b[i] != b'=' && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = body[key_start..i].to_string();
        while i < b.len() && (b[i] == b'=' || b[i].is_ascii_whitespace()) {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let quote = b[i];
        if quote == b'"' || quote == b'\'' {
            let start = i + 1;
            let end = body[start..]
                .find(quote as char)
                .map_or(b.len(), |e| start + e);
            attrs.push((key, unescape(&body[start..end])));
            i = end + 1;
        } else {
            let start = i;
            while i < b.len() && !b[i].is_ascii_whitespace() {
                i += 1;
            }
            attrs.push((key, unescape(&body[start..i])));
        }
    }
    (name, attrs)
}

/// Apply presentation attributes to `paint`.
fn apply_attrs(paint: &mut Paint, attrs: &[(String, String)]) {
    for (k, v) in attrs {
        match k.as_str() {
            "fill" => {
                if let Some(c) = parse_color(v) {
                    paint.fill = c;
                }
            }
            "stroke" => {
                if let Some(c) = parse_color(v) {
                    paint.stroke = c;
                }
            }
            "fill-opacity" => paint.fill_opacity = num(v).clamp(0.0, 1.0),
            "stroke-opacity" => paint.stroke_opacity = num(v).clamp(0.0, 1.0),
            "opacity" => paint.opacity *= num(v).clamp(0.0, 1.0),
            "stroke-width" => paint.stroke_width = num(v),
            "stroke-dasharray" => {
                paint.dash = if v.trim() == "none" {
                    Vec::new()
                } else {
                    v.split(|c: char| c == ',' || c.is_whitespace())
                        .filter(|s| !s.is_empty())
                        .map(num)
                        .collect()
                };
            }
            "stroke-linecap" => paint.round_cap = v.trim() == "round",
            "font-size" => paint.font_size = num(v),
            "font-weight" => {
                let w = v.trim();
                paint.bold = w == "bold" || w.parse::<u32>().is_ok_and(|n| n >= 600);
            }
            "text-anchor" => {
                paint.anchor = match v.trim() {
                    "middle" => 0.5,
                    "end" => 1.0,
                    _ => 0.0,
                };
            }
            "transform" => paint.ctm = paint.ctm.then(parse_transform(v)),
            _ => {}
        }
    }
}

fn attr<'a>(attrs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// Subpaths `(points, closed)` of a path `d` (`M L H V Z`, absolute and relative).
fn parse_path(d: &str) -> Vec<(Vec<Pt>, bool)> {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in d.chars() {
        if ch.is_ascii_alphabetic() && ch != 'e' && ch != 'E' {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else if ch == ',' || ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else if ch == '-' && !cur.is_empty() && !cur.ends_with(['e', 'E']) {
            tokens.push(std::mem::take(&mut cur));
            cur.push(ch);
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    let mut out: Vec<(Vec<Pt>, bool)> = Vec::new();
    let mut current: Vec<Pt> = Vec::new();
    let (mut x, mut y) = (0.0, 0.0);
    let mut cmd = 'M';
    let mut i = 0;
    let next = |i: &mut usize| -> Option<f64> {
        let v = tokens.get(*i)?.parse().ok()?;
        *i += 1;
        Some(v)
    };
    while i < tokens.len() {
        if let Some(c) = tokens[i].chars().next()
            && c.is_ascii_alphabetic()
        {
            cmd = c;
            i += 1;
            if c == 'Z' || c == 'z' {
                if !current.is_empty() {
                    out.push((std::mem::take(&mut current), true));
                }
                continue;
            }
        }
        match cmd {
            'M' | 'm' | 'L' | 'l' => {
                let (Some(a), Some(b)) = (next(&mut i), next(&mut i)) else {
                    break;
                };
                let rel = cmd.is_ascii_lowercase();
                (x, y) = if rel { (x + a, y + b) } else { (a, b) };
                if cmd == 'M' || cmd == 'm' {
                    if current.len() > 1 {
                        out.push((std::mem::take(&mut current), false));
                    }
                    current.clear();
                    cmd = if rel { 'l' } else { 'L' };
                }
                current.push((x, y));
            }
            'H' | 'h' => {
                let Some(a) = next(&mut i) else { break };
                x = if cmd == 'h' { x + a } else { a };
                current.push((x, y));
            }
            'V' | 'v' => {
                let Some(b) = next(&mut i) else { break };
                y = if cmd == 'v' { y + b } else { b };
                current.push((x, y));
            }
            'A' => {
                let mut arc = [0.0; 7];
                for value in &mut arc {
                    *value = next(&mut i).unwrap_or(0.0);
                }
                let [r, _, _, large, sweep, to_x, to_y] = arc;
                current.extend(arc_points(
                    (x, y),
                    (to_x, to_y),
                    r,
                    large > 0.0,
                    sweep > 0.0,
                ));
                (x, y) = (to_x, to_y);
            }
            _ => {
                i += 1;
            }
        }
    }
    if current.len() > 1 {
        out.push((current, false));
    }
    out
}

/// The points of an arc of a circle after `from`: the `large` or the small one, clockwise if `sweep`.
fn arc_points(from: Pt, to: Pt, r: f64, large: bool, sweep: bool) -> Vec<Pt> {
    let half = ((from.0 - to.0) / 2.0, (from.1 - to.1) / 2.0);
    let square = half.0.powi(2) + half.1.powi(2);
    if square == 0.0 {
        return Vec::new();
    }
    let side = if large == sweep { -1.0 } else { 1.0 };
    let k = side * ((r * r - square) / square).max(0.0).sqrt();
    let middle = (
        k * half.1 + f64::midpoint(from.0, to.0),
        -k * half.0 + f64::midpoint(from.1, to.1),
    );
    let angle = |p: Pt| (p.1 - middle.1).atan2(p.0 - middle.0);
    let start = angle(from);
    let mut turn = (angle(to) - start).rem_euclid(std::f64::consts::TAU);
    if !sweep {
        turn -= std::f64::consts::TAU;
    }
    let n = (turn.abs().to_degrees() / 2.0).ceil().max(1.0);
    let at = |i: usize| {
        let (sin, cos) = (start + turn * i as f64 / n).sin_cos();
        (middle.0 + r * cos, middle.1 + r * sin)
    };
    (1..n as usize).map(at).chain([to]).collect()
}

/// Parse the SVG subset into a [`Doc`].
#[allow(clippy::too_many_lines)]
pub(super) fn parse_svg(svg: &str) -> Result<Doc, String> {
    let mut doc = Doc {
        width: 720.0,
        height: 450.0,
        title: String::new(),
        items: Vec::new(),
    };
    let mut stack: Vec<(String, Paint)> = Vec::new();
    let mut paint = Paint::default();
    let mut text_state: Option<(Paint, f64, f64, String)> = None;
    let mut skip_depth: Option<(String, usize)> = None;
    let mut root_seen = false;
    let mut i = 0usize;
    let b = svg.as_bytes();
    while i < b.len() {
        if b[i] != b'<' {
            let end = svg[i..].find('<').map_or(b.len(), |e| i + e);
            let chunk = &svg[i..end];
            if let Some((_, _, _, buf)) = text_state.as_mut() {
                buf.push_str(&unescape(chunk));
            } else if let Some((name, _)) = &skip_depth
                && name == "title"
                && doc.title.is_empty()
            {
                doc.title = unescape(chunk).trim().to_string();
            }
            i = end;
            continue;
        }
        if svg[i..].starts_with("<?") {
            i = svg[i..].find("?>").map_or(b.len(), |e| i + e + 2);
            continue;
        }
        if svg[i..].starts_with("<!--") {
            i = svg[i..].find("-->").map_or(b.len(), |e| i + e + 3);
            continue;
        }
        if svg[i..].starts_with("<!") {
            i = svg[i..].find('>').map_or(b.len(), |e| i + e + 1);
            continue;
        }
        let end = svg[i..]
            .find('>')
            .map(|e| i + e)
            .ok_or_else(|| "unterminated tag".to_string())?;
        let tag = &svg[i + 1..end];
        i = end + 1;
        if let Some(name) = tag.strip_prefix('/') {
            let name = name.trim();
            if let Some((skip, depth)) = &mut skip_depth {
                if name == skip.as_str() {
                    if *depth == 0 {
                        skip_depth = None;
                    } else {
                        *depth -= 1;
                    }
                }
                continue;
            }
            if name == "text"
                && let Some((p, x, y, buf)) = text_state.take()
            {
                let (tx, ty) = p.ctm.apply((x, y));
                let angle = p.ctm.b.atan2(p.ctm.a).to_degrees();
                if let Some(color) = p.fill
                    && !buf.trim().is_empty()
                {
                    doc.items.push(Item::Text {
                        x: tx,
                        y: ty,
                        text: buf,
                        size: p.font_size * p.ctm.scale(),
                        bold: p.bold,
                        anchor: p.anchor,
                        angle,
                        color,
                        alpha: p.fill_opacity * p.opacity,
                    });
                }
            }
            if let Some((_, parent)) = stack.pop() {
                paint = parent;
            }
            continue;
        }
        let self_closing = tag.ends_with('/');
        let body = tag.trim_end_matches('/');
        let (name, attrs) = parse_attrs(body);
        if let Some((skip, depth)) = &mut skip_depth {
            if !self_closing && name == *skip {
                *depth += 1;
            }
            continue;
        }
        if matches!(
            name.as_str(),
            "title" | "desc" | "defs" | "style" | "metadata"
        ) {
            if !self_closing {
                skip_depth = Some((name, 0));
            }
            continue;
        }
        let mut p = paint.clone();
        apply_attrs(&mut p, &attrs);
        let get = |k: &str| attr(&attrs, k).map_or(0.0, num);
        match name.as_str() {
            "svg" if !root_seen => {
                root_seen = true;
                let vb: Vec<f64> = attr(&attrs, "viewBox")
                    .map(|v| {
                        v.split(|c: char| c == ',' || c.is_whitespace())
                            .filter(|s| !s.is_empty())
                            .map(num)
                            .collect()
                    })
                    .unwrap_or_default();
                let w = attr(&attrs, "width").map(num).filter(|v| *v > 0.0);
                let h = attr(&attrs, "height").map(num).filter(|v| *v > 0.0);
                if let [_, _, vw, vh] = vb.as_slice() {
                    doc.width = w.unwrap_or(*vw);
                    doc.height = h.unwrap_or(*vh);
                } else {
                    doc.width = w.unwrap_or(doc.width);
                    doc.height = h.unwrap_or(doc.height);
                }
            }
            "rect" => {
                let (x, y, w, h) = (get("x"), get("y"), get("width"), get("height"));
                if w > 0.0 && h > 0.0 {
                    let pts: Vec<Pt> = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                        .iter()
                        .map(|&q| p.ctm.apply(q))
                        .collect();
                    push_shape(&mut doc.items, &p, vec![(pts, true)]);
                }
            }
            "line" => {
                let pts = vec![
                    p.ctm.apply((get("x1"), get("y1"))),
                    p.ctm.apply((get("x2"), get("y2"))),
                ];
                let mut q = p.clone();
                q.fill = None;
                push_shape(&mut doc.items, &q, vec![(pts, false)]);
            }
            "path" => {
                let subpaths: Vec<(Vec<Pt>, bool)> = parse_path(attr(&attrs, "d").unwrap_or(""))
                    .into_iter()
                    .map(|(pts, closed)| {
                        (pts.into_iter().map(|q| p.ctm.apply(q)).collect(), closed)
                    })
                    .collect();
                push_shape(&mut doc.items, &p, subpaths);
            }
            "polygon" | "polyline" => {
                // A point list is path data without its first `M`.
                let points = format!("M{}", attr(&attrs, "points").unwrap_or(""));
                let subpaths = parse_path(&points)
                    .into_iter()
                    .map(|(pts, _)| {
                        let pts = pts.into_iter().map(|q| p.ctm.apply(q)).collect();
                        (pts, name == "polygon")
                    })
                    .collect();
                push_shape(&mut doc.items, &p, subpaths);
            }
            "circle" => {
                let (cx, cy) = p.ctm.apply((get("cx"), get("cy")));
                let r = get("r") * p.ctm.scale();
                if r > 0.0 {
                    doc.items.push(Item::Circle {
                        cx,
                        cy,
                        r,
                        fill: p.fill.map(|c| (c, p.fill_opacity * p.opacity)),
                        stroke: p.stroke.filter(|_| p.stroke_width > 0.0).map(|c| {
                            (
                                c,
                                p.stroke_opacity * p.opacity,
                                p.stroke_width * p.ctm.scale(),
                            )
                        }),
                    });
                }
            }
            "text" => {
                text_state = Some((p.clone(), get("x"), get("y"), String::new()));
            }
            "g" | "tspan" => {}
            other => return Err(format!("cannot export the SVG element <{other}>")),
        }
        if !self_closing {
            stack.push((name, paint));
            paint = p;
        }
    }
    if !root_seen {
        return Err("not an SVG document".into());
    }
    Ok(doc)
}

/// Fill and/or stroke `subpaths` with `p`.
fn push_shape(items: &mut Vec<Item>, p: &Paint, subpaths: Vec<(Vec<Pt>, bool)>) {
    if subpaths.is_empty() {
        return;
    }
    if let Some(color) = p.fill {
        let polys: Vec<Vec<Pt>> = subpaths
            .iter()
            .filter(|(pts, _)| pts.len() >= 3)
            .map(|(pts, _)| pts.clone())
            .collect();
        if !polys.is_empty() {
            items.push(Item::Fill {
                polys,
                color,
                alpha: p.fill_opacity * p.opacity,
            });
        }
    }
    if let Some(color) = p.stroke
        && p.stroke_width > 0.0
    {
        let s = p.ctm.scale();
        items.push(Item::Stroke {
            lines: subpaths,
            color,
            alpha: p.stroke_opacity * p.opacity,
            width: p.stroke_width * s,
            dash: p.dash.iter().map(|d| d * s).collect(),
            round: p.round_cap,
        });
    }
}

/// Helvetica advance width of `text` at `size` (bold slightly wider).
fn text_advance(text: &str, size: f64, bold: bool) -> f64 {
    let units: f64 = text.chars().map(super::advance).sum();
    units / 1000.0 * size * if bold { 1.05 } else { 1.0 }
}

/// Short decimal text for PDF / PostScript operands.
fn n3(v: f64) -> String {
    let r = (v * 1000.0).round();
    if r == 0.0 || !r.is_finite() {
        return "0".into();
    }
    let mut s = if r.abs() < 1e15 {
        let n = r.abs() as u64;
        let sign = if r < 0.0 { "-" } else { "" };
        if n.is_multiple_of(1000) {
            return format!("{sign}{}", n / 1000);
        }
        format!("{sign}{}.{:03}", n / 1000, n % 1000)
    } else {
        format!("{:.3}", r / 1000.0)
    };
    s.truncate(s.trim_end_matches('0').trim_end_matches('.').len());
    s
}

/// A font of the vector exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Face {
    /// Helvetica (Helvetica-Bold): WinAnsi in PDF, an ISO Latin-1 re-encoding with the same
    /// `0x80..=0x97` additions in PostScript.
    Text,
    /// The standard Symbol font: Greek letters and mathematical operators.
    Symbol,
}

/// The bytes of `ch` in the text faces' encoding (`None` when the encoding lacks it).
fn text_bytes(ch: char) -> Option<Vec<u8>> {
    Some(match ch {
        '\u{20AC}' => vec![0x80],
        '\u{2026}' => vec![0x85],
        '\u{2018}' => vec![0x91],
        '\u{2019}' => vec![0x92],
        '\u{201C}' => vec![0x93],
        '\u{201D}' => vec![0x94],
        '\u{2022}' => vec![0x95],
        '\u{2013}' => vec![0x96],
        '\u{2014}' => vec![0x97],
        c if (c as u32) < 0x20 => vec![b' '],
        c if (c as u32) < 0x7F => vec![c as u8],
        c if (0xA0..=0xFF).contains(&(c as u32)) => vec![c as u32 as u8],
        _ => return None,
    })
}

/// Symbol-font codes of the Greek capitals U+0391..=U+03A9 (U+03A2 is unassigned).
const SYMBOL_GREEK_UPPER: &[u8; 25] = b"ABGDEZHQIKLMNXOPR?STUFCYW";
/// Symbol-font codes of the Greek small letters U+03B1..=U+03C9 (`V` is final sigma).
const SYMBOL_GREEK_LOWER: &[u8; 25] = b"abgdezhqiklmnxoprVstufcyw";

/// The byte of `ch` in the Symbol font (`None` when it has no such glyph).
fn symbol_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    let greek = |table: &[u8; 25], base: u32| {
        table
            .get((cp - base) as usize)
            .copied()
            .filter(|&b| b != b'?')
    };
    match cp {
        0x391..=0x3A9 => greek(SYMBOL_GREEK_UPPER, 0x391),
        0x3B1..=0x3C9 => greek(SYMBOL_GREEK_LOWER, 0x3B1),
        _ => Some(match ch {
            '\u{2212}' => 0x2D,
            '\u{2264}' => 0xA3,
            '\u{2265}' => 0xB3,
            '\u{2260}' => 0xB9,
            '\u{2248}' => 0xBB,
            '\u{2261}' => 0xBA,
            '\u{221E}' => 0xA5,
            '\u{221A}' => 0xD6,
            '\u{2202}' => 0xB6,
            '\u{2211}' => 0xE5,
            '\u{220F}' => 0xD5,
            '\u{2206}' => b'D',
            '\u{2126}' => b'W',
            '\u{2192}' => 0xAE,
            '\u{2190}' => 0xAC,
            '\u{2191}' => 0xAD,
            '\u{2193}' => 0xAF,
            '\u{2208}' => 0xCE,
            '\u{221D}' => 0xB5,
            '\u{22C5}' => 0xD7,
            '\u{2032}' => 0xA2,
            '\u{2033}' => 0xB2,
            _ => return None,
        }),
    }
}

/// `text` as runs of `(face, bytes)`: each character in the text face when its encoding has
/// it, else in the Symbol font (U+2212 is the Symbol minus), else `?`. Never empty.
fn text_runs(text: &str) -> Vec<(Face, Vec<u8>)> {
    let mut runs: Vec<(Face, Vec<u8>)> = Vec::new();
    for ch in text.chars() {
        let (face, bytes) = match (text_bytes(ch), symbol_byte(ch)) {
            (Some(bytes), _) => (Face::Text, bytes),
            (None, Some(b)) => (Face::Symbol, vec![b]),
            (None, None) => (Face::Text, vec![b'?']),
        };
        match runs.last_mut() {
            Some((f, buf)) if *f == face => buf.extend(bytes),
            _ => runs.push((face, bytes)),
        }
    }
    if runs.is_empty() {
        runs.push((Face::Text, Vec::new()));
    }
    runs
}

/// A PDF / PostScript string literal `( ... )` of encoded bytes.
fn ps_literal(bytes: &[u8]) -> String {
    let mut out = String::from("(");
    for &byte in bytes {
        match byte {
            b'(' | b')' | b'\\' => {
                out.push('\\');
                out.push(byte as char);
            }
            32..=126 => out.push(byte as char),
            _ => {
                let _ = write!(out, "\\{byte:03o}");
            }
        }
    }
    out.push(')');
    out
}

/// A PDF text string (document information): a literal when `text` is printable ASCII, else
/// UTF-16BE with a byte-order mark, so every character survives.
fn pdf_text_string(text: &str) -> String {
    if text.chars().all(|c| (' '..='~').contains(&c)) {
        return ps_literal(text.as_bytes());
    }
    let mut out = String::from("<FEFF");
    for unit in text.encode_utf16() {
        let _ = write!(out, "{unit:04X}");
    }
    out.push('>');
    out
}

/// Bezier control-point factor of a quarter circle.
const KAPPA: f64 = 0.552_284_749_830_793_4;

/// Path operators of a circle (`m` / `c` / `h`, or `moveto` / `curveto` / `closepath`).
fn circle_ops(cx: f64, cy: f64, r: f64, pdf: bool) -> String {
    let k = KAPPA * r;
    let (m, cv, close) = if pdf {
        ("m", "c", "h")
    } else {
        ("moveto", "curveto", "closepath")
    };
    let pts = [
        (
            (cx + r, cy),
            (cx + r, cy + k),
            (cx + k, cy + r),
            (cx, cy + r),
        ),
        (
            (cx, cy + r),
            (cx - k, cy + r),
            (cx - r, cy + k),
            (cx - r, cy),
        ),
        (
            (cx - r, cy),
            (cx - r, cy - k),
            (cx - k, cy - r),
            (cx, cy - r),
        ),
        (
            (cx, cy - r),
            (cx + k, cy - r),
            (cx + r, cy - k),
            (cx + r, cy),
        ),
    ];
    let mut s = format!("{} {} {m} ", n3(cx + r), n3(cy));
    for (_, c1, c2, p) in pts {
        let _ = write!(
            s,
            "{} {} {} {} {} {} {cv} ",
            n3(c1.0),
            n3(c1.1),
            n3(c2.0),
            n3(c2.1),
            n3(p.0),
            n3(p.1)
        );
    }
    s.push_str(close);
    s
}

/// Radius, fill and outline of a circle: circles with the same look are one marker.
type Look = [u64; 10];

fn look(r: f64, fill: &Option<(Rgb, f64)>, stroke: &Option<(Rgb, f64, f64)>) -> Look {
    // `MAX` is a NaN, which no colour is.
    let mut key = [u64::MAX; 10];
    key[0] = r.to_bits();
    if let Some(([r, g, b], a)) = fill {
        key[1..5].copy_from_slice(&[r, g, b, a].map(|v| v.to_bits()));
    }
    if let Some(([r, g, b], a, w)) = stroke {
        key[5..10].copy_from_slice(&[r, g, b, a, w].map(|v| v.to_bits()));
    }
    key
}

/// The markers that `doc` draws again and again, numbered in order of first use: the vector
/// formats define each once and then only place it.
fn repeated_markers(doc: &Doc) -> (HashMap<Look, usize>, Vec<&Item>) {
    const MIN_USES: usize = 4;
    let circles = || {
        doc.items.iter().filter_map(|item| match item {
            Item::Circle {
                r, fill, stroke, ..
            } => Some((look(*r, fill, stroke), item)),
            _ => None,
        })
    };
    let mut uses: HashMap<Look, usize> = HashMap::new();
    for (look, _) in circles() {
        *uses.entry(look).or_default() += 1;
    }
    uses.retain(|_, n| *n >= MIN_USES);
    let mut markers = Vec::new();
    let mut number: HashMap<Look, usize> = HashMap::new();
    for (look, item) in circles() {
        if number.len() == uses.len() {
            break;
        }
        if uses.contains_key(&look) && !number.contains_key(&look) {
            number.insert(look, markers.len());
            markers.push(item);
        }
    }
    (number, markers)
}

// =============================================================================================
// PDF
// =============================================================================================

fn deflate(data: &[u8]) -> Vec<u8> {
    let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    zlib.write_all(data)
        .and_then(|()| zlib.finish())
        .expect("writing to memory does not fail")
}

fn write_pdf(doc: &Doc) -> Vec<u8> {
    /// A content stream up to this size is left as readable text.
    const PLAIN_MAX: usize = 16 * 1024;
    /// Numbers of the content stream and of the first marker among the objects.
    const CONTENTS: usize = 4;
    const FIRST_FORM: usize = 9;
    let mut alphas: Vec<u32> = Vec::new();
    let mut gs = |a: f64| -> String {
        let key = (a.clamp(0.0, 1.0) * 1000.0).round() as u32;
        let idx = alphas.iter().position(|&k| k == key).unwrap_or_else(|| {
            alphas.push(key);
            alphas.len() - 1
        });
        format!("/GS{idx} gs")
    };
    let rgb = |c: &Rgb, op: &str| format!("{} {} {} {op}", n3(c[0]), n3(c[1]), n3(c[2]));
    let circle = |out: &mut String,
                  gs: &mut dyn FnMut(f64) -> String,
                  (cx, cy): Pt,
                  r: f64,
                  fill: &Option<(Rgb, f64)>,
                  stroke: &Option<(Rgb, f64, f64)>| {
        if let Some((c, a)) = fill {
            let path = circle_ops(cx, cy, r, true);
            let _ = writeln!(out, "{} {} {path} f", gs(*a), rgb(c, "rg"));
        }
        if let Some((c, a, w)) = stroke {
            let path = circle_ops(cx, cy, r, true);
            let (gs, color) = (gs(*a), rgb(c, "RG"));
            let _ = writeln!(out, "{gs} {color} {} w [] 0 d {path} S", n3(*w));
        }
    };
    let (number, markers) = repeated_markers(doc);
    let mut content = String::new();
    let _ = writeln!(content, "q 1 0 0 -1 0 {} cm 1 j", n3(doc.height));
    for item in &doc.items {
        match item {
            Item::Fill {
                polys,
                color,
                alpha,
            } => {
                let _ = write!(content, "{} {} ", gs(*alpha), rgb(color, "rg"));
                for poly in polys {
                    for (k, (x, y)) in poly.iter().enumerate() {
                        let op = if k == 0 { "m" } else { "l" };
                        let _ = write!(content, "{} {} {op} ", n3(*x), n3(*y));
                    }
                    content.push_str("h ");
                }
                content.push_str("f\n");
            }
            Item::Stroke {
                lines,
                color,
                alpha,
                width,
                dash,
                round,
            } => {
                let dash_text = if dash.is_empty() {
                    "[] 0 d".to_string()
                } else {
                    format!(
                        "[{}] 0 d",
                        dash.iter().map(|d| n3(*d)).collect::<Vec<_>>().join(" ")
                    )
                };
                let _ = write!(
                    content,
                    "{} {} {} w {} {} J ",
                    gs(*alpha),
                    rgb(color, "RG"),
                    n3(*width),
                    dash_text,
                    u8::from(*round)
                );
                for (pts, closed) in lines {
                    for (k, (x, y)) in pts.iter().enumerate() {
                        let op = if k == 0 { "m" } else { "l" };
                        let _ = write!(content, "{} {} {op} ", n3(*x), n3(*y));
                    }
                    if *closed {
                        content.push_str("h ");
                    }
                }
                content.push_str("S\n");
            }
            Item::Circle {
                cx,
                cy,
                r,
                fill,
                stroke,
            } => {
                if let Some(k) = number.get(&look(*r, fill, stroke)) {
                    let _ = writeln!(content, "q 1 0 0 1 {} {} cm /M{k} Do Q", n3(*cx), n3(*cy));
                } else {
                    circle(&mut content, &mut gs, (*cx, *cy), *r, fill, stroke);
                }
            }
            Item::Text {
                x,
                y,
                text,
                size,
                bold,
                anchor,
                angle,
                color,
                alpha,
            } => {
                let (s, c) = angle.to_radians().sin_cos();
                let shift = anchor * text_advance(text, *size, *bold);
                let (ox, oy) = (x - shift * c, y - shift * s);
                let font = |face: Face| match face {
                    Face::Text if *bold => "/F2",
                    Face::Text => "/F1",
                    Face::Symbol => "/F3",
                };
                let runs = text_runs(text);
                // The first run's font is selected before `Tm`; each later run switches font
                // and continues from where the previous `Tj` left the text position.
                let mut shows = String::new();
                for (k, (face, bytes)) in runs.iter().enumerate() {
                    if k > 0 {
                        let _ = write!(shows, " {} {} Tf", font(*face), n3(*size));
                    }
                    let _ = write!(shows, " {} Tj", ps_literal(bytes));
                }
                let _ = writeln!(
                    content,
                    "{} {} BT {} {} Tf {} {} {} {} {} {} Tm{shows} ET",
                    gs(*alpha),
                    rgb(color, "rg"),
                    font(runs[0].0),
                    n3(*size),
                    n3(c),
                    n3(s),
                    n3(s),
                    n3(-c),
                    n3(ox),
                    n3(oy),
                );
            }
        }
    }
    content.push_str("Q\n");
    let forms: Vec<(f64, String)> = markers
        .iter()
        .filter_map(|item| match item {
            Item::Circle {
                r, fill, stroke, ..
            } => {
                let mut body = String::new();
                circle(&mut body, &mut gs, (0.0, 0.0), *r, fill, stroke);
                Some((r + stroke.map_or(0.0, |(_, _, w)| w) + 1.0, body))
            }
            _ => None,
        })
        .collect();

    let ext: String = alphas
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let a = n3(f64::from(*k) / 1000.0);
            format!("/GS{i} << /Type /ExtGState /ca {a} /CA {a} >> ")
        })
        .collect();
    let mut xobjects = String::new();
    if !forms.is_empty() {
        xobjects.push_str("/XObject << ");
        for k in 0..forms.len() {
            let _ = write!(xobjects, "/M{k} {} 0 R ", FIRST_FORM + k);
        }
        xobjects.push_str(">> ");
    }
    let (filter, content) = if content.len() > PLAIN_MAX {
        ("/Filter /FlateDecode ", deflate(content.as_bytes()))
    } else {
        ("", content.into_bytes())
    };
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] /Resources << /Font << /F1 5 0 R \
             /F2 6 0 R /F3 8 0 R >> /ExtGState << {ext}>> {xobjects}>> /Contents 4 0 R >>",
            n3(doc.width),
            n3(doc.height)
        ),
        format!("<< /Length {} {filter}>>\nstream\n", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!(
            "<< /Producer (Rustata) /Title {} >>",
            pdf_text_string(&doc.title)
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>".to_string(),
    ];
    for (half, body) in &forms {
        let (lo, hi) = (n3(-half), n3(*half));
        objects.push(format!(
            "<< /Type /XObject /Subtype /Form /BBox [{lo} {lo} {hi} {hi}] /Resources << \
             /ExtGState << {ext}>> >> /Length {} >>\nstream\n{body}endstream",
            body.len()
        ));
    }
    let mut out: Vec<u8> = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}", i + 1).as_bytes());
        if i + 1 == CONTENTS {
            out.extend_from_slice(&content);
            out.extend_from_slice(b"endstream");
        }
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let mut tail = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for off in offsets {
        let _ = writeln!(tail, "{off:010} 00000 n ");
    }
    let _ = write!(
        tail,
        "trailer\n<< /Size {} /Root 1 0 R /Info 7 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    );
    out.extend_from_slice(tail.as_bytes());
    out
}

// =============================================================================================
// EPS / PostScript
// =============================================================================================

/// `c` blended over white at opacity `a` (PostScript has no transparency).
fn over_white(c: &Rgb, a: f64) -> String {
    let a = a.clamp(0.0, 1.0);
    let ch = |v: f64| n3(1.0 - a * (1.0 - v));
    format!("{} {} {} setrgbcolor", ch(c[0]), ch(c[1]), ch(c[2]))
}

fn ps_page_transform(doc_w: f64, doc_h: f64, ps_page: PsPageOptions) -> (f64, f64, f64, f64, f64) {
    let raw_pw = ps_page.page_width_pt.unwrap_or(612.0);
    let raw_ph = ps_page.page_height_pt.unwrap_or(792.0);
    let (page_w, page_h) = if ps_page.landscape {
        (raw_ph, raw_pw)
    } else {
        (raw_pw, raw_ph)
    };
    let lm = ps_page.lmargin_in.unwrap_or(1.0) * 72.0;
    let tm = ps_page.tmargin_in.unwrap_or(1.0) * 72.0;
    let right_m = if 2.0 * lm < page_w { lm } else { 0.0 };
    let bot_m = if 2.0 * tm < page_h { tm } else { 0.0 };
    let avail_w = (page_w - lm - right_m).max(1.0);
    let avail_h = (page_h - tm - bot_m).max(1.0);
    let scale = (avail_w / doc_w.max(1.0))
        .min(avail_h / doc_h.max(1.0))
        .min(1.0);
    let draw_w = doc_w * scale;
    let draw_h = doc_h * scale;
    let tx = lm.min((page_w - draw_w).max(0.0));
    let ty = (page_h - tm).max(draw_h).min(page_h);
    (page_w, page_h, tx, ty, scale)
}

fn write_ps(doc: &Doc, eps: bool, ps_page: PsPageOptions) -> String {
    let (w, h) = (doc.width, doc.height);
    let (page_w, page_h, tx, ty, scale) = if eps {
        (w, h, 0.0, h, 1.0)
    } else {
        ps_page_transform(w, h, ps_page)
    };
    let mut s = String::new();
    if eps {
        s.push_str("%!PS-Adobe-3.0 EPSF-3.0\n");
    } else {
        s.push_str("%!PS-Adobe-3.0\n");
    }
    let _ = writeln!(
        s,
        "%%BoundingBox: 0 0 {} {}",
        page_w.ceil() as i64,
        page_h.ceil() as i64
    );
    let _ = writeln!(s, "%%HiResBoundingBox: 0 0 {} {}", n3(page_w), n3(page_h));
    if !eps {
        let orient = if ps_page.landscape {
            "Landscape"
        } else {
            "Portrait"
        };
        let _ = writeln!(s, "%%Orientation: {orient}");
    }
    s.push_str("%%Creator: Rustata\n");
    let title: String = doc
        .title
        .chars()
        .map(|c| {
            if c.is_ascii_graphic() || c == ' ' {
                c
            } else {
                '?'
            }
        })
        .collect();
    let _ = writeln!(s, "%%Title: {title}");
    s.push_str("%%LanguageLevel: 2\n%%Pages: 1\n%%EndComments\n%%BeginProlog\n");
    // ISO Latin-1 plus the WinAnsi slots the text encoding uses (euro, ellipsis, curly
    // quotes, bullet, en and em dashes), so PDF and PostScript share one byte mapping.
    s.push_str(
        "/RustataEncoding ISOLatin1Encoding 256 array copy dup 16#80 /Euro put dup 16#85 \
         /ellipsis put dup 16#91 /quoteleft put dup 16#92 /quoteright put dup 16#93 \
         /quotedblleft put dup 16#94 /quotedblright put dup 16#95 /bullet put dup 16#96 \
         /endash put dup 16#97 /emdash put def\n",
    );
    for font in ["Helvetica", "Helvetica-Bold"] {
        let _ = writeln!(
            s,
            "/{font} findfont dup length dict begin {{1 index /FID ne {{def}} {{pop pop}} \
             ifelse}} forall /Encoding RustataEncoding def currentdict end /{font}-Latin1 \
             exch definefont pop"
        );
    }
    let circle = |s: &mut String,
                  (cx, cy): Pt,
                  r: f64,
                  fill: &Option<(Rgb, f64)>,
                  stroke: &Option<(Rgb, f64, f64)>| {
        if let Some((c, a)) = fill.as_ref().filter(|(_, a)| *a > 0.0) {
            let path = circle_ops(cx, cy, r, false);
            let _ = writeln!(s, "{} newpath {path} fill", over_white(c, *a));
        }
        if let Some((c, a, wd)) = stroke.as_ref().filter(|(_, a, _)| *a > 0.0) {
            let path = circle_ops(cx, cy, r, false);
            let (color, wd) = (over_white(c, *a), n3(*wd));
            let _ = writeln!(
                s,
                "{color} {wd} setlinewidth [] 0 setdash newpath {path} stroke"
            );
        }
    };
    let (number, markers) = repeated_markers(doc);
    for (k, item) in markers.iter().enumerate() {
        if let Item::Circle {
            r, fill, stroke, ..
        } = item
        {
            let _ = writeln!(s, "/M{k} {{gsave translate");
            circle(&mut s, (0.0, 0.0), *r, fill, stroke);
            s.push_str("grestore} bind def\n");
        }
    }
    s.push_str("%%EndProlog\n%%Page: 1 1\n");
    if !eps {
        let _ = writeln!(
            s,
            "<< /PageSize [{} {}] >> setpagedevice",
            n3(page_w),
            n3(page_h)
        );
    }
    // Floor transform scale at 6 decimal places so serialization rounding never pushes
    // tight-margin graphics past the page boundary (e.g. `lmargin(8.484)` / `lmargin(10.984)`).
    let scale_ps = (scale * 1e6).floor() / 1e6;
    let _ = writeln!(
        s,
        "gsave {} {} translate {scale_ps:.6} -{scale_ps:.6} scale 1 setlinejoin",
        n3(tx),
        n3(ty),
    );
    let path = |s: &mut String, pts: &[Pt], closed: bool| {
        for (k, (x, y)) in pts.iter().enumerate() {
            let op = if k == 0 { "moveto" } else { "lineto" };
            let _ = write!(s, "{} {} {op} ", n3(*x), n3(*y));
        }
        if closed {
            s.push_str("closepath ");
        }
    };
    for item in &doc.items {
        match item {
            // White would cover what is below.
            Item::Fill { alpha, .. } | Item::Stroke { alpha, .. } | Item::Text { alpha, .. }
                if *alpha <= 0.0 => {}
            Item::Fill {
                polys,
                color,
                alpha,
            } => {
                let _ = write!(s, "{} newpath ", over_white(color, *alpha));
                for poly in polys {
                    path(&mut s, poly, true);
                }
                s.push_str("fill\n");
            }
            Item::Stroke {
                lines,
                color,
                alpha,
                width,
                dash,
                round,
            } => {
                let _ = write!(
                    s,
                    "{} {} setlinewidth [{}] 0 setdash {} setlinecap newpath ",
                    over_white(color, *alpha),
                    n3(*width),
                    dash.iter().map(|d| n3(*d)).collect::<Vec<_>>().join(" "),
                    u8::from(*round)
                );
                for (pts, closed) in lines {
                    path(&mut s, pts, *closed);
                }
                s.push_str("stroke\n");
            }
            Item::Circle {
                cx,
                cy,
                r,
                fill,
                stroke,
            } => {
                if let Some(k) = number.get(&look(*r, fill, stroke)) {
                    let _ = writeln!(s, "{} {} M{k}", n3(*cx), n3(*cy));
                } else {
                    circle(&mut s, (*cx, *cy), *r, fill, stroke);
                }
            }
            Item::Text {
                x,
                y,
                text,
                size,
                bold,
                anchor,
                angle,
                color,
                alpha,
            } => {
                let select = |face: Face| {
                    let font = match face {
                        Face::Text if *bold => "Helvetica-Bold-Latin1",
                        Face::Text => "Helvetica-Latin1",
                        Face::Symbol => "Symbol",
                    };
                    format!("/{font} findfont {} scalefont setfont", n3(*size))
                };
                let runs = text_runs(text);
                let _ = write!(
                    s,
                    "{} gsave {} {} translate {} rotate 1 -1 scale ",
                    over_white(color, *alpha),
                    n3(*x),
                    n3(*y),
                    n3(*angle),
                );
                if let [(face, bytes)] = runs.as_slice() {
                    let _ = writeln!(
                        s,
                        "{} {} dup stringwidth pop {} mul neg 0 moveto show grestore",
                        select(*face),
                        ps_literal(bytes),
                        n3(*anchor)
                    );
                } else {
                    // Mixed fonts: sum the run widths for the anchor, then show run by run.
                    s.push('0');
                    for (face, bytes) in &runs {
                        let _ = write!(
                            s,
                            " {} {} stringwidth pop add",
                            select(*face),
                            ps_literal(bytes)
                        );
                    }
                    let _ = write!(s, " {} mul neg 0 moveto", n3(*anchor));
                    for (face, bytes) in &runs {
                        let _ = write!(s, " {} {} show", select(*face), ps_literal(bytes));
                    }
                    s.push_str(" grestore\n");
                }
            }
        }
    }
    s.push_str("grestore\nshowpage\n%%Trailer\n%%EOF\n");
    s
}

// =============================================================================================
// PNG: rasterizer
// =============================================================================================

/// An RGB canvas (opaque white) with source-over compositing.
struct Canvas {
    w: usize,
    h: usize,
    px: Vec<[f32; 3]>,
    sx: f64,
    sy: f64,
    /// Coverage steps of the shape being filled; all zero between two shapes.
    acc: Vec<f32>,
}

impl Canvas {
    fn new(w: usize, h: usize, sx: f64, sy: f64) -> Self {
        Self {
            w,
            h,
            px: vec![[1.0; 3]; w * h],
            sx,
            sy,
            acc: Vec::new(),
        }
    }

    fn to_px(&self, (x, y): Pt) -> Pt {
        (x * self.sx, y * self.sy)
    }

    /// Fill `polys` (device pixels) with `color` at `alpha`; `normalize` orients every polygon
    /// the same way so overlapping pieces of one shape never cancel.
    fn fill(&mut self, polys: &[Vec<Pt>], color: &Rgb, alpha: f64, normalize: bool) {
        if alpha <= 0.0 {
            return;
        }
        let (mut minx, mut miny, mut maxx, mut maxy) = (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        );
        for p in polys.iter().flatten() {
            if !p.0.is_finite() || !p.1.is_finite() {
                return;
            }
            minx = minx.min(p.0);
            miny = miny.min(p.1);
            maxx = maxx.max(p.0);
            maxy = maxy.max(p.1);
        }
        let x0 = floor(minx).max(0.0) as usize;
        let y0 = floor(miny).max(0.0) as usize;
        let x1 = (ceil(maxx).max(0.0) as usize + 1).min(self.w);
        let y1 = (ceil(maxy).max(0.0) as usize + 1).min(self.h);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let (lw, lh) = (x1 - x0, y1 - y0);
        let len = lw * (lh + 1) + 4;
        if self.acc.len() < len {
            self.acc = vec![0.0; len];
        }
        let acc = &mut self.acc[..len];
        for poly in polys {
            if poly.len() < 3 {
                continue;
            }
            let reverse = normalize && signed_area(poly) < 0.0;
            let n = poly.len();
            for k in 0..n {
                let (a, b) = if reverse {
                    (poly[(k + 1) % n], poly[k])
                } else {
                    (poly[k], poly[(k + 1) % n])
                };
                let clamp = |p: Pt| -> Pt {
                    (
                        (p.0 - x0 as f64).clamp(0.0, lw as f64 - 1e-4),
                        p.1 - y0 as f64,
                    )
                };
                draw_line(acc, lw, lh, clamp(a), clamp(b));
            }
        }
        let mut sum = 0.0f32;
        let col = [color[0] as f32, color[1] as f32, color[2] as f32];
        let paint = |px: &mut [[f32; 3]], sum: f32| {
            let cov = sum.abs().min(1.0) * alpha as f32;
            if cov == 1.0 {
                px.fill(col);
            } else if cov > 1e-4 {
                for p in px {
                    for ch in 0..3 {
                        p[ch] = p[ch] * (1.0 - cov) + col[ch] * cov;
                    }
                }
            }
        };
        for row in 0..lh {
            let steps = &mut acc[row * lw..(row + 1) * lw];
            let start = (y0 + row) * self.w + x0;
            let px = &mut self.px[start..start + lw];
            for (steps, px) in steps.chunks_mut(16).zip(px.chunks_mut(16)) {
                // Most of a large shape's box is all inside or all outside.
                if steps.iter().fold(true, |zero, d| zero & (*d == 0.0)) {
                    paint(px, sum);
                    continue;
                }
                for (d, p) in steps.iter_mut().zip(px) {
                    sum += std::mem::take(d);
                    paint(std::slice::from_mut(p), sum);
                }
            }
        }
        acc[lh * lw..].fill(0.0);
    }

    fn draw(&mut self, item: &Item) {
        match item {
            Item::Fill {
                polys,
                color,
                alpha,
            } => {
                let polys: Vec<Vec<Pt>> = polys
                    .iter()
                    .map(|p| p.iter().map(|&q| self.to_px(q)).collect())
                    .collect();
                self.fill(&polys, color, *alpha, false);
            }
            Item::Stroke {
                lines,
                color,
                alpha,
                width,
                dash,
                round,
            } => {
                let s = (self.sx * self.sy).sqrt();
                let w = (width * s).max(0.8);
                let dash: Vec<f64> = dash.iter().map(|d| d * s).collect();
                let mut polys = Vec::new();
                for (pts, closed) in lines {
                    let mut px: Vec<Pt> = pts.iter().map(|&q| self.to_px(q)).collect();
                    if *closed && px.len() > 2 {
                        px.push(px[0]);
                    }
                    if dash.len() >= 2 && dash.iter().all(|d| *d > 0.0) {
                        for piece in dashes(&px, &dash) {
                            polys.extend(stroke_polys(&piece, w, false));
                        }
                    } else {
                        polys.extend(stroke_polys(&px, w, *round));
                    }
                }
                self.fill(&polys, color, *alpha, true);
            }
            Item::Circle {
                cx,
                cy,
                r,
                fill,
                stroke,
            } => {
                let (x, y) = self.to_px((*cx, *cy));
                let s = (self.sx * self.sy).sqrt();
                let rr = r * s;
                if let Some((c, a)) = fill {
                    self.fill(&[disk(x, y, rr)], c, *a, true);
                }
                if let Some((c, a, w)) = stroke {
                    let hw = (w * s).max(0.8) / 2.0;
                    let outer = disk(x, y, rr + hw);
                    let mut inner = disk(x, y, (rr - hw).max(0.0));
                    inner.reverse();
                    self.fill(&[outer, inner], c, *a, false);
                }
            }
            Item::Text {
                x,
                y,
                text,
                size,
                bold,
                anchor,
                angle,
                color,
                alpha,
            } => {
                let polys = text_polys(*x, *y, text, *size, *bold, *anchor, *angle);
                let polys: Vec<Vec<Pt>> = polys
                    .iter()
                    .map(|p| p.iter().map(|&q| self.to_px(q)).collect())
                    .collect();
                self.fill(&polys, color, *alpha, true);
            }
        }
    }
}

/// `v.floor()` and `v.ceil()` without a call into the math library.
fn floor(v: f64) -> f64 {
    let t = v as i64 as f64;
    if t > v { t - 1.0 } else { t }
}

fn ceil(v: f64) -> f64 {
    let t = v as i64 as f64;
    if t < v { t + 1.0 } else { t }
}

fn signed_area(poly: &[Pt]) -> f64 {
    let n = poly.len();
    (0..n)
        .map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum::<f64>()
        / 2.0
}

/// Accumulate the signed-area coverage of edge `p0 -> p1` (exact-area anti-aliasing: the
/// running sum along a row is the pixel coverage).
fn draw_line(acc: &mut [f32], w: usize, h: usize, p0: Pt, p1: Pt) {
    if (p0.1 - p1.1).abs() <= 1e-12 {
        return;
    }
    let (dir, p0, p1) = if p0.1 < p1.1 {
        (1.0, p0, p1)
    } else {
        (-1.0, p1, p0)
    };
    let dxdy = (p1.0 - p0.0) / (p1.1 - p0.1);
    let last = acc.len() - 1;
    let mut x = p0.0;
    if p0.1 < 0.0 {
        x -= p0.1 * dxdy;
    }
    let y_start = p0.1.max(0.0) as usize;
    let y_end = (ceil(p1.1).max(0.0) as usize).min(h);
    for y in y_start..y_end {
        let linestart = y * w;
        let dy = ((y + 1) as f64).min(p1.1) - (y as f64).max(p0.1);
        let xnext = x + dxdy * dy;
        let d = (dy * dir) as f32;
        let (x0, x1) = if x < xnext { (x, xnext) } else { (xnext, x) };
        let x0floor = floor(x0);
        let x0i = x0floor as usize;
        let x1ceil = ceil(x1);
        let x1i = x1ceil as usize;
        let at = |i: usize| (linestart + i).min(last);
        if x1i <= x0i + 1 {
            let xmf = (0.5 * (x + xnext) - x0floor) as f32;
            acc[at(x0i)] += d - d * xmf;
            acc[at(x0i + 1)] += d * xmf;
        } else {
            let s = (1.0 / (x1 - x0)) as f32;
            let x0f = (x0 - x0floor) as f32;
            let a0 = 0.5 * s * (1.0 - x0f) * (1.0 - x0f);
            let x1f = (x1 - x1ceil + 1.0) as f32;
            let am = 0.5 * s * x1f * x1f;
            acc[at(x0i)] += d * a0;
            if x1i == x0i + 2 {
                acc[at(x0i + 1)] += d * (1.0 - a0 - am);
            } else {
                let a1 = s * (1.5 - x0f);
                acc[at(x0i + 1)] += d * (a1 - a0);
                for xi in x0i + 2..x1i - 1 {
                    acc[at(xi)] += d * s;
                }
                let a2 = a1 + (x1i - x0i - 3) as f32 * s;
                acc[at(x1i - 1)] += d * (1.0 - a2 - am);
            }
            acc[at(x1i)] += d * am;
        }
        x = xnext;
    }
}

/// A circle as a polygon (counter-clockwise in y-down coordinates).
fn disk(cx: f64, cy: f64, r: f64) -> Vec<Pt> {
    static UNIT: [OnceLock<Vec<Pt>>; 97] = [const { OnceLock::new() }; 97];
    let n = ((std::f64::consts::TAU * r / 1.5).ceil() as usize).clamp(12, 96);
    let unit = UNIT[n].get_or_init(|| {
        let angle = |i: usize| std::f64::consts::TAU * i as f64 / n as f64;
        (0..n).map(|i| (angle(i).cos(), angle(i).sin())).collect()
    });
    unit.iter().map(|(c, s)| (cx + r * c, cy + r * s)).collect()
}

/// The outline pieces of a stroked polyline: a quad per segment, round joins, optional round
/// caps.
fn stroke_polys(pts: &[Pt], width: f64, round_caps: bool) -> Vec<Vec<Pt>> {
    let hw = width / 2.0;
    let mut out = Vec::new();
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-9 {
            continue;
        }
        let (nx, ny) = (-dy / len * hw, dx / len * hw);
        out.push(vec![
            (a.0 + nx, a.1 + ny),
            (b.0 + nx, b.1 + ny),
            (b.0 - nx, b.1 - ny),
            (a.0 - nx, a.1 - ny),
        ]);
    }
    if hw > 0.75 {
        let n = pts.len();
        for (i, p) in pts.iter().enumerate() {
            let end = i == 0 || i + 1 == n;
            if !end || round_caps {
                out.push(disk(p.0, p.1, hw));
            }
        }
    }
    out
}

/// The dashes of a polyline under `pattern` (on/off lengths).
fn dashes(pts: &[Pt], pattern: &[f64]) -> Vec<Vec<Pt>> {
    let mut out = Vec::new();
    let mut cur: Vec<Pt> = Vec::new();
    let (mut idx, mut left, mut on) = (0usize, pattern[0], true);
    if on && !pts.is_empty() {
        cur.push(pts[0]);
    }
    for w in pts.windows(2) {
        let (mut a, b) = (w[0], w[1]);
        let mut seg = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
        while seg > 1e-12 {
            let step = left.min(seg);
            let t = step / seg;
            let p = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
            if on {
                cur.push(p);
            }
            seg -= step;
            left -= step;
            a = p;
            if left <= 1e-12 {
                if on && cur.len() > 1 {
                    out.push(std::mem::take(&mut cur));
                }
                cur.clear();
                on = !on;
                idx = (idx + 1) % pattern.len();
                left = pattern[idx];
                if on {
                    cur.push(a);
                }
            }
        }
    }
    if on && cur.len() > 1 {
        out.push(cur);
    }
    out
}

/// Column-major 5x7 glyphs of ASCII 32..=126 (bit 0 = top row).
const FONT_5X7: [[u8; 5]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00],
    [0x00, 0x00, 0x5F, 0x00, 0x00],
    [0x00, 0x07, 0x00, 0x07, 0x00],
    [0x14, 0x7F, 0x14, 0x7F, 0x14],
    [0x24, 0x2A, 0x7F, 0x2A, 0x12],
    [0x23, 0x13, 0x08, 0x64, 0x62],
    [0x36, 0x49, 0x55, 0x22, 0x50],
    [0x00, 0x05, 0x03, 0x00, 0x00],
    [0x00, 0x1C, 0x22, 0x41, 0x00],
    [0x00, 0x41, 0x22, 0x1C, 0x00],
    [0x14, 0x08, 0x3E, 0x08, 0x14],
    [0x08, 0x08, 0x3E, 0x08, 0x08],
    [0x00, 0x50, 0x30, 0x00, 0x00],
    [0x00, 0x08, 0x08, 0x08, 0x00],
    [0x00, 0x60, 0x60, 0x00, 0x00],
    [0x20, 0x10, 0x08, 0x04, 0x02],
    [0x3E, 0x51, 0x49, 0x45, 0x3E],
    [0x00, 0x42, 0x7F, 0x40, 0x00],
    [0x42, 0x61, 0x51, 0x49, 0x46],
    [0x21, 0x41, 0x45, 0x4B, 0x31],
    [0x18, 0x14, 0x12, 0x7F, 0x10],
    [0x27, 0x45, 0x45, 0x45, 0x39],
    [0x3C, 0x4A, 0x49, 0x49, 0x30],
    [0x01, 0x71, 0x09, 0x05, 0x03],
    [0x36, 0x49, 0x49, 0x49, 0x36],
    [0x06, 0x49, 0x49, 0x29, 0x1E],
    [0x00, 0x36, 0x36, 0x00, 0x00],
    [0x00, 0x56, 0x36, 0x00, 0x00],
    [0x08, 0x14, 0x22, 0x41, 0x00],
    [0x14, 0x14, 0x14, 0x14, 0x14],
    [0x00, 0x41, 0x22, 0x14, 0x08],
    [0x02, 0x01, 0x51, 0x09, 0x06],
    [0x32, 0x49, 0x79, 0x41, 0x3E],
    [0x7E, 0x11, 0x11, 0x11, 0x7E],
    [0x7F, 0x49, 0x49, 0x49, 0x36],
    [0x3E, 0x41, 0x41, 0x41, 0x22],
    [0x7F, 0x41, 0x41, 0x22, 0x1C],
    [0x7F, 0x49, 0x49, 0x49, 0x41],
    [0x7F, 0x09, 0x09, 0x09, 0x01],
    [0x3E, 0x41, 0x49, 0x49, 0x7A],
    [0x7F, 0x08, 0x08, 0x08, 0x7F],
    [0x00, 0x41, 0x7F, 0x41, 0x00],
    [0x20, 0x40, 0x41, 0x3F, 0x01],
    [0x7F, 0x08, 0x14, 0x22, 0x41],
    [0x7F, 0x40, 0x40, 0x40, 0x40],
    [0x7F, 0x02, 0x0C, 0x02, 0x7F],
    [0x7F, 0x04, 0x08, 0x10, 0x7F],
    [0x3E, 0x41, 0x41, 0x41, 0x3E],
    [0x7F, 0x09, 0x09, 0x09, 0x06],
    [0x3E, 0x41, 0x51, 0x21, 0x5E],
    [0x7F, 0x09, 0x19, 0x29, 0x46],
    [0x46, 0x49, 0x49, 0x49, 0x31],
    [0x01, 0x01, 0x7F, 0x01, 0x01],
    [0x3F, 0x40, 0x40, 0x40, 0x3F],
    [0x1F, 0x20, 0x40, 0x20, 0x1F],
    [0x3F, 0x40, 0x38, 0x40, 0x3F],
    [0x63, 0x14, 0x08, 0x14, 0x63],
    [0x07, 0x08, 0x70, 0x08, 0x07],
    [0x61, 0x51, 0x49, 0x45, 0x43],
    [0x00, 0x7F, 0x41, 0x41, 0x00],
    [0x02, 0x04, 0x08, 0x10, 0x20],
    [0x00, 0x41, 0x41, 0x7F, 0x00],
    [0x04, 0x02, 0x01, 0x02, 0x04],
    [0x40, 0x40, 0x40, 0x40, 0x40],
    [0x00, 0x01, 0x02, 0x04, 0x00],
    [0x20, 0x54, 0x54, 0x54, 0x78],
    [0x7F, 0x48, 0x44, 0x44, 0x38],
    [0x38, 0x44, 0x44, 0x44, 0x20],
    [0x38, 0x44, 0x44, 0x48, 0x7F],
    [0x38, 0x54, 0x54, 0x54, 0x18],
    [0x08, 0x7E, 0x09, 0x01, 0x02],
    [0x0C, 0x52, 0x52, 0x52, 0x3E],
    [0x7F, 0x08, 0x04, 0x04, 0x78],
    [0x00, 0x44, 0x7D, 0x40, 0x00],
    [0x20, 0x40, 0x44, 0x3D, 0x00],
    [0x7F, 0x10, 0x28, 0x44, 0x00],
    [0x00, 0x41, 0x7F, 0x40, 0x00],
    [0x7C, 0x04, 0x18, 0x04, 0x78],
    [0x7C, 0x08, 0x04, 0x04, 0x78],
    [0x38, 0x44, 0x44, 0x44, 0x38],
    [0x7C, 0x14, 0x14, 0x14, 0x08],
    [0x08, 0x14, 0x14, 0x18, 0x7C],
    [0x7C, 0x08, 0x04, 0x04, 0x08],
    [0x48, 0x54, 0x54, 0x54, 0x20],
    [0x04, 0x3F, 0x44, 0x40, 0x20],
    [0x3C, 0x40, 0x40, 0x20, 0x7C],
    [0x1C, 0x20, 0x40, 0x20, 0x1C],
    [0x3C, 0x40, 0x30, 0x40, 0x3C],
    [0x44, 0x28, 0x10, 0x28, 0x44],
    [0x0C, 0x50, 0x50, 0x50, 0x3C],
    [0x44, 0x64, 0x54, 0x4C, 0x44],
    [0x00, 0x08, 0x36, 0x41, 0x00],
    [0x00, 0x00, 0x7F, 0x00, 0x00],
    [0x00, 0x41, 0x36, 0x08, 0x00],
    [0x02, 0x01, 0x02, 0x04, 0x02],
];

/// Bitmap glyphs beyond ASCII, drawn as rows of `#` (ink) and `.` (blank): row 0 is the cap
/// line, row 6 sits on the baseline and row 7 descends below it (rows left out are blank).
/// Every row of a glyph has its width; mathematical operators sit on the math axis (row 3).
#[rustfmt::skip]
const EXTRA_GLYPHS: &[(char, &[&str])] = &[
    // Typography and currency.
    ('\u{2212}', &[".....", ".....", ".....", "#####"]),
    ('\u{2013}', &["......", "......", "......", "######"]),
    ('\u{2014}', &["..........", "..........", "..........", "##########"]),
    ('\u{2026}', &["..........", "..........", "..........", "..........", "..........", "##..##..##", "##..##..##"]),
    ('\u{2018}', &[".#", "#.", "##"]),
    ('\u{2019}', &["##", ".#", "#."]),
    ('\u{201C}', &[".#..#", "#..#.", "##.##"]),
    ('\u{201D}', &["##.##", ".#..#", "#..#."]),
    ('\u{2022}', &["...", "...", "###", "###", "###"]),
    ('\u{00B7}', &["..", "..", "..", "##", "##"]),
    ('\u{00B0}', &[".##.", "#..#", "#..#", ".##."]),
    ('\u{00B9}', &[".#.", "##.", ".#.", ".#.", "###"]),
    ('\u{00B2}', &[".##.", "#..#", "..#.", ".#..", "####"]),
    ('\u{00B3}', &["###.", "...#", ".##.", "...#", "###."]),
    ('\u{20AC}', &["..###", ".#...", "####.", ".#...", "####.", ".#...", "..###"]),
    ('\u{00A3}', &["..##.", ".#..#", ".#...", "###..", ".#...", ".#...", "#####"]),
    // Mathematical operators.
    ('\u{00D7}', &[".....", "#...#", ".#.#.", "..#..", ".#.#.", "#...#"]),
    ('\u{00B1}', &["..#..", "..#..", "#####", "..#..", "..#..", ".....", "#####"]),
    ('\u{00F7}', &[".....", "..#..", ".....", "#####", ".....", "..#.."]),
    ('\u{2264}', &["...##", ".##..", "#....", ".##..", "...##", ".....", "#####"]),
    ('\u{2265}', &["##...", "..##.", "....#", "..##.", "##...", ".....", "#####"]),
    ('\u{2260}', &[".....", "....#", "#####", "..#..", "#####", "#...."]),
    ('\u{2248}', &[".....", ".##.#", "#..#.", ".....", ".##.#", "#..#."]),
    ('\u{221E}', &[".....", ".....", ".#.#.", "#.#.#", ".#.#."]),
    ('\u{221A}', &["....#", "....#", "...#.", "#..#.", ".#.#.", ".##..", "..#.."]),
    ('\u{2202}', &[".##..", "...#.", "....#", ".####", "#...#", "#...#", ".###."]),
    ('\u{2192}', &[".....", ".....", "...#.", "#####", "...#."]),
    ('\u{2190}', &[".....", ".....", ".#...", "#####", ".#..."]),
    ('\u{2191}', &["..#..", ".###.", "#.#.#", "..#..", "..#..", "..#..", "..#.."]),
    ('\u{2193}', &["..#..", "..#..", "..#..", "..#..", "#.#.#", ".###.", "..#.."]),
    // Greek capitals not shaped like Latin ones.
    ('\u{0393}', &["#####", "#....", "#....", "#....", "#....", "#....", "#...."]),
    ('\u{0394}', &["..#..", "..#..", ".#.#.", ".#.#.", "#...#", "#...#", "#####"]),
    ('\u{0398}', &[".###.", "#...#", "#...#", "#####", "#...#", "#...#", ".###."]),
    ('\u{039B}', &["..#..", "..#..", ".#.#.", ".#.#.", "#...#", "#...#", "#...#"]),
    ('\u{039E}', &["#####", ".....", ".....", ".###.", ".....", ".....", "#####"]),
    ('\u{03A0}', &["#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#...#"]),
    ('\u{03A3}', &["#####", "#....", ".#...", "..#..", ".#...", "#....", "#####"]),
    ('\u{03A6}', &["..#..", ".###.", "#.#.#", "#.#.#", "#.#.#", ".###.", "..#.."]),
    ('\u{03A8}', &["#.#.#", "#.#.#", "#.#.#", ".###.", "..#..", "..#..", "..#.."]),
    ('\u{03A9}', &[".###.", "#...#", "#...#", "#...#", ".#.#.", ".#.#.", "##.##"]),
    // Greek small letters.
    ('\u{03B1}', &[".....", ".....", ".##.#", "#..#.", "#..#.", "#..#.", ".##.#"]),
    ('\u{03B2}', &[".##..", "#..#.", "#..#.", "###..", "#..#.", "#..#.", "###..", "#...."]),
    ('\u{03B3}', &[".....", ".....", "#...#", ".#.#.", ".#.#.", "..#..", "..#..", "..#.."]),
    ('\u{03B4}', &[".###.", "#....", ".##..", "#..#.", "#..#.", "#..#.", ".##.."]),
    ('\u{03B5}', &[".....", ".....", ".###.", "#....", ".##..", "#....", ".###."]),
    ('\u{03B6}', &["#####", "...#.", "..#..", ".#...", "#....", "#....", ".###.", "....#"]),
    ('\u{03B7}', &[".....", ".....", "#.##.", "##..#", "#...#", "#...#", "#...#", "....#"]),
    ('\u{03B8}', &[".##.", "#..#", "#..#", "####", "#..#", "#..#", ".##."]),
    ('\u{03B9}', &["...", "...", "#..", "#..", "#..", "#..", ".##"]),
    ('\u{03BA}', &[".....", ".....", "#..#.", "#.#..", "##...", "#.#..", "#..#."]),
    ('\u{03BB}', &["#....", ".#...", ".#...", "..#..", ".#.#.", "#...#", "#...#"]),
    ('\u{03BC}', &[".....", ".....", "#..#.", "#..#.", "#..#.", "#..#.", "###.#", "#...."]),
    ('\u{03BD}', &[".....", ".....", "##..#", ".#..#", ".#.#.", ".#.#.", "..#.."]),
    ('\u{03BE}', &["#####", ".#...", "..##.", ".#...", "#....", ".###.", "....#", "...#."]),
    ('\u{03C0}', &[".....", ".....", "#####", ".#.#.", ".#.#.", ".#.#.", ".#..#"]),
    ('\u{03C1}', &[".....", ".....", ".##..", "#..#.", "#..#.", "#..#.", "###..", "#...."]),
    ('\u{03C2}', &[".....", ".....", ".###.", "#....", "#....", ".##..", "...#.", "..#.."]),
    ('\u{03C3}', &[".....", ".....", ".####", "#..#.", "#..#.", "#..#.", ".##.."]),
    ('\u{03C4}', &[".....", ".....", "#####", "..#..", "..#..", "..#..", "...##"]),
    ('\u{03C5}', &[".....", ".....", "#...#", "#...#", "#...#", "#...#", ".###."]),
    ('\u{03C6}', &[".....", "..#..", ".###.", "#.#.#", "#.#.#", ".###.", "..#..", "..#.."]),
    ('\u{03C7}', &[".....", ".....", "#...#", ".#.#.", "..#..", "..#..", ".#.#.", "#...#"]),
    ('\u{03C8}', &[".....", "..#..", "#.#.#", "#.#.#", "#.#.#", ".###.", "..#..", "..#.."]),
    ('\u{03C9}', &[".....", ".....", ".#.#.", "#...#", "#.#.#", "#.#.#", ".#.#."]),
];

/// A glyph of the PNG bitmap face.
#[derive(Debug, Clone, Copy)]
enum Glyph {
    /// A column-major 5x7 cell of [`FONT_5X7`] (bit 0 = top row).
    Cell([u8; 5]),
    /// Row art of [`EXTRA_GLYPHS`].
    Art(&'static [&'static str]),
}

impl Glyph {
    fn width(self) -> usize {
        match self {
            Self::Cell(_) => 5,
            Self::Art(rows) => rows.first().map_or(0, |r| r.len()),
        }
    }

    /// Whether the pixel at `col`, `row` (0..8, row 7 below the baseline) is inked.
    fn ink(self, col: usize, row: usize) -> bool {
        match self {
            Self::Cell(bits) => row < 8 && bits[col] & (1 << row) != 0,
            Self::Art(rows) => rows
                .get(row)
                .is_some_and(|r| r.as_bytes().get(col) == Some(&b'#')),
        }
    }
}

/// The bitmap glyph of `ch`: ASCII cells, the [`EXTRA_GLYPHS`] art (Greek capitals shaped like
/// Latin letters, the micro sign and the operator look-alikes share a glyph), else `?`.
fn glyph(ch: char) -> Glyph {
    let cell = |c: char| Glyph::Cell(FONT_5X7[(c as usize) - 32]);
    let ch = match ch {
        '\u{00B5}' => '\u{03BC}',
        '\u{2211}' => '\u{03A3}',
        '\u{220F}' => '\u{03A0}',
        '\u{2206}' => '\u{0394}',
        '\u{2126}' => '\u{03A9}',
        '\u{22C5}' => '\u{00B7}',
        other => other,
    };
    let latin = match ch {
        '\u{0391}' => 'A',
        '\u{0392}' => 'B',
        '\u{0395}' => 'E',
        '\u{0396}' => 'Z',
        '\u{0397}' => 'H',
        '\u{0399}' => 'I',
        '\u{039A}' => 'K',
        '\u{039C}' => 'M',
        '\u{039D}' => 'N',
        '\u{039F}' => 'O',
        '\u{03A1}' => 'P',
        '\u{03A4}' => 'T',
        '\u{03A5}' => 'Y',
        '\u{03A7}' => 'X',
        '\u{03BF}' => 'o',
        c => c,
    };
    if (' '..='~').contains(&latin) {
        return cell(latin);
    }
    EXTRA_GLYPHS
        .iter()
        .find(|(c, _)| *c == ch)
        .map_or_else(|| cell('?'), |(_, rows)| Glyph::Art(rows))
}

/// Glyph pixel rectangles of `text` (SVG user units), anchored and rotated like the SVG text.
fn text_polys(
    x: f64,
    y: f64,
    text: &str,
    size: f64,
    bold: bool,
    anchor: f64,
    angle: f64,
) -> Vec<Vec<Pt>> {
    let u = size * 0.1;
    let (s, c) = angle.to_radians().sin_cos();
    let place = |tx: f64, ty: f64| -> Pt { (x + tx * c - ty * s, y + tx * s + ty * c) };
    let mut pen = -anchor * text_advance(text, size, bold);
    let mut out = Vec::new();
    for ch in text.chars() {
        let adv = super::advance(ch) / 1000.0 * size * if bold { 1.05 } else { 1.0 };
        let glyph = glyph(ch);
        let width = glyph.width();
        let gx = pen + (adv - width as f64 * u) / 2.0;
        let extra = if bold { 0.35 * u } else { 0.0 };
        for col in 0..width {
            for row in 0..8 {
                if glyph.ink(col, row) {
                    let x0 = gx + col as f64 * u;
                    let y0 = -(7.0 - row as f64) * u;
                    out.push(vec![
                        place(x0, y0),
                        place(x0 + u + extra, y0),
                        place(x0 + u + extra, y0 + u),
                        place(x0, y0 + u),
                    ]);
                }
            }
        }
        pen += adv;
    }
    out
}

// =============================================================================================
// PNG: encoder
// =============================================================================================

fn rasterize(doc: &Doc, width: Option<u32>, height: Option<u32>) -> Canvas {
    let (w, h) = (doc.width.max(1.0), doc.height.max(1.0));
    let (pw, ph) = match (width, height) {
        (Some(a), Some(b)) => (f64::from(a), f64::from(b)),
        (Some(a), None) => (f64::from(a), (h * f64::from(a) / w).round().max(1.0)),
        (None, Some(b)) => ((w * f64::from(b) / h).round().max(1.0), f64::from(b)),
        (None, None) => ((2.0 * w).round(), (2.0 * h).round()),
    };
    let mut canvas = Canvas::new(pw as usize, ph as usize, pw / w, ph / h);
    for item in &doc.items {
        canvas.draw(item);
    }
    canvas
}

/// The colour channels of `px` as bytes: `(v * 255).round()`, in a form the compiler turns into
/// vector instructions.
fn to_bytes(px: &[[f32; 3]], out: &mut [u8]) {
    // From 2^23 on, consecutive `f32` are one apart: adding it rounds to the nearest integer,
    // which then is the low bits. A half goes to the even neighbour and is moved up below.
    const ONES: f32 = 8_388_608.0;
    for (out, v) in out.iter_mut().zip(px.as_flattened()) {
        let v = v.clamp(0.0, 1.0) * 255.0;
        let n = v + ONES;
        *out = n.to_bits() as u8 + u8::from(v - (n - ONES) >= 0.5);
    }
}

fn rasterize_rgb(doc: &Doc, width: Option<u32>, height: Option<u32>) -> (u32, u32, Vec<u8>) {
    let canvas = rasterize(doc, width, height);
    let mut rgb = vec![0u8; canvas.px.len() * 3];
    to_bytes(&canvas.px, &mut rgb);
    (canvas.w as u32, canvas.h as u32, rgb)
}

fn write_jpg(doc: &Doc, width: Option<u32>, height: Option<u32>, quality: u8) -> Vec<u8> {
    let (cw, ch, rgb) = rasterize_rgb(doc, width, height);
    encode_jpeg_444(cw, ch, &rgb, quality)
}

/// Pure-Rust baseline JFIF/JPEG encoder (4:4:4 YCbCr, standard Annex K quantization & Huffman
/// tables, zero external crate dependencies).
fn encode_jpeg_444(w: u32, h: u32, rgb: &[u8], quality: u8) -> Vec<u8> {
    const ZIGZAG: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    const STD_Y_QT: [u16; 64] = [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69,
        56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81,
        104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    ];
    const STD_C_QT: [u16; 64] = [
        17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99,
        99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    ];
    const DC_LUM_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    const DC_LUM_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const DC_CHR_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    const DC_CHR_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const AC_LUM_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
    const AC_LUM_VALS: [u8; 162] = [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
        0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52,
        0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25,
        0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
        0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64,
        0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
        0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
        0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
        0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3,
        0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8,
        0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ];
    const AC_CHR_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
    const AC_CHR_VALS: [u8; 162] = [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
        0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33,
        0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18,
        0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44,
        0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63,
        0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
        0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
        0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
        0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca,
        0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7,
        0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ];

    fn build_huff(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
        let mut table = [(0u16, 0u8); 256];
        let mut code = 0u32;
        let mut idx = 0usize;
        for (len_idx, &count) in bits.iter().enumerate() {
            let nbits = (len_idx + 1) as u8;
            for _ in 0..count {
                let sym = vals[idx] as usize;
                table[sym] = (code as u16, nbits);
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }
        table
    }

    let q = u32::from(quality.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let scale_qt = |base: &[u16; 64]| -> [u8; 64] {
        let mut out = [1u8; 64];
        for i in 0..64 {
            let v = (u32::from(base[i]) * scale + 50) / 100;
            out[i] = v.clamp(1, 255) as u8;
        }
        out
    };
    let y_qt = scale_qt(&STD_Y_QT);
    let c_qt = scale_qt(&STD_C_QT);

    let dc_lum = build_huff(&DC_LUM_BITS, &DC_LUM_VALS);
    let dc_chr = build_huff(&DC_CHR_BITS, &DC_CHR_VALS);
    let ac_lum = build_huff(&AC_LUM_BITS, &AC_LUM_VALS);
    let ac_chr = build_huff(&AC_CHR_BITS, &AC_CHR_VALS);

    // Precompute 8x8 DCT cosine matrix `cos((2x+1)u*pi/16)`.
    let mut cos_t = [[0.0f64; 8]; 8];
    for (u, row) in cos_t.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos();
        }
    }
    let half_alpha = |u: usize| {
        if u == 0 {
            0.5 * std::f64::consts::FRAC_1_SQRT_2
        } else {
            0.5
        }
    };

    let mut out = Vec::with_capacity(((w as usize) * (h as usize)) / 4 + 1024);
    // SOI + JFIF APP0
    out.extend_from_slice(&[
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00,
    ]);
    // DQT (Y table 0, C table 1) in zigzag order.
    let write_dqt = |out: &mut Vec<u8>, id: u8, qt: &[u8; 64]| {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, id]);
        for &z in &ZIGZAG {
            out.push(qt[z]);
        }
    };
    write_dqt(&mut out, 0, &y_qt);
    write_dqt(&mut out, 1, &c_qt);

    // SOF0 (Baseline DCT, 8-bit, 4:4:4 sampling 0x11 for Y/Cb/Cr).
    let w16 = (w.min(65535)) as u16;
    let h16 = (h.min(65535)) as u16;
    out.extend_from_slice(&[
        0xFF,
        0xC0,
        0x00,
        17,
        8,
        (h16 >> 8) as u8,
        (h16 & 0xFF) as u8,
        (w16 >> 8) as u8,
        (w16 & 0xFF) as u8,
        3,
        1,
        0x11,
        0,
        2,
        0x11,
        1,
        3,
        0x11,
        1,
    ]);

    // DHT (DC0, AC0, DC1, AC1).
    let write_dht = |out: &mut Vec<u8>, tc_th: u8, bits: &[u8; 16], vals: &[u8]| {
        let len = (2 + 1 + 16 + vals.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xC4, (len >> 8) as u8, (len & 0xFF) as u8, tc_th]);
        out.extend_from_slice(bits);
        out.extend_from_slice(vals);
    };
    write_dht(&mut out, 0x00, &DC_LUM_BITS, &DC_LUM_VALS);
    write_dht(&mut out, 0x10, &AC_LUM_BITS, &AC_LUM_VALS);
    write_dht(&mut out, 0x01, &DC_CHR_BITS, &DC_CHR_VALS);
    write_dht(&mut out, 0x11, &AC_CHR_BITS, &AC_CHR_VALS);

    // SOS header.
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00,
    ]);

    struct BitWriter<'a> {
        out: &'a mut Vec<u8>,
        buf: u64,
        bits: u8,
    }
    impl BitWriter<'_> {
        fn put(&mut self, val: u16, nbits: u8) {
            if nbits == 0 {
                return;
            }
            self.buf = (self.buf << nbits) | u64::from(val);
            self.bits += nbits;
            while self.bits >= 8 {
                self.bits -= 8;
                let byte = ((self.buf >> self.bits) & 0xFF) as u8;
                self.out.push(byte);
                if byte == 0xFF {
                    self.out.push(0x00);
                }
            }
            if self.bits == 0 {
                self.buf = 0;
            } else {
                self.buf &= (1u64 << self.bits) - 1;
            }
        }
        fn flush(&mut self) {
            if self.bits > 0 {
                let pad = 8 - self.bits;
                self.put((1u16 << pad) - 1, pad);
            }
        }
    }

    let encode_val_bits = |v: i32| -> (u8, u16) {
        if v == 0 {
            return (0, 0);
        }
        let mag = v.unsigned_abs();
        let nbits = (32 - mag.leading_zeros()) as u8;
        let bits = if v > 0 {
            mag as u16
        } else {
            ((1u32 << nbits) - 1 - mag) as u16
        };
        (nbits, bits)
    };

    // The quantized coefficients of a block in zigzag order.
    let transform = |block: &[f64; 64], qt: &[u8; 64]| -> [i32; 64] {
        // Separable 2D DCT: row pass then column pass, eight sums side by side.
        let mut tmp = [[0.0f64; 8]; 8];
        for (row, out) in block.chunks_exact(8).zip(&mut tmp) {
            for (x, v) in row.iter().enumerate() {
                for u in 0..8 {
                    out[u] += v * cos_t[u][x];
                }
            }
            for (u, v) in out.iter_mut().enumerate() {
                *v *= half_alpha(u);
            }
        }
        let mut coef = [[0.0f64; 8]; 8];
        for (v, out) in coef.iter_mut().enumerate() {
            for (r, row) in tmp.iter().enumerate() {
                for u in 0..8 {
                    out[u] += row[u] * cos_t[v][r];
                }
            }
        }
        ZIGZAG.map(|idx| {
            let q = half_alpha(idx / 8) * coef[idx / 8][idx % 8] / f64::from(qt[idx]);
            // `q.round()`
            let t = q as i32;
            let rest = q - f64::from(t);
            (t + i32::from(rest >= 0.5) - i32::from(rest <= -0.5)).clamp(-1023, 1023)
        })
    };
    let encode_block = |bw: &mut BitWriter<'_>,
                        zz: &[i32; 64],
                        dc_ht: &[(u16, u8); 256],
                        ac_ht: &[(u16, u8); 256],
                        prev_dc: &mut i32| {
        // DC
        let diff = zz[0] - *prev_dc;
        *prev_dc = zz[0];
        let (dc_cat, dc_bits) = encode_val_bits(diff);
        let (code, clen) = dc_ht[dc_cat as usize];
        bw.put(code, clen);
        if dc_cat > 0 {
            bw.put(dc_bits, dc_cat);
        }
        // AC
        let mut last_nz = 63usize;
        while last_nz > 0 && zz[last_nz] == 0 {
            last_nz -= 1;
        }
        let mut run = 0u8;
        for &val in &zz[1..=last_nz] {
            if val == 0 {
                run += 1;
                if run == 16 {
                    let (zrl_c, zrl_l) = ac_ht[0xF0];
                    bw.put(zrl_c, zrl_l);
                    run = 0;
                }
            } else {
                let (cat, bits) = encode_val_bits(val);
                let sym = ((run << 4) | cat) as usize;
                let (ac_c, ac_l) = ac_ht[sym];
                bw.put(ac_c, ac_l);
                bw.put(bits, cat);
                run = 0;
            }
        }
        if last_nz < 63 {
            let (eob_c, eob_l) = ac_ht[0x00];
            bw.put(eob_c, eob_l);
        }
    };

    let wu = w as usize;
    let hu = h as usize;
    let mut bw = BitWriter {
        out: &mut out,
        buf: 0,
        bits: 0,
    };
    let (mut dc_y, mut dc_cb, mut dc_cr) = (0i32, 0i32, 0i32);
    // The last block of one colour: most of a graph is empty canvas.
    let mut plain: Option<([u8; 3], [[i32; 64]; 3])> = None;
    for by in (0..hu).step_by(8) {
        for bx in (0..wu).step_by(8) {
            let first = &rgb[(by * wu + bx) * 3..][..3];
            let is_plain = (by..(by + 8).min(hu)).all(|y| {
                let row = &rgb[(y * wu + bx) * 3..(y * wu + (bx + 8).min(wu)) * 3];
                row.chunks_exact(3).all(|px| px == first)
            });
            if let Some((color, [y, cb, cr])) = &plain
                && is_plain
                && color == first
            {
                encode_block(&mut bw, y, &dc_lum, &ac_lum, &mut dc_y);
                encode_block(&mut bw, cb, &dc_chr, &ac_chr, &mut dc_cb);
                encode_block(&mut bw, cr, &dc_chr, &ac_chr, &mut dc_cr);
                continue;
            }
            let mut yb = [0.0f64; 64];
            let mut cbb = [0.0f64; 64];
            let mut crb = [0.0f64; 64];
            for dy in 0..8 {
                let py = (by + dy).min(hu - 1);
                for dx in 0..8 {
                    let px = (bx + dx).min(wu - 1);
                    let off = (py * wu + px) * 3;
                    let r = f64::from(rgb[off]);
                    let g = f64::from(rgb[off + 1]);
                    let b = f64::from(rgb[off + 2]);
                    let k = dy * 8 + dx;
                    yb[k] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    cbb[k] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                    crb[k] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                }
            }
            let zz = [
                transform(&yb, &y_qt),
                transform(&cbb, &c_qt),
                transform(&crb, &c_qt),
            ];
            encode_block(&mut bw, &zz[0], &dc_lum, &ac_lum, &mut dc_y);
            encode_block(&mut bw, &zz[1], &dc_chr, &ac_chr, &mut dc_cb);
            encode_block(&mut bw, &zz[2], &dc_chr, &ac_chr, &mut dc_cr);
            if is_plain {
                plain = Some(([first[0], first[1], first[2]], zz));
            }
        }
    }
    bw.flush();
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// A PNG (RGBA, 8 bits per channel).
fn write_png(doc: &Doc, width: Option<u32>, height: Option<u32>) -> Vec<u8> {
    let canvas = rasterize(doc, width, height);
    let stride = canvas.w * 4;
    let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(3));
    let mut row = |filter: u8, bytes: &[u8]| {
        zlib.write_all(&[filter])
            .and_then(|()| zlib.write_all(bytes))
            .expect("writing to memory does not fail");
    };
    let cost = |v: &[u8]| {
        v.iter()
            .map(|&b| u32::from((b as i8).unsigned_abs()))
            .sum::<u32>()
    };
    let (mut prev, mut cur) = (vec![0u8; stride], vec![0u8; stride]);
    let (mut sub, mut up) = (vec![0u8; stride], vec![0u8; stride]);
    let mut rgb = vec![0u8; canvas.w * 3];
    for px in canvas.px.chunks_exact(canvas.w.max(1)) {
        to_bytes(px, &mut rgb);
        for (out, p) in cur.chunks_exact_mut(4).zip(rgb.chunks_exact(3)) {
            out.copy_from_slice(&[p[0], p[1], p[2], 255]);
        }
        for ((out, a), b) in up.iter_mut().zip(&cur).zip(&prev) {
            *out = a.wrapping_sub(*b);
        }
        let up_c = cost(&up);
        if up_c == 0 {
            row(2, &up);
            continue;
        }
        sub[..4].copy_from_slice(&cur[..4]);
        for ((out, a), b) in sub[4..].iter_mut().zip(&cur[4..]).zip(&cur) {
            *out = a.wrapping_sub(*b);
        }
        let (none_c, sub_c) = (cost(&cur), cost(&sub));
        if up_c <= sub_c && up_c <= none_c {
            row(2, &up);
        } else if sub_c <= none_c {
            row(1, &sub);
        } else {
            row(0, &cur);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let z = zlib.finish().expect("writing to memory does not fail");
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(canvas.w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(canvas.h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &z);
    png_chunk(&mut out, b"IEND", &[]);
    out
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// CRC-32 (IEEE 802.3, reflected polynomial `0xEDB88320`).
fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *slot = c;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inflate(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        std::io::Read::read_to_end(&mut flate2::read::ZlibDecoder::new(data), &mut out).unwrap();
        out
    }

    #[test]
    fn png_rows_give_back_the_canvas() {
        // Text, a slope and transparency: rows of both filters.
        let svg = "<svg width=\"90\" height=\"60\" font-size=\"11\"><rect width=\"90\" \
                   height=\"60\" fill=\"#FFFFFF\"/><g stroke=\"#2953B4\" stroke-width=\"3\">\
                   <line x1=\"5\" y1=\"5\" x2=\"80\" y2=\"50\"/></g><text x=\"9\" y=\"50\">Ab</text>\
                   <circle cx=\"60\" cy=\"20\" r=\"12\" fill=\"#C55638\" fill-opacity=\"0.4\"/></svg>";
        let doc = parse_svg(svg).unwrap();
        let (w, h, rgb) = rasterize_rgb(&doc, None, None);
        let png = write_png(&doc, None, None);
        let at = png.windows(4).position(|kind| kind == b"IDAT").unwrap();
        let len = u32::from_be_bytes(png[at - 4..at].try_into().unwrap()) as usize;
        let rows = inflate(&png[at + 4..at + 4 + len]);
        let stride = w as usize * 4;
        assert_eq!(rows.len(), (stride + 1) * h as usize);
        let mut above = vec![0u8; stride];
        let mut filters = [false; 3];
        for (row, rgb) in rows
            .chunks_exact(stride + 1)
            .zip(rgb.chunks_exact(w as usize * 3))
        {
            filters[usize::from(row[0])] = true;
            let mut line = row[1..].to_vec();
            for i in 0..stride {
                let left = if i >= 4 { line[i - 4] } else { 0 };
                line[i] = line[i].wrapping_add([0, left, above[i]][usize::from(row[0])]);
            }
            for (px, rgb) in line.chunks_exact(4).zip(rgb.chunks_exact(3)) {
                assert_eq!((&px[..3], px[3]), (rgb, 255));
            }
            above = line;
        }
        assert!(filters[1] && filters[2]);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn channels_are_rounded_like_round() {
        let values: Vec<f32> = (0..=3 * 5100)
            .map(|k| k as f32 / 10_200.0 - 0.2)
            .flat_map(|v| [v, f32::from_bits(v.to_bits() + 1)])
            .collect();
        for px in values.chunks_exact(3) {
            let mut out = [0u8; 3];
            to_bytes(&[[px[0], px[1], px[2]]], &mut out);
            for (byte, v) in out.iter().zip(px) {
                assert_eq!(*byte, (v.clamp(0.0, 1.0) * 255.0).round() as u8, "{v}");
            }
        }
    }

    #[test]
    fn operands_have_up_to_three_decimals() {
        for (v, text) in [
            (0.0, "0"),
            (-0.0, "0"),
            (0.0004, "0"),
            (-0.0004, "0"),
            (0.0005, "0.001"),
            (-0.05, "-0.05"),
            (12.0, "12"),
            (-12.34, "-12.34"),
            (100.1, "100.1"),
            (99.9996, "100"),
            (1e13, "10000000000000"),
            (-1e20, "-99999999999999983616"),
            (f64::NAN, "0"),
            (f64::INFINITY, "0"),
        ] {
            assert_eq!(n3(v), text, "{v}");
        }
        for k in 0..20_000 {
            let v = f64::from(k - 10_000) * 0.123_456_7;
            let long = format!("{:.3}", (v * 1000.0).round() / 1000.0);
            let short = long.trim_end_matches('0').trim_end_matches('.');
            assert_eq!(n3(v), if short == "-0" { "0" } else { short }, "{v}");
        }
    }

    #[test]
    fn repeated_markers_are_defined_once() {
        let marker = |k: i32| format!("<circle cx=\"{k}.25\" cy=\"20\" r=\"2.5\"/>");
        let markers: String = (1..=5).map(marker).collect();
        let svg = format!(
            "<svg width=\"100\" height=\"50\"><g fill=\"#2953B4\" fill-opacity=\"0.6\" \
             stroke=\"#FFFFFF\" stroke-width=\"0.75\">{markers}<circle cx=\"70\" cy=\"9\" \
             r=\"4\"/></g></svg>"
        );
        let doc = parse_svg(&svg).unwrap();
        let pdf = String::from_utf8_lossy(&write_pdf(&doc)).into_owned();
        assert_eq!(pdf.matches(" cm /M0 Do Q\n").count(), 5);
        assert!(pdf.contains("q 1 0 0 1 3.25 20 cm /M0 Do Q\n"));
        assert_eq!(pdf.matches("/Subtype /Form").count(), 1);
        assert!(pdf.contains("/XObject << /M0 9 0 R >>") && pdf.contains("\n9 0 obj\n"));
        // The form at the origin, the lone circle where it is.
        assert!(pdf.contains("0.161 0.325 0.706 rg 2.5 0 m "));
        assert!(pdf.contains("0.161 0.325 0.706 rg 74 9 m "));
        let eps = write_ps(&doc, true, PsPageOptions::default());
        assert_eq!(eps.matches(" 20 M0\n").count(), 5);
        assert_eq!(eps.matches("/M0 {gsave translate\n").count(), 1);
        assert_eq!(
            eps.matches("gsave").count(),
            eps.matches("grestore").count()
        );
        // Fewer markers stay as they are.
        let few = parse_svg(&svg.replacen(&marker(1), "", 1).replacen(&marker(2), "", 1)).unwrap();
        let pdf = String::from_utf8_lossy(&write_pdf(&few)).into_owned();
        assert!(!pdf.contains("/XObject") && pdf.contains("rg 5.75 20 m "));
    }

    #[test]
    fn a_large_content_stream_is_compressed() {
        let line = |k: u32| {
            let x = k % 700;
            format!("<line x1=\"{x}\" y1=\"{k}\" x2=\"9\" y2=\"3\" stroke=\"#000000\"/>")
        };
        for (lines, compressed) in [(10, false), (2000, true)] {
            let body: String = (0..lines).map(line).collect();
            let svg = format!(
                "<svg width=\"700\" height=\"500\">{body}<text x=\"1\" y=\"9\">Title</text></svg>"
            );
            let pdf = write_pdf(&parse_svg(&svg).unwrap());
            let find = |what: &[u8]| pdf.windows(what.len()).position(|w| w == what).unwrap();
            let (start, end) = (find(b"stream\n") + 7, find(b"endstream"));
            let content = &pdf[start..end];
            let length = format!("/Length {} ", content.len());
            find(length.as_bytes());
            assert_eq!(content.starts_with(b"q 1 0 0 -1 0 500 cm"), !compressed);
            let text = if compressed {
                find(b"/Filter /FlateDecode");
                String::from_utf8(inflate(content)).unwrap()
            } else {
                String::from_utf8(content.to_vec()).unwrap()
            };
            assert_eq!(text.matches(" 9 3 l S\n").count(), lines as usize);
            assert!(text.contains("(Title) Tj ET\nQ\n"));
        }
    }

    /// A glyph's width and inked `(col, row)` pixels.
    type Pixels = (usize, Vec<(usize, usize)>);

    /// Width and inked pixels of the glyph of `ch`.
    fn glyph_pixels(ch: char) -> Pixels {
        let g = glyph(ch);
        let mut px = Vec::new();
        for col in 0..g.width() {
            for row in 0..8 {
                if g.ink(col, row) {
                    px.push((col, row));
                }
            }
        }
        (g.width(), px)
    }

    #[test]
    fn extra_glyph_art_is_well_formed_and_distinct() {
        let mut seen: Vec<(char, Pixels)> = Vec::new();
        for (ch, rows) in EXTRA_GLYPHS {
            assert!(!rows.is_empty() && rows.len() <= 8, "{ch}: rows");
            let w = rows[0].len();
            assert!(w > 0, "{ch}: width");
            for r in *rows {
                assert_eq!(r.len(), w, "{ch}: ragged row {r}");
                assert!(r.bytes().all(|b| b == b'#' || b == b'.'), "{ch}: {r}");
            }
            assert!(rows.iter().any(|r| r.contains('#')), "{ch}: blank glyph");
            assert!(!(' '..='~').contains(ch), "{ch}: ASCII is in FONT_5X7");
            let pixels = glyph_pixels(*ch);
            for (other, p) in &seen {
                assert_ne!(&pixels, p, "{ch} and {other} share a bitmap");
            }
            seen.push((*ch, pixels));
        }
        // ASCII look-alikes stay distinct too.
        let ascii: Vec<(char, Pixels)> = (' '..='~').map(|c| (c, glyph_pixels(c))).collect();
        for (ch, pixels) in &seen {
            for (a, p) in &ascii {
                assert_ne!(pixels, p, "{ch} looks exactly like ASCII {a:?}");
            }
        }
    }

    #[test]
    fn econometrics_symbols_have_their_own_glyphs() {
        let required = "×±÷−–—·°≤≥≠≈²³µμαβγδΔστρλθπΣ€£";
        let fallback = glyph_pixels('?');
        let mut seen: Vec<(char, Pixels)> = Vec::new();
        for ch in required.chars() {
            let pixels = glyph_pixels(ch);
            assert_ne!(pixels, fallback, "{ch} falls back to ?");
            assert!(matches!(glyph(ch), Glyph::Art(_)), "{ch}");
            for (other, p) in &seen {
                // The micro sign and the Greek small mu are one letter.
                if !matches!((ch, *other), ('μ', 'µ') | ('µ', 'μ')) {
                    assert_ne!(&pixels, p, "{ch} and {other} render alike");
                }
            }
            seen.push((ch, pixels));
        }
        assert_ne!(
            glyph_pixels('-'),
            glyph_pixels('\u{2212}'),
            "hyphen vs minus"
        );
        assert_ne!(glyph_pixels('x'), glyph_pixels('×'), "x vs times");
        // Greek capitals shaped like Latin letters reuse them; unknown characters fall back.
        assert_eq!(glyph_pixels('\u{0391}'), glyph_pixels('A'));
        assert_eq!(glyph_pixels('\u{4E00}'), fallback);
    }

    #[test]
    fn vector_text_uses_symbol_runs_for_greek_and_operators() {
        assert_eq!(text_runs("A × B"), vec![(Face::Text, b"A \xD7 B".to_vec())]);
        assert_eq!(text_runs("A ± B"), vec![(Face::Text, b"A \xB1 B".to_vec())]);
        assert_eq!(
            text_runs("β ≤ 2"),
            vec![
                (Face::Symbol, vec![b'b']),
                (Face::Text, b" ".to_vec()),
                (Face::Symbol, vec![0xA3]),
                (Face::Text, b" 2".to_vec()),
            ]
        );
        assert_eq!(
            text_runs("\u{2212}1"),
            vec![(Face::Symbol, vec![0x2D]), (Face::Text, b"1".to_vec())]
        );
        assert_eq!(
            text_runs("€5 – £3"),
            vec![(Face::Text, b"\x805 \x96 \xA33".to_vec())]
        );
        assert_eq!(text_runs("\u{4E00}"), vec![(Face::Text, b"?".to_vec())]);
        assert_eq!(text_runs(""), vec![(Face::Text, Vec::new())]);
        assert_eq!(symbol_byte('Σ'), Some(b'S'));
        assert_eq!(symbol_byte('σ'), Some(b's'));
        assert_eq!(symbol_byte('ω'), Some(b'w'));
        assert_eq!(symbol_byte('Ω'), Some(b'W'));
        assert_eq!(symbol_byte('\u{03A2}'), None);
        assert_eq!(pdf_text_string("T & U"), "(T & U)");
        assert_eq!(pdf_text_string("α"), "<FEFF03B1>");
    }

    #[test]
    fn polygons_and_polylines_are_drawn() {
        let svg = "<svg width=\"100\" height=\"50\"><g transform=\"translate(10 0)\">\
                   <polygon points=\"0,0 20,0 20,20 0,20\" fill=\"#00FF00\"/></g>\
                   <polyline points=\"50,10 90,10 90,40\" fill=\"none\" stroke=\"#FF0000\" \
                   stroke-width=\"4\"/></svg>";
        let doc = parse_svg(svg).unwrap();
        let (w, _, rgb) = rasterize_rgb(&doc, Some(100), None);
        let pixel = |x: usize, y: usize| &rgb[3 * (y * w as usize + x)..][..3];
        assert_eq!(pixel(20, 10), [0, 255, 0]);
        assert_eq!(pixel(5, 10), [255, 255, 255]);
        assert_eq!(pixel(70, 10), [255, 0, 0]);
        assert_eq!(pixel(90, 30), [255, 0, 0]);
        // A polyline stays open.
        assert_eq!(pixel(70, 25), [255, 255, 255]);
        assert!(parse_svg("<svg><ellipse rx=\"1\"/></svg>").is_err());
    }

    /// Slices of a pie, on each side and of each size, are as large as they should be.
    #[test]
    fn arcs_are_drawn() {
        for (path, share) in [
            ("M100 100 L100 0 A100 100 0 0 1 200 100 Z", 0.25),
            ("M100 100 L100 0 A100 100 0 1 1 0 100 Z", 0.75),
            ("M100 100 L100 0 A100 100 0 0 0 0 100 Z", 0.25),
            ("M100 100 L100 0 A100 100 0 1 0 200 100 Z", 0.75),
            ("M100 100 L100 0 A100 100 0 0 1 100 200 Z", 0.5),
        ] {
            let slices = parse_path(path);
            let [(points, true)] = &slices[..] else {
                panic!("{path}: {} parts", slices.len());
            };
            let circle = std::f64::consts::PI * 1e4;
            assert!((signed_area(points).abs() / circle - share).abs() < 1e-3);
            let inside = |v: f64| (-1e-9..=200.0 + 1e-9).contains(&v);
            assert!(points.iter().all(|p| inside(p.0) && inside(p.1)));
        }
    }

    #[test]
    fn eps_leaves_out_transparent_circles() {
        let circle = |opacity: &str| {
            let svg = format!(
                "<svg width=\"90\" height=\"60\"><circle cx=\"60\" cy=\"20\" r=\"12\" \
                 fill=\"#C55638\" fill-opacity=\"{opacity}\" stroke=\"#2953B4\" \
                 stroke-opacity=\"{opacity}\"/></svg>"
            );
            let doc = parse_svg(&svg).unwrap();
            write_ps(&doc, true, PsPageOptions::default())
        };
        let marks = |eps: &str| eps.matches("newpath").count();
        assert_eq!(marks(&circle("0.5")), marks(&circle("0")) + 2);
    }

    #[test]
    fn svg_subset_parses_into_items() {
        let svg = "<?xml version=\"1.0\"?>\n<svg xmlns=\"x\" width=\"100\" height=\"50\" \
                   font-size=\"11\"><title>T &amp; U</title><rect width=\"100\" height=\"50\" \
                   fill=\"#FFFFFF\"/><g stroke=\"#2953B4\" stroke-width=\"2\"><line x1=\"0\" \
                   y1=\"0\" x2=\"10\" y2=\"10\"/></g><g transform=\"translate(10 5) scale(0.5)\">\
                   <circle cx=\"2\" cy=\"2\" r=\"4\" fill=\"#C55638\"/><text x=\"1\" y=\"2\" \
                   text-anchor=\"middle\" transform=\"rotate(-90 1 2)\">\u{2212}5</text></g>\
                   <path d=\"M0 0L10 0L10 10Z\" fill=\"none\" stroke=\"#000\"/></svg>";
        let doc = parse_svg(svg).unwrap();
        assert_eq!((doc.width, doc.height), (100.0, 50.0));
        assert_eq!(doc.title, "T & U");
        assert_eq!(doc.items.len(), 5);
        match &doc.items[2] {
            Item::Circle { cx, cy, r, .. } => assert_eq!((*cx, *cy, *r), (11.0, 6.0, 2.0)),
            other => panic!("{other:?}"),
        }
        match &doc.items[3] {
            Item::Text {
                angle, size, text, ..
            } => {
                assert!((angle + 90.0).abs() < 1e-9);
                assert!((size - 5.5).abs() < 1e-12);
                assert_eq!(text, "\u{2212}5");
            }
            other => panic!("{other:?}"),
        }
        let pdf = write_pdf(&doc);
        assert!(pdf.starts_with(b"%PDF-1.4"));
        let eps = write_ps(&doc, true, PsPageOptions::default());
        assert!(eps.contains("%%BoundingBox: 0 0 100 50"));
        let ps_a4 = write_ps(
            &doc,
            false,
            PsPageOptions {
                page_width_pt: Some(595.28),
                page_height_pt: Some(841.89),
                ..PsPageOptions::default()
            },
        );
        let ps_letter = write_ps(
            &doc,
            false,
            PsPageOptions {
                page_width_pt: Some(612.0),
                page_height_pt: Some(792.0),
                ..PsPageOptions::default()
            },
        );
        assert_ne!(ps_a4, ps_letter);
        let ps_land = write_ps(
            &doc,
            false,
            PsPageOptions {
                page_width_pt: Some(612.0),
                page_height_pt: Some(792.0),
                landscape: true,
                ..PsPageOptions::default()
            },
        );
        assert_ne!(ps_letter, ps_land);
        assert!(ps_land.contains("%%Orientation: Landscape"));
        assert!(ps_land.contains("/PageSize [792 612]"));
        // Verify full 720x450 canvas with edge markers transforms strictly inside A4, Letter,
        // and Landscape page bounds (zero clipped markers).
        let big_svg = "<svg xmlns=\"x\" width=\"720\" height=\"450\">\
                       <circle cx=\"60\" cy=\"40\" r=\"3\" fill=\"#000\"/>\
                       <circle cx=\"685\" cy=\"380\" r=\"3\" fill=\"#000\"/></svg>";
        let big_doc = parse_svg(big_svg).unwrap();
        for opts in [
            PsPageOptions {
                page_width_pt: Some(595.28),
                page_height_pt: Some(841.89),
                ..PsPageOptions::default()
            },
            PsPageOptions {
                page_width_pt: Some(612.0),
                page_height_pt: Some(792.0),
                ..PsPageOptions::default()
            },
            PsPageOptions {
                page_width_pt: Some(612.0),
                page_height_pt: Some(792.0),
                landscape: true,
                ..PsPageOptions::default()
            },
        ] {
            let (pw, ph, tx, ty, sc) = ps_page_transform(big_doc.width, big_doc.height, opts);
            for item in &big_doc.items {
                if let Item::Circle { cx, cy, r, .. } = item {
                    let px = tx + cx * sc;
                    let py = ty - cy * sc;
                    let pr = r * sc;
                    assert!(px - pr >= 0.0 && px + pr <= pw, "x={px} r={pr} pw={pw}");
                    assert!(py - pr >= 0.0 && py + pr <= ph, "y={py} r={pr} ph={ph}");
                }
            }
        }
        assert!(resize_svg_root(svg, Some(300), None).contains("width=\"300px\" height=\"180px\""));
        assert!(resize_svg_root(svg, Some(600), None).contains("width=\"600px\" height=\"360px\""));
        let sq_svg =
            "<svg xmlns=\"x\" width=\"720\" height=\"450\" data-aspect=\"1.000000\"></svg>";
        assert!(
            resize_svg_root(sq_svg, Some(300), None).contains("width=\"300px\" height=\"300px\"")
        );
        assert!(
            resize_svg_root(sq_svg, None, Some(300)).contains("width=\"300px\" height=\"300px\"")
        );
        assert!(
            resize_svg_root(sq_svg, Some(300), Some(200))
                .contains("width=\"300px\" height=\"200px\"")
        );
        let png = write_png(&doc, Some(200), None);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(u32::from_be_bytes(png[16..20].try_into().unwrap()), 200);
        assert_eq!(u32::from_be_bytes(png[20..24].try_into().unwrap()), 100);
        let jpg_hi = write_jpg(&doc, Some(200), None, 95);
        let jpg_lo = write_jpg(&doc, Some(200), None, 30);
        assert_eq!(&jpg_hi[..4], b"\xFF\xD8\xFF\xE0");
        assert_eq!(&jpg_hi[6..11], b"JFIF\0");
        assert_eq!(&jpg_hi[jpg_hi.len() - 2..], b"\xFF\xD9");
        assert_eq!(&jpg_lo[..4], b"\xFF\xD8\xFF\xE0");
        assert_eq!(&jpg_lo[jpg_lo.len() - 2..], b"\xFF\xD9");
        assert!(
            jpg_hi.len() > jpg_lo.len(),
            "higher JPEG quality should emit more data"
        );
    }
}
