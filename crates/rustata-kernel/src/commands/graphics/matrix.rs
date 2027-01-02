//! `graph matrix`: a scatterplot of every two variables.
//!
//! Every variable has an x axis for its column and a y axis for its row, with the scale of its own
//! data. Black-box Stata 19.5: the name of the variable is on the diagonal, and the labels of the
//! first, third, ... column are at the bottom and those of the others at the top; those of the
//! first, third, ... row are on the right and those of the others on the left. With `half` all are
//! at the bottom and on the left.

use super::*;

/// The x axis of variable 1 is 101 in the maps of [`GraphOptions`]; its y axis is 1.
pub(super) const X_AXES: u8 = 100;
/// Metadata keys of the variables, of `half`, and of the texts on the diagonal.
const VARS: &str = "matrix_vars";
const HALF: &str = "matrix_half";
const ENDS: &str = "matrix_ends";
const NAMES: &str = "matrix_names";
/// The options of axes in `maxes()`.
const AXIS_OPTIONS: &str = "xsc.ale ysc.ale xla.bels yla.bels xtic.ks ytic.ks xmt.icks ymt.icks \
    xml.abels yml.abels";
/// The room between the cells, the height of a line on the diagonal, and the least height of a cell.
const GAP: f64 = 6.0;
const NAME_LH: f64 = 14.0;
const MIN_CELL_H: f64 = 60.0;

/// The options for the look of the texts on the diagonal, which are ignored.
const LOOKS: [&str; 32] = [
    "alignment",
    "angle",
    "bcolor",
    "bexpand",
    "bfcolor",
    "blalign",
    "blcolor",
    "blpattern",
    "blstyle",
    "blwidth",
    "bmargin",
    "box",
    "color",
    "fcolor",
    "height",
    "justification",
    "lalign",
    "lcolor",
    "linegap",
    "lpattern",
    "lstyle",
    "lwidth",
    "margin",
    "nobexpand",
    "nobox",
    "orientation",
    "placement",
    "size",
    "tstyle",
    "width",
    "xoffset",
    "yoffset",
];

/// Refuse options in `looks` that are not among [`LOOKS`].
fn check_looks(looks: &str) -> Result<(), SessionError> {
    let is_look = |opt: &ParsedOption| {
        let is_switch = |look: &str| look.ends_with("box") || look.ends_with("bexpand");
        let mut looks = LOOKS.iter().filter(|look| look.starts_with(&opt.name));
        looks.any(|look| is_switch(look) == opt.arg.is_none())
    };
    match graph_options(looks)?.iter().find(|opt| !is_look(opt)) {
        Some(opt) => Err(SessionError::option_not_allowed(&opt.name)),
        None => Ok(()),
    }
}

/// What a cell shows besides its points.
#[derive(Debug, Clone, Default)]
pub(super) struct Cell {
    /// The lines of the name on the diagonal.
    name: Option<Vec<String>>,
    /// Whether the labels of its axes are at its bottom and at its top, and on its left and right.
    x_sides: [bool; 2],
    y_sides: [bool; 2],
}

pub(super) fn is_matrix(spec: &PlotSpec) -> bool {
    spec.metadata.contains_key(VARS)
}

impl Cell {
    pub(super) fn has_name(&self) -> bool {
        self.name.is_some()
    }

    pub(super) fn write_axes(&self, out: &mut String, layout: &Layout, f: &Frame) {
        let _ = write!(
            out,
            "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"none\"/>",
            c(f.x0 - 0.5),
            c(f.y0 - 0.5),
            c(f.x1 - f.x0 + 1.0),
            c(f.y1 - f.y0 + 1.0)
        );
        let mut line = |x1: f64, y1: f64, x2: f64, y2: f64| {
            let [x1, y1, x2, y2] = [x1, y1, x2, y2].map(c);
            let _ = write!(
                out,
                "<line x1=\"{x1}\" y1=\"{y1}\" x2=\"{x2}\" y2=\"{y2}\"/>"
            );
        };
        for &(value, _) in &layout.x_of(f).ticks {
            let x = half(layout.xs(value, f));
            for (y, end) in side(self.x_sides, f.y1 + 1.0, f.y0 - 1.0, TICK) {
                line(x, y, x, end);
            }
        }
        for &(value, _) in &layout.y_of(f).ticks {
            let y = half(layout.ys(value, f));
            for (x, end) in side(self.y_sides, f.x0 - 1.0, f.x1 + 1.0, -TICK) {
                line(x, y, end, y);
            }
        }
    }

    pub(super) fn write_text(&self, out: &mut String, layout: &Layout, f: &Frame) {
        let mut text = |x: f64, y: f64, anchor: &str, look: &str, text: &str| {
            let _ = write!(
                out,
                "<text x=\"{}\" y=\"{}\" text-anchor=\"{anchor}\" {look}>{}</text>",
                c(x),
                c(y),
                esc(text)
            );
        };
        let look = format!("font-size=\"11\" fill=\"{INK_2}\" class=\"rs-tick\"");
        for (value, label) in &layout.x_of(f).ticks {
            let x = half(layout.xs(*value, f));
            for (y, _) in side(self.x_sides, f.y1 + 19.0, f.y0 - 9.0, 0.0) {
                text(x, y, "middle", &look, label);
            }
        }
        for (value, label) in &layout.y_of(f).ticks {
            let y = layout.ys(*value, f).floor() + 4.0;
            if self.y_sides[0] {
                text(f.x0 - 9.0, y, "end", &look, label);
            }
            if self.y_sides[1] {
                text(f.x1 + 9.0, y, "start", &look, label);
            }
        }
        let look = format!("font-size=\"12\" fill=\"{INK}\" class=\"rs-facet\"");
        let lines = self.name.iter().flatten();
        let count = lines.clone().count() as f64;
        let top = (f.y0 + f.y1 - count * NAME_LH) / 2.0 + 11.0;
        for (k, line) in lines.enumerate() {
            let y = top + k as f64 * NAME_LH;
            text((f.x0 + f.x1) / 2.0, y, "middle", &look, line);
        }
    }
}

/// The start and the end of marks on the two sides that `has` says, which go `by` outwards.
fn side(has: [bool; 2], first: f64, second: f64, by: f64) -> impl Iterator<Item = (f64, f64)> {
    let ends = [(first, first + by), (second, second - by)];
    ends.into_iter()
        .zip(has)
        .filter_map(|(end, has)| has.then_some(end))
}

/// `name` in lines no wider than `width`, and no more than fit into `height`.
fn wrap(name: &str, width: f64, height: f64) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in name.split_whitespace() {
        let longer = lines.last().map(|line| format!("{line} {word}"));
        match longer.filter(|line| text_width(line, AXIS_TITLE_PX, false) <= width) {
            Some(longer) => *lines.last_mut().expect("there is a line") = longer,
            None => lines.push(word.to_string()),
        }
    }
    let most = ((height / NAME_LH) as usize).max(1);
    if lines.len() > most {
        let rest = lines.split_off(most - 1).join(" ");
        lines.push(rest);
    }
    let cut = |line: &String| truncate_width(line, AXIS_TITLE_PX, false, width);
    lines.iter().map(cut).collect()
}

impl Layout {
    /// Place the cells of a matrix below `top`, with `extra` room at the bottom.
    pub(super) fn place_matrix(&mut self, spec: &PlotSpec, top: f64, extra: f64) {
        let names = spec.metadata.get(NAMES).cloned().unwrap_or_default();
        let names: Vec<String> = serde_json::from_value(names).unwrap_or_default();
        let (count, is_half) = (names.len(), is_flag(spec, HALF));
        let ends = spec.metadata.get(ENDS).cloned().unwrap_or_default();
        let ends: Vec<Option<(f64, f64)>> = serde_json::from_value(ends).unwrap_or_default();
        // A variable without values has only the labels that are asked for.
        let of_labels = |axis: u8| -> Option<(f64, f64)> {
            let rule = spec.metadata.get(&format!("labels_{axis}"));
            let ticks = match axis {
                1 => Some(spec.y_ticks.clone()),
                _ => rule.and_then(|rule| serde_json::from_value(rule["ticks"].clone()).ok()),
            };
            let values = ticks.iter().flatten().map(|tick| tick.value);
            let scale = Scale::of(spec, axis);
            values.filter(|&v| scale.has(v)).fold(None, |ends, v| {
                let (lo, hi) = ends.unwrap_or((v, v));
                Some((v.min(lo), v.max(hi)))
            })
        };
        let axis_for = |axis: u8, ends: Option<(f64, f64)>, width: f64, target: usize| {
            let ends = ends.or_else(|| of_labels(axis));
            let (lo, hi) = ends.unwrap_or((0.0, 1.0));
            let domain = tight_domain(lo, hi, Scale::of(spec, axis));
            let mut axis = labelled_axis(spec, axis, width, domain, target);
            if ends.is_none() {
                axis.ticks.clear();
            }
            axis
        };
        // Whether the labels of the axis of variable `k` are on the first or on the other side.
        let sides = |k: usize, is_x: bool| match is_half {
            true => [if is_x { k + 1 < count } else { k > 0 }, false],
            false => [k.is_multiple_of(2) == is_x, k.is_multiple_of(2) != is_x],
        };
        let y_axes: Vec<NumAxis> = (1..)
            .zip(&ends)
            .map(|(axis, &ends)| axis_for(axis, ends, 0.0, TICK_TARGET_BY_Y))
            .collect();
        let room = |side: usize| {
            let shown = (0..count).filter(|&k| sides(k, false)[side] && !y_axes[k].scale.is_off);
            let labels = shown.flat_map(|k| &y_axes[k].ticks);
            let widths = labels.map(|(_, label)| text_width(label, TICK_PX, false));
            let widest = widths.fold(0.0, f64::max);
            let room = widest + TICK_GAP + TICK + 1.0;
            if widest > 0.0 { room } else { 0.0 }
        };
        // Labels at the bottom and at the top may reach over the side of the last cell.
        let (left, right) = (PAD_L + room(0), PAD_R + room(1));
        let gaps = GAP * (count as f64 - 1.0);
        let width = ((CANVAS_W - left - right - gaps) / count as f64)
            .floor()
            .max(1.0);
        let height = (BY_ASPECT * width).round().clamp(MIN_CELL_H, 300.0);
        let x_axes: Vec<NumAxis> = (X_AXES + 1..)
            .zip(&ends)
            .map(|(axis, &ends)| axis_for(axis, ends, width, TICK_TARGET_BY_X))
            .collect();
        let label_room = TICK + TICK_GAP + XLAB_LH;
        let top = top + if is_half { 0.0 } else { label_room };
        for (row, y) in y_axes.iter().enumerate() {
            for (column, x) in x_axes.iter().enumerate() {
                if is_half && column > row {
                    continue;
                }
                let x0 = left + column as f64 * (width + GAP);
                let y0 = top + row as f64 * (height + GAP);
                let [x_sides, y_sides] = [sides(column, true), sides(row, false)];
                let is_last = [row + 1 == count, column + 1 == count];
                let lines = || wrap(&names[row], width - 8.0, height - 8.0);
                let cell = Cell {
                    name: (row == column).then(lines),
                    x_sides: [x_sides[0] && is_last[0], x_sides[1] && row == 0]
                        .map(|has| has && !x.scale.is_off),
                    y_sides: [y_sides[0] && column == 0, y_sides[1] && is_last[1]]
                        .map(|has| has && !y.scale.is_off),
                };
                let id = format!("m-{}-{}", row + 1, column + 1);
                self.panel_frames.insert(id, self.frames.len());
                self.frames.push(Frame {
                    x0,
                    x1: x0 + width,
                    y0,
                    y1: y0 + height,
                    x_labels: false,
                    y_labels: false,
                    facet: None,
                    own_x: Some(x.clone()),
                    own_y: Some(y.clone()),
                    cell: Some(cell),
                });
            }
        }
        let bottom = self.frames.last().map_or(top, |f| f.y1);
        self.height = bottom + 1.0 + label_room + PAD_B + extra;
        (self.x, self.y) = (x_axes[0].clone(), y_axes[0].clone());
        (self.x_axis, self.y_axis) = (self.x.spec(), self.y.spec());
    }
}

/// `graph matrix varlist [if] [in] [, half diagonal(...) maxes(...) ...]`: scatterplot matrix.
pub(super) fn exec_graph_matrix(
    session: &mut StataSession,
    rest: &str,
) -> Result<(), SessionError> {
    let command = format!("graph matrix {}", rest.trim());
    let (main, opts_raw) = split_options(rest);
    let (main, weight) = split_weight(main)?;
    let (var_raw, if_expr, in_range) = extract_if_in(&main)?;
    let vars = crate::commands::resolve_varlist_repeats(session.dataset(), &var_raw)?;
    if vars.len() < 2 {
        return Err(too_few_variables());
    }
    if vars.len() >= usize::from(X_AXES) {
        return Err(not_yet("graph matrix", "100 or more variables"));
    }
    let count = vars.len() as u8;
    let mut gopts = GraphOptions {
        matrix: Some(0),
        ..GraphOptions::default()
    };
    let mut names: Vec<String> = vars.iter().map(|v| var_label(session, v)).collect();
    let mut has_diagonal = false;
    let options = graph_options(opts_raw)?;
    // Black-box Stata 19.5: the options in `maxes()` are for every variable, whatever `axis()` they
    // name, and those outside win.
    for opt in options.iter().filter(|opt| opt_is(&opt.name, "maxes", 3)) {
        let arg = opt.arg.as_deref();
        for inner in graph_options(arg.ok_or_else(|| SessionError::option_not_allowed(&opt.name))?)?
        {
            for only in 1..=count {
                gopts.matrix = Some(only);
                if inner.arg.is_none()
                    || !is_in(AXIS_OPTIONS, &inner.name)
                    || !gopts.take(&inner, false)?
                {
                    return Err(SessionError::option_not_allowed(&inner.name));
                }
            }
        }
    }
    gopts.matrix = Some(0);
    let (mut half, mut is_named) = (false, false);
    let mut markers = MarkerOptions::default();
    let is_color = |l: &str| {
        [("color", 3), ("mfcolor", 3), ("mlcolor", 3)]
            .iter()
            .any(|of| opt_is(l, of.0, of.1))
    };
    for opt in options {
        let l = opt.name.as_str();
        if l == "half" && opt.arg.is_none() {
            half = true;
        } else if opt_is(l, "maxes", 3) {
        } else if let Some(arg) = opt.arg.as_deref().filter(|_| opt_is(l, "diagonal", 4)) {
            if std::mem::replace(&mut has_diagonal, true) {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
            is_named = !arg.is_empty();
            let (texts, looks) = split_options(arg);
            let texts = crate::commands::split_tokens(texts, false).0;
            for (name, text) in names
                .iter_mut()
                .zip(&texts)
                .filter(|(_, text)| *text != ".")
            {
                *name = unquote_stata_string(text)?;
            }
            check_looks(looks)?;
            if !is_blank(looks) {
                gopts.ignored.push(opt.name.clone());
            }
        } else if let Some(looks) = opt.arg.as_deref().filter(|_| opt_is(l, "diagopts", 5)) {
            check_looks(looks)?;
            gopts.ignored.push(opt.name.clone());
        } else if let Some(arg) = opt.arg.as_deref().filter(|_| is_in("tti.tle tli.nes", l)) {
            // Stata draws them; here they are only read.
            let is_line = is_in("tli.nes", l);
            let Some(name) = vars.get(usize::from(axis_of(Some(arg))?) - 1) else {
                let code = if is_line { 198 } else { 133 };
                return Err(SessionError::runtime(code, "option axis() invalid"));
            };
            let var = session.dataset().variable(name);
            if is_line {
                time_lines(arg, var.map_or("", |var| var.display_format.as_str()))?;
            }
            gopts.ignored.push(opt.name.clone());
        } else if is_in("xti.tle yti.tle tti.tle xli.nes yli.nes tli.nes", l) {
            // Black-box Stata 19.5: a matrix has none of them.
            return Err(SessionError::option_not_allowed(&opt.name));
        } else if markers.take(session, &opt, true)?
            || (is_color(l) && markers.colors.take(&opt))
            || gopts.take(&opt, true)?
        {
        } else if [
            ("iscale", 3),
            ("jitter", 3),
            ("jitterseed", 7),
            ("mlwidth", 3),
            ("mlalign", 4),
            ("mlabsize", 5),
            ("mlabcolor", 5),
            ("mlabgap", 5),
            ("mlabangle", 5),
            ("mangle", 4),
            ("msangle", 4),
            ("plotregion", 5),
            ("graphregion", 6),
        ]
        .iter()
        .any(|(full, min)| opt_is(l, full, *min))
        {
            gopts.ignored.push(opt.name.clone());
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if !is_blank(&markers.connect) {
        return Err(SessionError::option_not_allowed("connect"));
    }
    // Black-box Stata 19.5: `half` cannot stand next to `diagonal()`, unless that is empty.
    if half && is_named {
        return Err(SessionError::option_not_allowed("diagonal"));
    }
    if let Some(by) = &gopts.by {
        by.check(session)?;
        return Err(not_yet("graph matrix", "by()"));
    }
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let cols: Vec<Vec<Option<f64>>> = vars
        .iter()
        .map(|v| numeric_column(session, v))
        .collect::<Result<_, _>>()?;
    let mut spec = PlotSpec::new("", PlotKind::Graph);
    spec.command = Some(command);
    // Black-box Stata 19.5: the markers have sizes like those of `twoway`, relative to `medium` ones.
    // Rows with a weight of 0 or missing are not drawn.
    let mut sizes = Vec::new();
    if let Some((kind, exp)) = &weight {
        if matches!(kind.as_str(), "iw" | "iweight") {
            return Err(SessionError::runtime(101, "iweights not allowed"));
        }
        let exp = parse_expr(exp)?;
        reset_running_sums();
        let weights = (0..mask.len()).map(|row| weight_cell(session, &exp, row));
        let weights: Vec<Option<f64>> = weights.collect::<Result<_, _>>()?;
        refuse_weights(kind, &weights, &mask)?;
        for (on, weight) in mask.iter_mut().zip(&weights) {
            *on &= weight.is_some_and(|w| w > 0.0);
        }
        if markers.label.is_empty() {
            let sample: Vec<usize> = (0..mask.len()).filter(|&row| mask[row]).collect();
            let rows: Vec<usize> = (0..mask.len()).collect();
            let scale = marker_scale(&markers.size, 0, MEDIUM_MARKER);
            sizes = marker_sizes(&weights, &sample, &rows, scale)?;
        }
    }
    for row_i in 0..vars.len() {
        for col_j in 0..vars.len() {
            if row_i == col_j || (half && row_i < col_j) {
                continue;
            }
            let mut pts = Vec::new();
            let mut drawn = Vec::new();
            for r in 0..mask.len() {
                if !mask[r] {
                    continue;
                }
                if let (Some(x), Some(y)) = (cols[col_j][r], cols[row_i][r]) {
                    pts.push((x, y));
                    drawn.push(r);
                }
            }
            let layer = spec.layers.len();
            if !sizes.is_empty() {
                let sizes: Vec<_> = drawn.iter().map(|&r| sizes[r]).collect();
                set_of_layer(&mut spec, MARKER_SIZES, layer, json!(sizes));
            }
            markers.mark(session, &mut spec, layer, drawn.into_iter())?;
            let panel_id = format!("m-{}-{}", row_i + 1, col_j + 1);
            let panel_title = format!("{} vs {}", vars[row_i], vars[col_j]);
            spec.panels.push(PlotPanel {
                id: panel_id.clone(),
                label: panel_title.clone(),
                by_values: vec![vars[row_i].clone(), vars[col_j].clone()],
            });
            spec.layers.push(PlotLayer::Scatter {
                label: Some(panel_title),
                points: pts,
                panel: Some(panel_id),
                style: LayerStyle::default(),
                palette_slot: Some(0),
            });
            let symbol = list_word(&markers.symbol, 0);
            (markers.colors).paint(0, &mut spec.layers[layer], &symbol, false, 1.0);
        }
    }
    let given = (gopts.labels.keys())
        .chain(gopts.ranges.keys())
        .chain(gopts.scales.keys().map(|(axis, _)| axis))
        .chain(gopts.t_ranges.iter().map(|(axis, _, _)| axis));
    if given.into_iter().any(|axis| axis % X_AXES > count) {
        return Err(SessionError::syntax("option axis() invalid"));
    }
    for (axis, var) in (1..).zip(&vars) {
        gopts.axis_vars.insert(axis, Some(var.clone()));
        gopts.axis_vars.insert(X_AXES + axis, Some(var.clone()));
    }
    apply_graph_options(session, &mut spec, &gopts, None, None)?;
    spec.metadata.insert(VARS.into(), json!(vars));
    spec.metadata.insert(HALF.into(), json!(half));
    // Black-box Stata 19.5: the axes of a variable hold all of its values in the sample, also those
    // without a partner.
    let ends = cols.iter().map(|values| {
        let sample = values.iter().zip(&mask).filter(|(_, on)| **on);
        sample.filter_map(|(v, _)| *v).fold(None, |ends, v| {
            let (lo, hi) = ends.unwrap_or((v, v));
            Some((v.min(lo), v.max(hi)))
        })
    });
    let ends: Vec<Option<(f64, f64)>> = ends.collect();
    spec.metadata.insert(ENDS.into(), json!(ends));
    spec.metadata.insert(NAMES.into(), json!(names));
    spec.metadata.insert(KERNEL_DRAWN.into(), json!(true));
    // Black-box Stata 19.5: there is no legend.
    spec.legend.show = false;
    record_plot(session, spec, gopts.target())
}
