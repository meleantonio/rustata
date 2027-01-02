//! `xscale()` and `yscale()` with `log`, `reverse` and `off`, and the axes, labels and names of
//! `graph matrix`, against the SVG files of Stata 19.5.

use super::placement_and_overlays::{lines, rc, recorded_text, session};

const DATA: &str = "\
set obs 7
gen x = 1000 ^ ((_n - 1) / 6)
gen y = 10 + mod(_n * 3, 7) + _n / 10
gen w = 3 * _n ^ 2
gen v = 40 ^ ((_n - 1) / 6)
gen u = _n ^ 2
gen zero = cond(_n == 3, 0, v)
gen neg = x - 5
gen miss = cond(_n == 2, ., y * 2)
gen t = ym(2000, 1) + _n
gen n1 = v
gen n2 = u
gen n3 = y
gen n4 = v
gen a = cond(_n == 1, 30, _n)
gen b = cond(_n == 1, ., _n * 10)
gen none = .
format t %tm
";

/// Labels that say on which axis they are.
const LABELS: &str = r#"xlabel(1 "x1" 200 "x200" 500 "x500") ylabel(11 "y11" 13 "y13" 16 "y16") xtitle("tx") ytitle("ty")"#;

/// Options of `scatter y x` with [`LABELS`].
const SCALES: &str = r#"
xscale(log)
yscale(log)
xscale(log) yscale(log)
xscale(reverse)
yscale(rev)
xscale(log reverse) yscale(reverse)
xscale(log) xscale(reverse)
xscale(log range(.01 1000))
xscale(range(-500 2000) reverse)
xscale(log) xscale(range(10000))
xscale(log) yscale(log range(1 100))
tscale(log)
tscale(log) xscale(nolog)
xscale(reverse) tscale(noreverse)
xscale(reverse) tscale(log)
yscale(off)
xscale(off)
xscale(off) yscale(off)
yscale(off) yscale(on)
yscale(on) yscale(off)
yscale(off on)
yscale(on off)
yscale(log) yscale(nolog)
yscale(log) yscale(log)
yscale(reverse) yscale(noreverse)
yscale(reverse) yscale(reverse)
yscale(reverse noreverse)
yscale(noreverse reverse)
yscale(noreverse noreverse)
yscale(off reverse log)
yscale(nolog)
yscale(nooff)
yscale(noon)
yscale(noline)
yscale(log log)
yscale(log nolog)
yscale(nolog log)
yscale(nolog nolog)
yscale(reverse reverse)
yscale(reverse noreverse noreverse)
yscale(off off)
yscale(on on)
yscale(off nooff)
yscale(nooff off)
yscale(nooff nooff)
yscale(on noon)
yscale(off on nooff)
yscale(noalt noalt)
yscale(alt alt)
yscale(alt noalt)
yscale(lo)
yscale(re)
yscale(r)
yscale(nore)
yscale(of)
yscale(al)
yscale(noal)
yscale(LOG)
yscale(Reverse)
yscale(log(3))
yscale(reverse(1))
yscale(off(1))
yscale(bogus)
yscale(3)
yscale()
yscale(reverse, off)
yscale(li)
yscale(nol)
yscale(noli)
yscale(line noline)
yscale(noline noline line)
yscale(e)
yscale(ex)
yscale(noextend)
yscale(fe)
yscale(nofex)
yscale(fil)
yscale(fill)
yscale(fill fill)
yscale(titlegap(2) outergap(2))
yscale(titleg(2))
yscale(title(2))
yscale(outer(2))
yscale(titlegap)
yscale(titlegap(2) titlegap(3))
yscale(lcolor(red) lwidth(thick) lpattern(dash) lstyle(none))
yscale(lc(red) lw(1) lp(dash) lst(none))
yscale(ls(none))
yscale(l(red))
yscale(lcolor)
yscale(lcolor(red) lcolor(red))
yscale(lalign(inside))
yscale(color(red))
"#;

/// Whole commands with labels that say where they are.
const GRAPHS: &str = r#"
scatter y zero, xscale(log) xlabel(20 "x20") ylabel(11 "y11" 16 "y16")
scatter y neg, xscale(log) xlabel(100 "x100") ylabel(11 "y11" 16 "y16")
scatter y neg, xscale(log) xlabel(-4 "x-4" 100 "x100") ylabel(11 "y11" 16 "y16")
scatter y x, xscale(log range(0 1000)) xlabel(none) ylabel(11 "y11" 16 "y16")
scatter y x, by(w, total) xscale(off) yscale(log(1))
graph matrix v u
graph matrix v u y, diagonal("n1" "n2" "n3") maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20"))
graph matrix v u y, diag(n1 n2 n3) maxe(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20"))
graph matrix v u, diagonal("n1" "n2") maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20"))
graph matrix v u y u, diagonal("n1" "n2" "n3" "n4" "n5") maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20"))
graph matrix v u y zero miss, diagonal("n1" "n2" "n3" "n4" "n5") maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20"))
graph matrix v u y, diagonal("n1" "n2" "n3") maxes(xscale(log) yscale(log) xlabel(1 "x1" 20 "x20") ylabel(5 "y5" 20 "y20"))
graph matrix v u y, diagonal("n1" "n2" "n3") xscale(log) yscale(reverse axis(2)) maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20"))
graph matrix v u y, diagonal("n1" "n2" "n3") maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20")) xlabel(1 "xa" 90 "xb", axis(2)) ylabel(30 "ya" 40 "yb", axis(3))
graph matrix v u y, diagonal("n1" "n2" "n3") maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20")) xscale(off axis(2)) yscale(off)
graph matrix v u y, diagonal("n1" "n2" "n3") maxes(xlabel(1 "x1" 20 "x20", axis(2)) ylabel(none))
graph matrix v u y, diagonal("n1" "n2" "n3") yscale(range(0 30) axis(3)) maxes(ylabel(1 "y1" 20 "y20")) xlabel(none) xlabel(none, axis(2)) xlabel(1 "x1" 20 "x20", axis(3))
graph matrix v u y if v > 5, diagonal("n1" "n2" "n3") maxes(xlabel(20 "x20") ylabel(20 "y20" 40 "y40"))
graph matrix v u y, diagonal("n1" . "") diagopts(size(large))
graph matrix a b, diagonal("n1" "n2") maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20"))
graph matrix a b if a < 30, diagonal("n1" "n2") maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20"))
graph matrix a b y, diagonal("n1" "n2" "n3") half maxes(xlabel(1 20))
graph matrix v t, diagonal("n1" "n2") tscale(range(480 500) axis(2)) xlabel(485 "x485" 495 "x495", axis(2))
graph matrix t v, diagonal("n1" "n2") tscale(range(2000m1 2001m6)) xlabel(485 "x485" 495 "x495")
graph matrix t v, tline(2000m5)
graph matrix t v, ttitle("my")
graph matrix t v, tline(bogus)
graph matrix v t, tline(2000m3)
graph matrix v t, tline(2000m3, axis(2))
graph matrix t v, tline(2000m3, axis(2))
graph matrix t v, tline(2000m3, axis(3))
graph matrix t v, ttitle("my", axis(2))
graph matrix t v, ttitle("my", axis(3))
graph matrix t v, maxes(tscale(log))
graph matrix t v, maxes(tlabel(485))
graph matrix v none, diagonal("n1" "n2") xlabel(1 "1st" 20 "2nd", axis(2)) ylabel(1 "3rd", axis(2))
graph matrix t v, diagopts(size)
graph matrix t v, diagopts(box(red))
graph matrix v u y, diagonal() half
graph matrix v u y, diagonal("n1" "n2" "n3") half
graph matrix v u y, diagopts(size(large)) half
graph matrix n1 n2 n3, half maxes(xlabel(1 "x1" 20 "x20") ylabel(1 "y1" 20 "y20"))
graph matrix n1 n2 n3 n4, half xscale(log) yscale(reverse axis(2)) xlabel(1 "x1" 30 "x30")
graph matrix v u y, diagopts(bogus)
graph matrix v u y, diagonal("n1") diagonal("n2")
graph matrix v u y, dia("n1")
graph matrix v u y, dlabel("n1")
graph matrix v u y, diagonal(n1, bogus)
graph matrix v u y, maxes(bogus)
graph matrix v u y, maxes(title("a"))
graph matrix v u y, maxes(yscale(bogus))
graph matrix v u y, ma(ylabel(none))
graph matrix v u y, maxes(xtick(1 20) ymtick(1 20))
graph matrix v u y, xlabel(1 20, axis(4))
graph matrix v u y, yscale(log axis(4))
graph matrix v u y, xtitle("tx")
graph matrix v u y, ytitle("ty")
graph matrix v u y, xline(5)
graph matrix v u y, yline(5)
graph pie y, over(w) sort(x x)
graph pie y, over(w) sort(" ")
graph pie y, over(w) noclockwise clockwise noclockwise
graph pie y, over(w) noclockwise noclockwise noclockwise
graph pie y, over(w) noclockwise noclockwise
graph pie y, over(w) noclockwise clockwise
graph pie y, over(w) clockwise noclockwise clockwise
graph pie y, over(w) plabel(1 percent, nobox box nobox)
graph pie y, over(w) plabel(1 percent, nobox nobox nobox)
graph pie y, over(w) plabel(1 percent, nobox box)
graph pie y, over(w) plabel(1 percent, box box)
graph pie y, over(w) plabel(1 percent, nobexpand bexpand nobexpand)
graph pie y, over(w) plabel(1 percent, nobexpand bexpand nobox box)
"#;

/// The places of the points and the texts of each graph.
const OBSERVE: &str = r#"program observe
if `1' == "0" {
  quietly graph export g.svg, replace
  file open svg using g.svg, read text
  file read svg line
  while r(eof) == 0 {
    local mark
    if regexm(`"`macval(line)'"', `"<circle cx="([-0-9.]+)" cy="([-0-9.]+)""') {
      local mark = "C " + regexs(1) + " " + regexs(2)
    }
    if regexm(`"`macval(line)'"', `"<text x="([-0-9.]+)" y="([-0-9.]+)"[^>]*>(.*)</text>"') {
      local mark = "T " + regexs(1) + " " + regexs(2) + " " + regexs(3)
    }
    if `"`mark'"' != "" & strpos(`1' + "|", `"|`mark'|"') == 0 scalar `1' = `1' + `"|`mark'"'
    file read svg line
  }
  file close svg
}
end
"#;

/// The marks of the kernel's file in the words of [`OBSERVE`].
fn marks(svg: &str) -> String {
    let mut marks = String::new();
    for tag in svg.split('<') {
        let value = |name: &str| {
            let at = tag.split_once(&format!(" {name}=\"")).map(|(_, at)| at);
            at.and_then(|at| at.split('"').next()).unwrap_or_default()
        };
        if tag.starts_with("circle") {
            marks += &format!("|C {} {}", value("cx"), value("cy"));
        } else if tag.starts_with("text ") {
            let text = tag.split_once('>').unwrap().1;
            marks += &format!("|T {} {} {text}", value("x"), value("y"));
        }
    }
    marks
}

/// The points and the labels by their place among the points of their cell, where 0 and 1 are its
/// outermost points, and the other texts. The names `n1`, `n2`, ... are in the middle of the cells
/// on the diagonal. The labels of y axes are compared with the first one there, because the two
/// programs put the texts of a place at different heights.
fn seen(marks: &str) -> (Vec<f64>, Vec<String>) {
    let (mut points, mut texts) = (Vec::new(), Vec::new());
    for mark in marks.split('|').skip(1) {
        let parts: Vec<&str> = mark.splitn(4, ' ').collect();
        let at = [1, 2].map(|k| parts[k].parse::<f64>().unwrap());
        match parts.get(3) {
            Some(text) => texts.push((at, text.trim())),
            None if points.contains(&at) => {}
            None => points.push(at),
        }
    }
    let name = |k: usize| texts.iter().find(|(_, text)| *text == format!("n{k}"));
    let mut middles: Vec<[f64; 2]> = (1..).map_while(|k| Some(name(k)?.0)).collect();
    let mut lift = 0.0;
    // Texts stand on their places: the middles of the rows are a little higher.
    if let [first, second, ..] = middles[..] {
        let rise = 0.04 * (second[1] - first[1]);
        middles.iter_mut().for_each(|middle| middle[1] -= rise);
        lift = rise / 2.0;
    }
    texts.iter_mut().for_each(|(at, _)| at[1] -= lift);
    let nearest = |at: f64, k: usize| {
        let far = |cell: &usize| (middles[*cell][k] - at).abs();
        let cells = 0..middles.len();
        cells.min_by(|a, b| far(a).total_cmp(&far(b))).unwrap_or(0)
    };
    // The ends of the points in every column and row.
    let mut ends = vec![[(f64::MAX, f64::MIN); 2]; middles.len().max(1)];
    for at in &points {
        for k in 0..2 {
            let end = &mut ends[nearest(at[k], k)][k];
            *end = (end.0.min(at[k]), end.1.max(at[k]));
        }
    }
    let share = |at: f64, k: usize| {
        let (lo, hi) = ends[nearest(at, k)][k];
        if hi > lo { (at - lo) / (hi - lo) } else { 0.5 }
    };
    let mut cells: Vec<([usize; 2], [f64; 2])> = points
        .iter()
        .map(|at| {
            let cell = [nearest(at[1], 1), nearest(at[0], 0)];
            (cell, [share(at[1], 1), share(at[0], 0)])
        })
        .collect();
    cells.sort_by(|a, b| (a.0.cmp(&b.0)).then(a.1[0].total_cmp(&b.1[0])));
    let mut numbers: Vec<f64> = cells.iter().flat_map(|(_, at)| *at).collect();
    let mut words = vec![format!("{} points", points.len())];
    let mut labels = Vec::new();
    for (at, text) in &texts {
        let k = match text.as_bytes() {
            [b'x', _, ..] => 0,
            [b'y', _, ..] => 1,
            [b'n' | b't', _, ..] => {
                labels.push((text.to_string(), 0.0));
                continue;
            }
            _ => continue,
        };
        // On which side of the points the labels are.
        let outer = points.iter().map(|point| point[1 - k]);
        let side = at[1 - k] > outer.fold(f64::MIN, f64::max);
        let cell = nearest(at[k], k);
        let is_like = |other: &&([f64; 2], &str)| {
            other.1.starts_with(&text[..1]) && other.1.len() > 1 && nearest(other.0[k], k) == cell
        };
        let first = texts.iter().filter(is_like).map(|(at, _)| at[k]);
        let start = if k == 1 {
            first.fold(f64::MAX, f64::min)
        } else {
            0.0
        };
        let place = share(at[k], k) - if k == 1 { share(start, k) } else { 0.0 };
        labels.push((format!("{cell} {side} {text}"), place));
    }
    labels.sort_by(|a, b| a.0.cmp(&b.0));
    for (label, place) in labels {
        words.push(label);
        numbers.push(place);
    }
    (numbers, words)
}

fn compare(case: &str, commands: &[String]) {
    let data = format!("{DATA}{OBSERVE}");
    let stata = recorded_text(case, &data, commands, |i| format!("observe c{i}\n"));
    let (dir, mut session) = session(DATA);
    let mut unlike = Vec::new();
    for (command, stata) in commands.iter().zip(&stata) {
        let code = rc(&mut session, command);
        let mut found = String::new();
        if code == 0 {
            session.eval("graph export g.svg, replace").unwrap();
            found = marks(&std::fs::read_to_string(dir.path().join("g.svg")).unwrap());
        }
        let stata_rc: i32 = stata.split('|').next().unwrap().parse().unwrap();
        // Pies are measured elsewhere.
        let (found, expected) = match command.starts_with("graph pie") {
            true => Default::default(),
            false => (seen(&found), seen(stata)),
        };
        // Without names nothing tells the cells of a matrix apart.
        let is_matrix = command.starts_with("graph matrix");
        let places = |(numbers, words): (Vec<f64>, Vec<String>)| {
            let is_told = !is_matrix || words.iter().any(|word| word == "n2");
            (if is_told { numbers } else { Vec::new() }, words)
        };
        let (found, expected) = (places(found), places(expected));
        // The kernel writes tenths of a pixel.
        let is_near = |(a, b): (&f64, &f64)| (a - b).abs() <= 0.02 * b.abs().max(1.0);
        let is_same = found.0.len() == expected.0.len()
            && found.0.iter().zip(&expected.0).all(is_near)
            && found.1 == expected.1;
        if code != stata_rc || !is_same {
            unlike.push(format!(
                "{command}\n  kernel {code} {:.2?} {:?}\n  Stata  {stata_rc} {:.2?} {:?}",
                found.0, found.1, expected.0, expected.1
            ));
        }
    }
    let count = unlike.len();
    assert!(count == 0, "{count} graphs:\n{}", unlike.join("\n"));
}

#[test]
fn scales_put_points_and_labels_where_stata_does() {
    let commands = lines(SCALES).map(|options| format!("scatter y x, {LABELS} {options}"));
    compare("graph_axis_scales", &commands.collect::<Vec<_>>());
}

#[test]
fn matrices_have_the_axes_and_names_of_stata() {
    let commands: Vec<String> = lines(GRAPHS).map(str::to_string).collect();
    compare("graph_matrix_axes", &commands);
}

/// What Stata's files show and the tests above do not measure: bars start at the end of a log scale
/// and hang from the top of a reversed one; the grid stays without the axis.
#[test]
fn bars_on_scales() {
    let (dir, mut s) = session(DATA);
    let mut svg = |command: &str| {
        s.eval(command).unwrap();
        s.eval("graph export g.svg, replace").unwrap();
        std::fs::read_to_string(dir.path().join("g.svg")).unwrap()
    };
    let bars = |svg: &str| -> Vec<(f64, f64)> {
        let bars = svg
            .split("rs-layer rs-")
            .nth(1)
            .unwrap()
            .split("</g>")
            .next();
        let number = |tag: &str, name: &str| {
            let at = tag.split_once(&format!(" {name}=\"")).unwrap().1;
            at.split('"').next().unwrap().parse::<f64>().unwrap()
        };
        let rects = bars.unwrap().split("<rect").skip(1);
        rects
            .map(|tag| (number(tag, "y"), number(tag, "height")))
            .collect()
    };
    let log = bars(&svg("twoway bar x t, yscale(log)"));
    assert_eq!(log.len(), 7);
    let foot = log[6].0 + log[6].1;
    assert!(
        log.iter()
            .all(|(y, height)| (y + height - foot).abs() < 1.5),
        "{log:?}"
    );
    // The heights are those of the logarithms.
    assert!((log[3].1 / log[6].1 - 0.5).abs() < 0.01, "{log:?}");
    for command in [
        "twoway bar x t, yscale(reverse)",
        "graph bar x, over(t) yscale(reverse)",
        "histogram x, yscale(reverse) frequency",
    ] {
        let reversed = bars(&svg(command));
        let top = reversed[0].0;
        assert!(
            reversed
                .iter()
                .all(|(y, height)| *y == top && *height >= 0.0),
            "{command}: {reversed:?}"
        );
    }
    // Across, `reverse` turns the categories around and leaves the values, which `off` hides.
    let names = |svg: &str| -> Vec<String> {
        let names = svg.split("class=\"rs-term\">").skip(1);
        let mut names: Vec<(f64, String)> = names
            .zip(
                svg.split("class=\"rs-term\"")
                    .map(|before| before.rsplit("<text").next()),
            )
            .map(|(name, tag)| {
                let y = tag.unwrap().split(" y=\"").nth(1).unwrap();
                let y = y.split('"').next().unwrap().parse().unwrap();
                (y, name.split('<').next().unwrap().to_string())
            })
            .collect();
        names.sort_by(|a, b| a.0.total_cmp(&b.0));
        names.into_iter().map(|(_, name)| name).collect()
    };
    let plain = svg("graph hbar v if _n < 4, over(u)");
    let turned = svg("graph hbar v if _n < 4, over(u) yscale(reverse)");
    assert_eq!(names(&plain), ["1", "4", "9"]);
    assert_eq!(names(&turned), ["9", "4", "1"]);
    let (mut old, new) = (bars(&plain), bars(&turned));
    old.reverse();
    let places = |bars: &[(f64, f64)]| bars.iter().map(|bar| bar.0).collect::<Vec<_>>();
    assert_eq!(places(&old), places(&new));
    // Panels with categories of their own too.
    let panels = "graph hbar v if _n < 4, over(u) by(none, missing) yscale";
    let heights = |svg: &str| bars(svg).iter().map(|bar| bar.0).collect::<Vec<_>>();
    let (mut old, new) = (
        heights(&svg(&format!("{panels}(noreverse)"))),
        heights(&svg(&format!("{panels}(reverse)"))),
    );
    assert!(
        old.len() == 3 && old[0] < old[2] && new[0] > new[2],
        "{old:?} {new:?}"
    );
    old.reverse();
    assert!(
        old.iter().zip(&new).all(|(a, b)| (a - b).abs() <= 1.0),
        "{old:?} {new:?}"
    );
    let hidden = svg("graph hbar v if _n < 4, over(u) yscale(off)");
    assert!(names(&hidden).len() == 3 && !hidden.contains("rs-xtitle"));
    // Bars on a log scale are 1 wide, or as wide as `barwidth()` says.
    let widths = |svg: &str| -> Vec<f64> {
        let marks = svg.split("rs-layer rs-").nth(1).unwrap();
        let rects = marks.split("</g>").next().unwrap().split("<rect").skip(1);
        let width = |tag: &str| {
            tag.split(" width=\"")
                .nth(1)?
                .split('"')
                .next()?
                .parse()
                .ok()
        };
        rects.map(|tag| width(tag).unwrap()).collect()
    };
    // Each plot has its own width: the wide bars do not reach 0 where the narrow ones are.
    let two = widths(&svg(
        "twoway (bar y x if x > 90, barwidth(20)) (bar y v, barwidth(.2)), xscale(log)",
    ));
    assert!(two[0] > 10.0, "{two:?}");
    for (command, least) in [
        ("twoway bar y x if x > 5, xscale(log)", 10.0),
        ("twoway bar y x if x > 5, xscale(log) barwidth(5)", 60.0),
    ] {
        let widths = widths(&svg(command));
        assert!(
            widths[0] > least && widths[0] < 2.0 * least,
            "{command}: {widths:?}"
        );
        assert!(widths[4] <= 2.0, "{command}: {widths:?}");
    }
    let on = svg("scatter y x");
    let off = svg("scatter y x, yscale(off)");
    let grid = |svg: &str| {
        let grid = svg.split("rs-grid").nth(1).unwrap();
        grid.split("</g>").next().unwrap().matches("<line").count()
    };
    assert_eq!(grid(&on), grid(&off));
    assert!(on.contains("rs-ytitle") && !off.contains("rs-ytitle"));
}

/// Places among the points do not tell how far an axis goes. In Stata 19.5 that of a variable in a
/// matrix holds its value of 30, where the other variable is missing: the points, from 2 to 7, take
/// a sixth of the cell. A single estimate on a log scale is in the middle of its axis.
#[test]
fn axes_hold_values_without_points() {
    let (dir, mut s) = session(DATA);
    let mut places = |command: &str, k: &str| {
        s.eval(command).unwrap();
        s.eval("graph export g.svg, replace").unwrap();
        let svg = std::fs::read_to_string(dir.path().join("g.svg")).unwrap();
        let circles = svg.split("<circle").skip(1);
        let place = |tag: &str| tag.split(k).nth(1)?.split('"').next()?.parse().ok();
        let places: Vec<f64> = circles.map(|tag| place(tag).unwrap()).collect();
        places
    };
    for (command, least, most) in [
        ("graph matrix a b", 40.0, 65.0),
        ("graph matrix a b if a < 30", 200.0, 320.0),
    ] {
        // The second cell has `a` across.
        let across = places(command, " cx=\"")[6..].to_vec();
        let ends = across.iter().fold((f64::MAX, f64::MIN), |ends, &x| {
            (ends.0.min(x), ends.1.max(x))
        });
        let span = ends.1 - ends.0;
        assert!(span > least && span < most, "{command}: {span}");
    }
    // Labels that are asked for are there without any value, and a single value has labels.
    for (command, label) in [
        (
            "graph matrix a none, xlabel(1 \"1st\" 20 \"2nd\", axis(2))",
            "2nd",
        ),
        ("scatter y seven, xscale(log)", "7.0"),
    ] {
        s.eval(&format!("capture generate seven = 7\n{command}"))
            .unwrap();
        s.eval("graph export g.svg, replace").unwrap();
        let svg = std::fs::read_to_string(dir.path().join("g.svg")).unwrap();
        assert!(svg.contains(&format!(">{label}</text>")), "{command}");
    }
    // A label without a place on a log axis leaves the others where they are.
    s.eval("graph matrix a none, yscale(log axis(2)) ylabel(0 \"1st\" 10 \"2nd\" 100 \"3rd\", axis(2))")
        .unwrap();
    s.eval("graph export g.svg, replace").unwrap();
    let svg = std::fs::read_to_string(dir.path().join("g.svg")).unwrap();
    let height = |label: &str| -> f64 {
        let tag = svg.split(&format!(">{label}</text>")).next().unwrap();
        let y = tag.rsplit(" y=\"").next().unwrap().split('"').next();
        y.unwrap().parse().unwrap()
    };
    assert!(!svg.contains(">1st</text>"));
    assert!(height("2nd") - height("3rd") > 50.0);
    s.eval("quietly regress a b, noconstant").unwrap();
    s.eval("coefplot, vertical noci yscale(log) ylabel(0.01 1)\ngraph export g.svg, replace")
        .unwrap();
    let svg = std::fs::read_to_string(dir.path().join("g.svg")).unwrap();
    let at = svg.split("<circle").nth(1).unwrap().split(" cy=\"").nth(1);
    let at: f64 = at.unwrap().split('"').next().unwrap().parse().unwrap();
    assert!(at > 100.0 && at < 350.0, "{at}");
}

/// Stata 19.5 with the community `addplot`: new switches are laid over the old ones.
#[test]
fn addplot_keeps_the_switches_it_does_not_name() {
    let (dir, mut s) = session(DATA);
    let mut heights = |commands: &str| {
        s.eval(&format!("{commands}\ngraph export g.svg, replace"))
            .unwrap();
        let svg = std::fs::read_to_string(dir.path().join("g.svg")).unwrap();
        let circles = svg.split("<circle").skip(1);
        let height = |tag: &str| tag.split(" cy=\"").nth(1)?.split('"').next()?.parse().ok();
        let heights: Vec<f64> = circles.map(|tag| height(tag).unwrap()).collect();
        (heights, svg.contains("rs-ytitle"))
    };
    for (old, new, both) in [
        ("log", "nolog", "nolog"),
        ("log", "reverse", "log reverse"),
        ("reverse", "log", "log reverse"),
        ("log reverse", "nolog", "reverse"),
        ("off", "on", "on"),
    ] {
        let added = format!("scatter x y, yscale({old})\naddplot: scatter v y, yscale({new})");
        let whole = format!("scatter x y, yscale({both})\naddplot: scatter v y");
        assert_eq!(heights(&added), heights(&whole), "{old}, then {new}");
    }
}
