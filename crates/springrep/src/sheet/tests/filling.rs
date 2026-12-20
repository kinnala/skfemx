use super::*;
use crate::{
    geom::{BSpline, Circle},
    numeric::integrate,
    sew::Span,
};

fn lines(points: &[Vec3]) -> Vec<Span> {
    points
        .windows(2)
        .map(|w| Span::line(w[0], w[1]).unwrap())
        .collect()
}

fn circle(frame: Frame, radius: f64, start: f64, end: f64) -> Span {
    Span::new(Curve::Circle(Circle { frame, radius }), start, end)
}

#[test]
fn flat_loops_face_the_way_they_run() {
    let (o, x, y) = (Vec3::ZERO, Vec3::X * 10.0, Vec3::Y * 10.0);
    for (a, b, normal) in [(x, y, Vec3::Z), (y, x, -Vec3::Z)] {
        let s = fill(&lines(&[o, a, a + b, b, o]), "f").unwrap();
        assert!(check::check_sheet(&s).is_empty());
        assert_eq!(s.face_count(), 1);
        let f = s.face(named(&s, &["f.filled"])[0]);
        assert!(!f.reversed);
        assert_eq!(f.surface.normal(0.0, 0.0), normal);
        close(measure::area(&s), 100.0);
    }
    let half = [
        circle(Frame::WORLD, 5.0, 0.0, PI),
        Span::line(-x * 0.5, x * 0.5).unwrap(),
    ];
    close(measure::area(&fill(&half, "f").unwrap()), 12.5 * PI);
    let disc = circle(Frame::WORLD, 5.0, 0.0, TAU);
    close(
        measure::area(&fill(std::slice::from_ref(&disc), "f").unwrap()),
        25.0 * PI,
    );
    let hole = circle(Frame::WORLD, 2.0, TAU, 0.0);
    assert!(matches!(
        fill(&[disc, hole], "f"),
        Err(Error::Unsupported(_))
    ));
}

// Integrate the cross product of the two partials of the Coons formula on the exact
// curves. The four sides run from 0 to 1, 1 to 2, 2 to 3 and 3 to 4 along the loop, and a
// side past the last span is the loop's start.
fn check_patch(spans: &[Span], knots: &[f64]) -> Brep {
    let at = |t: f64| {
        let i = knots.partition_point(|&k| k < t).saturating_sub(1);
        let Some(s) = spans.get(i) else {
            return (spans[0].start(), Vec3::ZERO);
        };
        let rate = (s.t1 - s.t0) / (knots[i + 1] - knots[i]);
        let (p, d) = s.curve.d1(s.t0 + (t - knots[i]) * rate);
        (p, d * rate)
    };
    let [a, b, c, d] = [0.0, 1.0, 2.0, 3.0].map(|t| at(t).0);
    let density = |u: f64, v: f64| {
        let (bottom, db) = at(u);
        let (right, dr) = at(1.0 + v);
        let (top, dt) = at(3.0 - u);
        let (left, dl) = at(4.0 - v);
        let du = db.lerp(-dt, v) + right - left - (b - a).lerp(c - d, v);
        let dv = (-dl).lerp(dr, u) + top - bottom - (d - a).lerp(c - b, u);
        du.cross(dv).norm()
    };
    let area = integrate(
        &mut |u| integrate(&mut |v| density(u, v), 0.0, 1.0, 1e-8),
        0.0,
        1.0,
        1e-8,
    );
    let sheet = fill(spans, "f").unwrap();
    close(measure::area(&sheet), area);
    sheet
}

#[test]
fn skew_lines_and_six_edges_of_a_box() {
    let (o, x, y, z) = (Vec3::ZERO, Vec3::X * 10.0, Vec3::Y * 10.0, Vec3::Z * 4.0);
    let corners = [o, x + z, x + y, y + z];
    let twisted = lines(&[o, x + z, x + y, y + z, o]);
    check_patch(&twisted, &[0.0, 1.0, 2.0, 3.0, 4.0]);
    let (y, z) = (Vec3::Y * 20.0, Vec3::Z * 15.0);
    let six = lines(&[o, x, x + z, x + y + z, y + z, z, o]);
    check_patch(
        &six,
        &[0.0, 10.0 / 25.0, 1.0, 2.0, 2.0 + 10.0 / 30.0, 3.0, 4.0],
    );
    let spline = BSpline::interpolate_periodic(&corners).unwrap();
    let (a, b) = spline.domain();
    let single = [Span::new(Curve::BSpline(spline), a, b)];
    for bad in [&six[..5], &[], &single] {
        assert!(matches!(fill(bad, "f"), Err(Error::InvalidInput(_))));
    }
}

#[test]
fn a_fitted_side_keeps_its_circular_edge() {
    let arc = circle(
        Frame::new(Vec3::X * 5.0, Vec3::Y, -Vec3::X).unwrap(),
        5.0,
        0.0,
        PI,
    );
    let mut spans = vec![arc.clone()];
    spans.extend(lines(&[
        Vec3::X * 10.0,
        Vec3::new(10.0, 10.0, 2.0),
        Vec3::Y * 10.0,
        Vec3::ZERO,
    ]));
    let s = check_patch(&spans, &[0.0, 1.0, 2.0, 3.0, 4.0]);
    let e = s.edge(s.edge_ids().next().unwrap());
    assert_eq!(e.range, (0.0, PI));
    assert_eq!(e.curve.as_ref(), Some(&arc.curve));
    let surface = &s.face(s.face_ids().next().unwrap()).surface;
    for i in 0..=1024 {
        let u = i as f64 / 1024.0;
        assert!(surface.eval(u, 0.0).dist(arc.curve.eval(u * PI)) <= 1e-8);
    }
    let mut three = vec![arc];
    three.extend(lines(&[
        Vec3::X * 10.0,
        Vec3::new(2.0, 8.0, 3.0),
        Vec3::ZERO,
    ]));
    check_patch(&three, &[0.0, 1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn the_cut_nearest_a_quarter_counts_all_eight_chords_either_way() {
    let length = 80.0 * (PI / 16.0).sin();
    let (o, a, b) = (Vec3::ZERO, Vec3::X * 2.0, Vec3::X * 12.0);
    for (h, knots) in [
        (4.825, [0.0, 2.0 / (2.0 + length), 1.0, 2.0, 3.0, 4.0]),
        (4.5, [0.0, 1.0, 2.0, 2.0 + 4.5 / 16.5, 3.0, 4.0]),
    ] {
        let y = Vec3::Y * h;
        for (sign, start, end) in [(1.0, 0.0, PI), (-1.0, PI, 0.0)] {
            let frame = Frame::new(Vec3::X * 7.0, Vec3::Y * sign, -Vec3::X * sign).unwrap();
            let arc = circle(frame, 5.0, start, end);
            let mut spans = vec![Span::line(o, a).unwrap(), arc];
            spans.extend(lines(&[b, b + y, y, o]));
            check_patch(&spans, &knots);
        }
    }
}
