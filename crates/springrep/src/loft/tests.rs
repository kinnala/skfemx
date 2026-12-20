use std::f64::consts::PI;

use super::*;
use crate::{geom::NurbsCurve, measure, profile::PointsInterp};

fn at_z(z: f64) -> Frame {
    Frame::WORLD.translated(Vec3::Z * z)
}

fn sec(profile: Profile, frame: Frame) -> Section {
    Section { profile, frame }
}

fn volume(b: &Brep) -> f64 {
    measure::volume(b)
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

fn square(side: f64, z: f64) -> Section {
    sec(Profile::rect(Vec2::ZERO, side, side), at_z(z))
}

#[test]
fn a_guide_crossing_sections_at_its_interior_knots() {
    let widths = [4., 6., 7., 6., 5., 4.];
    let sections: Vec<_> = widths
        .iter()
        .enumerate()
        .map(|(i, &w)| square(w, i as f64 * 5.))
        .collect();
    let points: Vec<_> = widths
        .iter()
        .enumerate()
        .map(|(i, &w)| Vec3::new(w / 2., w / 2., i as f64 * 5.))
        .collect();
    let spline =
        crate::geom::BSpline::interpolate_at(&points, &[0., 0.2, 0.4, 0.6, 0.8, 1.]).unwrap();
    let guide = Guide {
        curve: Curve::BSpline(spline.clone()),
        range: (0., 1.),
    };
    let b = loft_guided(&sections, &[guide], None, "lf").unwrap();
    for t in [0.1, 0.4, 0.5, 0.6, 0.9] {
        let p = spline.eval(t);
        for name in ["u_max", "v_max"] {
            let f = b
                .face_ids()
                .find(|&f| b.face(f).names.contains(&FaceName::new("lf", name)))
                .unwrap();
            let surface = &b.face(f).surface;
            let uv = surface.project(p);
            assert!(surface.eval(uv.x, uv.y).dist(p) < tol::LINEAR);
        }
    }
}

fn normal_ends(magnitude: f64) -> LoftOptions {
    let condition = EndCondition::Normal { magnitude };
    LoftOptions::default()
        .start(condition.clone())
        .end(condition)
}

#[test]
fn natural_loft_follows_the_given_section_parameters() {
    // A C² piecewise cubic with zero second derivative at both ends.
    let width = |t: f64| 4. + t.powi(3) - (t - 0.25).max(0.).powi(3) - (t - 0.75).max(0.).powi(3);
    let sections = [0., 0.25, 0.75, 1.].map(|t| square(width(t), 20. * t));
    let options = LoftOptions::default()
        .start(EndCondition::Natural)
        .end(EndCondition::Natural)
        .parameters(vec![2., 3., 5., 6.]);
    let b = loft_with(&sections, None, false, &options, "lf").unwrap();
    let mut sides = 0;
    for f in b.face_ids() {
        let Surface::Nurbs(s) = &b.face(f).surface else {
            continue;
        };
        sides += 1;
        let mid = s.iso_curve(true, 0.5);
        for t in [0., 0.125, 0.25, 0.5, 0.75, 0.875, 1.] {
            let p = mid.eval(t);
            assert!((p.z - 20. * t).abs() < tol::LINEAR);
            assert!((p.x.hypot(p.y) - width(t) / 2.).abs() < tol::LINEAR);
        }
        for t in [0., 1.] {
            assert!(mid.d2(t).2.norm() < tol::LINEAR);
        }
    }
    assert_eq!(sides, 4);
}

#[test]
fn section_parameters_must_span_the_smooth_loft_in_order() {
    let sections = [square(4., 0.), square(6., 5.), square(5., 10.)];
    for values in [
        vec![],
        vec![0., 1.],
        vec![0., 0., 1.],
        vec![2., 1., 0.],
        vec![0., 2., 1.],
        vec![0., f64::NAN, 1.],
        vec![0., 1., f64::INFINITY],
    ] {
        let options = LoftOptions::default().parameters(values);
        assert!(matches!(
            loft_with(&sections, None, false, &options, "lf"),
            Err(Error::InvalidInput(_))
        ));
    }
    let options = LoftOptions::default().parameters(vec![0., 1., 2.]);
    assert!(matches!(
        loft_with(&sections, None, true, &options, "lf"),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        loft_with(&sections, Some(Vec3::Z * 15.), false, &options, "lf"),
        Err(Error::InvalidInput(_))
    ));
}

/// Integrate 4s² z′ over [0, end], with s the half-width and s and z given by their coefficients.
fn square_slice_volume(s: [f64; 4], z: [f64; 4], end: f64) -> f64 {
    let mut volume = 0.0;
    for (i, a) in s.into_iter().enumerate() {
        for (j, b) in s.into_iter().enumerate() {
            for (k, c) in z.into_iter().enumerate().skip(1) {
                let power = i + j + k;
                volume += 4.0 * a * b * c * k as f64 * end.powi(power as i32) / power as f64;
            }
        }
    }
    volume
}

fn height_with_equal_end_slopes(d: f64) -> [f64; 4] {
    [0.0, d, 30.0 - 3.0 * d, 2.0 * d - 20.0]
}

#[test]
fn end_conditions_make_a_two_section_loft_leave_square() {
    let sections = [square(10.0, 0.0), square(20.0, 10.0)];
    let side_normal = |b: &Brep, p: Point3| {
        let side = FaceName::new("lf", "u_max");
        let face = b
            .face_ids()
            .find(|&f| b.face(f).names.contains(&side))
            .unwrap();
        let surface = &b.face(face).surface;
        let uv = surface.project(p);
        surface.normal(uv.x, uv.y)
    };
    let base = Vec3::new(5.0, 0.0, 0.0);
    let top = Vec3::new(10.0, 0.0, 10.0);
    let free = loft_with(&sections, None, false, &LoftOptions::default(), "lf").unwrap();
    let want = square_slice_volume([5.0, 5.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0], 1.0);
    assert!(rel(volume(&free), want) < tol::ANGULAR);
    assert!((side_normal(&free, base).z + 1.0 / 5f64.sqrt()).abs() < tol::ANGULAR);

    for magnitude in [1.0, 2.0] {
        let b = loft_with(&sections, None, false, &normal_ends(magnitude), "lf").unwrap();
        let d = magnitude * 150f64.sqrt();
        let want = square_slice_volume(
            [5.0, 0.0, 15.0, -10.0],
            height_with_equal_end_slopes(d),
            1.0,
        );
        assert!(
            rel(volume(&b), want) < tol::ANGULAR,
            "magnitude {magnitude}: {} vs {want}",
            volume(&b)
        );
        for p in [base, top] {
            assert!(side_normal(&b, p).z.abs() < tol::ANGULAR);
        }
    }
}

#[test]
fn end_conditions_leave_the_free_end_natural() {
    let start = square(10.0, 0.0);
    let end = square(20.0, 10.0);
    let options = LoftOptions::default().start(EndCondition::Normal { magnitude: 1.0 });
    let d = 150f64.sqrt();
    let z = [0.0, d, 1.5 * (10.0 - d), 0.5 * (d - 10.0)];
    for (sections, apex, half_width) in [
        (&[start.clone(), end][..], None, [5.0, 0.0, 7.5, -2.5]),
        (&[start][..], Some(Vec3::Z * 10.0), [5.0, 0.0, -7.5, 2.5]),
    ] {
        let b = loft_with(sections, apex, false, &options, "lf").unwrap();
        let want = square_slice_volume(half_width, z, 1.0);
        assert!(
            rel(volume(&b), want) < tol::ANGULAR,
            "apex {apex:?}: {} vs {want}",
            volume(&b)
        );
    }
}

#[test]
fn end_conditions_keep_the_middle_section() {
    let sections = [square(10.0, 0.0), square(20.0, 5.0), square(10.0, 10.0)];
    let b = loft_with(&sections, None, false, &normal_ends(1.0), "lf").unwrap();
    let d = 300f64.sqrt();
    // The second half mirrors the first about z = 5.
    let want = 2.0
        * square_slice_volume(
            [5.0, 0.0, 60.0, -80.0],
            height_with_equal_end_slopes(d),
            0.5,
        );
    assert!(
        rel(volume(&b), want) < tol::ANGULAR,
        "{} vs {want}",
        volume(&b)
    );
}

#[test]
fn end_conditions_count_the_holes_in_the_chord_length() {
    let sections = [
        sec(hollow_square(10.0, 5.0), at_z(0.0)),
        sec(hollow_square(20.0, 10.0), at_z(10.0)),
    ];
    let b = loft_with(&sections, None, false, &normal_ends(1.0), "lf").unwrap();
    let d = (150f64.sqrt() + 112.5f64.sqrt()) / 2.0;
    // The hole takes a quarter of every slice, with the same z(v) as the outline.
    let want = 0.75
        * square_slice_volume(
            [5.0, 0.0, 15.0, -10.0],
            height_with_equal_end_slopes(d),
            1.0,
        );
    assert!(
        rel(volume(&b), want) < tol::ANGULAR,
        "{} vs {want}",
        volume(&b)
    );
}

#[test]
fn end_conditions_refuse_ruled_sides_an_apex_end_and_bad_magnitudes() {
    let sections = [square(10.0, 0.0), square(20.0, 10.0)];
    let normal = EndCondition::Normal { magnitude: 1.0 };
    let refused = |apex, ruled, options| {
        matches!(
            loft_with(&sections, apex, ruled, &options, "lf"),
            Err(Error::InvalidInput(_))
        )
    };
    assert!(refused(
        None,
        true,
        LoftOptions::default().start(normal.clone())
    ));
    assert!(refused(
        Some(Vec3::Z * 20.0),
        false,
        LoftOptions::default().end(normal)
    ));
    for magnitude in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(refused(None, false, normal_ends(magnitude)), "{magnitude}");
    }
}

fn connected(connections: &[&[[f64; 3]]]) -> LoftOptions {
    connections
        .iter()
        .fold(LoftOptions::default(), |o, points| {
            o.connect(points.iter().map(|&[x, y, z]| Vec3::new(x, y, z)).collect())
        })
}

// A connection from the middle of the bottom square's +x edge to the middle of the top square's +y
// edge splits both edges and turns the top a quarter: the corner (5, 5) runs to (−5, 5), and each
// slice is a square of twice the corner's squared distance from the axis,
// ∫ 2(25 + (5 − 10t)²) · 10 dt = 20(25 + 25/3).
#[test]
fn a_connection_splits_an_edge_and_turns_the_sections() {
    let sections = [square(10.0, 0.0), square(10.0, 10.0)];
    let options = connected(&[&[[5.0, 0.0, 0.0], [0.0, 5.0, 10.0]]]);
    let b = loft_with(&sections, None, true, &options, "lf").unwrap();
    assert!(check::check(&b).is_empty());
    assert!(measure::edge_at(&b, Vec3::new(2.5, 2.5, 5.0)).is_some());
    let names = b.name_counts();
    assert_eq!(names["lf.side"], 5);
    assert_eq!(names["lf.u_max"], 2);
    let want = 20.0 * (25.0 + 25.0 / 3.0);
    assert!(rel(volume(&b), want) < 1e-9, "{} vs {want}", volume(&b));
}

#[test]
fn connections_fit_a_free_smooth_loft_through_three_sections() {
    let sections = [square(10.0, 0.0), square(10.0, 5.0), square(10.0, 10.0)];
    let middle = Vec3::new(-5.0, 5.0, 5.0);
    let options = LoftOptions::default().connect(vec![
        Vec3::new(5.0, 5.0, 0.0),
        middle,
        Vec3::new(-5.0, -5.0, 10.0),
    ]);
    let b = loft_with(&sections, None, false, &options, "lf").unwrap();
    assert!(check::check(&b).is_empty());
    assert!(measure::edge_at(&b, middle).is_some());
    // Each slice is a square. Its area is 100[(1 − 2t)² + 16t²(1 − t)²].
    let want = 1000.0 * (1.0 / 3.0 + 16.0 / 30.0);
    assert!(rel(volume(&b), want) < 1e-9, "{} vs {want}", volume(&b));
}

#[test]
fn a_connection_splits_a_rational_edge() {
    let mut profile = Profile::rect(Vec2::ZERO, 10.0, 10.0);
    profile.loops[0].segments[1].segment = crate::profile::Segment::Bezier {
        ctrl: vec![
            Vec2::new(5.0, -5.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(5.0, 5.0),
        ],
        weights: vec![1.0, 0.5, 1.0],
    };
    let sections = [sec(profile, at_z(0.0)), square(10.0, 10.0)];
    let options = connected(&[&[[5.0, 0.0, 0.0], [5.0, 0.0, 10.0]]]);
    let b = loft_with(&sections, None, true, &options, "lf").unwrap();
    assert!(check::check(&b).is_empty());
    assert_eq!(b.name_counts()["lf.side"], 5);
    // The rational Bézier describes a straight side with nonconstant speed.
    let want = 10.0 * 10.0 * 10.0;
    assert!(rel(volume(&b), want) < 1e-9, "{} vs {want}", volume(&b));
}

// A quarter turn with normal ends: every corner's column is √200 long, so z = 10h + √200(v − 3v² +
// 2v³) with h = 3v² − 2v³, and the slice 100((1 − h)² + h²) gives 2000/3 + (160/21)√200.
#[test]
fn connections_combine_with_end_conditions() {
    let sections = [square(10.0, 0.0), square(10.0, 10.0)];
    let options =
        normal_ends(1.0).connect(vec![Vec3::new(5.0, 5.0, 0.0), Vec3::new(5.0, -5.0, 10.0)]);
    let b = loft_with(&sections, None, false, &options, "lf").unwrap();
    assert!(check::check(&b).is_empty());
    assert!(measure::edge_at(&b, Vec3::new(5.0, 0.0, 5.0)).is_some());
    let want = 2000.0 / 3.0 + 160.0 / 21.0 * 200f64.sqrt();
    assert!(rel(volume(&b), want) < 1e-9, "{} vs {want}", volume(&b));
}

#[test]
fn a_connection_to_an_apex_takes_no_point_there() {
    let options = connected(&[&[[5.0, 0.0, 0.0]]]);
    let apex = Some(Vec3::Z * 10.0);
    let b = loft_with(&[square(10.0, 0.0)], apex, true, &options, "py").unwrap();
    assert!(check::check(&b).is_empty());
    assert_eq!(b.name_counts()["py.side"], 5);
    assert!(rel(volume(&b), 1000.0 / 3.0) < 1e-12, "{}", volume(&b));
}

#[test]
fn connections_reseat_circle_and_ellipse_seams() {
    use crate::profile::{NamedSegment, Segment};

    let w = std::f64::consts::FRAC_1_SQRT_2;
    // At physical height 10t the side is (1 − t)P(u) + tC(u), for a straight side P
    // and a rational quarter circle C. The mixed terms in Green's area integral
    // reduce by integration by parts to 20 times the mean x of C on the +x side.
    let mean_x = 5.0 + 5.0 * (PI / 4.0 - w) / (1.0 - w);
    for scale_x in [1.0, 2.0] {
        let radius = 5.0 * 2f64.sqrt();
        let profile = if scale_x == 1.0 {
            Profile::circle(Vec2::ZERO, 2.0 * radius)
        } else {
            Profile::outline(vec![NamedSegment::new(
                Segment::Ellipse {
                    center: Vec2::ZERO,
                    rotation: 0.0,
                    major: scale_x * radius,
                    minor: radius,
                    start: 0.0,
                    sweep: TAU,
                },
                "ellipse",
            )])
        };
        let bottom = Profile::rect(Vec2::ZERO, 10.0 * scale_x, 10.0);
        let sections = [
            sec(bottom, at_z(0.0)),
            sec(
                profile,
                Frame::new(Vec3::Z * 10.0, -Vec3::Z, Vec3::X).unwrap(),
            ),
        ];
        let corners = [[5.0, 5.0], [-5.0, 5.0], [-5.0, -5.0], [5.0, -5.0]];
        let options = corners
            .into_iter()
            .fold(LoftOptions::default(), |o, [x, y]| {
                let p = Vec3::new(scale_x * x, y, 0.0);
                o.connect(vec![p, p + Vec3::Z * 10.0])
            });
        let b = loft_with(&sections, None, true, &options, "lf").unwrap();
        assert!(check::check(&b).is_empty());
        assert_eq!(b.name_counts()["lf.side"], 4);
        let want = scale_x * 10.0 / 3.0 * (100.0 + 50.0 * PI + 20.0 * mean_x);
        assert!(rel(volume(&b), want) < 1e-9, "{} vs {want}", volume(&b));
    }
}

#[test]
fn a_half_turn_between_circles_is_refused() {
    let sections = [0.0, 10.0].map(|z| sec(Profile::circle(Vec2::ZERO, 10.0), at_z(z)));
    let first = vec![Vec3::new(5.0, 0.0, 0.0), Vec3::new(-5.0, 0.0, 10.0)];
    let other = vec![Vec3::new(-5.0, 0.0, 0.0), Vec3::new(5.0, 0.0, 10.0)];
    let cases = [
        (true, LoftOptions::default().connect(first.clone())),
        (false, normal_ends(1.0).connect(first.clone())),
        (false, normal_ends(1.0).connect(first).connect(other)),
    ];
    for (ruled, options) in cases {
        let got = loft_with(&sections, None, ruled, &options, "lf");
        assert!(matches!(got, Err(Error::InvalidInput(_))), "{got:?}");
    }

    // The two section planes share the x direction. A half turn cancels only that
    // direction at mid-height, collapsing the section to a line away from the seam.
    let tilted = Frame::new(
        Vec3::Z * 10.0,
        Vec3::new(0.0, 0.5, 3f64.sqrt() / 2.0),
        Vec3::X,
    )
    .unwrap();
    let a = 5.0 / 2f64.sqrt();
    let options = LoftOptions::default().connect(vec![Vec3::new(a, a, 0.0), tilted.at(-a, -a)]);
    let top = sec(Profile::circle(Vec2::ZERO, 10.0), tilted);
    let got = loft_with(&[sections[0].clone(), top], None, true, &options, "lf");
    assert!(matches!(got, Err(Error::InvalidInput(_))), "{got:?}");
}

#[test]
fn connections_refuse_bad_points_holes_and_unequal_edge_counts() {
    let squares = [square(10.0, 0.0), square(10.0, 10.0)];
    let invalid = [
        connected(&[
            &[[5.0, 5.0, 0.0], [5.0, 5.0, 10.0]],
            &[[-5.0, 5.0, 0.0], [-5.0, -5.0, 10.0]],
            &[[-5.0, -5.0, 0.0], [-5.0, 5.0, 10.0]],
        ]),
        connected(&[&[[5.0, 5.0, 0.0], [6.0, 6.0, 10.0]]]),
        connected(&[&[[5.0, 5.0, 0.0]]]),
    ];
    for options in invalid {
        let got = loft_with(&squares, None, true, &options, "lf");
        assert!(
            matches!(got, Err(Error::InvalidInput(_))),
            "{options:?}: {got:?}"
        );
    }
    let uneven_stretches = connected(&[
        &[[5.0, 5.0, 0.0], [5.0, 5.0, 10.0]],
        &[[-5.0, 5.0, 0.0], [5.0, -5.0, 10.0]],
    ]);
    let got = loft_with(&squares, None, true, &uneven_stretches, "lf");
    assert!(matches!(got, Err(Error::Unsupported(_))), "{got:?}");
    let corner = connected(&[&[[5.0, 5.0, 0.0], [5.0, 5.0, 10.0]]]);
    let circle = sec(Profile::circle(Vec2::ZERO, 10.0 * 2f64.sqrt()), at_z(10.0));
    let hollow = sec(hollow_square(10.0, 4.0), at_z(10.0));
    for sections in [
        [square(10.0, 0.0), circle],
        [square(10.0, 0.0), hollow.clone()],
    ] {
        let got = loft_with(&sections, None, true, &corner, "lf");
        assert!(matches!(got, Err(Error::Unsupported(_))), "{got:?}");
    }
    let hole_at_apex = connected(&[&[[5.0, 5.0, 10.0]]]);
    let got = loft_with(&[hollow], Some(Vec3::Z * 20.0), true, &hole_at_apex, "lf");
    assert!(matches!(got, Err(Error::Unsupported(_))), "{got:?}");
}

fn quarter_arc(radius: f64) -> LoftOptions {
    let circle = crate::geom::Circle {
        frame: Frame::WORLD,
        radius,
    };
    LoftOptions::default().along(Curve::Circle(circle), (0.0, PI / 2.0))
}

/// `profile` square to the arc of `radius` about z at angle `a`, its x axis turned `turn` from
/// pointing out from the axis toward +z.
fn on_arc(profile: &Profile, radius: f64, a: f64, turn: f64) -> Section {
    let out = Vec3::new(a.cos(), a.sin(), 0.0);
    let along = Vec3::new(-a.sin(), a.cos(), 0.0);
    let x = out * turn.cos() + Vec3::Z * turn.sin();
    sec(profile.clone(), Frame::new(out * radius, along, x).unwrap())
}

// A section square to an arc of radius R, centred on it, sweeps R dθ times its area, so a loft
// along the arc from the x axis to the y axis holds R(π/2) ∫ A dσ, σ the fraction of arc length.
fn check_arc(sections: &[Section], radius: f64, ruled: bool, mean_area: f64) {
    let b = loft_with(sections, None, ruled, &quarter_arc(radius), "lf").unwrap();
    let want = radius * PI / 2.0 * mean_area;
    let got = volume(&b);
    assert!(
        rel(got, want) < tol::ANGULAR,
        "ruled {ruled}: {got} vs {want}"
    );
}

// A circle turned 45° in the last section still lofts to the quarter torus.
#[test]
fn circles_along_an_arc_sweep_their_pappus_volume() {
    let disc = Profile::circle(Vec2::ZERO, 4.0);
    let circles = [
        on_arc(&disc, 20.0, 0.0, 0.0),
        on_arc(&disc, 20.0, PI / 2.0, PI / 4.0),
    ];
    check_arc(&circles, 20.0, false, PI * 2.0 * 2.0);
}

// A side growing from 10 to 20 gives ∫ 100(1 + σ)² dσ = 700/3, as does growing over a third
// and shrinking over the rest. Smooth through all three, the half side is 5 + aσ(1 − σ) with
// a = 45/2, and ∫ 4(5 + aσ(1 − σ))² dσ = 4(25 + 10a/6 + a²/30).
#[test]
fn squares_along_an_arc_run_by_arc_length() {
    let sq = |side: f64, a, turn| on_arc(&Profile::rect(Vec2::ZERO, side, side), 50.0, a, turn);
    let start = sq(10.0, 0.0, 0.0);
    let pair = [start.clone(), sq(20.0, PI / 2.0, PI / 2.0)];
    check_arc(&pair, 50.0, true, 700.0 / 3.0);
    let three = [start, sq(20.0, PI / 6.0, 0.0), sq(10.0, PI / 2.0, 0.0)];
    check_arc(&three, 50.0, true, 700.0 / 3.0);
    let a: f64 = 22.5;
    let mean = 4.0 * (25.0 + 10.0 * a / 6.0 + a * a / 30.0);
    check_arc(&three, 50.0, false, mean);

    let hollow = [
        on_arc(&hollow_square(10.0, 5.0), 50.0, 0.0, 0.0),
        on_arc(&hollow_square(20.0, 10.0), 50.0, PI / 2.0, PI / 2.0),
    ];
    check_arc(&hollow, 50.0, true, (1.0 - 0.5 * 0.5) * 700.0 / 3.0);
}

// The straight cubic gives the frustum h/3 · (A₀ + A₁ + √(A₀A₁)) = 7000/3 by arc length.
#[test]
fn sections_off_a_straight_cubic_loft_as_without_it() {
    let pts = [0.0, 1.0, 3.0, 10.0].map(|z| Vec3::Z * z).to_vec();
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let cubic = Curve::BSpline(crate::geom::BSpline::new(3, knots, pts).unwrap());
    let options = LoftOptions::default().along(cubic, (0.0, 1.0));
    let off = |profile: Profile, z: f64| sec(profile, at_z(z).translated(Vec3::X * 3.0));
    let frustum = [
        off(Profile::rect(Vec2::ZERO, 10.0, 10.0), 0.0),
        off(Profile::rect(Vec2::ZERO, 20.0, 20.0), 10.0),
    ];
    let b = loft_with(&frustum, None, true, &options, "lf").unwrap();
    assert!(rel(volume(&b), 7000.0 / 3.0) < tol::ANGULAR);
    assert!((measure::bbox(&b).min.x - (3.0 - 10.0)).abs() < tol::LINEAR);

    let triangle = [
        Vec2::new(-6.0, -4.0),
        Vec2::new(6.0, -4.0),
        Vec2::new(0.0, 8.0),
    ];
    let mixed = [
        frustum[0].clone(),
        off(Profile::polygon(&triangle, &["t"]), 10.0),
    ];
    let b = loft_with(&mixed, None, true, &options, "lf").unwrap();
    let want = volume(&loft(&mixed, true, "lf").unwrap());
    assert!(rel(volume(&b), want) < tol::ANGULAR);
}

// Equal sections square to a path at its ends, in the frame it carries, loft to its sweep.
#[test]
fn equal_sections_along_an_s_curve_loft_to_its_sweep() {
    let ys = [0.0, 10.0, -10.0, 0.0, 5.0];
    let pts: Vec<_> = (0..5)
        .map(|i| Vec3::new(20.0 * i as f64, ys[i], 0.0))
        .collect();
    let spline = crate::geom::BSpline::interpolate(&pts).unwrap();
    let range = spline.domain();
    let path = Curve::BSpline(spline);
    let rect = Profile::rect(Vec2::ZERO, 10.0, 2.0);
    let at = |u: f64| {
        let (p, d) = path.d1(u);
        sec(rect.clone(), Frame::new(p, d, Vec3::Z).unwrap())
    };
    let ends = [at(range.0), at(range.1)];
    let options = LoftOptions::default().along(path.clone(), range);
    let got = volume(&loft_with(&ends, None, true, &options, "lf").unwrap());
    let swept = crate::sweep::along_curve(&rect, &ends[0].frame, &path, range, 0.0, "sw").unwrap();
    let want = volume(&swept);
    assert!(rel(got, want) < tol::ANGULAR, "{got} vs {want}");
}

#[test]
fn a_loft_along_a_path_refuses_sections_it_cannot_place() {
    let disc = Profile::circle(Vec2::ZERO, 4.0);
    let at = |degrees: f64| on_arc(&disc, 20.0, degrees.to_radians(), 0.0);
    let arc = quarter_arc(20.0);
    let (path, _) = arc.path.clone().unwrap();
    let flat = sec(disc.clone(), at_z(0.0).translated(Vec3::X * 20.0));
    for (sections, options) in [
        (
            vec![at(0.0), at(90.0)],
            LoftOptions::default().along(path, (PI / 2.0, 0.0)),
        ),
        (vec![at(0.0), at(120.0), at(90.0)], arc.clone()),
        (vec![flat, at(90.0)], arc.clone()),
    ] {
        let got = loft_with(&sections, None, false, &options, "lf");
        assert!(matches!(got, Err(Error::InvalidInput(_))), "{got:?}");
    }
    let ends = [at(0.0), at(90.0)];
    let normal = arc.clone().start(EndCondition::Normal { magnitude: 1.0 });
    for (apex, options) in [(Some(Vec3::Z * 30.0), &arc), (None, &normal)] {
        let got = loft_with(&ends, apex, false, options, "lf");
        assert!(matches!(got, Err(Error::Unsupported(_))), "{got:?}");
    }
}

#[test]
fn ruled_rectangles_make_a_planar_frustum() {
    let b = loft(
        &[
            sec(Profile::rect(Vec2::ZERO, 20.0, 10.0), at_z(0.0)),
            sec(Profile::rect(Vec2::ZERO, 10.0, 6.0), at_z(4.0)),
        ],
        true,
        "lf",
    )
    .unwrap();
    assert_eq!(b.face_count(), 6);
    assert!(b.face_ids().all(|f| b.face(f).surface.kind() == "plane"));
    // Prismoid: h/6 (A0 + 4 Am + A1).
    let want = 4.0 / 6.0 * (200.0 + 4.0 * 15.0 * 8.0 + 60.0);
    assert!(rel(volume(&b), want) < 1e-12, "{}", volume(&b));
    let names = b.name_counts();
    assert_eq!(names["lf.side"], 4);
    assert_eq!(names["lf.start"], 1);
    assert_eq!(names["lf.end"], 1);
}

fn named_area(b: &Brep, name: &str) -> Vec<f64> {
    b.face_ids()
        .filter(|&f| b.face(f).names.iter().any(|n| n.to_string() == name))
        .map(|f| measure::face_area(b, f))
        .collect()
}

#[test]
fn a_side_carries_the_name_of_the_first_sections_edge() {
    let b = loft(
        &[
            sec(Profile::rect(Vec2::ZERO, 20.0, 10.0), at_z(0.0)),
            sec(Profile::rect(Vec2::ZERO, 10.0, 6.0), at_z(4.0)),
        ],
        true,
        "lf",
    )
    .unwrap();
    // Each side is a trapezoid: the two edges it joins, and a slant of the 4 mm rise and half the
    // change in the other dimension. The long sides lean 2 mm, the short ones 5 mm.
    let long = 0.5 * (20.0 + 10.0) * 20f64.sqrt();
    let short = 0.5 * (10.0 + 6.0) * 41f64.sqrt();
    for (name, want) in [
        ("lf.v_min", long),
        ("lf.v_max", long),
        ("lf.u_min", short),
        ("lf.u_max", short),
    ] {
        let got = named_area(&b, name);
        assert_eq!(got.len(), 1, "{name}");
        assert!(rel(got[0], want) < 1e-12, "{name}: {}", got[0]);
    }
}

#[test]
fn a_split_edge_gives_its_name_to_each_part() {
    let b = loft(
        &[
            sec(Profile::rect(Vec2::ZERO, 20.0, 20.0), at_z(0.0)),
            sec(Profile::circle(Vec2::ZERO, 20.0), at_z(30.0)),
        ],
        false,
        "lf",
    )
    .unwrap();
    // The circle starts on +x, which splits the square's +x edge at its middle.
    let names = b.name_counts();
    assert_eq!(names["lf.side"], 5);
    assert_eq!(names["lf.u_max"], 2);
    for whole in ["lf.u_min", "lf.v_min", "lf.v_max"] {
        assert_eq!(names[whole], 1, "{whole}");
    }
    let halves = named_area(&b, "lf.u_max");
    assert!(rel(halves[0], halves[1]) < 1e-9, "{halves:?}");
}

#[test]
fn parallel_sections_out_of_order_are_refused() {
    let circle = |r| Profile::circle(Vec2::ZERO, r);
    for zs in [[0.0, 6.0, 3.0], [0.0, 3.0, 3.0]] {
        let sections = zs.map(|z| sec(circle(10.0), at_z(z)));
        assert!(loft(&sections, false, "lf").is_err(), "{zs:?}");
    }
    let falling = [6.0, 3.0, 0.0].map(|z| sec(circle(10.0), at_z(z)));
    assert!(loft(&falling, false, "lf").is_ok());
}

#[test]
fn circles_loft_to_a_frustum() {
    let b = loft(
        &[
            sec(Profile::circle(Vec2::ZERO, 20.0), at_z(0.0)),
            sec(Profile::circle(Vec2::ZERO, 10.0), at_z(6.0)),
        ],
        false,
        "lf",
    )
    .unwrap();
    assert_eq!(b.face_count(), 3);
    let want = PI * 6.0 / 3.0 * (100.0 + 50.0 + 25.0);
    assert!(rel(volume(&b), want) < 1e-9, "{}", volume(&b));
}

#[test]
fn circle_to_square_splits_at_every_vertex_angle() {
    let b = loft(
        &[
            sec(Profile::circle(Vec2::ZERO, 20.0), at_z(0.0)),
            sec(Profile::rect(Vec2::ZERO, 20.0, 20.0), at_z(30.0)),
        ],
        false,
        "lf",
    )
    .unwrap();
    // The circle's start and the square's four corners: five sides. The circle's one edge is
    // `side`, so the sides take no second name.
    assert_eq!(b.face_count(), 7);
    let names: Vec<_> = b.name_counts().into_iter().collect();
    let want = [("lf.end", 1), ("lf.side", 5), ("lf.start", 1)].map(|(n, c)| (n.to_string(), c));
    assert_eq!(names, want);
    assert!(rel(volume(&b), 10667.102709516572) < 0.02, "{}", volume(&b));
    let bb = measure::bbox(&b);
    assert!((bb.min.x + 10.0).abs() < 1e-6 && (bb.max.z - 30.0).abs() < 1e-6);
}

/// An ellipse turned steadily along z: every z section is the same outline, so the volume is the
/// straight prism's to within the skinning's fit.
#[test]
fn twisted_sections_skin_smoothly() {
    let pts: Vec<Vec2> = (0..12)
        .map(|i| {
            let a = TAU * i as f64 / 12.0;
            Vec2::new(5.0 * a.cos() + 2.0, 3.0 * a.sin())
        })
        .collect();
    let p = Profile::points(&pts, PointsInterp::PeriodicSpline, "side").unwrap();
    let prism = volume(&crate::sweep::extrude(&p, &at_z(0.0), 10.0, "x").unwrap());
    let sections: Vec<Section> = (0..=4)
        .map(|i| {
            let z = 10.0 * i as f64 / 4.0;
            let th = 0.06 * z;
            let x = Vec3::new(th.cos(), th.sin(), 0.0);
            sec(p.clone(), Frame::new(Vec3::Z * z, Vec3::Z, x).unwrap())
        })
        .collect();
    let b = loft(&sections, false, "tw").unwrap();
    assert_eq!(b.face_count(), 3);
    assert!(rel(volume(&b), prism) < 1e-6, "{} {prism}", volume(&b));
}

/// A helical gear's tooth space, 1.4 mm across at its root, lofted through 9 sections from
/// z = -0.5 over `length`, turned `twist` rad/mm.
fn tooth_space(twist: f64, length: f64) -> Brep {
    let flank = |i: usize, s: f64| {
        let t = i as f64 / 12.0;
        let (r, a) = (21.5 - 4.5 * t, s * (0.09 - 0.05 * t * t));
        Vec2::new(r * a.cos(), r * a.sin())
    };
    let mut pts: Vec<Vec2> = (0..=12).map(|i| flank(i, -1.0)).collect();
    pts.extend((1..12).map(|i| {
        let a = -0.04 + 0.08 * i as f64 / 12.0;
        let r = 17.0 - 0.3 * (PI * i as f64 / 12.0).sin();
        Vec2::new(r * a.cos(), r * a.sin())
    }));
    pts.extend((0..=12).rev().map(|i| flank(i, 1.0)));
    let corner = 30f64.to_radians();
    let p = Profile::points(&pts, PointsInterp::Smooth { corner }, "space").unwrap();
    let sections: Vec<Section> = (0..=8)
        .map(|i| {
            let z = -0.5 + length * i as f64 / 8.0;
            let x = Vec3::new((twist * z).cos(), (twist * z).sin(), 0.0);
            sec(p.clone(), Frame::new(Vec3::Z * z, Vec3::Z, x).unwrap())
        })
        .collect();
    loft(&sections, false, "g").unwrap()
}

/// Points `off` from each face, on an `n`×`m` grid of its parameters, project back `off` away.
fn assert_projects_nearest(b: &Brep, off: f64, n: usize, m: usize) {
    for f in b.face_ids() {
        let s = &b.face(f).surface;
        for i in 0..=n {
            for j in 0..=m {
                let (u, v) = (i as f64 / n as f64, j as f64 / m as f64);
                let q = s.eval(u, v) + s.normal(u, v) * off;
                let uv = s.project(q);
                let d = s.eval(uv.x, uv.y).dist(q);
                assert!(d <= off + 1e-9, "face {f:?} at ({u}, {v}): {d}");
            }
        }
    }
}

#[test]
fn projection_finds_the_nearest_point_on_a_narrow_twisted_side() {
    // The root winds 1.4 rad round the axis, so seeds spaced along its length alone sit in other
    // points' basins.
    assert_projects_nearest(&tooth_space(0.2, 7.0), 0.01, 12, 12);
}

// A tooth space's wedge, 8.5 to 11.5 mm from the axis and 0.1 to 0.3 rad across, lofted through 9
// sections over 15.5 mm and turned 5 rad about the axis, as a helical gear's is: each section moves
// 6 mm, twice its width, from the one before. Matched by where their vertices lie in space, the
// sections paired each vertex with the next one round, and the skin came out inside out. Its
// volume is the wedge's area times the length, to the Bézier skin's departure from the helix
// between sections.
#[test]
fn sections_turned_further_than_their_width_keep_their_edges_matched() {
    let polar = [
        (8.5, 0.05),
        (8.5, -0.05),
        (9.5, -0.09),
        (10.5, -0.12),
        (11.5, -0.15),
        (11.5, 0.15),
        (10.5, 0.12),
        (9.5, 0.09),
    ];
    let pts: Vec<Vec2> = polar
        .iter()
        .map(|&(r, a): &(f64, f64)| Vec2::new(r * a.cos(), r * a.sin()))
        .collect();
    let area = 0.5 * (0..8).map(|i| pts[i].cross(pts[(i + 1) % 8])).sum::<f64>();
    let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let p = Profile::polygon(&pts, &names);
    let sections: Vec<Section> = (0..=8)
        .map(|i| {
            let z = 15.5 * i as f64 / 8.0;
            let th = 5.0 * z / 15.5;
            let x = Vec3::new(th.cos(), th.sin(), 0.0);
            sec(p.clone(), Frame::new(Vec3::Z * z, Vec3::Z, x).unwrap())
        })
        .collect();
    let b = loft(&sections, false, "g").unwrap();
    assert_eq!(b.face_count(), 10);
    let want = area * 15.5;
    assert!(rel(volume(&b), want) < 1e-4, "{}", rel(volume(&b), want));
}

// The same 20 x 10 rectangle in space, the second drawn 10 x 20 on a plane whose x is world y, or
// on one facing down the loft: matched in each section's own frame, each corner paired with the
// next one round and the 2000 mm³ prism came out a twisted 1333.33.
#[test]
fn sections_on_differently_turned_planes_match_where_they_lie() {
    for z in [Vec3::Z, -Vec3::Z] {
        for ruled in [true, false] {
            let b = loft(
                &[
                    sec(Profile::rect(Vec2::ZERO, 20.0, 10.0), at_z(0.0)),
                    sec(
                        Profile::rect(Vec2::ZERO, 10.0, 20.0),
                        Frame::new(Vec3::Z * 10.0, z, Vec3::Y).unwrap(),
                    ),
                ],
                ruled,
                "lf",
            )
            .unwrap();
            assert_eq!(b.face_count(), 6);
            assert!(
                rel(volume(&b), 2000.0) < 1e-12,
                "{z:?} {ruled} {}",
                volume(&b)
            );
        }
    }
}

#[test]
fn projection_finds_the_nearest_point_on_a_side_wound_past_a_turn() {
    // One span along the sections wound 6.6 rad: the root is about 110 mm long, so seeds a few
    // millimetres apart along it miss its basin.
    assert_projects_nearest(&tooth_space(0.6, 11.0), 1e-3, 4, 24);
}

// The quarter circle of radius 1 as a rational quadratic: a rail cut from it runs on the circle.
#[test]
fn a_rail_cut_from_a_rational_spline_stays_on_it() {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let quarter = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y],
        Some(vec![1.0, w, 1.0]),
    )
    .unwrap();
    let curve = Curve::Nurbs(Box::new(quarter));
    let r = Rail::of_curve(&curve, 0.75, 0.25).unwrap();
    assert!(r.start().dist(curve.eval(0.75)) < 1e-12);
    assert!(r.end().dist(curve.eval(0.25)) < 1e-12);
    for k in 0..=10 {
        let s = f64::from(k) / 10.0;
        let mut h = [0.0; 4];
        for (b, p) in rail::basis(r.degree, &r.knots, s).iter().zip(&r.pw) {
            for i in 0..4 {
                h[i] += b * p[i];
            }
        }
        assert!((point(h).norm() - 1.0).abs() < 1e-12, "{s}");
    }
}

fn hollow_square(outside: f64, hole: f64) -> Profile {
    let hole = Profile::rect(Vec2::ZERO, hole, hole).loops.remove(0);
    Profile::rect(Vec2::ZERO, outside, outside).with_holes([hole])
}

// A tube tapering from 24 square with a 20 square hole to 12 with an 8 hole over 40: the outside
// frustum less the hole's, each h/3 · (A₀ + A₁ + √(A₀A₁)).
#[test]
fn a_hole_is_lofted_with_its_match() {
    let b = loft(
        &[
            sec(hollow_square(24.0, 20.0), at_z(0.0)),
            sec(hollow_square(12.0, 8.0), at_z(40.0)),
        ],
        true,
        "tube",
    )
    .unwrap();
    assert_eq!(b.face_count(), 10);
    let frustum = |a: f64, c: f64| 40.0 / 3.0 * (a * a + c * c + a * c);
    let want = frustum(24.0, 12.0) - frustum(20.0, 8.0);
    assert!(rel(volume(&b), want) < 1e-12, "{}", volume(&b));
    let caps = 24.0 * 24.0 - 400.0 + 144.0 - 64.0;
    let walls = 4.0 * (18.0 + 14.0) * (40f64 * 40.0 + 36.0).sqrt();
    assert!(rel(measure::area(&b), caps + walls) < 1e-12);
}

#[test]
fn holes_are_lofted_with_the_holes_they_lie_over_whatever_order_they_are_listed_in() {
    // A 20 × 16 plate with a hole of radius 2 at (−5, 0) and one of radius 3 at (5, 0), as equal
    // sections 0, 4 and 10 up: the outline listed last in the middle section and the holes in
    // the other order in the top one. Each hole lofts with the one over it, so the loft is the
    // holed prism, (320 − 4π − 9π)·10, one piece with two tunnels.
    let hole = |x: f64, d: f64| Profile::circle(Vec2::new(x, 0.0), d).loops.remove(0);
    let outline = Profile::rect(Vec2::ZERO, 20.0, 16.0).loops.remove(0);
    let (small, big) = (hole(-5.0, 4.0), hole(5.0, 6.0));
    let listed = |loops: Vec<ProfileLoop>| Profile { loops };
    let b = loft(
        &[
            sec(
                listed(vec![outline.clone(), small.clone(), big.clone()]),
                at_z(0.0),
            ),
            sec(
                listed(vec![small.clone(), big.clone(), outline.clone()]),
                at_z(4.0),
            ),
            sec(listed(vec![outline, big, small]), at_z(10.0)),
        ],
        false,
        "plate",
    )
    .unwrap();
    assert!(crate::check::check(&b).is_empty());
    let want = (320.0 - 13.0 * PI) * 10.0;
    assert!(rel(volume(&b), want) < 1e-9, "{}", volume(&b));
    assert_eq!(measure::betti(&b), [1, 2, 0]);
}

#[test]
fn a_profile_s_outline_is_found_wherever_it_is_listed() {
    // The outline listed after its hole: normalized, it comes first, counter-clockwise, and the
    // hole after it, clockwise.
    let hole = Profile::circle(Vec2::ZERO, 2.0).loops.remove(0);
    let outline = Profile::rect(Vec2::ZERO, 10.0, 10.0).loops.remove(0);
    let p = Profile {
        loops: vec![hole, outline.clone()],
    }
    .normalized()
    .unwrap();
    assert_eq!(p.loops[0].segments.len(), outline.segments.len());
    assert!(p.loops[0].signed_area2() > 0.0);
    assert!(p.loops[1].signed_area2() < 0.0);
}

#[test]
fn sections_with_unequal_holes_are_refused() {
    let sections = [
        sec(hollow_square(24.0, 20.0), at_z(0.0)),
        sec(Profile::rect(Vec2::ZERO, 12.0, 12.0), at_z(40.0)),
    ];
    assert!(loft(&sections, true, "tube").is_err());
}

// A square to a point straight above its centre is a pyramid of four flat triangles, A·h/3; a
// circle to a point off its axis an oblique cone, its volume the same by Cavalieri.
#[test]
fn a_loft_to_a_point_closes_in_a_pyramid_or_a_cone() {
    let square = [sec(Profile::rect(Vec2::ZERO, 10.0, 10.0), at_z(0.0))];
    let b = loft_to_point(&square, Vec3::new(0.0, 0.0, 6.0), true, "py").unwrap();
    assert_eq!(b.face_count(), 5);
    assert!(b.face_ids().all(|f| b.face(f).surface.kind() == "plane"));
    assert!(rel(volume(&b), 200.0) < 1e-12, "{}", volume(&b));
    let slant = (25.0f64 + 36.0).sqrt();
    assert!(rel(measure::area(&b), 100.0 + 2.0 * 10.0 * slant) < 1e-12);

    let circle = [sec(Profile::circle(Vec2::ZERO, 10.0), at_z(0.0))];
    let b = loft_to_point(&circle, Vec3::new(3.0, 1.0, 6.0), true, "cone").unwrap();
    assert_eq!(b.face_count(), 2);
    let want = PI * 25.0 * 6.0 / 3.0;
    assert!(rel(volume(&b), want) < 1e-9, "{}", volume(&b));
}

// Two squares and an apex, smooth: the sides pass through every section and close in a point.
#[test]
fn a_smooth_loft_runs_through_its_sections_to_the_apex() {
    let sections = [
        sec(Profile::rect(Vec2::ZERO, 10.0, 10.0), at_z(0.0)),
        sec(Profile::rect(Vec2::ZERO, 12.0, 12.0), at_z(4.0)),
    ];
    let b = loft_to_point(&sections, Vec3::new(0.0, 0.0, 10.0), false, "sp").unwrap();
    assert_eq!(b.face_count(), 5);
    let bb = measure::bbox(&b);
    assert!(
        bb.max.x >= 6.0 - 1e-9 && (bb.max.z - 10.0).abs() < 1e-9,
        "{bb:?}"
    );
}

// A square 40 at z = 0 to the 28 square with its corners cut to 8√2 sides at z = 30: each side of
// the square to the side parallel to it (a trapezoid), each corner to the cut side facing it (a
// triangle). The level section at t = z/30 is the Minkowski mix (1 − t)S + tO, of area
// (1 − t)²|S| + 2t(1 − t)M + t²|O|, M = ½Σ h_S(n)·ℓ_O(n) the mixed area, so the volume is
// 30(|S| + M + |O|)/3.
#[test]
fn a_developable_loft_pairs_a_corner_with_a_side() {
    let o: Vec<Vec2> = [
        (6.0, -14.0),
        (14.0, -6.0),
        (14.0, 6.0),
        (6.0, 14.0),
        (-6.0, 14.0),
        (-14.0, 6.0),
        (-14.0, -6.0),
        (-6.0, -14.0),
    ]
    .iter()
    .map(|&(x, y)| Vec2::new(x, y))
    .collect();
    let b = loft_developable(
        &[
            sec(Profile::rect(Vec2::ZERO, 40.0, 40.0), at_z(0.0)),
            sec(Profile::polygon(&o, &["o"]), at_z(30.0)),
        ],
        "hood",
    )
    .unwrap();
    assert_eq!(b.face_count(), 10);
    assert!(b.face_ids().all(|f| b.face(f).surface.kind() == "plane"));
    let (s, oct) = (1600.0, 28.0 * 28.0 - 4.0 * 32.0);
    let mixed = 0.5 * (4.0 * 20.0 * 12.0 + 4.0 * 20.0 * 2f64.sqrt() * 8.0 * 2f64.sqrt());
    let want = 30.0 * (s + mixed + oct) / 3.0;
    assert!(rel(volume(&b), want) < 1e-12, "{}", volume(&b));
    let trapezoids = 4.0 * 0.5 * (40.0 + 12.0) * (36.0f64 + 900.0).sqrt();
    let triangles = 4.0 * 0.5 * 8.0 * 2f64.sqrt() * 1100f64.sqrt();
    let area = s + oct + trapezoids + triangles;
    assert!(
        rel(measure::area(&b), area) < 1e-12,
        "{}",
        measure::area(&b)
    );
}

// A square 40 at z = 0 to a circle of radius 15 at z = 30: each side to the circle's nearest
// point (a triangle), each corner to the quarter circle between (an oblique cone). The section at
// t is (1 − t)S + tD, of area (1 − t)²·1600 + t(1 − t)·160·15 + t²·225π.
#[test]
fn a_developable_loft_pairs_a_corner_with_an_arc() {
    let b = loft_developable(
        &[
            sec(Profile::rect(Vec2::ZERO, 40.0, 40.0), at_z(0.0)),
            sec(Profile::circle(Vec2::ZERO, 30.0), at_z(30.0)),
        ],
        "sq",
    )
    .unwrap();
    assert_eq!(b.face_count(), 10);
    let planes = b
        .face_ids()
        .filter(|&f| b.face(f).surface.kind() == "plane")
        .count();
    assert_eq!(planes, 6);
    let want = 30.0 * (1600.0 / 3.0 + 160.0 * 15.0 / 6.0 + 225.0 * PI / 3.0);
    assert!(rel(volume(&b), want) < 1e-9, "{}", volume(&b));
}

#[test]
fn a_developable_loft_refuses_a_section_that_is_not_convex() {
    let l: Vec<Vec2> = [
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 5.0),
        (5.0, 5.0),
        (5.0, 10.0),
        (0.0, 10.0),
    ]
    .iter()
    .map(|&(x, y)| Vec2::new(x, y))
    .collect();
    let sections = [
        sec(Profile::polygon(&l, &["l"]), at_z(0.0)),
        sec(Profile::rect(Vec2::new(5.0, 5.0), 10.0, 10.0), at_z(10.0)),
    ];
    assert!(loft_developable(&sections, "l").is_err());
}

/// The cubic Bézier through `ctrl` and its mirror images in the xz plane, the yz plane and both,
/// as guides over `[0, 1]`.
fn mirrored_guides(ctrl: [[f64; 3]; 4]) -> Vec<Guide> {
    [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
        .iter()
        .map(|&(sx, sy)| {
            let pts = ctrl
                .iter()
                .map(|c| Vec3::new(sx * c[0], sy * c[1], c[2]))
                .collect();
            let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
            Guide {
                curve: Curve::Nurbs(Box::new(NurbsCurve::new(3, knots, pts, None).unwrap())),
                range: (0.0, 1.0),
            }
        })
        .collect()
}

fn quadratic_guide(ctrl: [[f64; 3]; 3]) -> Guide {
    let pts = ctrl
        .into_iter()
        .map(|[x, y, z]| Vec3::new(x, y, z))
        .collect();
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    Guide {
        curve: Curve::Nurbs(Box::new(NurbsCurve::new(2, knots, pts, None).unwrap())),
        range: (0.0, 1.0),
    }
}

fn bowed(x: f64, y: f64) -> Guide {
    quadratic_guide([[x, y, 0.0], [1.6 * x, 1.6 * y, 5.0], [x, y, 10.0]])
}

// At height 10t each guided coordinate of ±5 moves out by b = 6t(1 − t).
// The slice gains 10b per corner or a triangle of area 5b at the edge middle. ∫ b dt = 1.
// A connection through the guided corner changes nothing, and a hole of 5 takes off 250.
#[test]
fn a_guide_can_move_one_corner_or_split_an_edge() {
    let sections = [square(10.0, 0.0), square(10.0, 10.0)];
    let b = loft_guided(&sections, &[bowed(5.0, 5.0)], None, "lf").unwrap();
    assert!(rel(volume(&b), 1100.0) < tol::ANGULAR);
    let b = loft_guided(&sections, &[bowed(5.0, 0.0)], None, "lf").unwrap();
    assert_eq!(b.name_counts()["lf.side"], 5);
    assert!(rel(volume(&b), 1050.0) < tol::ANGULAR);
    let connected = connected(&[&[[5.0, 5.0, 0.0], [5.0, 5.0, 10.0]]]).guide(bowed(5.0, 5.0));
    let b = loft_with(&sections, None, false, &connected, "lf").unwrap();
    assert!(rel(volume(&b), 1100.0) < tol::ANGULAR);
    let hollow = [0.0, 10.0].map(|z| sec(hollow_square(10.0, 5.0), at_z(z)));
    let b = loft_guided(&hollow, &[bowed(5.0, 5.0)], None, "lf").unwrap();
    assert!(rel(volume(&b), 1100.0 - 250.0) < tol::ANGULAR);
}

#[test]
fn a_guide_keeps_its_tangent_at_a_normal_end() {
    let sections = [
        square(10.0, 0.0),
        sec(Profile::rect(Vec2::new(10.0, 0.0), 10.0, 10.0), at_z(10.0)),
    ];
    let g = quadratic_guide([[5.0, 5.0, 0.0], [5.0, 5.0, 5.0], [15.0, 5.0, 10.0]]);
    let normal = EndCondition::Normal {
        magnitude: 1.0 / 2f64.sqrt(),
    };
    let options = LoftOptions::default().guide(g);
    // At z = 10t the guide shifts by 10t², the other corners by 15t² − 5t³.
    // The slice loses 25t²(1 − t), so the volume loses 250/12.
    let b = loft_with(
        &sections,
        None,
        false,
        &options.clone().start(normal.clone()),
        "lf",
    )
    .unwrap();
    assert!(rel(volume(&b), 1000.0 - 250.0 / 12.0) < tol::ANGULAR);
    assert!(matches!(
        loft_with(&sections, None, false, &options.end(normal), "lf"),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn guides_refuse_ruled_lofts_missed_sections_and_rational_edges() {
    let sections = [square(10.0, 0.0), square(10.0, 10.0)];
    let options = LoftOptions::default().guide(bowed(5.0, 5.0));
    assert!(matches!(
        loft_with(&sections, None, true, &options, "lf"),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        loft_guided(&sections, &[bowed(6.0, 6.0)], None, "lf"),
        Err(Error::InvalidInput(_))
    ));
    let circles = [0.0, 10.0].map(|z| sec(Profile::circle(Vec2::ZERO, 10.0), at_z(z)));
    assert!(matches!(
        loft_guided(&circles, &[bowed(5.0, 0.0)], None, "lf"),
        Err(Error::Unsupported(_))
    ));
}

// Rectangles centred on z, their corners on four mirrored cubic guides (p, q, z)(t): the volume is
// ∫ 4pq dz over t, a polynomial, 426312/175; each wall is the guide's plane curve carried across,
// its area ∫ 2q·|(p′, z′)| dt, and these guides are Pythagorean-hodograph cubics,
// |(p′, z′)| = |(q′, z′)| = 3(9 + (1 − 3t)²), so the walls are ∫ 4(p + q)·3(9 + (1 − 3t)²) dt with
// p + q = 15.2: 4·15.2·30.
#[test]
fn a_loft_along_guides_follows_them_between_its_sections() {
    let b = loft_guided(
        &[
            sec(Profile::rect(Vec2::ZERO, 24.0, 6.4), at_z(0.0)),
            sec(Profile::rect(Vec2::ZERO, 6.0, 24.4), at_z(24.0)),
        ],
        &mirrored_guides([
            [12.0, 3.2, 0.0],
            [18.0, -2.8, 8.0],
            [15.0, 0.2, 19.0],
            [3.0, 12.2, 24.0],
        ]),
        None,
        "slab",
    )
    .unwrap();
    assert_eq!(b.face_count(), 6);
    assert!(rel(volume(&b), 426312.0 / 175.0) < 1e-9, "{}", volume(&b));
    let area = 24.0 * 6.4 + 6.0 * 24.4 + 4.0 * 15.2 * 30.0;
    assert!(rel(measure::area(&b), area) < 1e-9, "{}", measure::area(&b));
}

// A square at z = 0 closing to a point at (0, 0, 24) along four ridges (g, g, z)(t): the volume is
// ∫ 4g² dz = 329832/35, and the walls' area ∫ 8g·3(9 + (1 − 3t)²) dt = 10368/5.
#[test]
fn a_loft_along_guides_closes_at_its_apex() {
    let b = loft_guided(
        &[sec(Profile::rect(Vec2::ZERO, 18.0, 18.0), at_z(0.0))],
        &mirrored_guides([
            [9.0, 9.0, 0.0],
            [15.0, 15.0, 8.0],
            [12.0, 12.0, 19.0],
            [0.0, 0.0, 24.0],
        ]),
        Some(Vec3::new(0.0, 0.0, 24.0)),
        "spire",
    )
    .unwrap();
    assert_eq!(b.face_count(), 5);
    assert!(rel(volume(&b), 329832.0 / 35.0) < 1e-9, "{}", volume(&b));
    let area = 324.0 + 10368.0 / 5.0;
    assert!(rel(measure::area(&b), area) < 1e-9, "{}", measure::area(&b));
}

// A 10 × 2 rectangle at z = 0, 10 and 20, its corners on four helices turning once over the 20:
// every level section is the same rectangle turned, so the volume is 20·20 to within the helices'
// fit, whatever the middle section adds.
#[test]
fn a_loft_along_helical_guides_twists_its_section() {
    let screw = crate::sweep::Helix {
        origin: Vec3::ZERO,
        axis: Vec3::Z,
        rise: 20.0 / TAU,
        sign: 1.0,
    };
    let corners = [(5.0, -1.0), (5.0, 1.0), (-5.0, 1.0), (-5.0, -1.0)];
    let guides: Vec<Guide> = corners
        .iter()
        .map(|&(x, y)| Guide {
            curve: screw.spiral(Vec3::new(x, y, 0.0), TAU, 0.0).unwrap(),
            range: (0.0, TAU),
        })
        .collect();
    let turned = |z: f64| {
        let a = TAU * z / 20.0;
        sec(
            Profile::rect(Vec2::ZERO, 10.0, 2.0),
            Frame::new(Vec3::Z * z, Vec3::Z, Vec3::new(a.cos(), a.sin(), 0.0)).unwrap(),
        )
    };
    for sections in [
        vec![turned(0.0), turned(20.0)],
        vec![turned(0.0), turned(10.0), turned(20.0)],
    ] {
        let b = loft_guided(&sections, &guides, None, "blade").unwrap();
        assert_eq!(b.face_count(), 6);
        assert!(rel(volume(&b), 400.0) < 1e-9, "{}", volume(&b));
    }
}

#[test]
fn a_guide_that_misses_a_vertex_is_refused() {
    let mut guides = mirrored_guides([
        [12.0, 3.2, 0.0],
        [18.0, -2.8, 8.0],
        [15.0, 0.2, 19.0],
        [3.0, 12.2, 24.0],
    ]);
    guides[0].range = (0.0, 0.9);
    let sections = [
        sec(Profile::rect(Vec2::ZERO, 24.0, 6.4), at_z(0.0)),
        sec(Profile::rect(Vec2::ZERO, 6.0, 24.4), at_z(24.0)),
    ];
    assert!(loft_guided(&sections, &guides, None, "slab").is_err());
}

// A square of side 30 − z/2 from z = 0 to 40, turned half a turn on the way, its corners on four
// conical spirals: every level is a square, so the volume is ∫ s² dz = 52000/3.
#[test]
fn a_loft_along_spiral_guides_twists_and_tapers() {
    let screw = crate::sweep::Helix {
        origin: Vec3::ZERO,
        axis: Vec3::Z,
        rise: 40.0 / PI,
        sign: 1.0,
    };
    let growth = -10.0 * 2f64.sqrt() / PI;
    let guides: Vec<Guide> = [(15.0, 15.0), (-15.0, 15.0), (-15.0, -15.0), (15.0, -15.0)]
        .iter()
        .map(|&(x, y)| Guide {
            curve: screw.spiral(Vec3::new(x, y, 0.0), PI, growth).unwrap(),
            range: (0.0, PI),
        })
        .collect();
    let sections = [
        sec(Profile::rect(Vec2::ZERO, 30.0, 30.0), at_z(0.0)),
        sec(Profile::rect(Vec2::ZERO, 10.0, 10.0), at_z(40.0)),
    ];
    let b = loft_guided(&sections, &guides, None, "tw").unwrap();
    assert_eq!(b.face_count(), 6);
    assert!(rel(volume(&b), 52000.0 / 3.0) < 1e-9, "{}", volume(&b));
}

// A hollow square duct round a quarter turn of radius 30 about z, its half-width h running 9 → 6
// and its wall 2: each corner, at (30 ± h) from the axis and z = ±h, runs on a spiral. Pappus
// over the turn: ∫ 30·16(h − 1) dθ = 1560π.
#[test]
fn a_loft_along_guides_carries_a_hole_on_its_own_guides() {
    let dh = -6.0 / PI;
    let mut guides = Vec::new();
    for wall in [0.0, 2.0] {
        for (sr, sz) in [(1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let h = 9.0 - wall;
            let screw = crate::sweep::Helix {
                origin: Vec3::ZERO,
                axis: Vec3::Z,
                rise: sz * dh,
                sign: 1.0,
            };
            let p = Vec3::new(30.0 + sr * h, 0.0, sz * h);
            guides.push(Guide {
                curve: screw.spiral(p, PI / 2.0, sr * dh).unwrap(),
                range: (0.0, PI / 2.0),
            });
        }
    }
    let sections = [
        sec(
            hollow_square(18.0, 14.0),
            Frame::new(Vec3::new(30.0, 0.0, 0.0), Vec3::Y, Vec3::X).unwrap(),
        ),
        sec(
            hollow_square(12.0, 8.0),
            Frame::new(Vec3::new(0.0, 30.0, 0.0), -Vec3::X, Vec3::Y).unwrap(),
        ),
    ];
    let b = loft_guided(&sections, &guides, None, "duct").unwrap();
    assert_eq!(b.face_count(), 10);
    assert!(rel(volume(&b), 1560.0 * PI) < 1e-9, "{}", volume(&b));
}

// Data whose second derivative jumps at the middle, as a frame carried past a cubic path's
// breakpoint does: cubics joined there follow it at fourth order, halving the spacing dividing the
// error by about 16, and stay C¹ across the join.
#[test]
fn pieces_joined_where_the_data_bends_converge_at_fourth_order() {
    use super::rail::{Across, interpolation_pieces};
    let g = |u: f64| (u - 0.5) * (u - 0.5).abs();
    let f = |u: f64| [g(u), (2.0 * u).sin(), 0.0, 1.0];
    let fit = |per: usize| {
        let n = 2 * per;
        let us: Vec<f64> = (0..=n).map(|k| k as f64 / n as f64).collect();
        let data: Vec<_> = us.iter().map(|&u| f(u)).collect();
        let a: Across = interpolation_pieces(&us, per).unwrap();
        let c = a.apply(&data);
        let err = (0..n)
            .map(|k| {
                let u = (k as f64 + 0.5) / n as f64;
                let p = a.eval(&c, u);
                (0..2).map(|i| (p[i] - f(u)[i]).abs()).fold(0.0, f64::max)
            })
            .fold(0.0, f64::max);
        // The slopes either side of the join, from the control points beside it.
        let j = per;
        let slope = |i: usize, h: f64| (c[i + 1][0] - c[i][0]) / h;
        let (left, right) = (a.knots[j + 1] - a.knots[j], a.knots[j + 4] - a.knots[j + 1]);
        (err, slope(j - 1, left), slope(j, right))
    };
    let errs: Vec<f64> = [8, 16, 32]
        .into_iter()
        .map(|per| {
            let (err, l, r) = fit(per);
            assert!((l - r).abs() < 1e-12, "slopes {l} and {r} at the join");
            err
        })
        .collect();
    for w in errs.windows(2) {
        assert!(w[0] / w[1] > 12.0, "errors {errs:?}");
    }
}
