mod filling;

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use super::*;
use crate::{
    check,
    error::Error,
    geom::{BSpline, Curve, Surface},
    loft::{Section, loft},
    math::{Frame, Vec2, Vec3},
    measure,
    pick::{concave_edges, convex_edges, faces_named},
    primitive::{block, cylinder, sphere, spindle_torus, torus},
    profile::{NamedSegment, Profile, Segment},
    sheet,
    sweep::{extrude, revolve},
    tol,
    topo::{Brep, FaceId, FaceName},
};

fn at(x: f64, y: f64, z: f64) -> Frame {
    Frame::WORLD.translated(Vec3::new(x, y, z))
}

fn named(b: &Brep, names: &[&str]) -> Vec<FaceId> {
    names
        .iter()
        .flat_map(|n| faces_named(b, n))
        .collect::<Vec<_>>()
}

fn close(got: f64, want: f64) {
    assert!(
        (got - want).abs() < 1e-7 * want.max(1.0),
        "{got} against {want}"
    );
}

/// The floor, z = 0 from (0, 0) to (10, 8), and the wall, x = 0 up to z = 10, of the block from
/// the origin to (10, 8, 10): an angle whose normals, -z and -x, point out of its crease.
fn angle() -> Brep {
    let b = block(&Frame::WORLD, Vec3::new(10.0, 8.0, 10.0), "b").unwrap();
    from_faces(&b, &named(&b, &["b.start", "b.u_min"])).unwrap()
}

#[test]
fn faces_of_a_solid_are_a_sheet_sharing_their_edges() {
    let s = angle();
    assert!(check::check_sheet(&s).is_empty());
    assert!(!check::check(&s).is_empty(), "a sheet is no solid");
    assert_eq!(s.face_count(), 2);
    // Two rectangles share one edge: 4 + 4 - 1 edges, and they are one shell.
    assert_eq!(s.edge_ids().count(), 7);
    assert_eq!(s.shell_ids().count(), 1);
    let boundary = s.edge_ids().filter(|&e| s.edge_uses(e).len() == 1).count();
    assert_eq!(boundary, 6);
}

#[test]
fn faces_apart_are_shells_apart_and_a_face_is_taken_once() {
    let b = block(&Frame::WORLD, Vec3::new(1.0, 2.0, 3.0), "b").unwrap();
    let ends = named(&b, &["b.start", "b.end"]);
    assert_eq!(from_faces(&b, &ends).unwrap().shell_ids().count(), 2);
    assert!(matches!(
        from_faces(&b, &[ends[0], ends[0]]),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(from_faces(&b, &[]), Err(Error::InvalidInput(_))));
}

fn cube(x: f64, z: f64) -> Brep {
    block(&at(x, 0.0, z), Vec3::new(10.0, 10.0, 10.0), "b").unwrap()
}

fn counts(s: &Brep) -> (usize, usize, usize) {
    (s.face_count(), s.edge_ids().count(), s.shell_ids().count())
}

#[test]
fn from_faces_of_joins_a_floor_and_a_wall_and_turns_the_wall_if_needed() {
    let base = cube(0.0, 0.0);
    let floor = named(&base, &["b.end"])[0];
    let (slabs, bar) = (2.0 * 10.0 * 10.0, 1.0 * 1.0 * 10.0);
    for (x, side, turn) in [(10.0, "b.u_min", false), (0.0, "b.u_max", true)] {
        let upper = cube(x, 10.0);
        let wall = named(&upper, &[side])[0];
        let s = from_faces_of(&[(&base, floor), (&upper, wall)], None).unwrap();
        assert_eq!(counts(&s), (2, 7, 1));
        assert_eq!(
            s.face(s.face_ids().last().unwrap()).reversed,
            upper.face(wall).reversed ^ turn
        );
        let front = thicken(&s, 1.0, 0.0, Corners::Sharp, "t").unwrap();
        close(measure::volume(&front), slabs - bar);
        if !turn {
            let back = thicken(&s, 0.0, 1.0, Corners::Sharp, "t").unwrap();
            close(measure::volume(&back), slabs + bar);
        }
    }
}

#[test]
fn from_faces_of_joins_a_disc_and_a_cylinder_into_a_cup() {
    let a = cylinder(&Frame::WORLD, 5.0, 10.0, "a").unwrap();
    let b = cylinder(&at(0.0, 0.0, 10.0), 5.0, 10.0, "b").unwrap();
    let faces = [
        (&a, named(&a, &["a.end"])[0]),
        (&b, named(&b, &["b.side"])[0]),
    ];
    let cup = from_faces_of(&faces, None).unwrap();
    let solid = thicken(&cup, 1.0, 0.0, Corners::Sharp, "t").unwrap();
    close(
        measure::volume(&solid),
        PI * (5.0 * 5.0 * 10.0 - 4.0 * 4.0 * 9.0),
    );

    let frame = Frame::new(Vec3::Z * 10.0, Vec3::Z, Vec3::Y).unwrap();
    let turned = cylinder(&frame, 5.0, 10.0, "b").unwrap();
    let side = named(&turned, &["b.side"])[0];
    let apart = from_faces_of(&[faces[0], (&turned, side)], None).unwrap();
    assert_eq!(apart.shell_ids().count(), 2);
}

#[test]
fn from_faces_of_one_body_is_from_faces() {
    let b = cube(0.0, 0.0);
    let fs = named(&b, &["b.end", "b.u_max"]);
    let s = from_faces_of(&[(&b, fs[0]), (&b, fs[1])], None).unwrap();
    assert!(s == from_faces(&b, &fs).unwrap());
}

#[test]
fn from_faces_of_joins_tops_within_tolerance() {
    let a = cube(0.0, 0.0);
    let top = named(&a, &["b.end"])[0];
    let join = |x, tolerance| from_faces_of(&[(&a, top), (&cube(x, 0.0), top)], tolerance);
    let x = 10.0 + 1e-6;
    assert_eq!(counts(&join(x, None).unwrap()), (2, 8, 2));
    let joined = join(x, Some(1e-5)).unwrap();
    assert_eq!(counts(&joined), (2, 7, 1));
    let e = joined
        .edge_ids()
        .find(|&e| joined.edge_uses(e).len() == 2)
        .unwrap();
    assert_eq!(joined.edge_tolerance(e), x - 10.0);
    for v in [joined.edge(e).start, joined.edge(e).end] {
        assert_eq!(joined.vertex_tolerance(v), x - 10.0);
    }
    let err = thicken(&joined, 1.0, 0.0, Corners::Sharp, "t").unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
}

#[test]
fn from_faces_of_refuses_no_face_a_repeat_and_three_faces_on_an_edge() {
    let (a, b, c) = (cube(0.0, 0.0), cube(10.0, 0.0), cube(0.0, 10.0));
    let top = named(&a, &["b.end"])[0];
    let side = named(&c, &["b.u_max"])[0];
    let faces = [(&a, top), (&b, top), (&c, side)];
    for fs in [&[][..], &[faces[0]; 2], &faces] {
        assert!(matches!(
            from_faces_of(fs, None),
            Err(Error::InvalidInput(_))
        ));
    }
}

#[test]
fn a_sheet_turned_over_faces_the_other_way() {
    let s = angle();
    let t = flipped(&s).unwrap();
    assert!(check::check_sheet(&t).is_empty());
    for (f, g) in s.face_ids().zip(t.face_ids()) {
        assert_ne!(s.face(f).reversed, t.face(g).reversed);
        assert_eq!(s.face(f).names, t.face(g).names);
    }
}

fn wall<'a>(s: &'a Brep, name: &str) -> &'a Surface {
    &s.face(named(s, &[name])[0]).surface
}

fn boundary(s: &Brep) -> usize {
    s.edge_ids()
        .filter(|&e| !s.edge(e).is_degenerate() && s.edge_uses(e).len() == 1)
        .count()
}

fn front(s: &Brep, p: Vec3, n: Vec3) {
    assert!(measure::normal_at(s, p, tol::LINEAR).unwrap().dist(n) < tol::ANGULAR);
}

#[test]
fn run_extruded_either_way_keeps_its_front_and_shares_the_upright() {
    let p = Vec2::new;
    let run = [
        NamedSegment::line(Vec2::ZERO, p(4.0, 0.0), "line"),
        NamedSegment::arc(p(4.0, 3.0), 3.0, -FRAC_PI_2, FRAC_PI_2, "arc"),
    ];
    for d in [5.0, -5.0] {
        let s = sheet::extrude(&run, &Frame::WORLD, d, "e").unwrap();
        assert!(matches!(wall(&s, "e.line"), Surface::Plane(_)));
        assert!(matches!(wall(&s, "e.arc"), Surface::Cylinder(_)));
        assert_eq!((s.edge_ids().count(), boundary(&s)), (7, 6));
        close(measure::area(&s), (4.0 + 3.0 * FRAC_PI_2) * 5.0);
        front(&s, Vec3::new(2.0, 0.0, d / 2.0), -Vec3::Y);
        let n = (Vec3::X - Vec3::Y) * FRAC_1_SQRT_2;
        front(&s, Vec3::new(4.0, 3.0, d / 2.0) + n * 3.0, n);
    }
}

#[test]
fn run_extruded_closed_or_parabolic() {
    let sweep = |run: &[NamedSegment], d| sheet::extrude(run, &Frame::WORLD, d, "e").unwrap();
    let circle = Profile::circle(Vec2::ZERO, 4.0);
    let s = sweep(&circle.loops[0].segments, 3.0);
    close(measure::area(&s), TAU * 2.0 * 3.0);
    let mut rect = Profile::rect(Vec2::ZERO, 10.0, 4.0);
    for n in [Vec3::X, -Vec3::X] {
        let s = sweep(&rect.loops[0].segments, 2.0);
        close(measure::area(&s), 2.0 * (10.0 + 4.0) * 2.0);
        front(&s, Vec3::new(5.0, 0.0, 1.0), n);
        rect.loops[0].reverse();
    }
    let parabola = Segment::Bezier {
        ctrl: vec![Vec2::ZERO, Vec2::new(0.5, 0.0), Vec2::new(1.0, 1.0)],
        weights: vec![1.0; 3],
    };
    let s = sweep(&[NamedSegment::new(parabola, "p")], 2.0);
    assert!(matches!(wall(&s, "e.p"), Surface::Extrusion(_)));
    // Length of (t, t²) from 0 to 1.
    let length = 5.0_f64.sqrt() / 2.0 + 2.0_f64.asinh() / 4.0;
    close(measure::area(&s), 2.0 * length);
}

fn turn(run: &[NamedSegment], angle: f64) -> Brep {
    sheet::revolve(run, &Frame::WORLD, Vec3::ZERO, Vec3::Y, angle, "r").unwrap()
}

#[test]
fn run_turned_to_make_a_wall_and_a_lid() {
    let p = Vec2::new;
    let cup = [
        NamedSegment::line(p(10.0, 0.0), p(10.0, 5.0), "wall"),
        NamedSegment::line(p(10.0, 5.0), p(0.0, 5.0), "lid"),
    ];
    for angle in [FRAC_PI_2, -FRAC_PI_2] {
        let s = turn(&cup[..1], angle);
        assert!(matches!(wall(&s, "r.wall"), Surface::Cylinder(_)));
        close(measure::area(&s), 10.0 * 5.0 * FRAC_PI_2);
        let n = (Vec3::X - Vec3::Z * angle.signum()) * FRAC_1_SQRT_2;
        front(&s, n * 10.0 + Vec3::Y * 2.5, n);
    }
    let s = turn(&cup, TAU);
    let area = TAU * 10.0 * 5.0 + PI * 10.0 * 10.0;
    close(measure::area(&s), area);
    assert_eq!(boundary(&s), 1);
    assert!(matches!(wall(&s, "r.lid"), Surface::Plane(_)));
    front(&s, Vec3::new(5.0, 5.0, 0.0), Vec3::Y);
    close(measure::area(&turn(&cup, FRAC_PI_2)), area / 4.0);
}

#[test]
fn run_of_an_arc_or_circle_turned_about_the_y_axis() {
    let p = Vec2::new;
    let arc = NamedSegment::arc(Vec2::ZERO, 5.0, 0.0, FRAC_PI_2, "dome");
    let s = turn(&[arc], TAU);
    assert!(matches!(wall(&s, "r.dome"), Surface::Sphere(_)));
    close(measure::area(&s), TAU * 5.0 * 5.0);
    let circle = Profile::circle(p(10.0, 0.0), 4.0);
    let s = turn(&circle.loops[0].segments, TAU);
    assert_eq!((s.face_count(), boundary(&s)), (1, 0));
    assert!(matches!(wall(&s, "r.side"), Surface::Torus(_)));
    close(measure::area(&s), 80.0 * PI * PI);
    let run = [NamedSegment::arc(p(2.0, 0.0), 2.0, FRAC_PI_2, PI, "touch")];
    for (angle, count) in [(FRAC_PI_2, 2), (TAU, 1)] {
        let s = turn(&run, angle);
        assert_eq!(s.face_count(), count);
        for f in s.face_ids() {
            assert!(s.face(f).names.contains(&FaceName::new("r", "touch")));
            assert!(matches!(s.face(f).surface, Surface::Torus(_)));
        }
        // Integral of x ds on the left semicircle, x = 2 + 2 cos(t), ds = 2 dt.
        close(measure::area(&s), angle * (4.0 * PI - 8.0));
    }
}

#[test]
fn run_and_motion_must_be_valid() {
    let p = Vec2::new;
    let line = |a, b| NamedSegment::line(a, b, "l");
    let (a, b, c, d) = (p(-1.0, 0.0), p(1.0, 2.0), p(-1.0, 2.0), p(1.0, 0.0));
    let sweep = |run: &[NamedSegment], h| sheet::extrude(run, &Frame::WORLD, h, "e");
    let rotate = |s, dir| sheet::revolve(&[s], &Frame::WORLD, Vec3::ZERO, dir, TAU, "r");
    for result in [
        sweep(&[], 1.0),
        sweep(&[line(a, d), line(c, b)], 1.0),
        sweep(&[line(a, d), line(d, p(0.0, 0.0))], 1.0),
        rotate(line(a, b), Vec3::Y),
        rotate(line(a, d), Vec3::X),
    ] {
        assert!(matches!(result, Err(Error::InvalidInput(_))));
    }
}

#[test]
fn offset_across_a_crease_and_a_corner() {
    let b = block(&Frame::WORLD, Vec3::new(10.0, 10.0, 10.0), "b").unwrap();
    let angle = from_faces(&b, &named(&b, &["b.end", "b.u_max"])).unwrap();
    let normal = |s, p| measure::normal_at(s, p, crate::tol::LINEAR).unwrap();
    let out = offset(&angle, 1.0, "o").unwrap();
    close(measure::area(&out), 200.0 + 10.0 * PI / 2.0);
    assert_eq!(normal(&out, Vec3::new(5.0, 5.0, 11.0)), Vec3::Z);
    let n = (Vec3::X + Vec3::Z) * FRAC_1_SQRT_2;
    close(normal(&out, Vec3::new(10.0, 5.0, 10.0) + n).dot(n), 1.0);
    let inside = offset(&angle, -1.0, "o").unwrap();
    assert_eq!(normal(&inside, Vec3::new(5.0, 5.0, 9.0)), Vec3::Z);

    let corner = from_faces(&b, &named(&b, &["b.v_max", "b.u_max", "b.end"])).unwrap();
    let out = offset(&corner, 1.0, "o").unwrap();
    close(measure::area(&out), 300.0 + 3.0 * 5.0 * PI + 4.0 * PI / 8.0);
    assert_eq!(out.face_count(), 7);
    for (f, g) in corner.face_ids().zip(out.face_ids()) {
        assert_eq!(out.face(g).names, corner.face(f).names);
    }
    assert_eq!(faces_named(&out, "o.round").len(), 4);
    let inset = offset(&corner, -1.0, "o").unwrap();
    for (s, count, area) in [(&inside, 2, 9.0 * 10.0), (&inset, 3, 9.0 * 9.0)] {
        assert_eq!(s.face_count(), count);
        for f in s.face_ids() {
            close(measure::face_area(s, f), area);
        }
    }
}

#[test]
fn an_outward_offset_of_a_closed_cone_caps_its_apex() {
    // The side's normal rises at s = R/L. The parallel side ends at z = H + ds, and a spherical
    // cap of height d(1 − s) closes the tip. The base round turns from -z to the side's normal.
    let (r, h, d) = (5.5_f64, 6.0, 0.4);
    let l = r.hypot(h);
    let s = r / l;
    let c = crate::primitive::cone(&Frame::WORLD, r, 0.0, h, "c").unwrap();
    let closed = from_faces(&c, &c.face_ids().collect::<Vec<_>>()).unwrap();
    let out = offset(&closed, d, "o").unwrap();
    assert!(check::check_sheet(&out).is_empty());
    assert_eq!(boundary(&out), 0);
    close(measure::bbox(&out).max.z, h + d);
    let base = PI * r * r;
    let side = PI * (r * l + 2.0 * d * h);
    let round = TAU * d * (r * (-s).acos() + d * (1.0 + s));
    let cap = TAU * d * d * (1.0 - s);
    close(measure::area(&out), base + side + round + cap);
}

#[test]
fn an_outward_offset_of_a_cone_joined_from_halves_caps_its_apex() {
    // Each half turned from its own side of the axis, so their frames differ.
    let half = |x: Vec3| {
        let profile = Profile::polygon(
            &[Vec2::ZERO, Vec2::new(5.5, 0.0), Vec2::new(0.0, 6.0)],
            &["bottom", "side", "axis"],
        );
        let plane = Frame::new(Vec3::ZERO, x.cross(Vec3::Z), x).unwrap();
        revolve(&profile, &plane, Vec3::ZERO, Vec3::Z, PI, "c").unwrap()
    };
    let (a, b) = (half(Vec3::X), half(-Vec3::X));
    let faces: Vec<_> = [&a, &b]
        .into_iter()
        .flat_map(|h| named(h, &["c.side"]).into_iter().map(move |f| (h, f)))
        .collect();
    let sheet = from_faces_of(&faces, None).unwrap();
    let out = offset(&sheet, 0.4, "o").unwrap();
    assert!(check::check_sheet(&out).is_empty());
    close(measure::bbox(&out).max.z, 6.4);
}

#[test]
fn an_hourglass_meeting_at_one_apex_is_offset_without_a_cap() {
    // Two nappes of one double cone, each from radius 2 to the apex over 3. Moved d out along
    // (3, 2)/L, each runs from radius 2 + 3d/L at its rim to 13d/3L where the two meet.
    let p = Vec2::new;
    let run = [
        NamedSegment::line(p(2.0, 0.0), p(0.0, 3.0), "bottom"),
        NamedSegment::line(p(0.0, 3.0), p(2.0, 6.0), "top"),
    ];
    let plane = Frame::new(Vec3::ZERO, -Vec3::Y, Vec3::X).unwrap();
    let hourglass = sheet::revolve(&run, &plane, Vec3::ZERO, Vec3::Z, TAU, "h").unwrap();
    let (d, l) = (0.4, 13f64.sqrt());
    let (outer, inner) = (2.0 + 3.0 * d / l, 13.0 * d / (3.0 * l));
    let out = offset(&hourglass, d, "o").unwrap();
    assert_eq!(boundary(&out), 2);
    let slant = (outer - inner) * l / 2.0;
    close(measure::area(&out), 2.0 * PI * (outer + inner) * slant);
    assert!(thicken(&hourglass, d, 0.0, Corners::Sharp, "t").is_ok());
}

#[test]
fn a_cone_too_flat_to_open_at_its_apex_still_offsets() {
    // The moved side ends 5e-8 from the axis, within the tolerance: no cap is needed.
    let c = crate::primitive::cone(&Frame::WORLD, 10.0, 0.0, 1e-3, "c").unwrap();
    let side = from_faces(&c, &named(&c, &["c.side"])).unwrap();
    let out = offset(&side, 5e-4, "o").unwrap();
    assert!(check::check_sheet(&out).is_empty());
    let out = thicken(&side, 5e-4, 0.0, Corners::Rounded, "t").unwrap();
    assert!(check::check(&out).is_empty());
}

#[test]
fn a_sharp_thicken_over_a_cones_apex_is_refused() {
    // Sharp, the moved side would run on past the apex to a point of its own.
    let c = crate::primitive::cone(&Frame::WORLD, 5.5, 0.0, 6.0, "c").unwrap();
    let side = from_faces(&c, &named(&c, &["c.side"])).unwrap();
    assert!(matches!(
        thicken(&side, 0.4, 0.0, Corners::Sharp, "t"),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn a_sharp_thicken_into_a_closed_cone_shrinks_it_about_its_inscribed_sphere() {
    // The base and side both touch the inscribed sphere, so moving them in by d scales the cone
    // about its centre by (ρ − d)/ρ.
    let (r, h, d) = (5.5_f64, 6.0, 0.4);
    let rho = r * h / (r + r.hypot(h));
    let c = crate::primitive::cone(&Frame::WORLD, r, 0.0, h, "c").unwrap();
    let closed = from_faces(&c, &c.face_ids().collect::<Vec<_>>()).unwrap();
    let out = thicken(&closed, 0.0, d, Corners::Sharp, "t").unwrap();
    assert!(check::check(&out).is_empty());
    let (volume, k) = (PI * r * r * h / 3.0, (rho - d) / rho);
    close(measure::volume(&out), volume * (1.0 - k.powi(3)));
}

#[test]
fn an_open_pencil_offset_out_closes_over_its_tip() {
    let p = Vec2::new;
    let plane = Frame::new(Vec3::ZERO, -Vec3::Y, Vec3::X).unwrap();
    let run = [
        NamedSegment::line(p(2.0, 0.0), p(2.0, 4.0), "side"),
        NamedSegment::line(p(2.0, 4.0), p(0.0, 7.0), "tip"),
    ];
    let pencil = sheet::revolve(&run, &plane, Vec3::ZERO, Vec3::Z, TAU, "p").unwrap();
    let d = 0.4;
    let out = offset(&pencil, d, "o").unwrap();
    assert_eq!(boundary(&out), 1);
    assert!(check::check_sheet(&out).is_empty());
    close(measure::bbox(&out).max.z, 7.0 + d);
    // The cylinder, the arc of the shoulder turned, the cone moved out along its normal, and the
    // ball's cap above that cone's top circle.
    let a = (2.0f64 / 3.0).atan();
    let r = d * a.cos();
    close(
        measure::area(&out),
        TAU * (2.0 + d) * 4.0
            + TAU * d * (2.0 * a + d * a.sin())
            + PI * (r + 2.0 + r) * 13.0f64.sqrt()
            + TAU * d * d * (1.0 - a.sin()),
    );
}

#[test]
fn offset_joins_moved_faces_on_one_surface() {
    let (a, b) = (5.0, 3.0);
    let arc = |start, sweep, name| {
        let ellipse = Segment::Ellipse {
            center: Vec2::ZERO,
            rotation: 0.0,
            major: a,
            minor: b,
            start,
            sweep,
        };
        NamedSegment::new(ellipse, name)
    };
    let drum = |arcs: Vec<NamedSegment>, holes: &[(f64, f64)]| {
        let holes = holes
            .iter()
            .flat_map(|&(x, y)| Profile::named_circle(Vec2::new(x, y), 0.9, "k").loops);
        extrude(
            &Profile::outline(arcs).with_holes(holes),
            &Frame::WORLD,
            10.0,
            "e",
        )
        .unwrap()
    };
    let halves = || vec![arc(0.0, PI, "h1"), arc(PI, PI, "h2")];
    let walls = |b: &Brep, names: &[&str]| from_faces(b, &named(b, names)).unwrap();
    let side = walls(&drum(halves(), &[]), &["e.h1"]);
    let mut speed = |t: f64| Vec2::new(a * t.sin(), b * t.cos()).norm();
    let perimeter = crate::numeric::integrate(&mut speed, 0.0, TAU, 1e-13);
    for d in [1.0, -1.0] {
        let out = offset(&side, d, "o").unwrap();
        close(measure::area(&out), 10.0 * (perimeter + TAU * d));
        assert_eq!(faces_named(&out, "e.h2").len(), 1);
    }

    // Two holes beside h2 cut pieces of h2 alone from the halves' one slab; a hole beside a
    // short arc h3 takes all of h3's.
    let holed = drum(halves(), &[(-2.0, -1.35), (2.0, -1.35)]);
    let out = offset(&walls(&holed, &["e.h1", "e.end", "e.k"]), -1.0, "o").unwrap();
    let h1 = out
        .face_ids()
        .filter(|&g| out.face(g).names.iter().any(|n| n.face == "h1"));
    assert_eq!(h1.count(), 1);
    let arcs = vec![
        arc(0.0, PI - 0.2, "h1"),
        arc(PI - 0.2, 0.4, "h3"),
        arc(PI + 0.2, PI - 0.2, "h2"),
    ];
    let holed = drum(arcs, &[(-3.5, 0.0)]);
    let lost = offset(&walls(&holed, &["e.h1", "e.end", "e.k"]), -1.0, "o");
    assert!(matches!(lost, Err(Error::InvalidInput(_))));

    // Faces a and b of a box's side on one plane, moved in with the wall c beside b and the
    // end: b keeps a corner joined to a's face, though its middle and the middle of the edge
    // they share are cut away.
    let corners = [(0, 0), (14, 0), (14, 10), (10, 10), (0, 10)];
    let corners = corners.map(|(x, y)| Vec2::new(x as f64, y as f64));
    let prism = Profile::polygon(&corners, &["s", "c", "b", "a", "s"]);
    let prism = extrude(&prism, &Frame::WORLD, 5.0, "l").unwrap();
    let sheet = from_faces(&prism, &named(&prism, &["l.a", "l.c", "l.end"])).unwrap();
    let out = offset(&sheet, -3.0, "o").unwrap();
    close(measure::area(&out), (11.0 + 7.0) * (5.0 - 3.0) + 11.0 * 7.0);
    assert_eq!(faces_named(&out, "l.b").len(), 1);
}

#[test]
fn offset_keeps_tangent_walls_joined() {
    let p = Vec2::new;
    let profile = Profile::outline(vec![
        NamedSegment::line(Vec2::ZERO, p(10.0, 0.0), "bottom"),
        NamedSegment::line(p(10.0, 0.0), p(10.0, 8.0), "right"),
        NamedSegment::arc(p(8.0, 8.0), 2.0, 0.0, PI / 2.0, "arc"),
        NamedSegment::line(p(8.0, 10.0), p(0.0, 10.0), "top"),
        NamedSegment::line(p(0.0, 10.0), Vec2::ZERO, "left"),
    ]);
    let b = extrude(&profile, &Frame::WORLD, 5.0, "b").unwrap();
    let walls = from_faces(&b, &named(&b, &["b.right", "b.arc", "b.top"])).unwrap();
    let out = offset(&walls, 1.0, "o").unwrap();
    assert_eq!(out.shell_ids().count(), 1);
    assert!(faces_named(&out, "o.round").is_empty());
    close(measure::area(&out), 5.0 * (2.0 * 8.0 + 3.0 * PI / 2.0));
}

#[test]
fn offset_of_loft_walls_with_straight_spline_creases() {
    let sections = [0.0, 5.0, 10.0]
        .map(|z| Section::new(Profile::rect(Vec2::ZERO, 10.0, 10.0), at(0.0, 0.0, z)));
    let b = loft(&sections, false, "b").unwrap();
    let walls = from_faces(&b, &named(&b, &["b.side"])).unwrap();
    let out = offset(&walls, 1.0, "o").unwrap();
    close(measure::area(&out), 4.0 * 100.0 + TAU * 10.0);
}

#[test]
fn offsets_on_both_sides_of_a_tight_natural_loft() {
    use crate::loft::{EndCondition, LoftOptions, loft_with};
    let sections = [(0., 0.), (90., 30.), (0., 60.)]
        .map(|(y, z)| Section::new(Profile::rect(Vec2::new(0., y), 10., 10.), at(0., 0., z)));
    let options = LoftOptions::default()
        .start(EndCondition::Natural)
        .end(EndCondition::Natural);
    let body = loft_with(&sections, None, false, &options, "l").unwrap();
    let side = from_faces(&body, &named(&body, &["l.v_min"])).unwrap();
    // The natural cubic on the first half, t = z/30, has y''(0) = 0
    // and y'(1) = 0 by symmetry. The other half is its reflection.
    // The tightest bend at z = 30 has radius 30²/270 = 10/3.
    for d in [-2., 0.3] {
        let moved = offset(&side, d, "s").unwrap();
        assert!(check::check_sheet(&moved).is_empty());
        assert_eq!(moved.face_count(), 1);
        let surface = &moved.face(moved.face_ids().next().unwrap()).surface;
        for i in 0..=1000 {
            let v = f64::from(i) / 1000.;
            let t = 2. * v.min(1. - v);
            let y = 45. * (3. * t - t.powi(3)) - 5.;
            let slope = 4.5 * (1. - t * t) * (0.5 - v).signum();
            let n = Vec3::new(0., -1., slope).unit().unwrap();
            for u in [0., 0.37, 1.] {
                let want = Vec3::new(10. * u - 5., y, 60. * v) + n * d;
                assert!(
                    surface.eval(u, v).dist(want) < tol::LINEAR,
                    "{d} at {u}, {v}"
                );
            }
        }
    }
    assert!(
        matches!(offset(&side,4.,"s"),Err(Error::Unsupported(why)) if why.contains("radius of curvature"))
    );
}

#[test]
fn a_parabolic_loft_offset_stays_compact_in_both_directions() {
    use crate::loft::{EndCondition, LoftOptions, loft_with};
    // y = x²/60, carried sideways by a natural cubic g(z) through
    // (0,0), (15,10), (30,0). The wall is a bicubic with two spans.
    let curve = BSpline::new(
        3,
        vec![0., 0., 0., 0., 1., 1., 1., 1.],
        vec![
            Vec3::ZERO,
            Vec3::new(10., 0., 0.),
            Vec3::new(20., 5., 0.),
            Vec3::new(30., 15., 0.),
        ],
    )
    .unwrap();
    let profile = Profile::outline(vec![
        NamedSegment::new(
            Segment::Spline {
                curve,
                reversed: false,
            },
            "curve",
        ),
        NamedSegment::line(Vec2::new(30., 15.), Vec2::new(0., 15.), "a"),
        NamedSegment::line(Vec2::new(0., 15.), Vec2::ZERO, "b"),
    ]);
    let sections =
        [(0., 0.), (10., 15.), (0., 30.)].map(|(y, z)| Section::new(profile.clone(), at(0., y, z)));
    let options = LoftOptions::default()
        .start(EndCondition::Natural)
        .end(EndCondition::Natural);
    let body = loft_with(&sections, None, false, &options, "l").unwrap();
    let side = from_faces(&body, &named(&body, &["l.curve"])).unwrap();
    let moved = offset(&side, 1., "o").unwrap();
    assert!(check::check_sheet(&moved).is_empty());
    let Surface::Nurbs(net) = &moved.face(moved.face_ids().next().unwrap()).surface else {
        panic!("expected a fitted offset")
    };
    // Allow a generous grid for each of the two smooth patches.
    assert!(
        net.control_points().len() < 2 * 32 * 32,
        "{:?}",
        net.counts()
    );
    for i in 0..=160 {
        let v = f64::from(i) / 160.;
        let t = 2. * v.min(1. - v);
        let g = 5. * (3. * t - t.powi(3));
        let slope = (1. - t * t) * (0.5 - v).signum();
        for j in 0..=160 {
            let u = f64::from(j) / 160.;
            let p = Vec3::new(30. * u, 15. * u * u + g, 30. * v);
            let normal = Vec3::new(u, -1., slope).unit().unwrap();
            assert!(net.eval(u, v).dist(p + normal) < tol::LINEAR, "{u}, {v}");
        }
    }
}

#[test]
fn a_loft_offset_keeps_both_edge_derivatives_at_a_curvature_jump() {
    use crate::loft::{EndCondition, LoftOptions, loft_with};
    // At x = 3 the section changes from a straight line to y = 4(x-3)²/9.
    // The tangent agrees but the offset's speed changes there. Moving
    // the middle section sideways makes the normal vary along both axes.
    let ctrl = [
        (0., 0.),
        (1., 0.),
        (2., 0.),
        (4., 0.),
        (5., 4. / 3.),
        (6., 4.),
    ]
    .map(|(x, y)| Vec3::new(x, y, 0.))
    .to_vec();
    let curve = BSpline::new(3, vec![0., 0., 0., 0., 0.5, 0.5, 1., 1., 1., 1.], ctrl).unwrap();
    let p = Profile::outline(vec![
        NamedSegment::new(
            Segment::Spline {
                curve,
                reversed: false,
            },
            "curve",
        ),
        NamedSegment::line(Vec2::new(6., 4.), Vec2::new(0., 4.), "a"),
        NamedSegment::line(Vec2::new(0., 4.), Vec2::ZERO, "b"),
    ]);
    let sections =
        [(0., 0.), (3., 10.), (0., 20.)].map(|(y, z)| Section::new(p.clone(), at(0., y, z)));
    let opts = LoftOptions::default()
        .start(EndCondition::Natural)
        .end(EndCondition::Natural);
    let body = loft_with(&sections, None, false, &opts, "l").unwrap();
    let side = from_faces(&body, &named(&body, &["l.curve"])).unwrap();
    for d in [-0.1, -0.5, 0.3] {
        let moved = offset(&side, d, "s").unwrap();
        assert!(check::check_sheet(&moved).is_empty());
        let face = moved.face(moved.face_ids().next().unwrap());
        // For y = f(x) + g(z) the outward normal is (f', -1, g') normalized.
        for i in 0..=100 {
            let v = f64::from(i) / 100.;
            let t = 2. * v.min(1. - v);
            let g = 1.5 * (3. * t - t.powi(3));
            let dg = 0.45 * (1. - t * t) * (0.5 - v).signum();
            for j in 0..=100 {
                let u = f64::from(j) / 100.;
                let x = 6. * u;
                let w = (x - 3.).max(0.);
                let n = Vec3::new(8. * w / 9., -1., dg).unit().unwrap();
                let want = Vec3::new(x, 4. * w * w / 9. + g, 20. * v) + n * d;
                assert!(
                    face.surface.eval(u, v).dist(want) < tol::LINEAR,
                    "{d} at {u}, {v}"
                );
            }
        }
    }
}

#[test]
fn a_torus_offset_past_its_axis_keeps_its_outer_part() {
    let (major, minor) = (2.1, 2.0);
    let ring = torus(&Frame::WORLD, major, minor, "ring").unwrap();
    let sheet = from_faces(&ring, &named(&ring, &["ring.tube"])).unwrap();
    for d in [0.5, 2.0] {
        let out = offset(&sheet, d, "o").unwrap();
        // The circle of radius a about (R, 0) where ρ ≥ 0, turned about the axis:
        // 2π a ∫ (R + a cos v) dv over |v| ≤ acos(−R / a).
        let a = minor + d;
        let v = (-major / a).acos();
        assert_eq!(out.face_count(), 1);
        close(
            measure::area(&out),
            4.0 * PI * a * (major * v + a * v.sin()),
        );
    }
}

#[test]
fn offset_refuses_a_lost_face_and_bad_inputs() {
    let b = block(&Frame::WORLD, Vec3::new(10.0, 10.0, 0.5), "b").unwrap();
    let s = from_faces(&b, &named(&b, &["b.end", "b.u_max"])).unwrap();
    for d in [-1.0, 0.0, 1e-9, f64::NAN, f64::INFINITY] {
        assert!(matches!(offset(&s, d, "o"), Err(Error::InvalidInput(_))));
    }
    assert!(matches!(offset(&b, 1.0, "o"), Err(Error::InvalidInput(_))));
    let c = cylinder(&Frame::WORLD, 5.0, 10.0, "c").unwrap();
    let wall = from_faces(&c, &named(&c, &["c.side"])).unwrap();
    assert!(matches!(
        offset(&wall, -5.0, "o"),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn a_rectangle_thickened_is_a_box() {
    let b = block(&at(0.0, 0.0, -1.0), Vec3::new(10.0, 8.0, 1.0), "p").unwrap();
    let sheet = from_faces(&b, &named(&b, &["p.end"])).unwrap();
    let out = thicken(&sheet, 2.0, 0.0, Corners::Sharp, "t").unwrap();
    close(measure::volume(&out), 160.0);
    close(measure::area(&out), 2.0 * 80.0 + 2.0 * 18.0 * 2.0);
    // The sheet and its moved copy keep its name; the four walls are the thicken's sides.
    let side = FaceName::new("t", "side");
    let walls = out
        .face_ids()
        .filter(|&f| out.face(f).names.contains(&side))
        .count();
    assert_eq!(walls, 4);
    assert_eq!(faces_named(&out, "p.end").len(), 2);
}

#[test]
fn an_angle_thickened_outside_inside_and_rounded() {
    // Each arm 10 × 8 × 1; outside, the corner square 1 × 1 × 8 joins them; inside they overlap
    // in it; rounded, the quarter cylinder of radius 1 and length 8 joins them.
    let s = angle();
    let out = thicken(&s, 1.0, 0.0, Corners::Sharp, "t").unwrap();
    close(measure::volume(&out), 168.0);
    let inside = thicken(&s, 0.0, 1.0, Corners::Sharp, "t").unwrap();
    close(measure::volume(&inside), 152.0);
    // Past the far end of the other arm, each arm's slab 10 × 12 × 8 runs on: they overlap in the
    // 10 × 10 × 8 between the arms.
    let deep = thicken(&s, 0.0, 12.0, Corners::Sharp, "t").unwrap();
    assert!(check::check(&deep).is_empty());
    close(measure::volume(&deep), 2.0 * 960.0 - 800.0);
    let round = thicken(&s, 1.0, 0.0, Corners::Rounded, "t").unwrap();
    close(measure::volume(&round), 160.0 + 8.0 * PI / 4.0);
}

#[test]
fn a_sheet_named_under_the_feature_sheet_thickens_as_any_other() {
    let (side, height, t) = (10.0, 4.0, 1.0);
    let p = Vec2::new;
    let profile = Profile::outline(vec![
        NamedSegment::line(p(0.0, 0.0), p(side, 0.0), "1"),
        NamedSegment::line(p(side, 0.0), p(side, side), "0"),
        NamedSegment::line(p(side, side), p(0.0, side), "back"),
        NamedSegment::line(p(0.0, side), p(0.0, 0.0), "left"),
    ]);
    let b = extrude(&profile, &Frame::WORLD, height, "#sheet").unwrap();
    let s = from_faces(&b, &named(&b, &["#sheet.1", "#sheet.0"])).unwrap();
    // The faces at y = 0 and x = 10 moved out: two slabs joined by a square (sharp, 8 faces) or a
    // quarter cylinder (rounded, 9 faces).
    let sharp = (side + side + t) * height * t;
    let round = (side + side) * height * t + height * PI * t * t / 4.0;
    for (corners, want, faces) in [(Corners::Sharp, sharp, 8), (Corners::Rounded, round, 9)] {
        for feature in ["t", "#sheet"] {
            let out = thicken(&s, t, 0.0, corners, feature).unwrap();
            close(measure::volume(&out), want);
            assert_eq!(out.face_count(), faces);
            let (at_y, at_x) = (faces_named(&out, "#sheet.1"), faces_named(&out, "#sheet.0"));
            assert_eq!((at_y.len(), at_x.len()), (2, 2));
            let centroid = |f| measure::face_centroid(&out, f);
            assert!(at_y.iter().all(|&f| centroid(f).y <= 1e-9));
            assert!(at_x.iter().all(|&f| centroid(f).x >= side - 1e-9));
            assert!(!faces_named(&out, &format!("{feature}.side")).is_empty());
        }
    }
}

#[test]
fn an_open_box_thickened_out_rounded_is_the_cube_grown_below_its_top() {
    // Steiner's formula over five faces, eight edges and four corners: 5a²t + 8·(π/4)t²a +
    // 4·(π/6)t³.
    let (a, t) = (4.0, 1.0);
    let cube = block(&Frame::WORLD, Vec3::new(a, a, a), "c").unwrap();
    let names = ["c.start", "c.u_min", "c.u_max", "c.v_min", "c.v_max"];
    let tray = from_faces(&cube, &named(&cube, &names)).unwrap();
    let out = thicken(&tray, t, 0.0, Corners::Rounded, "t").unwrap();
    let want = 5.0 * a * a * t + 2.0 * PI * t * t * a + 2.0 * PI * t.powi(3) / 3.0;
    close(measure::volume(&out), want);
    // Into the cube, sharp: the cube less the box (a − 2t)² × (a − t).
    let inward = thicken(&tray, 0.0, t, Corners::Sharp, "t").unwrap();
    close(
        measure::volume(&inward),
        a.powi(3) - (a - 2.0 * t).powi(2) * (a - t),
    );
}

#[test]
fn a_rounded_thicken_of_a_smooth_loft_reads_straight_spline_creases() {
    let sections = [0.0, 5.0, 10.0]
        .map(|z| Section::new(Profile::rect(Vec2::ZERO, 10.0, 10.0), at(0.0, 0.0, z)));
    let b = loft(&sections, false, "box").unwrap();
    let bottom = faces_named(&b, "box.start");
    let faces: Vec<_> = b.face_ids().filter(|f| !bottom.contains(f)).collect();
    let open = from_faces(&b, &faces).unwrap();
    let out = thicken(&open, 1.0, 0.0, Corners::Rounded, "t").unwrap();
    // Five slabs, eight quarter cylinders and four eighths of a unit ball.
    let want = 500.0 + 20.0 * PI + 2.0 * PI / 3.0;
    close(measure::volume(&out), want);
}

#[test]
fn a_rounded_thicken_of_a_cylinder_reads_circular_spline_creases() {
    let points = [
        Vec2::new(5.0, 0.0),
        Vec2::new(0.0, 5.0),
        Vec2::new(-5.0, 0.0),
        Vec2::new(0.0, -5.0),
    ];
    let profile = Profile::outline(
        (0..4)
            .map(|i| {
                let (a, b) = (points[i], points[(i + 1) % 4]);
                NamedSegment::new(
                    Segment::Bezier {
                        ctrl: vec![a, a + b, b],
                        weights: vec![1.0, FRAC_1_SQRT_2, 1.0],
                    },
                    "rim",
                )
            })
            .collect(),
    );
    let b = extrude(&profile, &Frame::WORLD, 10.0, "can").unwrap();
    let bottom = faces_named(&b, "can.start");
    let faces: Vec<_> = b.face_ids().filter(|f| !bottom.contains(f)).collect();
    let open = from_faces(&b, &faces).unwrap();
    let out = thicken(&open, 1.0, 0.0, Corners::Rounded, "t").unwrap();
    // Top and wall slabs, plus the quarter disc turned at radius 5. By Pappus the disc's
    // centroid travels 2π(5 + 4/(3π)), so the round adds 5π²/2 + 2π/3.
    let want = 135.0 * PI + 5.0 * PI * PI / 2.0 + 2.0 * PI / 3.0;
    close(measure::volume(&out), want);
}

fn round_areas(solid: &Brep) -> Vec<f64> {
    faces_named(solid, "t.round")
        .into_iter()
        .filter(|&f| matches!(solid.face(f).surface, Surface::Nurbs(_)))
        .map(|f| measure::face_area(solid, f))
        .collect()
}

fn half_ellipse_sheet(chord: bool) -> (Brep, f64, f64) {
    let (a, b, h) = (4.0, 2.0, 5.0);
    let profile = Profile::outline(vec![
        NamedSegment::new(
            Segment::Ellipse {
                center: Vec2::ZERO,
                rotation: 0.0,
                major: a,
                minor: b,
                start: 0.0,
                sweep: PI,
            },
            "arc",
        ),
        NamedSegment::line(Vec2::new(-a, 0.0), Vec2::new(a, 0.0), "chord"),
    ]);
    let prism = extrude(&profile, &Frame::WORLD, h, "p").unwrap();
    let mut keep = vec!["p.end", "p.arc"];
    if chord {
        keep.push("p.chord");
    }
    let sheet = from_faces(&prism, &named(&prism, &keep)).unwrap();
    let len = crate::numeric::integrate(&mut |t| (a * t.sin()).hypot(b * t.cos()), 0.0, PI, 1e-13);
    // The top slab, the wall slab after a turn of π, and the swept quarter disc
    // whose first moment along the outward normal is 1/3.
    let volume = PI * a * b / 2.0 + h * (len + PI / 2.0) + PI * len / 4.0 + PI / 3.0;
    (sheet, len, volume)
}

#[test]
fn a_rounded_thicken_follows_a_half_ellipse() {
    let (sheet, len, want) = half_ellipse_sheet(false);
    let solid = thicken(&sheet, 1.0, 0.0, Corners::Rounded, "t").unwrap();
    assert!(check::check(&solid).is_empty());
    close(measure::volume(&solid), want);
    let areas = round_areas(&solid);
    assert_eq!(areas.len(), 1);
    close(areas[0], PI * len / 2.0 + PI);
}

#[test]
fn a_rounded_half_ellipse_with_its_chord_wall_has_eighth_ball_corners() {
    let (sheet, _, without_chord) = half_ellipse_sheet(true);
    let solid = thicken(&sheet, 1.0, 0.0, Corners::Rounded, "t").unwrap();
    assert!(check::check(&solid).is_empty());
    // The chord slab, its top and upright quarter cylinders, and two eighths of the unit ball.
    let want = without_chord + 8.0 * 5.0 + PI / 4.0 * (8.0 + 2.0 * 5.0) + PI / 3.0;
    close(measure::volume(&solid), want);
}

fn bowed_loft() -> Brep {
    let sections = [(0.0, 10.0), (5.0, 12.0), (10.0, 10.0)]
        .map(|(z, w)| Section::new(Profile::rect(Vec2::ZERO, w, w), at(0.0, 0.0, z)));
    loft(&sections, false, "b").unwrap()
}

#[test]
fn a_rounded_thicken_follows_bowed_loft_walls() {
    let loft = bowed_loft();
    let walls = from_faces(&loft, &named(&loft, &["b.side"])).unwrap();
    for d in [1.0, 0.5] {
        let solid = thicken(&walls, d, 0.0, Corners::Rounded, "t").unwrap();
        assert!(check::check(&solid).is_empty());
        // The corner follows (q, q, z), q = 6 − (z − 5)²/25. Its normal bisector turns by
        // sqrt(2)·q″/s² per unit height, where s is the crease speed. At angle φ from
        // the bisector the round's area element is d·(s − d·sqrt(2)·q″·cos(φ)/s²).
        let mut element = |z: f64| {
            let slope = -2.0 * (z - 5.0) / 25.0;
            let speed = (1.0 + 2.0 * slope * slope).sqrt();
            let half_turn = speed.recip().atan();
            let turn = -2.0 * std::f64::consts::SQRT_2 / (25.0 * speed * speed);
            2.0 * d * (speed * half_turn - d * turn * half_turn.sin())
        };
        let want = crate::numeric::integrate(&mut element, 0.0, 10.0, 1e-13);
        let areas = round_areas(&solid);
        assert_eq!(areas.len(), 4);
        for area in areas {
            close(area, want);
        }
    }
}

#[test]
fn a_rounded_bowed_loft_with_its_top_refuses_non_square_corners() {
    let loft = bowed_loft();
    let sheet = from_faces(&loft, &named(&loft, &["b.side", "b.end"])).unwrap();
    let got = thicken(&sheet, 1.0, 0.0, Corners::Rounded, "t");
    assert!(
        matches!(&got, Err(Error::Unsupported(why)) if why.contains("not square")),
        "{got:?}"
    );
}

#[test]
fn a_cylinder_and_a_half_one_thickened_are_tubes() {
    let can = cylinder(&Frame::WORLD, 5.0, 10.0, "can").unwrap();
    let side = from_faces(&can, &named(&can, &["can.side"])).unwrap();
    let tube = thicken(&side, 1.0, 0.0, Corners::Sharp, "t").unwrap();
    close(measure::volume(&tube), PI * 10.0 * (36.0 - 25.0));
    // The half y >= 0, thickened toward the axis: a part of a turn's slab.
    let half_disk = Profile::outline(vec![
        NamedSegment::arc(Vec2::ZERO, 5.0, 0.0, PI, "skin"),
        NamedSegment::line(Vec2::new(-5.0, 0.0), Vec2::new(5.0, 0.0), "flat"),
    ]);
    let half = extrude(&half_disk, &Frame::WORLD, 10.0, "pipe").unwrap();
    let skin = from_faces(&half, &named(&half, &["pipe.skin"])).unwrap();
    let pipe = thicken(&skin, 0.0, 2.0, Corners::Sharp, "t").unwrap();
    close(measure::volume(&pipe), PI * 10.0 * (25.0 - 9.0) / 2.0);
}

#[test]
fn a_cylinder_thickened_inward_past_the_opposite_wall() {
    let can = cylinder(&Frame::WORLD, 2.0, 6.0, "can").unwrap();
    let side = from_faces(&can, &named(&can, &["can.side"])).unwrap();
    let out = thicken(&side, 0.0, 5.0, Corners::Sharp, "t").unwrap();
    let radius = 5.0 - 2.0;
    close(measure::volume(&out), PI * radius * radius * 6.0);
    // With its top, whose slab reaches down to z = 1 inside the side's: the same solid. The
    // crease turns concave inside, so sharp corners add nothing.
    let capped = from_faces(&can, &named(&can, &["can.side", "can.end"])).unwrap();
    let out = thicken(&capped, 0.0, 5.0, Corners::Sharp, "t").unwrap();
    assert!(check::check(&out).is_empty());
    close(measure::volume(&out), PI * radius * radius * 6.0);
}

/// The floor of length `l` from (-l, 0) to the origin, the quarter circle of radius `r` about
/// (0, r) to (r, r) and the wall up to (r, r + l), closed behind the bend and swept `w` along z:
/// faces `f.floor`, `f.bend` and `f.wall`, their normals pointing away from the bend's axis.
fn bent_flange(l: f64, r: f64, w: f64) -> Brep {
    let flange = Profile::outline(vec![
        NamedSegment::line(Vec2::new(-l, 0.0), Vec2::ZERO, "floor"),
        NamedSegment::arc(Vec2::new(0.0, r), r, -PI / 2.0, PI / 2.0, "bend"),
        NamedSegment::line(Vec2::new(r, r), Vec2::new(r, r + l), "wall"),
        NamedSegment::line(Vec2::new(r, r + l), Vec2::new(-l, r + l), "over"),
        NamedSegment::line(Vec2::new(-l, r + l), Vec2::new(-l, 0.0), "end"),
    ]);
    extrude(&flange, &Frame::WORLD, w, "f").unwrap()
}

// The flange's floor, bend of radius r and wall meet tangentially: no crease. Thickened t > r
// toward the bend's axis, the bend's slab passes through the axis. The section is the floor's band
// l × t and the wall's t × l, which overlap in the square of side t − r past the bend, and the
// quarter disk of radius r the bend bounds against them; what the bend carries past its axis lies
// in that square. Its outline is the sheet's (2l + πr/2), the two ends t each and the two moved
// faces, each l − (t − r).
#[test]
fn a_bent_flange_thickened_past_its_bend_closes_the_bend() {
    let (l, r, t, w) = (10.0, 2.0, 3.0, 8.0);
    let b = bent_flange(l, r, w);
    let sheet = from_faces(&b, &named(&b, &["f.floor", "f.bend", "f.wall"])).unwrap();
    assert!(convex_edges(&sheet).unwrap().is_empty() && concave_edges(&sheet).unwrap().is_empty());
    let section = 2.0 * l * t - (t - r).powi(2) + PI * r * r / 4.0;
    let outline = 2.0 * l + PI * r / 2.0 + 2.0 * t + 2.0 * (l - (t - r));
    for corners in [Corners::Sharp, Corners::Rounded] {
        let solid = thicken(&sheet, 0.0, t, corners, "t").unwrap();
        assert!(check::check(&solid).is_empty());
        close(measure::volume(&solid), w * section);
        close(measure::area(&solid), 2.0 * section + w * outline);
    }
}

// The bend alone, a quarter of the cylinder of radius r swept w, thickened t > r toward its axis:
// each point p + s·n with s ≤ r fills the quarter disk of radius r, and with s > r comes out past
// the axis on the far side, filling the opposite quarter disk of radius t − r. The two touch only
// along the axis, so the volume is w·(π/4)(r² + (t − r)²) and the area each quarter cylinder's:
// its two ends, its curved face and its two flat sides.
#[test]
fn a_lone_bend_thickened_past_its_axis_comes_out_on_the_far_side() {
    let (r, w) = (2.0, 8.0);
    let b = bent_flange(10.0, r, w);
    let sheet = from_faces(&b, &named(&b, &["f.bend"])).unwrap();
    for t in [3.0, 5.0] {
        let q = t - r;
        for corners in [Corners::Sharp, Corners::Rounded] {
            let solid = thicken(&sheet, 0.0, t, corners, "t").unwrap();
            assert!(check::check(&solid).is_empty());
            close(measure::volume(&solid), w * PI / 4.0 * (r * r + q * q));
            let ends = PI / 2.0 * (r * r + q * q);
            close(
                measure::area(&solid),
                ends + w * (PI / 2.0 * (r + q) + 2.0 * (r + q)),
            );
        }
    }
}

// A quarter of the sphere of radius r, its upper half over half a turn, a solid angle of π,
// thickened t > r toward its center: the cone over it from the center, of radius r, and its
// mirror through the center, of radius t − r, which touch only along the line where the turn's
// two meridian planes meet the equator's. The volume is (π/3)(r³ + (t − r)³); the area each
// piece's curved face, π times its radius squared, and flat sides, two quarter disks and a half
// disk, π times its radius squared again.
#[test]
fn a_quarter_sphere_thickened_past_its_center_comes_out_on_the_far_side() {
    let (r, t) = (2.0, 3.0);
    let q = t - r;
    let quarter_disk = Profile::outline(vec![
        NamedSegment::line(Vec2::ZERO, Vec2::new(r, 0.0), "floor"),
        NamedSegment::arc(Vec2::ZERO, r, 0.0, PI / 2.0, "skin"),
        NamedSegment::line(Vec2::new(0.0, r), Vec2::ZERO, "axis"),
    ]);
    let b = revolve(&quarter_disk, &Frame::WORLD, Vec3::ZERO, Vec3::Y, PI, "s").unwrap();
    let skin = named(&b, &["s.skin"]);
    assert!(matches!(b.face(skin[0]).surface, Surface::Sphere(_)));
    let sheet = from_faces(&b, &skin).unwrap();
    let solid = thicken(&sheet, 0.0, t, Corners::Sharp, "t").unwrap();
    assert!(check::check(&solid).is_empty());
    close(measure::volume(&solid), PI / 3.0 * (r.powi(3) + q.powi(3)));
    close(measure::area(&solid), 2.0 * PI * (r * r + q * q));
}

// The outer half of a torus's tube, major radius 10 and minor r, over a quarter turn, thickened
// t > r toward the tube's center: its meridian sweeps the half disk of radius r, and past the
// center the opposite half disk of radius t − r, which share their diameter's middle. By Pappus,
// over the quarter turn each half disk of radius a gives (π/2)(πa²/2)(10 ± 4a/(3π)) of volume, its
// arc (π/2)(πa)(10 ± 2a/π) of area, and each end the two half disks; the diameter keeps the
// stretch of length 2r − 2(t − r) beyond the smaller disk, at radius 10.
#[test]
fn half_a_torus_tube_thickened_past_its_center_comes_out_on_the_far_side() {
    let (major, r, t) = (10.0, 2.0, 3.0);
    let q = t - r;
    let c = Vec2::new(major, 0.0);
    let tube = Profile::outline(vec![
        NamedSegment::arc(c, r, -PI / 2.0, PI, "out"),
        NamedSegment::arc(c, r, PI / 2.0, PI, "in"),
    ]);
    let b = revolve(&tube, &Frame::WORLD, Vec3::ZERO, Vec3::Y, PI / 2.0, "s").unwrap();
    // The face named so alone: `named` would take the inner half on the same torus too.
    let out: Vec<FaceId> = b
        .face_ids()
        .filter(|&f| b.face(f).names.contains(&FaceName::new("s", "out")))
        .collect();
    assert!(matches!(b.face(out[0]).surface, Surface::Torus(_)));
    let sheet = from_faces(&b, &out).unwrap();
    let solid = thicken(&sheet, 0.0, t, Corners::Sharp, "t").unwrap();
    assert!(check::check(&solid).is_empty());
    let quarter = PI / 2.0;
    let disks = PI * (r * r + q * q) / 2.0;
    let volume = quarter
        * (PI * r * r / 2.0 * (major + 4.0 * r / (3.0 * PI))
            + PI * q * q / 2.0 * (major - 4.0 * q / (3.0 * PI)));
    close(measure::volume(&solid), volume);
    let arcs = quarter * (PI * r * (major + 2.0 * r / PI) + PI * q * (major - 2.0 * q / PI));
    let diameter = quarter * major * (2.0 * r - 2.0 * q);
    close(measure::area(&solid), arcs + 2.0 * disks + diameter);
}

// A cup turned about its axis: a floor of radius c, a rounded rim, a quarter of a torus whose tube
// has radius r, and a wall of radius R = c + r up to H, meeting tangentially. Thickened t > r
// inward, the rim's sweep passes its tube's center and comes out in the quarter disk of radius
// t − r opposite, which the floor's slab holds. The solid is the floor's slab, π c² t; the wall's
// between z = r and H, π(R² − w²)(H − r) with w = R − t; less the ring both hold, π(c² − w²)(t − r);
// and the rim's quarter disk turned, by Pappus (π r²/4)·2π(c + 4r/(3π)). Its area is the floor,
// the rim, π r·2π(c + 2r/π) by Pappus, and the wall; the moved floor and wall; and the rim at H.
#[test]
fn a_rounded_cup_thickened_inward_past_its_rim_radius() {
    let (c, r, h, t) = (4.0, 2.0, 10.0, 3.0);
    let (big, w) = (c + r, c + r - t);
    let cup = Profile::outline(vec![
        NamedSegment::line(Vec2::ZERO, Vec2::new(c, 0.0), "floor"),
        NamedSegment::arc(Vec2::new(c, r), r, -PI / 2.0, PI / 2.0, "rim"),
        NamedSegment::line(Vec2::new(big, r), Vec2::new(big, h), "wall"),
        NamedSegment::line(Vec2::new(big, h), Vec2::new(0.0, h), "mouth"),
        NamedSegment::line(Vec2::new(0.0, h), Vec2::ZERO, "axis"),
    ]);
    let b = revolve(&cup, &Frame::WORLD, Vec3::ZERO, Vec3::Y, TAU, "cup").unwrap();
    let rim = named(&b, &["cup.rim"]);
    assert!(matches!(b.face(rim[0]).surface, Surface::Torus(_)));
    let sheet = from_faces(&b, &named(&b, &["cup.floor", "cup.rim", "cup.wall"])).unwrap();
    let solid = thicken(&sheet, 0.0, t, Corners::Sharp, "t").unwrap();
    assert!(check::check(&solid).is_empty());
    let volume = PI * c * c * t + PI * (big * big - w * w) * (h - r)
        - PI * (c * c - w * w) * (t - r)
        + PI * PI * r * r / 2.0 * (c + 4.0 * r / (3.0 * PI));
    close(measure::volume(&solid), volume);
    let area = PI * c * c
        + PI * PI * r * (c + 2.0 * r / PI)
        + TAU * big * (h - r)
        + PI * w * w
        + TAU * w * (h - t)
        + PI * (big * big - w * w);
    close(measure::area(&solid), area);
}

// A flange running out from the cup's mouth makes a crease the inside turns convex at, so sharp
// corners move the faces; past the rim's tube center its moved face turns inside out, and that is
// refused rather than built wrong.
#[test]
fn a_flanged_cup_thickened_sharp_past_its_rim_center_is_refused() {
    let (c, r, h) = (4.0, 2.0, 10.0);
    let big = c + r;
    let cup = Profile::outline(vec![
        NamedSegment::line(Vec2::ZERO, Vec2::new(c, 0.0), "floor"),
        NamedSegment::arc(Vec2::new(c, r), r, -PI / 2.0, PI / 2.0, "rim"),
        NamedSegment::line(Vec2::new(big, r), Vec2::new(big, h), "wall"),
        NamedSegment::line(Vec2::new(big, h), Vec2::new(big + 2.0, h), "flange"),
        NamedSegment::line(
            Vec2::new(big + 2.0, h),
            Vec2::new(big + 2.0, h + 1.0),
            "lip",
        ),
        NamedSegment::line(
            Vec2::new(big + 2.0, h + 1.0),
            Vec2::new(0.0, h + 1.0),
            "mouth",
        ),
        NamedSegment::line(Vec2::new(0.0, h + 1.0), Vec2::ZERO, "axis"),
    ]);
    let b = revolve(&cup, &Frame::WORLD, Vec3::ZERO, Vec3::Y, TAU, "cup").unwrap();
    let faces = named(&b, &["cup.floor", "cup.rim", "cup.wall", "cup.flange"]);
    let sheet = from_faces(&b, &faces).unwrap();
    let sharp = thicken(&sheet, 0.0, 3.0, Corners::Sharp, "t");
    assert!(
        matches!(&sharp, Err(Error::Unsupported(why)) if why.contains("center")),
        "{sharp:?}"
    );
    let shallow = thicken(&sheet, 0.0, 1.0, Corners::Sharp, "t").unwrap();
    assert!(check::check(&shallow).is_empty());
}

// The side and bottom of a frustum of radii 6 and 2 and height 8, thickened 0.5 inward with sharp
// corners. They meet at a concave crease the rounded construction refuses where the wedge closes
// acute along a circle, so the faces are moved: in a half-section, the outline less the floor
// raised 0.5 and the side moved 0.5 along its normal, its top cut along the side's normal at the
// rim, turned about the axis.
#[test]
fn a_frustum_side_and_bottom_thicken_sharp_inward() {
    let b = crate::primitive::cone(&Frame::WORLD, 6.0, 2.0, 8.0, "c").unwrap();
    let sheet = from_faces(&b, &named(&b, &["c.side", "c.bottom"])).unwrap();
    let solid = thicken(&sheet, 0.0, 0.5, Corners::Sharp, "t").unwrap();
    assert!(check::check(&solid).is_empty());
    let s5 = 5f64.sqrt();
    let section = [
        (0.0, 0.0),
        (6.0, 0.0),
        (2.0, 8.0),
        (2.0 - 1.0 / s5, 8.0 - 0.5 / s5),
        (5.75 - 0.25 * s5, 0.5),
        (0.0, 0.5),
    ];
    // Pappus: 2π times the section's first moment about the axis.
    let moment: f64 = (0..section.len())
        .map(|i| {
            let ((x0, y0), (x1, y1)) = (section[i], section[(i + 1) % section.len()]);
            (x0 + x1) * (x0 * y1 - x1 * y0)
        })
        .sum::<f64>()
        / 6.0;
    close(measure::volume(&solid), TAU * moment);
}

// The inward normal of a ball of radius 2 runs through the center and, after 5, ends 3 past it:
// together they fill the ball of radius 3.
#[test]
fn a_sphere_thickened_inward_past_its_center_fills_the_larger_ball() {
    let b = sphere(&Frame::WORLD, 2.0, "ball").unwrap();
    let sheet = from_faces(&b, &[b.face_ids().next().unwrap()]).unwrap();
    for corners in [Corners::Sharp, Corners::Rounded] {
        let solid = thicken(&sheet, 0.0, 5.0, corners, "t").unwrap();
        assert!(check::check(&solid).is_empty());
        close(measure::volume(&solid), 4.0 / 3.0 * PI * 27.0);
    }
}

// The natural cubic through four points at chord lengths. By symmetry its two inner second
// derivatives are opposites, so the first is 6 times the change of chord slope over the length.
#[test]
fn a_tube_swept_along_a_spline_thickens_either_way() {
    let p = Vec3::new(5., 0., 10.);
    let q = Vec3::new(15., 0., 20.);
    let end = p + q;
    let (a, b) = (p.norm(), p.dist(q));
    let l = 2.0 * a + b;
    let tangent = p / a - ((q - p) / b - p / a) * (a / l);
    let (x, y) = (tangent * (a / 3.0), tangent * (l / 3.0));
    let knots = vec![0., 0., 0., 0., a, a + b, l, l, l, l];
    let ctrl = vec![Vec3::ZERO, x, y, end - y, end - x, end];
    let path = Curve::BSpline(BSpline::new(3, knots, ctrl).unwrap());
    let sketch = Frame::from_axis(Vec3::ZERO, path.d1(0.0).1).unwrap();
    let disc = Profile::circle(Vec2::ZERO, 10.0);
    let tube = crate::sweep::along_curve(&disc, &sketch, &path, (0.0, l), 0.0, "tube").unwrap();
    let wall = from_faces(&tube, &named(&tube, &["tube.side"])).unwrap();
    let length = crate::numeric::integrate(
        &mut |t| {
            let (_, v, a) = path.d2(t);
            assert!(v.norm().powi(3) > 11.0 * v.cross(a).norm());
            v.norm()
        },
        0.0,
        l,
        1e-11,
    );
    // With no crease, sharp corners take the rounded construction.
    for d in [1.0f64, -1.0, 6.0] {
        let solid = thicken(&wall, d.max(0.), (-d).max(0.), Corners::Sharp, "t").unwrap();
        assert!(check::check(&solid).is_empty());
        let want = PI * ((5.0 + d).powi(2) - 25.0).abs() * length;
        let got = measure::volume(&solid);
        assert!((got - want).abs() <= 1e-8 * want, "{got} against {want}");
    }
    let shrunk = crate::edit::offset(&tube, -1.0, "o");
    assert!(
        matches!(&shrunk, Err(Error::Unsupported(why)) if why.contains("not a circle")),
        "{shrunk:?}"
    );
}

#[test]
fn a_torus_thickened_inward_past_the_opposite_wall() {
    let ring = torus(&Frame::WORLD, 8.0, 2.0, "ring").unwrap();
    let skin = from_faces(&ring, &named(&ring, &["ring.tube"])).unwrap();
    let out = thicken(&skin, 0.0, 5.0, Corners::Sharp, "t").unwrap();
    let radius = 5.0 - 2.0;
    close(measure::volume(&out), TAU * 8.0 * PI * radius * radius);
    // A spindle torus, its tube of radius 4 about the circle of radius 3, holds the arc of its
    // meridian within a = acos(−3/4) of the outward direction. Thickened 5 inward, it sweeps the
    // sector of radius 4 over that arc, and past the tube's center the sector of radius 1 over
    // the opposite angles, of which only the b = π − a either side of the inward direction is
    // new. By Pappus, with the centroids 3 + 8 sin a/(3a) and 3 − 2 sin b/(3b) from the axis:
    let spindle = spindle_torus(&Frame::WORLD, 3.0, 4.0, "ring").unwrap();
    let skin = from_faces(&spindle, &named(&spindle, &["ring.tube"])).unwrap();
    let out = thicken(&skin, 0.0, 5.0, Corners::Sharp, "t").unwrap();
    assert!(check::check(&out).is_empty());
    let a = (-0.75f64).acos();
    let b = PI - a;
    let big = 16.0 * a * (3.0 + 8.0 * a.sin() / (3.0 * a));
    let small = b * (3.0 - 2.0 * b.sin() / (3.0 * b));
    close(measure::volume(&out), TAU * (big + small));
}

#[test]
fn a_sphere_thickened_both_ways_is_a_shell() {
    let ball = sphere(&Frame::WORLD, 5.0, "ball").unwrap();
    let skin = from_faces(&ball, &named(&ball, &["ball.skin"])).unwrap();
    let out = thicken(&skin, 1.0, 1.0, Corners::Sharp, "t").unwrap();
    close(measure::volume(&out), 4.0 * PI / 3.0 * (216.0 - 64.0));
}

#[test]
fn a_trimmed_torus_thickens_over_all_three_quadrants() {
    let frame = Frame::new(Vec3::ZERO, Vec3::Z, -Vec3::Y).unwrap();
    let cut = block(&at(-20.0, 0.0, 0.0), Vec3::new(40.0, 20.0, 30.0), "cut").unwrap();
    // The spindle's tube ends at the dimples, where its meridian circle meets the axis.
    let dimple = (-0.75f64).acos();
    let spindle = 2.0
        * PI
        * (3.0 * dimple * (16.0 - 3.8f64.powi(2))
            + 2.0 * dimple.sin() * (64.0 - 3.8f64.powi(3)) / 3.0);
    for (whole, front, back, shell) in [
        (
            torus(&frame, 8.0, 2.0, "ring").unwrap(),
            0.2,
            0.0,
            2.0 * PI * PI * 8.0 * (2.2f64.powi(2) - 4.0),
        ),
        (
            spindle_torus(&frame, 3.0, 4.0, "ring").unwrap(),
            0.0,
            0.2,
            spindle,
        ),
    ] {
        let part = crate::boolean::difference(&whole, &cut).unwrap();
        let sheet = from_faces(&part, &named(&part, &["ring.tube"])).unwrap();
        let out = thicken(&sheet, front, back, Corners::Sharp, "t").unwrap();
        close(measure::volume(&out), 0.75 * shell);
    }
}

/// The face of `b` named `name`, thickened by `front` and `back`, checked whole.
fn thickened_clean(b: &Brep, name: &str, front: f64, back: f64) -> Brep {
    let sheet = from_faces(b, &named(b, &[name])).unwrap();
    let out = thicken(&sheet, front, back, Corners::Sharp, "t").unwrap();
    assert!(check::check(&out).is_empty(), "{:?}", check::check(&out));
    out
}

#[test]
fn a_trimmed_sphere_cylinder_and_cone_thicken_over_every_part_left() {
    // Each face less the block over y ≥ 0 and its upper part. Turned about the z axis, the slab
    // is the meridian's strip of thickness t turned as far as the face holds each stretch of it.
    let cut = |z: f64| block(&at(-20.0, 0.0, z), Vec3::new(40.0, 20.0, 30.0), "cut").unwrap();
    let ball = crate::boolean::difference(&sphere(&Frame::WORLD, 5.0, "ball").unwrap(), &cut(0.0))
        .unwrap();
    let can = crate::boolean::difference(
        &cylinder(&Frame::WORLD, 5.0, 10.0, "can").unwrap(),
        &cut(5.0),
    )
    .unwrap();
    let tip = crate::boolean::difference(
        &crate::primitive::cone(&Frame::WORLD, 6.0, 2.0, 8.0, "tip").unwrap(),
        &cut(4.0),
    )
    .unwrap();
    for (front, back) in [(0.2, 0.0), (0.0, 0.2)] {
        let (r0, r1) = (5.0 - back, 5.0 + front);
        // The lower half of the sphere turns a whole turn and the upper half half a turn: three
        // quarters of the spherical shell.
        let out = thickened_clean(&ball, "ball.skin", front, back);
        close(
            measure::volume(&out),
            0.75 * 4.0 * PI / 3.0 * (r1.powi(3) - r0.powi(3)),
        );
        // The side's lower 5 turns a whole turn and its upper 5 half a turn: by Pappus, the
        // annulus between r0 and r1 times 5 + 2.5 of height.
        let out = thickened_clean(&can, "can.side", front, back);
        close(measure::volume(&out), PI * (r1 * r1 - r0 * r0) * 7.5);
        // The cone's side runs from radius 6 at z = 0 to 2 at z = 8, √80 long, its normal out
        // (8, 4)/√80. Each half's strip is √80/2 by t, its middle at radius 5 below and 3 above,
        // moved by t/2 along the normal: by Pappus, a whole turn of the lower strip and half a
        // turn of the upper.
        let (t, side) = (front + back, 80f64.sqrt());
        let shift = (front - back) / 2.0 * 8.0 / side;
        let strip = side / 2.0 * t;
        let out = thickened_clean(&tip, "tip.side", front, back);
        close(
            measure::volume(&out),
            TAU * strip * (5.0 + shift) + PI * strip * (3.0 + shift),
        );
    }
}

#[test]
fn a_quarter_sphere_and_cylinder_still_thicken_as_one_part() {
    // The parts the block keeps: one quarter of the sphere, and the upper half of the side over
    // y ≥ 0, a quarter of its whole.
    let keep = |z: f64| block(&at(-20.0, 0.0, z), Vec3::new(40.0, 20.0, 30.0), "keep").unwrap();
    let ball =
        crate::boolean::intersection(&sphere(&Frame::WORLD, 5.0, "ball").unwrap(), &keep(0.0))
            .unwrap();
    let can = crate::boolean::intersection(
        &cylinder(&Frame::WORLD, 5.0, 10.0, "can").unwrap(),
        &keep(5.0),
    )
    .unwrap();
    for (front, back) in [(0.2, 0.0), (0.0, 0.2)] {
        let (r0, r1) = (5.0 - back, 5.0 + front);
        let out = thickened_clean(&ball, "ball.skin", front, back);
        close(
            measure::volume(&out),
            0.25 * 4.0 * PI / 3.0 * (r1.powi(3) - r0.powi(3)),
        );
        let out = thickened_clean(&can, "can.side", front, back);
        close(measure::volume(&out), PI * (r1 * r1 - r0 * r0) * 2.5);
    }
}

#[test]
fn a_torus_thickened_past_its_axis_keeps_the_reflected_sweep() {
    let (major, inner, outer) = (2.1, 2.0, 2.5);
    let ring = torus(&Frame::WORLD, major, inner, "ring").unwrap();
    let sheet = from_faces(&ring, &named(&ring, &["ring.tube"])).unwrap();
    let out = thicken(&sheet, outer - inner, 0.0, Corners::Sharp, "t").unwrap();

    // Volume swept by the part of the disc centred at c to the right of x:
    // 4π ∫ from x to c + r of ρ √(r² − (ρ − c)²) dρ.
    let cap = |c: f64, r: f64, x: f64| {
        let u = x - c;
        let h = (r * r - u * u).sqrt();
        4.0 * PI * (c * (r * r * (u / r).acos() - u * h) / 2.0 + h.powi(3) / 3.0)
    };
    // The inner circle meets the reflected outer circle at x. Only the part of the
    // inner disc to the right of x and outside the reflected disc stays empty.
    let x = (outer * outer - inner * inner) / (4.0 * major);
    let want = cap(major, outer, 0.0) - cap(major, inner, x) + cap(-major, outer, x);
    close(measure::volume(&out), want);

    // The tube's inner half alone sweeps the inner half of the ring about c, and past the axis
    // the mirror of what crosses it, a sliver of the reflected outer disc. That lies within the
    // outer disc about c, so it adds only its part inside the inner disc, right of x.
    let c = Vec2::new(major, 0.0);
    let up = Vec2::new(0.0, inner);
    let half = Profile::outline(vec![
        NamedSegment::arc(c, inner, PI / 2.0, PI, "band"),
        NamedSegment::line(c - up, c + up, "chord"),
    ]);
    let plane = Frame::new(Vec3::ZERO, -Vec3::Y, Vec3::X).unwrap();
    let solid = revolve(&half, &plane, Vec3::ZERO, Vec3::Z, TAU, "half").unwrap();
    let band = from_faces(&solid, &named(&solid, &["half.band"])).unwrap();
    let out = thicken(&band, outer - inner, 0.0, Corners::Sharp, "t").unwrap();
    assert!(check::check(&out).is_empty());
    let half_ring = cap(major, outer, 0.0) - cap(major, outer, major) + cap(major, inner, major);
    let want = half_ring - cap(major, inner, x) + cap(-major, outer, x);
    close(measure::volume(&out), want);
}

#[test]
fn a_parabolic_sheet_thickened_toward_its_focus() {
    // z = x²/8 over -4 <= x <= 4, 10 long. The strip between a curve and its parallel at t on its
    // concave side has area t·L − t²·θ/2, θ its turning, here a right angle; L is the parabola's
    // length, 4√2 + 4 asinh 1.
    let parabola = Segment::Bezier {
        ctrl: vec![
            Vec2::new(-4.0, 2.0),
            Vec2::new(0.0, -2.0),
            Vec2::new(4.0, 2.0),
        ],
        weights: vec![1.0; 3],
    };
    let plane = Frame::new(Vec3::ZERO, -Vec3::Y, Vec3::X).unwrap();
    let trough = extrude(
        &Profile::outline(vec![
            NamedSegment::new(parabola, "sheet"),
            NamedSegment::line(Vec2::new(4.0, 2.0), Vec2::new(-4.0, 2.0), "top"),
        ]),
        &plane,
        -10.0,
        "trough",
    )
    .unwrap();
    let sheet = from_faces(&trough, &named(&trough, &["trough.sheet"])).unwrap();
    assert!(matches!(
        &sheet.face(sheet.face_ids().next().unwrap()).surface,
        Surface::Extrusion(e) if !matches!(e.curve, Curve::Line(_))
    ));
    let out = thicken(&sheet, 0.0, 1.0, Corners::Sharp, "t").unwrap();
    let length = 4.0 * 2f64.sqrt() + 4.0 * 1f64.asinh();
    close(measure::volume(&out), 10.0 * (length - PI / 4.0));
}

#[test]
fn only_a_valid_sheet_is_thickened() {
    let b = block(&Frame::WORLD, Vec3::new(1.0, 1.0, 1.0), "b").unwrap();
    assert!(matches!(
        thicken(&b, 1.0, 0.0, Corners::Sharp, "t"),
        Err(Error::InvalidInput(_))
    ));
    let s = angle();
    for (front, back) in [(0.0, 0.0), (6e-8, 6e-8), (-1.0, 2.0), (f64::NAN, 1.0)] {
        assert!(matches!(
            thicken(&s, front, back, Corners::Sharp, "t"),
            Err(Error::InvalidInput(_))
        ));
    }
}

#[test]
fn a_spherical_sheet_with_a_pole_crossing_keeps_its_area_when_flipped() {
    use std::f64::consts::{FRAC_PI_2, TAU};

    use crate::{
        geom::{Circle, Sphere},
        tol,
        topo::{CoedgeSpec, PCurve},
    };

    let radius = 3.0;
    let mut sheet = Brep::new();
    let positive_y = sheet.add_vertex(Vec3::Y * radius);
    let negative_y = sheet.add_vertex(-Vec3::Y * radius);
    let equator = sheet.add_edge(
        Curve::Circle(Circle {
            frame: Frame::WORLD,
            radius,
        }),
        (FRAC_PI_2, 3.0 * FRAC_PI_2),
        positive_y,
        negative_y,
    );
    let meridian = sheet.add_edge(
        Curve::Circle(Circle {
            frame: Frame::new(Vec3::ZERO, -Vec3::X, -Vec3::Y).unwrap(),
            radius,
        }),
        (0.0, PI),
        negative_y,
        positive_y,
    );
    let face = sheet.add_face(
        Surface::Sphere(Sphere {
            frame: Frame::WORLD,
            radius,
        }),
        false,
        [],
    );
    sheet.add_loop(
        face,
        [(equator, FRAC_PI_2), (meridian, 3.0 * FRAC_PI_2)]
            .into_iter()
            .map(|(edge, u)| CoedgeSpec {
                edge,
                reversed: false,
                pcurve: PCurve::Projected {
                    seed: Vec2::new(u, 0.0),
                },
            })
            .collect(),
    );
    sheet.add_shell(vec![face]);

    let turned = flipped(&sheet).unwrap();
    let area = PI * radius * radius;
    assert!((measure::area(&turned) - area).abs() <= TAU * radius * tol::LINEAR);
}

/// Whether `surface` keeps its tangent plane along the segment from `p0` to `p1` on it, the plane
/// taken at `p0`.
fn keeps_plane(surface: &Surface, p0: Vec3, p1: Vec3) -> bool {
    let uv = surface.project(p0);
    near::plane_fixed(surface, p0, p1, surface.normal(uv.x, uv.y))
}

/// The B-spline surface of `degrees` over the clamped knots with no inner knot, its net given
/// row by row along u.
fn bezier_patch(degrees: (usize, usize), ctrl: Vec<Vec3>, weights: Option<Vec<f64>>) -> Surface {
    let clamped = |p: usize| [vec![0.0; p + 1], vec![1.0; p + 1]].concat();
    Surface::Nurbs(Box::new(
        crate::geom::NurbsSurface::new(
            degrees,
            (clamped(degrees.0), clamped(degrees.1)),
            (degrees.0 + 1, degrees.1 + 1),
            ctrl,
            weights,
        )
        .unwrap(),
    ))
}

#[test]
fn a_b_spline_plane_or_cylinder_keeps_its_tangent_plane_along_an_isoparametric_line() {
    let v = Vec3::new;
    // A bilinear patch of the plane z = 0 and a biquadratic one of the plane z = x + y, their
    // control points spaced unevenly: every boundary line keeps the plane, a diagonal is no
    // isoparametric line and is refused.
    let flat = bezier_patch(
        (1, 1),
        vec![v(0., 0., 0.), v(0., 8., 0.), v(10., 0., 0.), v(10., 8., 0.)],
        None,
    );
    assert!(keeps_plane(&flat, v(0., 0., 0.), v(0., 8., 0.)));
    assert!(keeps_plane(&flat, v(0., 8., 0.), v(10., 8., 0.)));
    assert!(!keeps_plane(&flat, v(0., 0., 0.), v(10., 8., 0.)));
    let tilted = |x: f64, y: f64| v(x, y, x + y);
    let net = [0.0, 1.0, 4.0]
        .iter()
        .flat_map(|&x| [0.0, 3.0, 5.0].map(|y| tilted(x, y)))
        .collect();
    let tilted_patch = bezier_patch((2, 2), net, None);
    assert!(keeps_plane(&tilted_patch, tilted(0., 0.), tilted(0., 5.)));
    assert!(keeps_plane(&tilted_patch, tilted(4., 0.), tilted(4., 5.)));
    // A quarter of the cylinder of radius 1 about z, rational across, straight along: each of its
    // straight boundary lines is a ruling.
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let quarter = bezier_patch(
        (2, 1),
        vec![
            v(1., 0., 0.),
            v(1., 0., 5.),
            v(1., 1., 0.),
            v(1., 1., 5.),
            v(0., 1., 0.),
            v(0., 1., 5.),
        ],
        Some(vec![1.0, 1.0, h, h, 1.0, 1.0]),
    );
    assert!(keeps_plane(&quarter, v(1., 0., 0.), v(1., 0., 5.)));
    assert!(keeps_plane(&quarter, v(0., 1., 0.), v(0., 1., 5.)));
    // A twisted bilinear patch, a hyperbolic paraboloid: along its boundary line the normal
    // turns from +z to (−1, 0, 1)/√2.
    let saddle = bezier_patch(
        (1, 1),
        vec![v(0., 0., 0.), v(0., 1., 0.), v(1., 0., 0.), v(1., 1., 1.)],
        None,
    );
    assert!(!keeps_plane(&saddle, v(0., 0., 0.), v(0., 1., 0.)));
}

#[test]
fn a_turned_or_ruled_surface_keeps_its_tangent_plane_only_along_a_developable_line() {
    use crate::geom::{Line, Revolution, Ruled};
    let v = Vec3::new;
    let turned = |origin: Vec3, dir: Vec3| {
        Surface::Revolution(Box::new(Revolution {
            curve: Curve::Line(Line {
                origin,
                dir: dir.unit().unwrap(),
            }),
            origin: Vec3::ZERO,
            axis: Vec3::Z,
        }))
    };
    // A cone, along a meridian; a hyperboloid of one sheet, along the skew line that turned it.
    let cone = turned(v(1., 0., 0.), v(1., 0., 1.));
    assert!(keeps_plane(&cone, v(1., 0., 0.), v(2., 0., 1.)));
    let hyperboloid = turned(v(1., 0., 0.), v(0., 1., 1.));
    assert!(!keeps_plane(&hyperboloid, v(1., 0., 0.), v(1., 1., 1.)));
    // A plane turned about its normal, along a radius, through the axis, and off the axis.
    let disk = turned(v(1., 0., 0.), v(1., 0., 0.));
    assert!(keeps_plane(&disk, v(1., 0., 0.), v(5., 0., 0.)));
    assert!(!keeps_plane(&disk, v(-3., 0., 0.), v(5., 0., 0.)));
    assert!(!keeps_plane(&disk, v(1., 1., 0.), v(5., 1., 0.)));
    // Rulings between two parallel lines, a plane; between two skew ones, a hyperbolic paraboloid.
    let ruled = |b: Line, b_range: (f64, f64)| {
        Surface::Ruled(Box::new(Ruled {
            a: Curve::Line(Line {
                origin: Vec3::ZERO,
                dir: Vec3::X,
            }),
            a_range: (0.0, 1.0),
            b: Curve::Line(b),
            b_range,
        }))
    };
    let strip = ruled(
        Line {
            origin: v(0., 1., 0.),
            dir: Vec3::X,
        },
        (0.0, 1.0),
    );
    assert!(keeps_plane(&strip, v(0.5, 0., 0.), v(0.5, 1., 0.)));
    let skew = ruled(
        Line {
            origin: v(0., 1., 0.),
            dir: v(1., 0., 1.).unit().unwrap(),
        },
        (0.0, 2f64.sqrt()),
    );
    assert!(!keeps_plane(&skew, v(0.5, 0., 0.), v(0.5, 1., 0.5)));
}

/// The sheet of `faces`, each a surface and the polygon of `points` it is bounded by, its edges
/// straight and shared where two faces run between the same two points; each face's front is the
/// side its polygon runs counter-clockwise about.
fn polygon_sheet(points: &[Vec3], faces: Vec<(Surface, Vec<usize>)>) -> Brep {
    use crate::hash::HashMap;

    use crate::{
        geom::Line,
        topo::{CoedgeSpec, PCurve},
    };
    let mut sheet = Brep::new();
    let vs: Vec<_> = points.iter().map(|&p| sheet.add_vertex(p)).collect();
    let mut edges = HashMap::default();
    let mut ids = Vec::new();
    for (surface, poly) in faces {
        let ring: Vec<Vec3> = poly.iter().map(|&i| points[i]).collect();
        let centre = ring.iter().fold(Vec3::ZERO, |a, &p| a + p) / ring.len() as f64;
        let mut newell = Vec3::ZERO;
        for (k, &p) in ring.iter().enumerate() {
            newell += (p - centre).cross(ring[(k + 1) % ring.len()] - centre);
        }
        let uv = surface.project_near(centre, surface.project(ring[0]));
        let reversed = surface.normal(uv.x, uv.y).dot(newell) < 0.0;
        let mut coedges = Vec::new();
        for k in 0..poly.len() {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            let (edge, start) = *edges.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (line, len) = Line::through(points[a], points[b]).unwrap();
                (
                    sheet.add_edge(Curve::Line(line), (0.0, len), vs[a], vs[b]),
                    a,
                )
            });
            coedges.push(CoedgeSpec {
                edge,
                reversed: start != a,
                pcurve: PCurve::Projected {
                    seed: surface.project(points[a]),
                },
            });
        }
        let face = sheet.add_face(surface, reversed, []);
        sheet.add_loop(face, coedges);
        ids.push(face);
    }
    sheet.add_shell(ids);
    assert!(
        check::check_sheet(&sheet).is_empty(),
        "{:?}",
        check::check_sheet(&sheet)
    );
    sheet
}

/// The crease's run along x, from 2 to 10, and the width of each face across it.
const RUN: (f64, f64) = (2.0, 10.0);
const WIDTH: f64 = 8.0;

/// The direction across the crease in the tilted face, 60° up from the floor's +y.
fn up_wall() -> Vec3 {
    Vec3::new(0.0, 0.5, 0.75f64.sqrt())
}

/// The floor, z = 0 over x in [`RUN`] and 0 ≤ y ≤ [`WIDTH`], and the wall rising from the x axis
/// at 60° over it, as polygons: their fronts face into the 60° wedge between them.
fn wedge_points() -> Vec<Vec3> {
    let (x0, x1) = RUN;
    let up = up_wall() * WIDTH;
    vec![
        Vec3::new(x0, 0.0, 0.0),
        Vec3::new(x1, 0.0, 0.0),
        Vec3::new(x1, WIDTH, 0.0),
        Vec3::new(x0, WIDTH, 0.0),
        Vec3::new(x1, 0.0, 0.0) + up,
        Vec3::new(x0, 0.0, 0.0) + up,
    ]
}

/// The wedge of [`wedge_points`] with the floor on `floor` and the wall on `wall`.
fn wedge(floor: Surface, wall: Surface) -> Brep {
    polygon_sheet(
        &wedge_points(),
        vec![(floor, vec![0, 1, 2, 3]), (wall, vec![1, 0, 5, 4])],
    )
}

/// The wedge thickened by 1 into it, rounded and out of it, against its closed forms: each face's
/// strip of 8 × 1 over the run of 8; inside, less the two triangles past the bisector of the 60°
/// wedge, each of area t²·cot 30° / 2; outside, the sector of 120° between the normals of area
/// t²·π/3, or the kite of the moved faces' meeting of area t²·cot 30°, each to within 1e-9 of
/// itself. Unless `sharp_outside`, the sharp corner outside is expected refused as
/// unsupported: it carries each moved face 1·cot 30° past its edge, further than the offset fitted
/// over the face's parameters reaches.
fn thickened_wedge(sheet: &Brep, sharp_outside: bool) {
    let (t, run) = (1.0, RUN.1 - RUN.0);
    let strips = 2.0 * WIDTH * t;
    let s3 = 3f64.sqrt();
    for (front, back, corners, want) in [
        (t, 0.0, Corners::Rounded, run * (strips - t * t * s3)),
        (t, 0.0, Corners::Sharp, run * (strips - t * t * s3)),
        (0.0, t, Corners::Rounded, run * (strips + t * t * PI / 3.0)),
        (0.0, t, Corners::Sharp, run * (strips + t * t * s3)),
    ] {
        if back > 0.0 && corners == Corners::Sharp && !sharp_outside {
            let refused = thicken(sheet, front, back, corners, "t");
            assert!(matches!(refused, Err(Error::Unsupported(_))), "{refused:?}");
            continue;
        }
        let out = thicken(sheet, front, back, corners, "t")
            .unwrap_or_else(|e| panic!("{front} {back} {corners:?}: {e}"));
        let issues = check::check(&out);
        assert!(issues.is_empty(), "{front} {back} {corners:?}: {issues:?}");
        let v = measure::volume(&out);
        let err = (v - want).abs() / want;
        assert!(
            err <= 1e-9,
            "{front} {back} {corners:?}: {v} against {want}"
        );
    }
}

/// The segment from `foot + x` to `foot + 20·x`, a degree-1 B-spline, turned about `axis` through
/// `foot`, `x` square to it: the plane through `foot` square to the axis, as a surface of
/// revolution.
fn turned_plane_about(foot: Vec3, axis: Vec3, x: Vec3) -> Surface {
    let segment =
        crate::geom::BSpline::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![foot + x, foot + x * 20.0])
            .unwrap();
    Surface::Revolution(Box::new(crate::geom::Revolution {
        curve: Curve::BSpline(segment),
        origin: foot,
        axis,
    }))
}

/// [`turned_plane_about`] the origin, from the x axis.
fn turned_plane(axis: Vec3) -> Surface {
    turned_plane_about(Vec3::ZERO, axis, Vec3::X)
}

#[test]
fn a_wedge_of_turned_planes_thickens_across_its_crease_on_a_meridian() {
    // Each face is a plane square to the axis it is turned about, and the crease, the x axis,
    // passes through both axes: it is a meridian of each.
    let floor = turned_plane(Vec3::Z);
    let wall = turned_plane(Vec3::X.cross(up_wall()));
    let sheet = wedge(floor, wall);
    thickened_wedge(&sheet, true);
}

/// The ruled surface between the lines from (2, 0, 0) and (10, 0, 0) along `across`, each run 8:
/// the plane through the x axis holding `across`, its rulings parallel to the crease.
fn ruled_plane(across: Vec3) -> Surface {
    use crate::geom::{Line, Ruled};
    let line = |x: f64| {
        Curve::Line(Line {
            origin: Vec3::new(x, 0.0, 0.0),
            dir: across,
        })
    };
    Surface::Ruled(Box::new(Ruled {
        a: line(RUN.0),
        a_range: (0.0, WIDTH),
        b: line(RUN.1),
        b_range: (0.0, WIDTH),
    }))
}

#[test]
fn a_wedge_of_ruled_planes_thickens_across_its_crease_on_a_ruling() {
    let sheet = wedge(ruled_plane(Vec3::Y), ruled_plane(up_wall()));
    thickened_wedge(&sheet, false);
}

/// The biquadratic Bézier patch of the plane through the x axis holding `across`, its net at
/// x = 2, 3, 10 along u and 0, 5, 8 along `across` along v: spaced unevenly, so neither parameter
/// runs at a constant rate. The crease is its line v = 0.
fn b_spline_plane(across: Vec3) -> Surface {
    let net = [RUN.0, 3.0, RUN.1]
        .iter()
        .flat_map(|&x| [0.0, 5.0, WIDTH].map(|s| Vec3::new(x, 0.0, 0.0) + across * s))
        .collect();
    bezier_patch((2, 2), net, None)
}

#[test]
fn a_wedge_of_b_spline_planes_thickens_across_its_crease_on_an_isoparametric_line() {
    let sheet = wedge(b_spline_plane(Vec3::Y), b_spline_plane(up_wall()));
    thickened_wedge(&sheet, false);
}

/// `sheet` thickened 1 to either side, rounded or sharp, is refused as unsupported every way, for
/// a crease along which a face's normal turns: the acute wedge's bisecting plane on the side it
/// closes to, the round's sector on the other.
fn refused_every_way(sheet: &Brep) {
    for (front, back) in [(1.0, 0.0), (0.0, 1.0)] {
        for corners in [Corners::Rounded, Corners::Sharp] {
            match thicken(sheet, front, back, corners, "t") {
                Err(Error::Unsupported(why)) if why.contains("normals turn") => {}
                other => panic!("{front} {back} {corners:?}: {other:?}"),
            }
        }
    }
}

/// The plane through `p` holding `a` and `b`, as a plane surface.
fn plane_through(p: Vec3, a: Vec3, b: Vec3) -> Surface {
    Surface::Plane(crate::geom::Plane {
        frame: Frame::new(p, a.cross(b), a).unwrap(),
    })
}

/// The flat face at 60° to `surface` across the straight segment from `p` to `q` on it, at `p`,
/// run `WIDTH` from the segment, the face on `surface` lying toward `inside`: the wall's surface
/// and its far corners, from `q`'s side.
fn wall_beside(surface: &Surface, p: Vec3, q: Vec3, inside: Vec3) -> (Surface, [Vec3; 2]) {
    let uv = surface.project(p);
    let n = surface.normal(uv.x, uv.y);
    let c = (q - p).unit().unwrap();
    // In the tangent plane, square to the crease, toward the face's inside.
    let m = n.cross(c);
    let m = if m.dot(inside - p) > 0.0 { m } else { -m };
    let up = (m * 0.5 + n * 0.75f64.sqrt()) * WIDTH;
    (plane_through(p, c, up), [q + up, p + up])
}

#[test]
fn a_wedge_creased_along_a_hyperboloids_skew_line_is_refused() {
    // The hyperboloid x² + y² − z² = 1, a skew line turned about z. Through each point (x, y, z) runs one line of each family, along
    // (−sin α, cos α, 1) with α = atan2(y, x) − atan z and (sin β, −cos β, 1) with β = atan2(y, x)
    // + atan z. The face is the skew quadrilateral of two lines of each from (cos 1, sin 1, 0),
    // the crease along the first.
    let phi = 1.0f64;
    let p = Vec3::new(phi.cos(), phi.sin(), 0.0);
    let first = |x: Vec3| {
        let a = x.y.atan2(x.x) - x.z.atan();
        Vec3::new(-a.sin(), a.cos(), 1.0)
    };
    let second = |x: Vec3| {
        let b = x.y.atan2(x.x) + x.z.atan();
        Vec3::new(b.sin(), -b.cos(), 1.0)
    };
    // Turned from the line through (1, 0, 0), so the face lies clear of the seam.
    let seam = Vec3::X;
    let meridian = crate::geom::BSpline::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![seam - first(seam) * 3.0, seam + first(seam) * 3.0],
    )
    .unwrap();
    let hyperboloid = Surface::Revolution(Box::new(crate::geom::Revolution {
        curve: Curve::BSpline(meridian),
        origin: Vec3::ZERO,
        axis: Vec3::Z,
    }));
    let (q1, q2) = (p + first(p), p + second(p) * 0.5);
    // Where the second family's line through q1 meets the first's through q2.
    let (d1, d2) = (second(q1), first(q2));
    let w = q1 - q2;
    let (a, b, c, d, e) = (d1.dot(d1), d1.dot(d2), d2.dot(d2), d1.dot(w), d2.dot(w));
    let s = (b * e - c * d) / (a * c - b * b);
    let r = q1 + d1 * s;
    let on = |x: Vec3| x.x * x.x + x.y * x.y - x.z * x.z - 1.0;
    for x in [p, q1, q2, r] {
        assert!(on(x).abs() < 1e-12, "{x:?} off the hyperboloid");
    }
    // Its normal turns along the crease: the segment leaves every plane through the axis. The face's
    // slab is built, its offset fitted over the face as a bicubic, and the crease refused.
    assert!(!keeps_plane(&hyperboloid, p, q1));
    let (wall, [w1, w2]) = wall_beside(&hyperboloid, p, q1, q2);
    let sheet = polygon_sheet(
        &[p, q1, r, q2, w1, w2],
        vec![(hyperboloid, vec![0, 1, 2, 3]), (wall, vec![1, 0, 5, 4])],
    );
    refused_every_way(&sheet);
}

#[test]
fn a_wedge_creased_along_a_twisted_ruling_is_refused() {
    use crate::geom::{Line, Ruled};
    // Between the line from (2, 0, 0) along y and that from (10, 0, 0) along (0, 1, 1)/√2: a
    // hyperbolic paraboloid, whose normal turns along each ruling, the crease among them.
    let twist = (Vec3::Y + Vec3::Z).unit().unwrap();
    let saddle = Surface::Ruled(Box::new(Ruled {
        a: Curve::Line(Line {
            origin: Vec3::new(RUN.0, 0.0, 0.0),
            dir: Vec3::Y,
        }),
        a_range: (0.0, WIDTH),
        b: Curve::Line(Line {
            origin: Vec3::new(RUN.1, 0.0, 0.0),
            dir: twist,
        }),
        b_range: (0.0, WIDTH),
    }));
    let (p, q) = (Vec3::new(RUN.0, 0.0, 0.0), Vec3::new(RUN.1, 0.0, 0.0));
    assert!(!keeps_plane(&saddle, p, q));
    let (far_a, far_b) = (p + Vec3::Y * WIDTH, q + twist * WIDTH);
    let (wall, [w1, w2]) = wall_beside(&saddle, p, q, far_a);
    let sheet = polygon_sheet(
        &[p, q, far_b, far_a, w1, w2],
        vec![(saddle, vec![0, 1, 2, 3]), (wall, vec![1, 0, 5, 4])],
    );
    refused_every_way(&sheet);
}

#[test]
fn a_wedge_creased_across_a_b_splines_parameter_lines_is_refused() {
    // The bilinear patch of z = 0 over [2, 10] × [0, 8], creased along its diagonal: flat, but
    // along no line of one parameter, which is all the decision reads.
    let v = Vec3::new;
    let flat = bezier_patch(
        (1, 1),
        vec![v(2., 0., 0.), v(2., 8., 0.), v(10., 0., 0.), v(10., 8., 0.)],
        None,
    );
    let (p, q, corner) = (v(2., 0., 0.), v(10., 8., 0.), v(2., 8., 0.));
    assert!(!keeps_plane(&flat, p, q));
    let (wall, [w1, w2]) = wall_beside(&flat, p, q, corner);
    let sheet = polygon_sheet(
        &[p, q, corner, w1, w2],
        vec![(flat, vec![0, 1, 2]), (wall, vec![1, 0, 4, 3])],
    );
    refused_every_way(&sheet);
}

#[test]
fn a_wedge_of_turned_planes_creased_off_their_axes_is_refused() {
    // The wedge of turned planes with each axis moved 1 back from the crease within its face's
    // plane: the crease, the x axis, lies in no plane through either axis. Flat as the faces are,
    // the decision reads only where the segment lies against the axis, and refuses it.
    let floor = turned_plane_about(-Vec3::Y, Vec3::Z, Vec3::X);
    let across = Vec3::X.cross(up_wall());
    let wall = turned_plane_about(-up_wall(), across, Vec3::X);
    let (p, q) = (Vec3::new(RUN.0, 0.0, 0.0), Vec3::new(RUN.1, 0.0, 0.0));
    assert!(!keeps_plane(&floor, p, q) && !keeps_plane(&wall, p, q));
    refused_every_way(&wedge(floor, wall));
}

#[test]
fn a_b_spline_creased_at_an_inner_knot_keeps_no_tangent_plane_along_the_crease() {
    // Bilinear across u's knot at 1/2: the plane z = 0 up to x = 5, then rising to z = 5 at
    // x = 10. Along the line u = 1/4 the plane z = 0 is kept; along the crease at the knot the
    // derivative across leaves it on the far side, and both sides are held to it.
    let v = Vec3::new;
    let creased = crate::geom::NurbsSurface::new(
        (1, 1),
        (vec![0.0, 0.0, 0.5, 1.0, 1.0], vec![0.0, 0.0, 1.0, 1.0]),
        (3, 2),
        vec![
            v(0., 0., 0.),
            v(0., 8., 0.),
            v(5., 0., 0.),
            v(5., 8., 0.),
            v(10., 0., 5.),
            v(10., 8., 5.),
        ],
        None,
    )
    .unwrap();
    let kept = |at: f64, p: Vec3, dir: Vec3| {
        creased.tangent_plane_fixed(true, at, (0.0, 1.0), p, dir, Vec3::Z)
    };
    assert!(kept(0.25, v(2.5, 0., 0.), Vec3::Y));
    assert!(!kept(0.5, v(5., 0., 0.), Vec3::Y));
    // The line must start at the point given and run along the direction given.
    assert!(!kept(0.25, v(2.5, 1., 0.), Vec3::Y));
    assert!(!kept(0.25, v(2.5, 0., 0.), Vec3::X));
}

#[test]
fn half_a_band_of_a_hyperboloid_turned_from_a_skew_line_thickens_to_half_its_ring() {
    use std::f64::consts::TAU;

    use crate::{
        geom::{BSpline, Circle, Line, Revolution},
        topo::{CoedgeSpec, PCurve},
    };
    // x² + y² − z² = 1 turned from the skew line through (1, 0, 0) along (0, 1, 1), so a line of
    // one u is that line turned by u. The face runs from the line turned by α to the one turned by
    // α + π, between the parallels z = 0 and z = h: every parallel is cut by the two lines half way
    // round, so as the slab along the normals is the same about the axis at every height, its
    // volume is half that of the whole band's.
    let (alpha, h, t) = (0.3f64, 1.0f64, 0.25f64);
    let curve = BSpline::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Vec3::new(1.0, -3.0, -3.0), Vec3::new(1.0, 3.0, 3.0)],
    )
    .unwrap();
    let surface = Surface::Revolution(Box::new(Revolution {
        curve: Curve::BSpline(curve),
        origin: Vec3::ZERO,
        axis: Vec3::Z,
    }));
    let at = |u: f64, z: f64| {
        let (s, c) = u.sin_cos();
        Vec3::new(c - z * s, s + z * c, z)
    };
    let (v0, v1) = (0.5, (3.0 + h) / 6.0);
    let mut sheet = Brep::new();
    let corners = [
        at(alpha, 0.0),
        at(alpha + PI, 0.0),
        at(alpha + PI, h),
        at(alpha, h),
    ];
    let vs: Vec<_> = corners.iter().map(|&p| sheet.add_vertex(p)).collect();
    let low = sheet.add_edge(
        Curve::Circle(Circle {
            frame: Frame::WORLD,
            radius: 1.0,
        }),
        (alpha, alpha + PI),
        vs[0],
        vs[1],
    );
    let lean = h.atan();
    let high = sheet.add_edge(
        Curve::Circle(Circle {
            frame: Frame::WORLD.translated(Vec3::Z * h),
            radius: (1.0 + h * h).sqrt(),
        }),
        (alpha + lean, alpha + PI + lean),
        vs[3],
        vs[2],
    );
    let ruling = |sheet: &mut Brep, a: usize, b: usize| {
        let (line, len) = Line::through(corners[a], corners[b]).unwrap();
        sheet.add_edge(Curve::Line(line), (0.0, len), vs[a], vs[b])
    };
    let right = ruling(&mut sheet, 1, 2);
    let left = ruling(&mut sheet, 0, 3);
    let face = sheet.add_face(surface.clone(), false, []);
    let uv = Vec2::new;
    let coedges = [
        (low, false, uv(alpha, v0)),
        (right, false, uv(alpha + PI, v0)),
        (high, true, uv(alpha + PI, v1)),
        (left, true, uv(alpha, v1)),
    ]
    .map(|(edge, reversed, seed)| CoedgeSpec {
        edge,
        reversed,
        pcurve: PCurve::Projected { seed },
    });
    sheet.add_loop(face, coedges.to_vec());
    sheet.add_shell(vec![face]);
    assert!(
        check::check_sheet(&sheet).is_empty(),
        "{:?}",
        check::check_sheet(&sheet)
    );

    // The meridian is the hyperbola (ρ, z) = (cosh s, sinh s), its unit normal (cosh s, −sinh s)
    // over √cosh 2s, turned toward the face's front. The band's slab is the region that normal
    // sweeps over 0 ≤ s ≤ asinh h, turned whole: 2π ∫∫ ρ dA (Pappus), the integrand linear across
    // and smooth along, summed by 5-point Gauss-Legendre over 64 pieces along and two points
    // across.
    let n = surface.normal(alpha, 0.5);
    let out = Vec3::new(alpha.cos(), alpha.sin(), 0.0);
    let side = n.dot(out).signum();
    let point = |s: f64, w: f64| {
        let k = (2.0 * s).cosh().sqrt();
        let (q, m) = ((s.cosh(), s.sinh()), (s.cosh() / k, -s.sinh() / k));
        let dq = (s.sinh(), s.cosh());
        let dk = (2.0 * s).sinh() / k;
        let dm = (
            (s.sinh() * k - s.cosh() * dk) / (k * k),
            (-s.cosh() * k + s.sinh() * dk) / (k * k),
        );
        let w = w * side;
        let (pt, ps) = ((dq.0 + w * dm.0, dq.1 + w * dm.1), m);
        let rho = q.0 + w * m.0;
        rho * (pt.0 * ps.1 - pt.1 * ps.0).abs()
    };
    let gauss = [
        (0.0, 128.0 / 225.0),
        (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (-0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (0.906_179_845_938_664, 0.236_926_885_056_189_1),
        (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
    ];
    let (top, pieces) = (h.asinh(), 64);
    let step = top / pieces as f64;
    let across = [0.5 - 0.5 / 3f64.sqrt(), 0.5 + 0.5 / 3f64.sqrt()];
    let mut integral = 0.0;
    for k in 0..pieces {
        for (x, w) in gauss {
            let s = step * (k as f64 + 0.5 + 0.5 * x);
            for a in across {
                integral += w * step / 2.0 * t / 2.0 * point(s, a * t);
            }
        }
    }
    let want = 0.5 * TAU * integral;
    for corners in [Corners::Rounded, Corners::Sharp] {
        let out = thicken(&sheet, t, 0.0, corners, "t").unwrap();
        let issues = check::check(&out);
        assert!(issues.is_empty(), "{corners:?}: {issues:?}");
        let v = measure::volume(&out);
        assert!(
            (v - want).abs() <= 1e-6 * want,
            "{corners:?}: {v} against {want}, {:.1e}",
            (v - want).abs() / want
        );
    }
}

/// The points within `t` of the front of a convex sheet of planar faces, by Steiner's formula for
/// a one sided offset: `A·t + ½t²·Σ θL + ⅓t³·Σ Ω`, with `A` the faces' area, `θ` each inner
/// crease's turn and `L` its length, and `Ω` each inner corner's angle defect, the area of its
/// normals' spherical polygon. `faces` are each a polygon of indices into `points`, turning
/// counterclockwise seen from the front; `inner` are the corners off the sheet's boundary.
fn steiner(points: &[Vec3], faces: &[Vec<usize>], inner: &[usize], t: f64) -> f64 {
    let normal = |f: &[usize]| {
        let mut n = Vec3::ZERO;
        for k in 0..f.len() {
            n += points[f[k]].cross(points[f[(k + 1) % f.len()]]);
        }
        n
    };
    let area: f64 = faces.iter().map(|f| 0.5 * normal(f).norm()).sum();
    let mut creases = 0.0;
    for (i, f) in faces.iter().enumerate() {
        for g in &faces[i + 1..] {
            for k in 0..f.len() {
                let (a, b) = (f[k], f[(k + 1) % f.len()]);
                let shared = (0..g.len()).any(|j| g[j] == b && g[(j + 1) % g.len()] == a);
                if shared {
                    let (n, m) = (normal(f).unit().unwrap(), normal(g).unit().unwrap());
                    let turn = n.cross(m).norm().atan2(n.dot(m));
                    creases += turn * points[a].dist(points[b]);
                }
            }
        }
    }
    let mut corners = 0.0;
    for &v in inner {
        let mut angles = 0.0;
        for f in faces {
            if let Some(k) = f.iter().position(|&x| x == v) {
                let (a, b) = (f[(k + f.len() - 1) % f.len()], f[(k + 1) % f.len()]);
                let (u, w) = (points[a] - points[v], points[b] - points[v]);
                angles += u.cross(w).norm().atan2(u.dot(w));
            }
        }
        corners += TAU - angles;
    }
    area * t + 0.5 * t * t * creases + t * t * t * corners / 3.0
}

#[test]
fn a_rounded_thicken_mitres_near_flat_creases() {
    // An open box whose walls bulge out by `bulge` at half height: each wall is two trapezoids
    // meeting at a crease that turns by about 2e-7 rad. The round there is a fraction of a micron
    // wide. The offset walls meet at a mitre and the upright rounds meet across the same plane.
    for (bulge, t, z, mitred) in [
        (1e-6, 1.0, 5.0, true),
        (2e-7, 1.0, 5.0, true),
        (7e-7, 1.0, 5.0, true),
        (8e-7, 1.0, 5.0, true),
        (1.5e-6, 1.0, 5.0, true),
        (2e-6, 1.0, 5.0, true),
        (1e-5, 1.0, 5.0, true),
        // Unequal slopes: the upright edges no longer reflect in the wall bisectors.
        (1e-5, 1.0, 3.0, true),
        // With this bulge the mitre exceeds the round by about 1.25e-7 mm per mm of thickness.
        (0.005, 0.5, 5.0, true),
        (0.005, 1.0, 5.0, false),
        (0.05, 1.0, 5.0, false),
    ] {
        let sections = [(10.0, 0.0), (10.0 + bulge, z), (10.0, 10.0)]
            .map(|(w, z)| Section::new(Profile::rect(Vec2::ZERO, w, w), at(0.0, 0.0, z)));
        let b = loft(&sections, true, "box").unwrap();
        let bottom = faces_named(&b, "box.start");
        let faces: Vec<_> = b.face_ids().filter(|f| !bottom.contains(f)).collect();
        let open = from_faces(&b, &faces).unwrap();
        let out = thicken(&open, t, 0.0, Corners::Rounded, "t")
            .unwrap_or_else(|e| panic!("bulge {bulge:e}, thickness {t}: {e}"));
        assert!(check::check(&out).is_empty());
        let middle_round = out.face_ids().any(|f| {
            matches!(&out.face(f).surface, Surface::Cylinder(c)
                if (c.frame.origin.z - z).abs() < crate::tol::LINEAR
                    && c.frame.z.z.abs() < crate::tol::ANGULAR)
        });
        assert_eq!(middle_round, !mitred, "bulge {bulge:e}, thickness {t}");
        // Corners counterclockwise from (+, +): the top's, the bulge's and the bottom's.
        let h = 5.0 + 0.5 * bulge;
        let ring =
            |r: f64, z: f64| [(r, r), (-r, r), (-r, -r), (r, -r)].map(|(x, y)| Vec3::new(x, y, z));
        let points: Vec<Vec3> = [ring(5.0, 10.0), ring(h, z), ring(5.0, 0.0)].concat();
        let mut sheet = vec![vec![0, 1, 2, 3]];
        for k in 0..4 {
            let n = (k + 1) % 4;
            sheet.push(vec![4 + k, 4 + n, n, k]);
            sheet.push(vec![8 + k, 8 + n, 4 + n, 4 + k]);
        }
        let inner: Vec<usize> = (0..8).collect();
        close(measure::volume(&out), steiner(&points, &sheet, &inner, t));
    }
}

#[test]
fn a_mitre_is_local_to_the_crease() {
    // Two unequal arms with a shallow convex turn, a right-angled concave fold and an
    // independent cylindrical sheet. The concave fold removes one square from the section.
    let p = Vec2::new;
    let slope = 2e-4_f64;
    let pts = [
        p(0.0, 0.0),
        p(4.0, 0.0),
        p(10.0, 6.0 * slope),
        p(10.0, 6.0),
        p(-2.0, 6.0),
        p(-2.0, -3.0),
        p(0.0, -3.0),
    ];
    let mut b = extrude(
        &Profile::polygon(&pts, &["a", "b", "c", "d", "e", "f", "g"]),
        &Frame::WORLD,
        4.0,
        "p",
    )
    .unwrap();
    let tube = cylinder(&at(25.0, 0.0, 0.0), 2.0, 4.0, "tube").unwrap();
    b.append(&tube);
    let open = from_faces(&b, &named(&b, &["p.g", "p.a", "p.b", "tube.side"])).unwrap();
    let out = thicken(&open, 1.0, 0.0, Corners::Rounded, "t").unwrap();
    assert!(check::check(&out).is_empty());
    let area = 3.0 + 4.0 + 6.0 * slope.hypot(1.0) - 1.0 + (slope.atan() / 2.0).tan();
    close(measure::volume(&out), 4.0 * (area + 5.0 * PI));
    assert!(faces_named(&out, "t.round").is_empty());
    assert_eq!(faces_named(&out, "p.a").len(), 2);
}

#[test]
fn a_mitre_between_a_flat_wall_and_a_cylinder() {
    // The circular arc turns a quarter turn after a small kink at the end of the straight arm.
    // The extra section area at the kink is half the turn times the squared thickness.
    let turn = 2e-5_f64;
    let r = 3.0;
    let p = Vec2::new;
    let center = p(-r * turn.sin(), r * turn.cos());
    let end = center + p(r * turn.cos(), r * turn.sin());
    let profile = Profile::outline(vec![
        NamedSegment::line(p(-4.0, 0.0), Vec2::ZERO, "flat"),
        NamedSegment::arc(center, r, turn - PI / 2.0, PI / 2.0, "arc"),
        NamedSegment::line(end, p(-4.0, end.y), "top"),
        NamedSegment::line(p(-4.0, end.y), p(-4.0, 0.0), "left"),
    ]);
    let b = extrude(&profile, &Frame::WORLD, 5.0, "p").unwrap();
    let open = from_faces(&b, &named(&b, &["p.flat", "p.arc"])).unwrap();
    let out = thicken(&open, 1.0, 0.0, Corners::Rounded, "t").unwrap();
    assert!(check::check(&out).is_empty());
    close(
        measure::volume(&out),
        5.0 * (4.0 + 7.0 * PI / 4.0 + turn / 2.0),
    );
    assert!(faces_named(&out, "t.round").is_empty());
}

#[test]
fn a_mitre_ending_at_a_ball_corner() {
    // A pyramid with one almost flat fold. Its apex still needs a spherical patch after the
    // two front normals collapse to one; the two neighboring sectors must share its cuts.
    use crate::sew::{Piece, Span, sew};
    let p = Vec3::new;
    let points = [
        p(-4.0, -3.0, 0.0),
        p(0.0, -3.0000004, 0.0),
        p(4.0, -3.0, 0.0),
        p(4.0, 3.0, 0.0),
        p(-4.0, 3.0, 0.0),
        p(0.0, 0.0, 5.0),
    ];
    let flat = |ids: &[usize], name| {
        let spans = (0..ids.len())
            .map(|i| Span::line(points[ids[i]], points[ids[(i + 1) % ids.len()]]).unwrap())
            .collect();
        Piece::planar(vec![spans], name).unwrap()
    };
    let walls: Vec<_> = (0..5).map(|i| vec![i, (i + 1) % 5, 5]).collect();
    let mut pieces: Vec<_> = walls.iter().map(|w| flat(w, "wall")).collect();
    pieces.push(flat(&[4, 3, 2, 1, 0], "base"));
    let solid = sew(&pieces, crate::tol::LINEAR, "p").unwrap();
    let open = from_faces(&solid, &named(&solid, &["p.wall"])).unwrap();
    let out = thicken(&open, 1.0, 0.0, Corners::Rounded, "t").unwrap();
    assert!(check::check(&out).is_empty());
    close(measure::volume(&out), steiner(&points, &walls, &[5], 1.0));
    assert_eq!(
        out.face_ids()
            .filter(|&f| matches!(out.face(f).surface, Surface::Cylinder(_)))
            .count(),
        4
    );
}
