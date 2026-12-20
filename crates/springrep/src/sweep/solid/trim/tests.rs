use super::section::{Section, Shape};
use super::{PLAIN_SEARCH, Reach};
use crate::{
    check,
    math::{Frame, Point3, Vec3},
    measure,
    primitive::{block, torus},
    sweep::{Motion, solid},
};

// A torus's depth has a closed form: the tube's radius less the distance from its middle circle.
#[test]
fn a_torus_section_reads_the_depth_of_a_tube() {
    let frame = Frame::new(Vec3::new(1.0, -2.0, 0.5), Vec3::new(0.3, 0.4, 1.0), Vec3::X).unwrap();
    let (big, small) = (3.0, 1.0);
    let ring = torus(&frame, big, small, "ring").unwrap();
    let section = Section::of(&ring).unwrap();
    for k in 0..500 {
        let a = k as f64 * 0.731;
        let p = Point3::new(
            4.0 * (a * 1.3).sin(),
            4.0 * (a * 0.7).cos(),
            2.0 * (a * 2.1).sin(),
        ) + frame.origin;
        let l = frame.to_local(p);
        let rho = (l.x * l.x + l.y * l.y).sqrt();
        let want = small - ((rho - big).powi(2) + l.z * l.z).sqrt();
        let got = section.depth(p);
        assert!((got - want).abs() <= 1e-12, "{got} {want} at {p:?}");
    }
}

// A box's depth has a closed form: the least of how far a point lies behind its six faces, which
// inside is the distance to the nearest face and outside minus how far it lies beyond the face
// plane it is farthest past.
#[test]
fn a_box_reads_its_depth_from_its_faces_planes() {
    let (lo, size) = (Vec3::new(1.0, -2.0, 0.5), Vec3::new(2.0, 3.0, 5.0));
    let b = block(&Frame::WORLD.translated(lo), size, "box").unwrap();
    let shape = Shape::of(&b).unwrap();
    assert!(matches!(shape, Shape::Convex(_)));
    for k in 0..500 {
        let a = k as f64 * 0.731;
        let f = Vec3::new(
            0.5 + 0.8 * (a * 1.3).sin(),
            0.5 + 0.8 * (a * 0.7).cos(),
            0.5 + 0.8 * (a * 2.1).sin(),
        );
        let d = Vec3::new(f.x * size.x, f.y * size.y, f.z * size.z);
        let want = [d.x, d.y, d.z, size.x - d.x, size.y - d.y, size.z - d.z]
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        let got = shape.depth(lo + d);
        assert!((got - want).abs() <= 1e-12, "{got} {want} at {d:?}");
    }
}

/// The volume a torus (radii `big`, `small`, about `frame`) sweeps slid straight down by `drop`,
/// by the midpoint rule over upright lines `h` apart: along each, the stretches inside the torus,
/// each from its closed form `(|q|² + R² − r²)² = 4R²(|q|² − (q·a)²)`, run down by `drop` and
/// joined.
fn slid_torus_volume(frame: &Frame, big: f64, small: f64, drop: f64, h: f64) -> f64 {
    let inside = |p: Point3| {
        let l = frame.to_local(p);
        let rho = (l.x * l.x + l.y * l.y).sqrt();
        (rho - big).powi(2) + l.z * l.z < small * small
    };
    let reach = big + small;
    let (z0, z1) = (frame.origin.z - reach, frame.origin.z + reach);
    let n = ((2.0 * reach) / h).ceil() as i64;
    let steps = 400;
    let mut total = 0.0;
    for i in 0..n {
        for j in 0..n {
            let x = frame.origin.x - reach + h * (i as f64 + 0.5);
            let y = frame.origin.y - reach + h * (j as f64 + 0.5);
            let at = |k: usize| z0 + (z1 - z0) * k as f64 / steps as f64;
            let mut ends = Vec::new();
            let mut last = inside(Point3::new(x, y, at(0)));
            for k in 1..=steps {
                let now = inside(Point3::new(x, y, at(k)));
                if now != last {
                    let (mut lo, mut hi) = (at(k - 1), at(k));
                    for _ in 0..50 {
                        let m = 0.5 * (lo + hi);
                        if inside(Point3::new(x, y, m)) == last {
                            lo = m;
                        } else {
                            hi = m;
                        }
                    }
                    ends.push(0.5 * (lo + hi));
                }
                last = now;
            }
            let mut length = 0.0;
            let mut cur: Option<(f64, f64)> = None;
            for w in ends.chunks(2) {
                let (lo, hi) = (w[0] - drop, w[1]);
                cur = match cur {
                    Some((a, b)) if lo <= b => Some((a, b.max(hi))),
                    Some((a, b)) => {
                        length += b - a;
                        Some((lo, hi))
                    }
                    None => Some((lo, hi)),
                };
            }
            if let Some((a, b)) = cur {
                length += b - a;
            }
            total += length;
        }
    }
    total * h * h
}

// A ring leaning 65° pushed straight down: past a lean of atan √((R − r)/r) its inner outline, seen
// along the push, folds into two swallowtails, and the faces it sweeps run into each other there.
// The trimmed sweep is a valid solid of the volume its upright lines add up to.
#[test]
fn a_ring_pushed_past_its_fold_is_trimmed_where_it_folds() {
    let lean = 65f64.to_radians();
    let frame = Frame::new(
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(lean.sin(), 0.0, lean.cos()),
        Vec3::X,
    )
    .unwrap();
    let ring = torus(&frame, 3.0, 1.0, "ring").unwrap();
    let b = solid(&ring, &Motion::Slide(Vec3::new(0.0, 0.0, -8.0)), "push").unwrap();
    assert!(check::check(&b).is_empty());
    let volume = measure::volume(&b);
    let want = slid_torus_volume(&frame, 3.0, 1.0, 8.0, 0.02);
    assert!((volume - want).abs() <= 1e-4 * want, "{volume} {want}");
}

// The block under the plane z = 0 less the trimmed sweep of the leaning ring: the sweep is symmetric
// through the origin, where the ring's path is halved, so the block loses half of it. The plane
// cuts each face of the sheet's self-crossing, and the cut curve passes the vertex there twice.
#[test]
fn a_block_less_a_ring_pushed_past_its_fold_loses_half_of_it() {
    let lean = 65f64.to_radians();
    let frame = Frame::new(
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(lean.sin(), 0.0, lean.cos()),
        Vec3::X,
    )
    .unwrap();
    let ring = torus(&frame, 3.0, 1.0, "ring").unwrap();
    let b = solid(&ring, &Motion::Slide(Vec3::new(0.0, 0.0, -8.0)), "push").unwrap();
    let block = crate::primitive::block(
        &Frame::WORLD.translated(Vec3::new(-8.0, -8.0, -8.0)),
        Vec3::new(16.0, 16.0, 8.0),
        "block",
    )
    .unwrap();
    let cut = crate::boolean::difference(&block, &b).unwrap();
    assert!(check::check(&cut).is_empty());
    let want = 2048.0 - 0.5 * measure::volume(&b);
    let got = measure::volume(&cut);
    assert!((got - want).abs() <= 1e-8 * want, "{got} {want}");
}

/// The volume within `r` of the helix of radius `a` about the z axis rising `rise` a turn, from
/// turn 0 to `turns`, by the midpoint rule over upright lines `h` apart: along each, the stretches
/// within `r` of the helix, each end pinned by bisection, the distance the least over the helix's
/// parameter (samples, then Newton steps on the squared distance).
fn helix_tube_volume(a: f64, rise: f64, turns: f64, r: f64, h: f64) -> f64 {
    let end = turns * std::f64::consts::TAU;
    let k = rise / std::f64::consts::TAU;
    let dist2 = |p: Point3, s: f64| {
        let (x, y, z) = (p.x - a * s.cos(), p.y - a * s.sin(), p.z - k * s);
        x * x + y * y + z * z
    };
    let near = |p: Point3| {
        let n = 400;
        let mut best = (f64::INFINITY, 0.0);
        for i in 0..=n {
            let s = end * i as f64 / n as f64;
            let d = dist2(p, s);
            if d < best.0 {
                best = (d, s);
            }
        }
        let mut s = best.1;
        for _ in 0..30 {
            let ds = 1e-6;
            let (f0, fp, fm) = (dist2(p, s), dist2(p, s + ds), dist2(p, s - ds));
            let g = (fp - fm) / (2.0 * ds);
            let hh = (fp - 2.0 * f0 + fm) / (ds * ds);
            if hh <= 0.0 {
                break;
            }
            s = (s - g / hh).clamp(0.0, end);
        }
        dist2(p, s).min(best.0) <= r * r
    };
    let reach = a + r;
    let (z0, z1) = (-r, k * end + r);
    let n = ((2.0 * reach) / h).ceil() as i64;
    let steps = 200;
    let mut total = 0.0;
    for i in 0..n {
        for j in 0..n {
            let x = -reach + h * (i as f64 + 0.5);
            let y = -reach + h * (j as f64 + 0.5);
            let at = |q: usize| z0 + (z1 - z0) * q as f64 / steps as f64;
            let mut last = near(Point3::new(x, y, at(0)));
            let mut from = if last { Some(at(0)) } else { None };
            for q in 1..=steps {
                let now = near(Point3::new(x, y, at(q)));
                if now != last {
                    let (mut lo, mut hi) = (at(q - 1), at(q));
                    for _ in 0..40 {
                        let m = 0.5 * (lo + hi);
                        if near(Point3::new(x, y, m)) == last {
                            lo = m;
                        } else {
                            hi = m;
                        }
                    }
                    let z = 0.5 * (lo + hi);
                    match from.take() {
                        Some(f) => total += z - f,
                        None => from = Some(z),
                    }
                }
                last = now;
            }
        }
    }
    total * h * h
}

// A ball of radius 2 screwed two turns round a helix of radius 1.5 rising 3 a turn: the helix's
// radius of curvature, (1.5² + (3/2π)²)/1.5 ≈ 1.65, is less than the ball's, so the tube about it
// folds on its inner side, and the turns, 3 apart, run into each other. The trimmed sweep is a
// valid solid of the volume within 2 of the helix.
#[test]
fn a_ball_screwed_round_a_helix_tighter_than_itself_is_trimmed_where_it_folds() {
    let ball = crate::primitive::sphere(
        &Frame::WORLD.translated(Vec3::new(1.5, 0.0, 0.0)),
        2.0,
        "ball",
    )
    .unwrap();
    let screw = crate::sweep::Helix {
        origin: Point3::ZERO,
        axis: Vec3::Z,
        rise: 3.0 / std::f64::consts::TAU,
        sign: 1.0,
    };
    let m = Motion::Screw {
        screw,
        from: 0.0,
        to: 2.0 * std::f64::consts::TAU,
    };
    let b = solid(&ball, &m, "screw").unwrap();
    assert!(check::check(&b).is_empty());
    let volume = measure::volume(&b);
    let want = helix_tube_volume(1.5, 3.0, 2.0, 2.0, 0.1);
    assert!((volume - want).abs() <= 2e-3 * want, "{volume} {want}");
}

fn leaning_ring() -> crate::topo::Brep {
    let lean = 65f64.to_radians();
    let frame = Frame::new(
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(lean.sin(), 0.0, lean.cos()),
        Vec3::X,
    )
    .unwrap();
    torus(&frame, 3.0, 1.0, "ring").unwrap()
}

fn two_turns_of_a_tight_screw() -> Motion {
    Motion::Screw {
        screw: crate::sweep::Helix {
            origin: Point3::ZERO,
            axis: Vec3::Z,
            rise: 3.0 / std::f64::consts::TAU,
            sign: 1.0,
        },
        from: 0.0,
        to: 2.0 * std::f64::consts::TAU,
    }
}

// The depth is read at fewer places along a point's path than its samples, and its peaks are
// climbed by another method: the deepest reach of each point is the one every sample and a
// golden-section search give, and so is whether the body reaches it. A peak at a corner of the
// depth is as sharp as the bracket of `τ` it is climbed to, times the point's speed.
#[test]
fn the_deepest_reach_is_the_one_every_sample_gives() {
    let ring = leaning_ring();
    let ball = crate::primitive::sphere(
        &Frame::WORLD.translated(Vec3::new(1.5, 0.0, 0.0)),
        2.0,
        "ball",
    )
    .unwrap();
    let drum = crate::primitive::cylinder(
        &Frame::WORLD.translated(Vec3::new(2.0, 0.0, -1.0)),
        1.0,
        2.0,
        "drum",
    )
    .unwrap();
    let turn = Motion::Turn {
        origin: Point3::ZERO,
        axis: Vec3::new(0.2, 1.0, 0.1),
        from: 0.3,
        to: 4.0,
    };
    let cases = [
        (&ring, Motion::Slide(Vec3::new(0.0, 0.0, -8.0))),
        (&ball, two_turns_of_a_tight_screw()),
        (&drum, turn),
        (&drum, Motion::Slide(Vec3::new(40.0, 3.0, 0.0))),
    ];
    for (body, motion) in &cases {
        let reach = Reach::new(body, motion, (0.0, 1.0)).unwrap();
        let (mut held, mut free) = (0, 0);
        let bbox = measure::bbox(body);
        let (mid, half) = ((bbox.min + bbox.max) * 0.5, bbox.max - bbox.min);
        for k in 0..4000 {
            let a = k as f64 * 0.917;
            let tau = (a * 0.37).sin().abs();
            // Points about the body where the motion has carried it.
            let reach_out = 0.6 * (a * 0.53).sin().abs();
            let p = motion.rate(tau).0.point(Point3::new(
                mid.x + reach_out * half.x * (a * 1.3).sin(),
                mid.y + reach_out * half.y * (a * 0.7).cos(),
                mid.z + reach_out * half.z * (a * 2.1).sin(),
            ));
            let (got, holds) = (reach.deepest(p), reach.holds(p));
            PLAIN_SEARCH.set(true);
            let (want, plain) = (reach.deepest(p), reach.holds(p));
            PLAIN_SEARCH.set(false);
            assert!(
                (got - want).abs() <= 1e-7 * reach.size,
                "{got} {want} at {p:?}"
            );
            if (want - reach.hair).abs() > 1e-7 * reach.size {
                assert_eq!(holds, plain, "{got} {want} at {p:?}");
                assert_eq!(holds, want > reach.hair);
            }
            if holds {
                held += 1;
            } else {
                free += 1;
            }
        }
        assert!(held > 200 && free > 200, "{held} {free}");
    }
}

// A trimmed sweep is the same solid whichever way the depth's peaks and the curves' points are
// searched for.
#[test]
fn a_trimmed_sweep_is_the_one_the_plain_searches_trim() {
    let ring = leaning_ring();
    let ball = crate::primitive::sphere(
        &Frame::WORLD.translated(Vec3::new(1.5, 0.0, 0.0)),
        2.0,
        "ball",
    )
    .unwrap();
    for (body, motion) in [
        (&ring, Motion::Slide(Vec3::new(0.0, 0.0, -8.0))),
        (&ball, two_turns_of_a_tight_screw()),
    ] {
        let fast = solid(body, &motion, "sw").unwrap();
        PLAIN_SEARCH.set(true);
        let plain = solid(body, &motion, "sw");
        PLAIN_SEARCH.set(false);
        assert!(check::check(&fast).is_empty());
        super::super::tests::assert_same_solid(&fast, &plain.unwrap(), 1e-9);
    }
}

// A swept sheet cut to a rectangle of its parameters is the same sweep over less of each.
#[test]
fn a_swept_sheet_cut_to_a_rectangle_keeps_its_curve_and_motion() {
    use crate::{
        geom::{Curve, Line, Surface},
        loft::rail::Rail,
        math::Vec2,
        sweep,
    };
    let line = Curve::Line(Line {
        origin: Point3::new(2.0, -3.0, 0.0),
        dir: Vec3::new(0.0, 0.6, 0.8),
    });
    let screw = sweep::Helix {
        origin: Point3::new(0.0, 0.0, 0.0),
        axis: Vec3::Z,
        rise: 0.3,
        sign: 1.0,
    };
    let rail = Rail::of_curve(&line, 0.0, 5.0).unwrap();
    let whole = Surface::Nurbs(Box::new(sweep::screw_sheet(&rail, &screw, 4.0).unwrap()));
    let (lo, hi) = (Vec2::new(0.7, 0.25), Vec2::new(2.9, 0.8));
    let Some(Surface::Nurbs(cut)) = super::restrict::restricted(&whole, lo, hi) else {
        panic!("a spline sheet is cut to a spline sheet");
    };
    assert_eq!(cut.domain(), ((lo.x, hi.x), (lo.y, hi.y)));
    let swept = cut.swept().expect("the cut keeps what swept it");
    for i in 0..=20 {
        for j in 0..=8 {
            let (u, v) = (
                lo.x + (hi.x - lo.x) * i as f64 / 20.0,
                lo.y + (hi.y - lo.y) * j as f64 / 8.0,
            );
            let carried = swept.motion.pose(u).point(swept.generator.eval(v));
            assert!(carried.dist(cut.eval(u, v)) <= 2.0 * sweep::SCREW_FIT);
            assert!(cut.eval(u, v).dist(whole.eval(u, v)) <= 1e-12);
        }
    }
}

fn near_orthogonal_tumble(from_deg: f64, to_deg: f64) -> Motion {
    let (lean, tilt) = (1f64.to_radians(), 89f64.to_radians());
    let (from, to) = (from_deg.to_radians(), to_deg.to_radians());
    Motion::Then(
        Box::new(Motion::Turn {
            origin: Point3::new(2.0, 0.0, 0.0),
            axis: Vec3::Z,
            from: 1.01 * from,
            to: 1.01 * to,
        }),
        Box::new(Motion::Turn {
            origin: Point3::ZERO,
            axis: Vec3::new(tilt.cos(), tilt.sin() * lean.cos(), tilt.sin() * lean.sin()),
            from: -from,
            to: -to,
        }),
    )
}

#[test]
fn trimmed_tumbling_cube() {
    let (lo, side) = (Vec3::new(2.4, -0.6, 1.4), 1.2);
    let cube = block(
        &Frame::WORLD.translated(lo),
        Vec3::new(side, side, side),
        "cube",
    )
    .unwrap();
    let (from, to) = (-75f64.to_radians(), 75f64.to_radians());
    let motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: Vec3::new(2.0, 0.0, 0.0),
            axis: Vec3::Z,
            from: 0.25 * from,
            to: 0.25 * to,
        }),
        Box::new(Motion::Turn {
            origin: Vec3::new(0.0, 0.5, 0.5),
            axis: Vec3::X,
            from: -from,
            to: -to,
        }),
    );
    let swept = super::super::moving::sweep_trimmed(&cube, &motion, "sw").unwrap();
    let issues = check::check(&swept);
    assert!(issues.is_empty(), "{issues:?}");
    // The swept solid holds the cube wherever the motion has it: what the two have in common
    // is the whole cube, whose volume is its side cubed.
    for tau in [0.0, 0.3, 0.5, 1.0] {
        let mut placed = cube.clone();
        placed.transform(&motion.rate(tau).0);
        let common = crate::boolean::intersection(&swept, &placed).unwrap();
        let (v, want) = (measure::volume(&common), side * side * side);
        assert!(
            (v - want).abs() <= 1e-6 * want,
            "at {tau}: the common part {v:.10}, the cube {want:.10}"
        );
    }
}

#[test]
fn trimmed_thin_near_orthogonal_tumbling_torus() {
    let ring = torus(
        &Frame::WORLD.translated(Vec3::new(2.02, 0.0, 1.0)),
        1.0,
        0.08,
        "ring",
    )
    .unwrap();
    let motion = near_orthogonal_tumble(-180.0, 0.0);
    let ref_b = super::super::moving::sweep_by_spans(&ring, &motion, "ref").unwrap();
    let swept = super::super::moving::sweep_trimmed(&ring, &motion, "trim").unwrap();
    let issues = check::check(&swept);
    assert!(issues.is_empty(), "{issues:?}");
    let (v, want) = (measure::volume(&swept), measure::volume(&ref_b));
    let rel = (v - want).abs() / want;
    assert!(rel <= 1e-6, "volume {v:.10} vs {want:.10} (rel {rel:.3e})");
}

#[test]
fn trimmed_thick_near_orthogonal_tumbling_torus() {
    let ring = torus(
        &Frame::WORLD.translated(Vec3::new(2.02, 0.0, 1.0)),
        1.0,
        0.35,
        "ring",
    )
    .unwrap();
    let motion = near_orthogonal_tumble(-180.0, 0.0);
    let ref_b = super::super::moving::sweep_by_spans(&ring, &motion, "ref").unwrap();
    let swept = super::super::moving::sweep_trimmed(&ring, &motion, "trim").unwrap();
    let issues = check::check(&swept);
    assert!(issues.is_empty(), "{issues:?}");
    let (v, want) = (measure::volume(&swept), measure::volume(&ref_b));
    let rel = (v - want).abs() / want;
    assert!(rel <= 1e-6, "volume {v:.10} vs {want:.10} (rel {rel:.3e})");
}

// A block two wide slid four along x passes through the box from 0 to 6: a line along its middle
// is a unit deep in it but for a unit at each end, where its depth is the distance from the end.
#[test]
fn a_line_through_a_swept_block_is_open_only_where_it_comes_out() {
    use crate::geom::{Curve, Line};
    let b = block(&Frame::WORLD, Vec3::new(2.0, 2.0, 2.0), "box").unwrap();
    let motion = Motion::Slide(Vec3::new(4.0, 0.0, 0.0));
    let reach = Reach::new(&b, &motion, (0.0, 1.0)).unwrap();
    let (line, len) =
        Line::through(Point3::new(-2.0, 1.0, 1.0), Point3::new(8.0, 1.0, 1.0)).unwrap();
    let open = super::crossed::open_ranges(&Curve::Line(line), (0.0, len), &reach);
    // The line's parameter is its x plus 2. All of it outside the box is open. A stretch is
    // proved buried once its middle is deeper than it is long, so once it starts deeper than
    // half its length: of the ten halvings, the stretches of the sixth on, under a twentieth
    // long, leave less than that open inside the box.
    assert_eq!(open.len(), 2, "{open:?}");
    let (a, b) = (open[0], open[1]);
    assert!(a.0 == 0.0 && a.1 >= 2.0 && a.1 <= 2.05, "{open:?}");
    assert!(b.1 == len && b.0 <= 8.0 && b.0 >= 7.95, "{open:?}");
}

fn bevel_pinion_tooth() -> (crate::topo::Brep, Motion) {
    use crate::{
        loft::{Section, loft},
        profile::Profile,
    };
    let outer = 15.0 * 5f64.sqrt();
    let r5 = 5f64.sqrt();
    let (g, d) = (
        Vec3::new(2.0 / r5, 0.0, 1.0 / r5),
        Vec3::new(-1.0 / r5, 0.0, 2.0 / r5),
    );
    let half = |u: f64| std::f64::consts::PI / 2.0 - u * 20f64.to_radians().tan();
    let section = |s: f64| {
        let k = s / outer;
        let pts = [
            crate::math::Vec2::new(-2.5 * k, -half(-2.5) * k),
            crate::math::Vec2::new(2.5 * k, -half(2.5) * k),
            crate::math::Vec2::new(2.5 * k, half(2.5) * k),
            crate::math::Vec2::new(-2.5 * k, half(-2.5) * k),
        ];
        let prof = Profile::polygon(&pts, &["f0", "f1", "f2", "f3"]);
        let plane = Frame::new(g * s, g, d).unwrap();
        Section::new(prof, plane)
    };
    let tooth = loft(
        &[section(outer - 12.0), section(outer + 2.0)],
        true,
        "tooth",
    )
    .unwrap();
    let motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: Point3::ZERO,
            axis: Vec3::X,
            from: -60f64.to_radians(),
            to: 60f64.to_radians(),
        }),
        Box::new(Motion::Turn {
            origin: Point3::ZERO,
            axis: Vec3::Z,
            from: -30f64.to_radians(),
            to: 30f64.to_radians(),
        }),
    );
    (tooth, motion)
}

fn hypoid_pinion_tooth() -> (crate::topo::Brep, Motion) {
    let (mut tooth, _) = bevel_pinion_tooth();
    let r5 = 5f64.sqrt();
    let phi = (24.0 / (75.0 - 5.0 * r5)).asin();
    tooth.transform(&crate::math::Transform::rotation(
        Point3::ZERO,
        Vec3::Z,
        phi,
    ));
    let motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: Point3::new(0.0, 12.0, 0.0),
            axis: Vec3::X,
            from: -70f64.to_radians(),
            to: 70f64.to_radians(),
        }),
        Box::new(Motion::Turn {
            origin: Point3::ZERO,
            axis: Vec3::Z,
            from: -70f64.to_radians() * 7.0 / 15.0,
            to: 70f64.to_radians() * 7.0 / 15.0,
        }),
    );
    (tooth, motion)
}

// The two below trim sweeps of many pieces, and take ten and twenty seconds each: run them with
// `cargo test --release -- --ignored trimmed_`.

#[test]
#[ignore = "takes about 20 s"]
fn trimmed_bevel_pinion_tooth() {
    let (tooth, motion) = bevel_pinion_tooth();
    let swept = super::super::moving::sweep_trimmed(&tooth, &motion, "trim").unwrap();
    let issues = check::check(&swept);
    assert!(issues.is_empty(), "{issues:?}");
    // The swept solid holds the tooth at every instant: it is larger than the tooth at three.
    let at = |tau: f64| {
        let mut placed = tooth.clone();
        placed.transform(&motion.rate(tau).0);
        placed
    };
    let ends = crate::boolean::union(&at(0.0), &at(1.0)).unwrap();
    let held = measure::volume(&crate::boolean::union(&ends, &at(0.5)).unwrap());
    let v = measure::volume(&swept);
    assert!(
        v > held,
        "volume {v:.6} vs the tooth at three instants {held:.6}"
    );
}

#[test]
#[ignore = "takes about 10 s"]
fn trimmed_hypoid_pinion_tooth() {
    let (tooth, motion) = hypoid_pinion_tooth();
    let swept = super::super::moving::sweep_trimmed(&tooth, &motion, "trim").unwrap();
    let issues = check::check(&swept);
    assert!(issues.is_empty(), "{issues:?}");
}
