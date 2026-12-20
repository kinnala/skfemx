use std::f64::consts::PI;

use super::charmap::CharMap;
use super::{Ctx, Span};
use crate::{
    math::{Frame, Vec3},
    primitive::block,
    sweep::solid::Motion,
};

// Two cones rolling on each other: turned by t about x and by t/2 about z, the body turns at t = 0
// about the line along (2, 0, 1), and a box whose ends are square to that line holds them in their
// own planes there. Each face's grazing curve at the end of the span stopping there is the limit
// of its curves just inside, read off cubic extrapolation from four places a thousandth apart.
#[test]
fn grazing_curves_run_on_to_a_span_end_where_faces_stand_still() {
    let g = Vec3::new(2.0, 0.0, 1.0).unit().unwrap();
    let d = Vec3::new(-1.0, 0.0, 2.0).unit().unwrap();
    let frame = Frame::new(g * 25.0 - d * 2.0 - Vec3::Y * 1.5, g, d).unwrap();
    let body = block(&frame, Vec3::new(4.0, 3.0, 10.0), "tooth").unwrap();
    let a = PI / 18.0;
    let motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: Vec3::ZERO,
            axis: Vec3::X,
            from: -a,
            to: a,
        }),
        Box::new(Motion::Turn {
            origin: Vec3::ZERO,
            axis: Vec3::Z,
            from: -a / 2.0,
            to: a / 2.0,
        }),
    );
    let span = Span {
        at: (0.0, 0.5),
        held: (false, true),
    };
    let ctx = Ctx::new(&crate::ctx::Ctx::NONE, &body, &motion, span, None).unwrap();
    let h = 1e-3;
    let mut checked = 0;
    for f in 0..ctx.faces.len() {
        if ctx.faces[f].still {
            continue;
        }
        for map in CharMap::of(&ctx, f).unwrap() {
            let (lo, hi) = map.range();
            let x = 0.5 * (lo + hi);
            let Some(end) = map.point(0.5, x) else {
                continue;
            };
            let at = |k: f64| map.point(0.5 - k * h, x).unwrap();
            let guess = at(1.0) * 4.0 - at(2.0) * 6.0 + at(3.0) * 4.0 - at(4.0);
            assert!(end.dist(guess) < 1e-9, "face {f}: {end:?} {guess:?}");
            checked += 1;
        }
    }
    assert!(checked >= 4, "{checked}");
}

// No candidate face produced by `Ctx::laterals` for the bevel tooth or tumbling torus/cube may
// hold a fold (normal turnover / cusp curve) inside its domain, but those whose sheet's fin plan
// was refused: those are taken to fold, so the sweep is united and trimmed rather than assembled
// from them, and each is listed below by body, span, face and reason. The list may only shrink: a
// face that joins it fails the test, and a fix that clears one must take it off.
#[test]
fn no_moving_candidate_face_holds_a_fold_inside_it() {
    use crate::math::Point3;
    use crate::primitive::{block as make_block, torus};
    use crate::sweep::solid::moving::{held, stills};

    // 1. Bevel pinion tooth (two perpendicular turns).
    let outer = 15.0 * 5f64.sqrt();
    let r5 = 5f64.sqrt();
    let (g, d) = (
        Vec3::new(2.0 / r5, 0.0, 1.0 / r5),
        Vec3::new(-1.0 / r5, 0.0, 2.0 / r5),
    );
    let half = |u: f64| PI / 2.0 - u * 20f64.to_radians().tan();
    let section = |s: f64| {
        let k = s / outer;
        let pts = [
            crate::math::Vec2::new(-2.5 * k, -half(-2.5) * k),
            crate::math::Vec2::new(2.5 * k, -half(2.5) * k),
            crate::math::Vec2::new(2.5 * k, half(2.5) * k),
            crate::math::Vec2::new(-2.5 * k, half(-2.5) * k),
        ];
        let prof = crate::profile::Profile::polygon(&pts, &["f0", "f1", "f2", "f3"]);
        let plane = Frame::new(g * s, g, d).unwrap();
        crate::loft::Section::new(prof, plane)
    };
    let tooth = crate::loft::loft(
        &[section(outer - 12.0), section(outer + 2.0)],
        true,
        "tooth",
    )
    .unwrap();
    let bevel_motion = Motion::Then(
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

    // 2. Tumbling torus (near-orthogonal turns).
    let ring = torus(
        &Frame::new(Point3::new(0.0, 0.0, 0.0), Vec3::X, Vec3::Y).unwrap(),
        2.0,
        0.3,
        "ring",
    )
    .unwrap();
    let torus_motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: Point3::new(0.0, 0.0, -1.0),
            axis: Vec3::X,
            from: 0.0,
            to: 1.0,
        }),
        Box::new(Motion::Turn {
            origin: Point3::new(0.0, 0.0, -1.0),
            axis: Vec3::new(0.0, 0.99, 0.141).unit().unwrap(),
            from: 0.0,
            to: 1.0,
        }),
    );

    // 3. Tumbling cube.
    let cube = make_block(
        &Frame::new(Point3::new(1.5, -0.6, -0.6), Vec3::X, Vec3::Y).unwrap(),
        Vec3::new(1.2, 1.2, 1.2),
        "cube",
    )
    .unwrap();
    let cube_motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: Point3::ZERO,
            axis: Vec3::Z,
            from: 0.0,
            to: 1.0,
        }),
        Box::new(Motion::Turn {
            origin: Point3::new(0.0, 0.0, 1.0),
            axis: Vec3::X,
            from: 0.0,
            to: 0.7,
        }),
    );

    // 4. Hypoid pinion tooth (skew-axis turns).
    let phi = (24.0 / (75.0 - 5.0 * r5)).asin();
    let mut hypoid_tooth = tooth.clone();
    hypoid_tooth.transform(&crate::math::Transform::rotation(
        Point3::ZERO,
        Vec3::Z,
        phi,
    ));
    let hypoid_motion = Motion::Then(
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

    let mut all_folded = Vec::new();
    let mut doubted: std::collections::BTreeMap<(&str, usize, usize), usize> = Default::default();
    // Which of a face's plans is refused first, and so the reason given, can turn on rounding in
    // the platform's own functions: the faces are pinned, and each reason is one of these.
    let reasons = [
        "along a cusp edge whose rate along its kernel cannot be told from its rounding",
        "along a cusp edge whose rate along its kernel vanishes along it",
        "along a cusp edge that cannot be followed across the span",
        "along a double curve that cannot be followed",
        "at a swallowtail point that cannot be found",
        "where its crossing with the body cannot be followed",
    ];
    for (label, body, motion) in [
        ("bevel_tooth", &tooth, &bevel_motion),
        ("hypoid_tooth", &hypoid_tooth, &hypoid_motion),
        ("tumbling_torus", &ring, &torus_motion),
        ("tumbling_cube", &cube, &cube_motion),
    ] {
        let mut stops = vec![0.0];
        stops.extend(stills(body, motion));
        stops.push(1.0);
        let last = stops.len() - 2;
        let held_at = |tau: f64| body.face_ids().any(|f| held(body, motion, f, tau));
        let ends = (held_at(0.0), held_at(1.0));
        for (i, w) in stops.windows(2).enumerate() {
            let span = Span {
                at: (w[0], w[1]),
                held: (i > 0 || ends.0, i < last || ends.1),
            };
            let mut ctx = Ctx::new(&crate::ctx::Ctx::NONE, body, motion, span, None).unwrap();
            ctx.laterals("test").unwrap();
            for (si, side) in ctx.sides.iter().enumerate() {
                if let Some(why) = &side.doubt {
                    assert!(
                        side.folds,
                        "{label} {i} {si}: a doubted side not taken to fold"
                    );
                    let why = why.trim_start_matches(
                        "a sweep along a motion whose velocity changes on the body, whose swept face folds ",
                    );
                    assert!(
                        reasons.contains(&why),
                        "{label} {i} {si}: taken to fold for a reason not listed: {why}"
                    );
                    *doubted.entry((label, i, side.owner)).or_default() += 1;
                    continue;
                }
                if side.whole && side.folds {
                    let dom = crate::boolean::domain::Domain::new(
                        side.face.surface.clone(),
                        side.face.reversed,
                        side.face.loops.clone(),
                    );
                    all_folded.push((
                        label,
                        i,
                        si,
                        side.owner,
                        side.face.surface.kind(),
                        dom.lo,
                        dom.hi,
                    ));
                }
            }
        }
    }
    assert!(
        all_folded.is_empty(),
        "{} candidate whole faces still hold a fold: {all_folded:#?}",
        all_folded.len()
    );
    // Body, span and the body's face, and how many of its swept faces.
    let listed: std::collections::BTreeMap<(&str, usize, usize), usize> = [
        (("bevel_tooth", 0, 4), 2),
        (("bevel_tooth", 0, 5), 2),
        (("bevel_tooth", 1, 4), 2),
        (("bevel_tooth", 1, 5), 2),
        (("hypoid_tooth", 0, 0), 3),
        (("hypoid_tooth", 0, 1), 1),
        (("hypoid_tooth", 0, 2), 2),
        (("hypoid_tooth", 0, 3), 1),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        doubted, listed,
        "the faces taken to fold where a fin plan was refused"
    );
}
/// A cylinder about z, its middle at (3, 0, 1.5) and its seam turned off the x direction, tumbled:
/// turned about z, and at once about the line along x through (0, 0, 1).
fn tumbled_cylinder() -> (crate::topo::Brep, Motion) {
    let frame = Frame::new(Vec3::new(3.0, 0.0, 0.7), Vec3::Z, Vec3::X).unwrap();
    let mut body = crate::primitive::cylinder(&frame, 0.5, 1.6, "cylinder").unwrap();
    body.transform(&crate::math::Transform::rotation(
        Vec3::new(3.0, 0.0, 1.5),
        Vec3::Z,
        37f64.to_radians(),
    ));
    let motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: Vec3::ZERO,
            axis: Vec3::Z,
            from: 0.0,
            to: 1.0,
        }),
        Box::new(Motion::Turn {
            origin: Vec3::new(0.0, 0.0, 1.0),
            axis: Vec3::X,
            from: 0.0,
            to: 0.7,
        }),
    );
    (body, motion)
}

// Tumbled from where it stands, a ball's center (3, 0, 1.5) starts moving along y, across its axis
// z: its grazing circle then runs through both poles. The ball is turned about its center so its
// axis runs the way its center moves on the whole, where the center moves across it at no instant,
// and is then the same ball, turned again by nothing.
#[test]
fn a_ball_whose_center_starts_moving_across_its_axis_is_turned_to_its_way() {
    let (_, motion) = tumbled_cylinder();
    let center = crate::math::Point3::new(3.0, 0.0, 1.5);
    let frame = Frame::new(center, Vec3::Z, Vec3::X).unwrap();
    let ball = crate::primitive::sphere(&frame, 0.6, "ball").unwrap();
    let turned = super::seams::turned_off(&ball, &motion).expect("the ball starts across its axis");
    assert!(crate::check::check(&turned).is_empty());
    let (a, b) = (
        crate::measure::volume(&ball),
        crate::measure::volume(&turned),
    );
    assert!((a - b).abs() <= 1e-9 * a, "{a} {b}");
    let f = turned.face_ids().next().unwrap();
    let crate::geom::Surface::Sphere(s) = &turned.face(f).surface else {
        panic!("a ball turned is a ball");
    };
    assert!(s.frame.origin.dist(center) <= 1e-12);
    // The center's velocity at the start, (0, 3 − 0.7·0.5, 0), lies along the new axis's way.
    let w = motion.body_twist(0.0).at(center);
    assert!(
        s.frame.z.dot(w).abs() > 0.5 * w.norm(),
        "{:?} {w:?}",
        s.frame.z
    );
    assert!(super::seams::turned_off(&turned, &motion).is_none());
}

// Tumbled, a cylinder drawn with its seam along x starts tangent to its side all along that seam:
// the velocity at the start, (0, 3.5 − 0.7 (z − 1), 0), lies in the side's tangent plane there. The
// seam is turned off that line, the body left as it is otherwise, and turned once it grazes nowhere
// along its length as the motion starts or stops, so it is not turned again.
#[test]
fn a_seam_the_motion_starts_grazing_along_is_turned_off_it() {
    let (_, motion) = tumbled_cylinder();
    let frame = Frame::new(Vec3::new(3.0, 0.0, 0.7), Vec3::Z, Vec3::X).unwrap();
    let body = crate::primitive::cylinder(&frame, 0.5, 1.6, "cylinder").unwrap();
    let turned = super::seams::turned_off(&body, &motion).expect("the seam grazes as it starts");
    assert!(crate::check::check(&turned).is_empty());
    let (a, b) = (
        crate::measure::volume(&body),
        crate::measure::volume(&turned),
    );
    assert!((a - b).abs() <= 1e-9 * a, "{a} {b}");
    assert!(super::seams::turned_off(&turned, &motion).is_none());
    // Turned already, as `tumbled_cylinder` draws it, its seam is left where it is.
    let (drawn, _) = tumbled_cylinder();
    assert!(super::seams::turned_off(&drawn, &motion).is_none());
}

// The turn about z carries each of the tumbled cylinder's ends within its own plane, so the planes
// an end passes through are those of the turn about the line along x through (0, 0, 1): the planes
// that touch a cylinder about that line, 0.3 in radius for the end at z = 0.7 and 1.3 for the one
// at z = 2.3. That line lies on the body's side of both ends, so each half-space the body fills at
// an instant holds all of that cylinder: where an end grazes a point of it, the end has just held
// it and holds it again. The face each end's grazing line sweeps bounds only what the end's
// outward-moving part sweeps, from within, and lies inside the whole sweep.
#[test]
fn the_ends_of_a_tumbled_cylinder_bound_their_own_sweeps_from_within() {
    let (body, motion) = tumbled_cylinder();
    let span = Span {
        at: (0.0, 1.0),
        held: (false, false),
    };
    let mut ctx = Ctx::new(&crate::ctx::Ctx::NONE, &body, &motion, span, None).unwrap();
    ctx.laterals("test").unwrap();
    let mut ends = std::collections::BTreeSet::new();
    for side in ctx.sides.iter().filter(|s| s.whole && s.edge.is_none()) {
        if matches!(
            ctx.faces[side.owner].surface,
            crate::geom::Surface::Plane(_)
        ) {
            assert!(
                side.inner,
                "an end's swept face is taken to bound the whole"
            );
            ends.insert(side.owner);
        }
    }
    assert_eq!(
        ends.len(),
        2,
        "each end sweeps a face along its grazing line"
    );
}

fn crossed(turn: f64) -> (crate::topo::Brep, Motion) {
    let deg = |x: f64| x.to_radians();
    let frame = Frame::new(crate::math::Point3::new(3.0, 0.0, 2.0), Vec3::Z, Vec3::X).unwrap();
    let ring = crate::primitive::torus(&frame, 1.0, 0.22, "ring").unwrap();
    let (l, a, h) = (deg(45.0), deg(20.0), std::f64::consts::FRAC_1_SQRT_2);
    let motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: crate::math::Point3::new(2.0, 0.0, 0.0),
            axis: Vec3::Z,
            from: 0.7 * deg(-100.0),
            to: 0.7 * deg(100.0),
        }),
        Box::new(Motion::Turn {
            origin: crate::math::Point3::new(0.0, h * l.cos(), h * l.sin()),
            axis: Vec3::new(a.cos(), a.sin() * l.cos(), a.sin() * l.sin()),
            from: turn * deg(-100.0),
            to: turn * deg(100.0),
        }),
    );
    (ring, motion)
}

// The events of the fold search along a segment read the other way: the same roots at the
// mirrored places and the same signs in the reverse order.
fn reversed(events: &[super::roots::Event]) -> Vec<super::roots::Event> {
    use super::roots::Event;
    events
        .iter()
        .rev()
        .map(|e| match *e {
            Event::Root(s) => Event::Root(1.0 - s),
            sign => sign,
        })
        .collect()
}

fn same_events(a: &[super::roots::Event], b: &[super::roots::Event]) -> bool {
    use super::roots::Event;
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| match (x, y) {
            (Event::Root(x), Event::Root(y)) => (x - y).abs() < 1e-9,
            _ => x == y,
        })
}

// The two forms of the fold invariant, `G` of `F` and of `F̃` toward a held end, never take
// opposite proved signs over a piece of a segment: checked over 64 pieces of it.
fn forms_agree(map: &CharMap, q0: crate::math::Vec2, q1: crate::math::Vec2) -> bool {
    use super::roots::Bound;
    use crate::sweep::solid::funnel::iv::Iv;
    let g = super::roots::bounds_along(map, q0, q1);
    (0..64).all(|i| {
        let s = Iv::new(i as f64 / 64.0, (i + 1) as f64 / 64.0);
        let signs: Vec<bool> = g
            .over(s)
            .iter()
            .filter(|b| !b.v.holds_zero())
            .map(|b| b.v.lo > 0.0)
            .collect();
        signs.windows(2).all(|w| w[0] == w[1])
    })
}

// The rolling cones' box of `grazing_curves_run_on_to_a_span_end_where_faces_stand_still`, held
// at `τ = 0.5`, at the upper end of the span before it and the lower end of the span after: only
// the faces the motion holds in their own surfaces there read `F̃` toward that end, and their
// rates vanish all over them at it. Along sides of their planes from the held end into the span,
// read either way, the search finds the same roots and signs, its two forms never at odds.
#[test]
fn a_fold_search_toward_a_held_end_reads_alike_either_way_and_only_where_the_face_is_held() {
    use crate::math::Vec2;
    use crate::sweep::solid::funnel::iv::D;
    let g = Vec3::new(2.0, 0.0, 1.0).unit().unwrap();
    let d = Vec3::new(-1.0, 0.0, 2.0).unit().unwrap();
    let frame = Frame::new(g * 25.0 - d * 2.0 - Vec3::Y * 1.5, g, d).unwrap();
    let body = block(&frame, Vec3::new(4.0, 3.0, 10.0), "tooth").unwrap();
    let a = PI / 18.0;
    let motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: Vec3::ZERO,
            axis: Vec3::X,
            from: -a,
            to: a,
        }),
        Box::new(Motion::Turn {
            origin: Vec3::ZERO,
            axis: Vec3::Z,
            from: -a / 2.0,
            to: a / 2.0,
        }),
    );
    let mut checked = [0; 2];
    for (at, held, end) in [
        ((0.0, 0.5), (false, true), 1),
        ((0.5, 1.0), (true, false), 0),
    ] {
        let span = Span { at, held };
        let ctx = Ctx::new(&crate::ctx::Ctx::NONE, &body, &motion, span, None).unwrap();
        let tau_e = if end == 0 { at.0 } else { at.1 };
        let inside = if end == 0 { at.0 + 0.2 } else { at.1 - 0.2 };
        let mut unheld = 0;
        for f in 0..ctx.faces.len() {
            if ctx.faces[f].still {
                continue;
            }
            let holds = super::held(&body, &motion, ctx.faces[f].id, tau_e);
            for map in CharMap::of(&ctx, f).unwrap() {
                let ends = map.still_ends();
                assert_eq!(ends[1 - end], None, "face {f}");
                assert_eq!(ends[end], holds.then_some(tau_e), "face {f}");
                if !holds {
                    unheld += 1;
                    continue;
                }
                // Held: the rate vanishes over the face at the end, to rounding.
                let face = &ctx.faces[f];
                let surface = &face.surface;
                let tw = super::roots::Twist::of(&motion, D::constant(tau_e), Vec3::ZERO).unwrap();
                for i in 0..=4 {
                    for j in 0..=4 {
                        let u = face.dom.lo.x + (face.dom.hi.x - face.dom.lo.x) * i as f64 / 4.0;
                        let v = face.dom.lo.y + (face.dom.hi.y - face.dom.lo.y) * j as f64 / 4.0;
                        let p = super::roots::Patch::of(surface, D::constant(u), D::constant(v))
                            .unwrap();
                        let rate = super::roots::rates(&p, &tw, false).f.v;
                        assert!(
                            rate.lo.abs().max(rate.hi.abs()) < 1e-9,
                            "face {f}: {rate:?}"
                        );
                    }
                }
                let (lo, hi) = map.range();
                for k in 1..4 {
                    let y = lo + (hi - lo) * k as f64 / 4.0;
                    let (q0, q1) = (Vec2::new(tau_e, y), Vec2::new(inside, lo + (hi - lo) * 0.5));
                    if map.uv_at(q0).is_none() || map.uv_at(q1).is_none() {
                        continue;
                    }
                    let there = super::roots::on_segment(&map, q0, q1).unwrap();
                    let back = super::roots::on_segment(&map, q1, q0).unwrap();
                    assert!(same_events(&there, &reversed(&back)), "{there:?} {back:?}");
                    assert!(forms_agree(&map, q0, q1) && forms_agree(&map, q1, q0));
                    checked[end] += 1;
                }
            }
        }
        assert!(unheld > 0);
    }
    assert!(checked[0] >= 4 && checked[1] >= 4, "{checked:?}");
}

// The crossed ring turned the other way, over the span from `τ = 0.75` to `0.84`, short of where
// it grazes along a whole meridian: along the side of each torus plane at `0.75` the search finds
// each place where the cusp function changes sign, as a fine scan of it in floating point sees
// them, and no other; among them two close together that a sampled search reads as none.
#[test]
fn a_fold_search_along_the_reversed_crossing_finds_each_change_of_sign() {
    use super::roots::Event;
    use crate::math::Vec2;
    let (ring, motion) = crossed(-1.0);
    let span = Span {
        at: (0.75, 0.84),
        held: (false, false),
    };
    let ctx = Ctx::new(&crate::ctx::Ctx::NONE, &ring, &motion, span, None).unwrap();
    let mut most = 0;
    for f in 0..ctx.faces.len() {
        for map in CharMap::of(&ctx, f).unwrap() {
            let (lo, hi) = map.range();
            let (q0, q1) = (Vec2::new(0.75, lo), Vec2::new(0.75, hi));
            let events = super::roots::on_segment(&map, q0, q1).unwrap();
            let found: Vec<f64> = events
                .iter()
                .filter_map(|e| match e {
                    Event::Root(s) => Some(*s),
                    Event::Sign(_) => None,
                })
                .collect();
            let sheet = super::tails::Sheet::new(&map);
            let n = 1 << 14;
            let mut seen = Vec::new();
            let mut last: Option<f64> = None;
            for i in 0..=n {
                let s = i as f64 / n as f64;
                let Some((c, _)) = sheet.cusp(q0.lerp(q1, s)) else {
                    continue;
                };
                if let Some(l) = last
                    && (l < 0.0) != (c < 0.0)
                {
                    seen.push(s);
                }
                last = Some(c);
            }
            assert_eq!(found.len(), seen.len(), "{found:?} {seen:?}");
            for (a, b) in found.iter().zip(&seen) {
                assert!((a - b).abs() <= 1.0 / n as f64, "{found:?} {seen:?}");
            }
            most = most.max(found.len());
        }
    }
    assert!(most >= 4, "{most}");
}

// The crossing of the sheet with the face at each end of `ctx`'s span, its function `C` the sheet's
// distance from the face over `w²`, read by quadrature of the distance's second derivatives near the
// end line and directly further in. Each check is held to the error it carries: the readings agree
// where they hand over to the quotient's rounding there and the rule's own; the end line's jet and
// the quadrature agree to the trapezoid rule's error, read from the rates themselves; and the
// curvature read a hundred-thousandth apart is the curvature read further apart, to that reading's
// error and rounding over its step's square, through the band where the quotient lost the places'
// rounding over `w²`.
fn crossing_reads_smoothly(ctx: &Ctx, map: &CharMap) {
    use super::tails::{NEAR, Sheet, cap_crossing};
    let eps = f64::EPSILON;
    let sheet = Sheet::new(map);
    for (end, tau) in [(0.0, ctx.span.0), (1.0, ctx.span.1)] {
        let cross = cap_crossing(&sheet, ctx.pose(tau), end);
        // At `w` in from the end line: `C`, its rate along `w` and its rate along `x`.
        let inward = if end == 0.0 { 1.0 } else { -1.0 };
        let at = |w: f64, x: f64| {
            let (v, g) = cross(&[end + inward * w, x]).unwrap();
            (v[0], inward * g[0][0], g[0][1])
        };
        for k in 0..16 {
            let x = (k as f64 + 0.5) / 16.0;
            let c = at(0.0, x).0;
            // The rounding the rule's reading carries, relative to its size: its integrand, second
            // derivatives of a distance read by jets from places near unit size, carries some six
            // hundred times rounding.
            let rule = |v: f64| 1e3 * eps * (1.0 + v.abs());
            // Where the readings hand over: the quotient loses the places' rounding over `w²`,
            // and its rate over `w³`.
            let places = ctx.size;
            let (inner, outer) = (at(NEAR - 1e-12, x), at(NEAR, x));
            let gap = 1e-12 * (1.0 + outer.1.abs());
            assert!(
                (inner.0 - outer.0).abs()
                    <= rule(outer.0) + 16.0 * eps * places / (NEAR * NEAR) + gap,
                "{end} {x} {inner:?} {outer:?}"
            );
            // The rates: the two readings have been seen to part by up to three parts in ten
            // thousand million, more than either's rounding and not yet explained (two rules agree
            // with each other there), and far less than a Newton step or a tangent minds.
            for (a, b) in [(inner.1, outer.1), (inner.2, outer.2)] {
                assert!(
                    (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                    "{end} {x} {inner:?} {outer:?}"
                );
            }
            // The trapezoid rule from the end line's jet, against its error `−w³·C‴/12`, `C‴` read
            // from the rates at the end line, halfway and at `w`, taken twice for the next order,
            // and the readings' rounding. A wrong value or rate at the end line would stand off by
            // far more.
            let edge = at(0.0, x);
            let w = 1e-3;
            let (mid, far) = (at(0.5 * w, x), at(w, x));
            let third = (far.1 - 2.0 * mid.1 + edge.1) / (0.25 * w * w);
            let residual = far.0 - edge.0 - 0.5 * w * (edge.1 + far.1);
            let bound = 2.0 * w.powi(3) * third.abs() / 12.0 + 4.0 * rule(c) + w * rule(edge.1);
            assert!(residual.abs() <= bound, "{end} {x} {residual} {bound}");
            // The curvature, centred: a hundred-thousandth apart against five times that, whose
            // own error is `h²·C⁗/12`, `C⁗` read from the same places.
            let f = |w: f64| at(w, x).0;
            let second = |w: f64, h: f64| (f(w - h) - 2.0 * f(w) + f(w + h)) / (h * h);
            for w in [1.5e-4, 1e-3, 5e-3] {
                let (hf, hc) = (1e-5, 5e-5);
                let (fine, coarse) = (second(w, hf), second(w, hc));
                let fourth = (f(w - 2.0 * hc) - 4.0 * f(w - hc) + 6.0 * f(w) - 4.0 * f(w + hc)
                    + f(w + 2.0 * hc))
                    / hc.powi(4);
                let bound = hc * hc * fourth.abs() / 12.0 * 2.0
                    + 4.0 * rule(f(w)) / (hf * hf)
                    + 16.0 * rule(f(w)) / (hc * hc);
                assert!(
                    (fine - coarse).abs() <= bound,
                    "{end} {x} {w} {fine} {coarse} {bound}"
                );
            }
        }
    }
}

// The ring turned about two skew lines, over the last quarter of its motion but a hundredth: its
// sheets fold, and the crossing of one with the ring where the span starts leaves the end line
// bending sharply. Its crossings read smoothly from both end lines, and every plane's fins are
// planned, none refused. The ring turned the other way about the second line over the whole
// motion, four times the span and so each derivative in the scaled plane four times the more per
// order, reads as smoothly.
#[test]
fn a_crossing_with_the_face_at_a_span_end_reads_smoothly_from_its_end_line() {
    for (turn, at) in [(1.0, (0.76, 1.0)), (-1.0, (0.0, 0.5))] {
        let (ring, motion) = crossed(turn);
        let span = Span {
            at,
            held: (false, false),
        };
        let ctx = Ctx::new(&crate::ctx::Ctx::NONE, &ring, &motion, span, None).unwrap();
        let mut planned = 0;
        for f in 0..ctx.faces.len() {
            for map in CharMap::of(&ctx, f).unwrap() {
                crossing_reads_smoothly(&ctx, &map);
                let sheet = super::tails::Sheet::new(&map);
                if turn == 1.0 && !sheet.roots_along(span.at.0, 2048).is_empty() {
                    assert!(super::fins::plan(&ctx, &map, f).unwrap().is_some());
                    planned += 1;
                }
            }
        }
        assert!(turn != 1.0 || planned >= 2, "{planned}");
    }
}

/// The links of a unit-high strip two wide, counter-clockwise from (0, 0) through its corners 0 to
/// 3, then `chords`, each as its ends and points.
/// A chord's ends and points.
type StripChord<'a> = (usize, usize, &'a [(f64, f64)]);

fn strip_with(chords: &[StripChord]) -> Vec<super::graph::Link> {
    use crate::math::Vec2;
    let corners = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)];
    let mut links: Vec<super::graph::Link> = (0..4)
        .map(|k| {
            let (a, b): ((f64, f64), (f64, f64)) = (corners[k], corners[(k + 1) % 4]);
            super::graph::Link {
                a: k,
                b: (k + 1) % 4,
                pts: (0..=4)
                    .map(|i| {
                        let t = f64::from(i) / 4.0;
                        Vec2::new(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
                    })
                    .collect(),
            }
        })
        .collect();
    for &(a, b, pts) in chords {
        links.push(super::graph::Link {
            a,
            b,
            pts: pts.iter().map(|&(x, y)| Vec2::new(x, y)).collect(),
        });
    }
    links
}

/// The links of each region, each region's sorted, and the regions in order.
fn links_of(regions: &[super::graph::Region]) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = regions
        .iter()
        .map(|r| {
            let mut v: Vec<usize> = r.loops.iter().flatten().map(|e| e.0).collect();
            v.sort_unstable();
            v
        })
        .collect();
    out.sort();
    out
}

// A chord from corner 2 to corner 3 that leaves each tangentially to the side between them and
// runs just outside it near both, as a crossing with the body leaves a cusp edge's ends on the
// grazing curve, closer to that curve than its polyline: the chord's ends alone split the strip,
// into the lens between it and that side and the rest.
#[test]
fn a_chord_tangent_to_a_face_side_at_its_ends_splits_the_face_by_its_ends() {
    let chord: &[(f64, f64)] = &[
        (2.0, 1.0),
        (1.9, 1.001),
        (1.0, 0.8),
        (0.1, 1.001),
        (0.0, 1.0),
    ];
    let links = strip_with(&[(2, 3, chord)]);
    let regions = super::fins::split_by_ends(&links, 4, 4).expect("split by its ends");
    assert_eq!(links_of(&regions), vec![vec![0, 1, 3, 4], vec![2, 4]]);
}

// Two chords joined at a node inside the strip run from corner 1 to corner 3 as one cut.
#[test]
fn chords_joined_inside_a_face_split_it_as_one_cut() {
    let one: &[(f64, f64)] = &[(2.0, 0.0), (1.0, 0.5)];
    let two: &[(f64, f64)] = &[(1.0, 0.5), (0.0, 1.0)];
    let links = strip_with(&[(1, 4, one), (4, 3, two)]);
    let regions = super::fins::split_by_ends(&links, 4, 4).expect("split by its ends");
    assert_eq!(links_of(&regions), vec![vec![0, 3, 4, 5], vec![1, 2, 4, 5]]);
}

// Three chords meeting at a node inside the strip make no single cut from side to side: they are
// left to the parameter graph.
#[test]
fn chords_meeting_three_at_a_node_inside_a_face_are_not_split_by_their_ends() {
    let one: &[(f64, f64)] = &[(2.0, 0.0), (1.0, 0.5)];
    let two: &[(f64, f64)] = &[(1.0, 0.5), (0.0, 1.0)];
    let three: &[(f64, f64)] = &[(1.0, 0.5), (2.0, 1.0)];
    let links = strip_with(&[(1, 4, one), (4, 3, two), (4, 2, three)]);
    assert!(super::fins::split_by_ends(&links, 4, 4).is_none());
}

// A cube 1.2 on a side about (3, 0, 1.5), turned about z through (2, 0, 0) by ±70° and at once
// about a line through (0, ½, ½) leaning 20° off x by ±100°. Its faces' sheets are planes' sweeps,
// which run past each face's sides, where a cusp edge's end on an end line can lie off the face;
// and its sheets' fits stray about their tolerance over long stretches. Every side over each span
// is made.
#[test]
fn a_cube_turned_about_two_skew_lines_has_each_side_made() {
    use crate::math::Point3;
    use crate::sweep::solid::moving::{held, stills};
    let d = 100f64.to_radians();
    let (l, a, h) = (
        45f64.to_radians(),
        20f64.to_radians(),
        std::f64::consts::FRAC_1_SQRT_2,
    );
    let motion = Motion::Then(
        Box::new(Motion::Turn {
            origin: Point3::new(2.0, 0.0, 0.0),
            axis: Vec3::Z,
            from: -0.7 * d,
            to: 0.7 * d,
        }),
        Box::new(Motion::Turn {
            origin: Point3::new(0.0, h * l.cos(), h * l.sin()),
            axis: Vec3::new(a.cos(), a.sin() * l.cos(), a.sin() * l.sin()),
            from: -d,
            to: d,
        }),
    );
    let cube = block(
        &Frame::WORLD.translated(Vec3::new(2.4, -0.6, 0.9)),
        Vec3::new(1.2, 1.2, 1.2),
        "cube",
    )
    .unwrap();
    let mut stops = vec![0.0];
    stops.extend(stills(&cube, &motion));
    stops.push(1.0);
    let last = stops.len() - 2;
    let held_at = |tau: f64| cube.face_ids().any(|f| held(&cube, &motion, f, tau));
    let ends = (held_at(0.0), held_at(1.0));
    for (i, w) in stops.windows(2).enumerate() {
        let span = Span {
            at: (w[0], w[1]),
            held: (i > 0 || ends.0, i < last || ends.1),
        };
        let mut ctx = Ctx::new(&crate::ctx::Ctx::NONE, &cube, &motion, span, None).unwrap();
        ctx.laterals("test").unwrap();
    }
}
