//! Rolling balls along plates whose plan runs from one arc into the next at a slight kink, as an
//! outline written to a few digits does: past an end where the next arc's wall runs on all but
//! tangentially from the round's wall, and through a vertex where the chain itself kinks within
//! the tangency tolerance. Each round is forced to roll, though a torus sweeps it, and comes out
//! that torus where the rolling ball builds it outright, its section the same all along, and
//! fitted elsewhere. Its volume is held to one worked from its sections and every point of it to
//! its ball's. A round named on one arc that runs on round the next at a kink within the chain
//! angle is built as it comes, two tori ending at the kink.

use std::f64::consts::PI;

use crate::{
    blend::{fillet, force_rolling},
    check,
    geom::Surface,
    math::{Frame, Point3, Vec2, Vec3},
    measure,
    mesh::{self, MeshOptions},
    numeric::gauss_fixed,
    profile::{NamedSegment, Profile},
    sweep::extrude,
    topo::Brep,
};

/// The plates' height and the round's radius.
const H: f64 = 10.0;
const R: f64 = 1.0;

/// A plate `H` high on a plan that runs from the origin out along the angle `start` to the arc
/// `big` of radius `r1` about the origin, round it to the angle `turn`, on along the arc `small`
/// of radius `r2` that leaves there along the first's tangent turned inward by `kink`, through
/// `sweep`, and straight back to the second arc's centre and to the origin. The second arc's
/// centre with the plate.
fn bent_plate(r1: f64, r2: f64, start: f64, turn: f64, kink: f64, sweep: f64) -> (Brep, Vec2) {
    let at = |c: Vec2, r: f64, a: f64| c + Vec2::new(a.cos(), a.sin()) * r;
    let p = at(Vec2::ZERO, r1, turn);
    let c2 = at(p, -r2, turn + kink);
    let q = at(c2, r2, turn + kink + sweep);
    let s0 = at(Vec2::ZERO, r1, start);
    let profile = Profile::outline(vec![
        NamedSegment::arc(Vec2::ZERO, r1, start, turn - start, "big"),
        NamedSegment::arc(c2, r2, turn + kink, sweep, "small"),
        NamedSegment::line(q, c2, "back"),
        NamedSegment::line(c2, Vec2::ZERO, "mid"),
        NamedSegment::line(Vec2::ZERO, s0, "front"),
    ]);
    let frame = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
    (extrude(&profile, &frame, H, "p").unwrap(), c2)
}

/// The top's rim along the wall `big` rounded `R`, made by the rolling ball.
fn rounded(body: &Brep) -> Brep {
    force_rolling(true);
    let out = fillet(body, &[("p.end", "p.big")], R, "g");
    force_rolling(false);
    out.unwrap()
}

/// The result valid and watertight.
fn sound(b: &Brep) {
    let issues = check::check(b);
    assert!(issues.is_empty(), "{issues:?}");
    let m = mesh::tessellate(b, &MeshOptions::new(0.05, 0.3)).unwrap();
    for s in b.solid_ids() {
        assert!(mesh::report(b, &m, s).watertight());
    }
}

/// The largest distance of any point of the round's faces, at even steps of their parameters,
/// from the nearest ball `R` round a point of one of the circles `centres` (each a centre and a
/// radius in plan, at the height `H − R`).
fn off_balls(b: &Brep, centres: &[(Vec2, f64)]) -> f64 {
    let mut worst = 0.0f64;
    for f in b.face_ids() {
        if !b.face(f).names.iter().any(|n| n.feature == "g") {
            continue;
        }
        let s = &b.face(f).surface;
        // A fitted face over its whole domain; a torus over the rectangle of parameters between
        // its corners, its edges on parameter lines.
        let ((u0, u1), (v0, v1)) = match s {
            Surface::Nurbs(n) => n.domain(),
            Surface::Torus(_) => {
                let corners: Vec<Point3> = b
                    .face(f)
                    .loops
                    .iter()
                    .flat_map(|&lp| b.lp(lp).coedges.clone())
                    .map(|c| b.vertex(b.coedge_start(c)).point)
                    .collect();
                let first = s.project(corners[0]);
                let uv: Vec<Vec2> = corners.iter().map(|&p| s.project_near(p, first)).collect();
                let lo = |g: fn(&Vec2) -> f64| uv.iter().map(g).fold(f64::INFINITY, f64::min);
                let hi = |g: fn(&Vec2) -> f64| uv.iter().map(g).fold(f64::NEG_INFINITY, f64::max);
                ((lo(|q| q.x), hi(|q| q.x)), (lo(|q| q.y), hi(|q| q.y)))
            }
            other => panic!("a rolled round is fitted or a torus, not {}", other.kind()),
        };
        for i in 0..=32 {
            for j in 0..=8 {
                let p: Point3 = s.eval(
                    u0 + (u1 - u0) * i as f64 / 32.0,
                    v0 + (v1 - v0) * j as f64 / 8.0,
                );
                let off = centres
                    .iter()
                    .map(|&(c, rho)| {
                        let across = (Vec2::new(p.x, p.y) - c).norm() - rho;
                        (across.hypot(p.z - (H - R)) - R).abs()
                    })
                    .fold(f64::INFINITY, f64::min);
                worst = worst.max(off);
            }
        }
    }
    worst
}

/// The round's section on a wall standing square to the top: the corner square of side `R` less
/// the quarter disk, its area and its centroid's depth into the wall,
/// R(5/6 − π/4)/(1 − π/4).
fn section() -> (f64, f64) {
    let area = R * R * (1.0 - PI / 4.0);
    (area, R * (5.0 / 6.0 - PI / 4.0) / (1.0 - PI / 4.0))
}

#[test]
fn a_rolled_round_ending_where_the_next_arc_runs_on_all_but_tangentially_is_trimmed_by_it() {
    // The big arc's wall runs on into the small one's at a kink of 0.1 (5.7°), past the 5° within
    // which the small arc's edge would run on in the round's chain, and little enough for the
    // small wall's surface to cut the contact on the big one at a glancing angle. The round rolls
    // on past the end, a torus about the
    // origin, and the small wall's cylinder trims it: in each half plane about the origin, a
    // point of the section at depth u into the big wall, ρ = r1 − u from the origin, is taken
    // from the front's plane at `start` round to where the circle ρ about the origin leaves the
    // small arc's disk, past the kink. That angle is the circles' crossing, α + acos(a/ρ), α the
    // small arc's centre's angle and a = (ρ² − r2² + d²)/2d, d its distance; the section's height
    // at depth u is R − √(2Ru − u²). So what the round takes is ∫ h(u)·(φ(ρ) − start)·ρ du over
    // u in [0, R], by Gauss–Legendre quadrature (Davis and Rabinowitz, Methods of Numerical
    // Integration, 1984) in w = √u, on panels graded toward the wall, where both h and φ turn
    // fast: φ moves as √(θ² + 2κu), θ the kink and κ the arcs' curvatures' difference.
    let (r1, r2) = (30.0, 6.0);
    let (start, turn) = (-PI / 6.0, PI / 6.0);
    let (body, c2) = bent_plate(r1, r2, start, turn, 0.1, PI / 3.0);
    let out = rounded(&body);
    sound(&out);
    assert!(off_balls(&out, &[(Vec2::ZERO, r1 - R)]) < 1e-6);
    // Its section the same all along the big arc, the round is the torus about the origin of the
    // circle `r1 − R` out and `H − R` up and of the ball's radius, built outright.
    let rounds: Vec<&Surface> = out
        .face_ids()
        .filter(|&f| out.face(f).names.iter().any(|n| n.feature == "g"))
        .map(|f| &out.face(f).surface)
        .collect();
    let [Surface::Torus(t)] = rounds[..] else {
        panic!("the round is one torus, not {rounds:?}");
    };
    assert!(
        (t.major - (r1 - R)).abs() < 1e-12 && (t.minor - R).abs() < 1e-12,
        "{t:?}"
    );
    assert!(t.frame.z.cross(Vec3::Z).norm() < 1e-12, "{t:?}");
    assert!(
        t.frame.origin.dist(Vec3::new(0.0, 0.0, H - R)) < 1e-12,
        "{t:?}"
    );

    let (d, alpha) = (c2.norm(), c2.y.atan2(c2.x));
    let leaves = |rho: f64| {
        let a = (rho * rho - r2 * r2 + d * d) / (2.0 * d);
        alpha + (a / rho).clamp(-1.0, 1.0).acos()
    };
    let mut taken_at = |w: f64| {
        let u = w * w;
        let rho = r1 - u;
        let h = R - (2.0 * R * u - u * u).max(0.0).sqrt();
        h * (leaves(rho) - start) * rho * 2.0 * w
    };
    let top = R.sqrt();
    let grades = [0.0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0];
    let expected: f64 = grades
        .windows(2)
        .map(|g| gauss_fixed(&mut taken_at, g[0] * top, g[1] * top, 24))
        .sum();
    // The same with half the panels' nodes, to show the quadrature has settled.
    let coarse: f64 = grades
        .windows(2)
        .map(|g| gauss_fixed(&mut taken_at, g[0] * top, g[1] * top, 16))
        .sum();
    assert!((expected - coarse).abs() < 1e-10, "{expected} {coarse}");
    let taken = measure::volume(&body) - measure::volume(&out);
    assert!((taken - expected).abs() < 1e-9, "{taken} {expected}");
    // More than the round to the vertex alone, by Pappus's centroid theorem.
    let (area, depth) = section();
    assert!(taken > area * (r1 - depth) * (turn - start) + 1e-3);
}

#[test]
fn a_rolled_round_through_a_vertex_kinked_within_the_tolerance_fits_either_side() {
    // The big arc runs on into the small one at a kink of 1e-7, within the tangency tolerance,
    // so the round runs round both as one chain. Its sections square to either arc's edge at the
    // vertex stand 1e-7 apart along the ball's path, a step no cubic through them follows: each
    // side's segment ends on its own, and the two share the section between. What the round
    // takes is each arc's section turned about the arc's centre, by Pappus's centroid theorem,
    // the front and back being half planes through those centres.
    let (r1, r2) = (30.0, 20.0);
    let (start, sweep) = (-PI / 6.0, 2.0 * PI / 9.0);
    let (body, c2) = bent_plate(r1, r2, start, 0.0, 1e-7, sweep);
    let out = rounded(&body);
    sound(&out);
    assert!(off_balls(&out, &[(Vec2::ZERO, r1 - R), (c2, r2 - R)]) < 1e-6);
    let (area, depth) = section();
    let expected = area * ((r1 - depth) * -start + (r2 - depth) * sweep);
    let taken = measure::volume(&body) - measure::volume(&out);
    assert!((taken - expected).abs() < 1e-6, "{taken} {expected}");
}

#[test]
fn a_round_named_on_one_arc_runs_on_round_the_next_at_a_kink_within_the_chain_angle() {
    // The big arc runs on into the small one at a kink inward, within the chain's 5°, so a round
    // named on the big arc alone runs round both, each to its own edge's end at the kink, the
    // plane there through the arc's centre. Past the kink the two runs overlap in the wedge
    // between those planes, and the solid loses the larger of the two cuts there: each arc's
    // section turned about its centre (Pappus) less the overlap. At depth y into a wall a run
    // takes the height w(y) = R − √(2Ry − y²), so in the wedge the two runs' sum counts
    // w(max(y₁, y₂)) twice, y₁ and y₂ the depths into the two circles. The overlap is that over
    // the wedge, integrated along rays from the kink turned φ from the big arc's inward normal
    // toward the small one's, ρ = t² taking out the square root at the kink, by Gauss–Legendre
    // quadrature (Davis and Rabinowitz, Methods of Numerical Integration, 1984) on panels split
    // where the deeper circle changes and where the greater depth reaches R. The front and back
    // are half planes through the arcs' centres, so the runs end flush.
    //
    // The two tori cross on a curve held within half the linear tolerance of its closed form
    // however slight the kink, from 1e-4 up, where the tori all but coincide, to 1e-2. Each face
    // meets it on its own surface, so the shell closes to that and no nearer, and the volume,
    // taken about a point some fifteen from the crease, reads it to a few parts in 1e7.
    let (r1, r2) = (30.0, 6.0);
    let (start, turn, sweep) = (-PI / 6.0, PI / 6.0, PI / 3.0);
    for kink in [1e-4, 5e-4, 1e-2] {
        let (body, c2) = bent_plate(r1, r2, start, turn, kink, sweep);
        let out = fillet(&body, &[("p.end", "p.big")], R, "g").unwrap();
        sound(&out);
        assert!(off_balls(&out, &[(Vec2::ZERO, r1 - R), (c2, r2 - R)]) < 1e-6);
        let (area, depth) = section();
        let runs = area * ((r1 - depth) * (turn - start) + (r2 - depth) * sweep);
        let v = Vec2::new(turn.cos(), turn.sin()) * r1;
        let w = |y: f64| R - (2.0 * R * y - y * y).max(0.0).sqrt();
        let overlap_along = |phi: f64, nodes: usize| {
            let a = turn + PI + phi;
            let u = Vec2::new(a.cos(), a.sin());
            let depths = |rho: f64| {
                let p = v + u * rho;
                (r1 - p.norm(), r2 - (p - c2).norm())
            };
            let deeper = |rho: f64| {
                let (a, b) = depths(rho);
                a.max(b)
            };
            // Where a monotone `f` of ρ reaches `at`, between 0 and 4R.
            let reach = |f: &dyn Fn(f64) -> f64, at: f64| {
                let (mut lo, mut hi) = (0.0, 4.0 * R);
                for _ in 0..200 {
                    let m = 0.5 * (lo + hi);
                    if f(m) < at { lo = m } else { hi = m }
                }
                0.5 * (lo + hi)
            };
            let far = reach(&deeper, R);
            let swap = reach(
                &|rho: f64| {
                    let (a, b) = depths(rho);
                    a - b
                },
                0.0,
            );
            let mut knots = vec![0.0, far];
            if swap > 0.0 && swap < far {
                knots.push(swap);
            }
            knots.sort_by(f64::total_cmp);
            let mut f = |t: f64| {
                let rho = t * t;
                w(deeper(rho)) * rho * 2.0 * t
            };
            knots
                .windows(2)
                .map(|k| gauss_fixed(&mut f, k[0].sqrt(), k[1].sqrt(), nodes))
                .sum::<f64>()
        };
        let overlap = |nodes: usize| {
            let mut g = |phi: f64| overlap_along(phi, nodes);
            gauss_fixed(&mut g, 0.0, kink, 8)
        };
        let (fine, coarse) = (overlap(32), overlap(24));
        assert!((fine - coarse).abs() < 1e-12, "{fine} {coarse}");
        let expected = runs - fine;
        let taken = measure::volume(&body) - measure::volume(&out);
        assert!(
            (taken - expected).abs() < 1e-6,
            "{kink}: {taken} {expected}"
        );
    }
}
