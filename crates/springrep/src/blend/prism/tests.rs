use std::f64::consts::{PI, TAU};

use super::*;
use crate::blend::fillet_edges;
use crate::blend::sew::tests::assert_straight_pcurves_exact;
use crate::profile::{NamedSegment, Profile, ProfileLoop, Segment};
use crate::{measure, sweep};

/// A hand-written linear congruential generator, so the cases are the same everywhere.
pub(crate) struct Lcg(pub(crate) u64);

impl Lcg {
    pub(crate) fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(crate) fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
}

/// A convex polygon, counter-clockwise: a rectangle, or three to eight corners near a circle.
pub(crate) fn polygon(g: &mut Lcg) -> Vec<Vec2> {
    if g.next() < 0.3 {
        let (w, h) = (g.range(4.0, 12.0), g.range(4.0, 12.0));
        return vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(w, 0.0),
            Vec2::new(w, h),
            Vec2::new(0.0, h),
        ];
    }
    let n = 3 + (g.next() * 6.0) as usize;
    let rad = g.range(4.0, 8.0);
    let turn = g.next();
    (0..n)
        .map(|i| {
            let t = turn + TAU * (i as f64 + g.range(-0.15, 0.15)) / n as f64;
            Vec2::new(rad * t.cos(), rad * t.sin())
        })
        .collect()
}

pub(crate) fn unit(v: Vec2) -> Vec2 {
    v * (1.0 / v.norm())
}

/// How far the polygon turns at corner `i`.
pub(crate) fn turn(pts: &[Vec2], i: usize) -> f64 {
    let n = pts.len();
    let (a, b) = (
        unit(pts[i] - pts[(i + n - 1) % n]),
        unit(pts[(i + 1) % n] - pts[i]),
    );
    a.cross(b).atan2(a.dot(b))
}

/// The profile of `pts` with each corner rounded by `rho[i]` (a negative radius leaves it sharp),
/// as an arc then the line to the next corner.
fn rounded_by(pts: &[Vec2], rho: &[f64]) -> Profile {
    let n = pts.len();
    let mut segments = Vec::new();
    let mut name = 0..;
    let mut seg = |s: Segment| NamedSegment::new(s, format!("s{}", name.next().unwrap_or(0)));
    let corner = |i: usize| {
        let (din, dout) = (
            unit(pts[i] - pts[(i + n - 1) % n]),
            unit(pts[(i + 1) % n] - pts[i]),
        );
        let th = turn(pts, i);
        let back = rho[i] * (th / 2.0).tan().abs();
        let a = pts[i] - din * back;
        let b = pts[i] + dout * back;
        (a, b, a + din.perp() * (rho[i] * th.signum()), th)
    };
    for (i, &radius) in rho.iter().enumerate().take(n) {
        let (a, b, c, th) = corner(i);
        let start = (a - c).y.atan2((a - c).x);
        segments.push(seg(Segment::Arc {
            center: c,
            radius,
            start,
            sweep: th,
        }));
        segments.push(seg(Segment::Line {
            a: b,
            b: corner((i + 1) % n).0,
        }));
    }
    Profile {
        loops: vec![ProfileLoop { segments }],
    }
}

/// The largest corner radius that leaves `0.45` of every side straight.
fn most(pts: &[Vec2]) -> f64 {
    let n = pts.len();
    (0..n)
        .map(|i| {
            let side = pts[i].dist(pts[(i + 1) % n]);
            let t = (turn(pts, i) / 2.0)
                .tan()
                .max((turn(pts, (i + 1) % n) / 2.0).tan());
            0.45 * side / t
        })
        .fold(f64::INFINITY, f64::min)
}

pub(crate) fn frame(g: &mut Lcg) -> Frame {
    let z = Vec3::new(g.range(-1.0, 1.0), g.range(-1.0, 1.0), g.range(-1.0, 1.0));
    let x = Vec3::new(g.range(-1.0, 1.0), g.range(-1.0, 1.0), g.range(-1.0, 1.0));
    let o = Vec3::new(g.range(-9.0, 9.0), g.range(-9.0, 9.0), g.range(-9.0, 9.0));
    Frame::new(o, z, x).unwrap_or(Frame::WORLD)
}

/// The fillet the general way.
fn general(body: &Brep, e: EdgeId, r: f64) -> crate::Result<Brep> {
    set_off(true);
    let out = fillet_edges(body, &[e], r, "fil");
    set_off(false);
    out
}

/// Whether every point of `a`'s face `f`'s edges lies on `b`'s face `f`'s surface.
pub(crate) fn same_surface(a: &Brep, b: &Brep, f: FaceId) -> bool {
    let s = &b.face(f).surface;
    a.face(f).loops.iter().all(|&lp| {
        a.lp(lp).coedges.iter().all(|&c| {
            let x = a.edge(a.coedge(c).edge);
            let Some(curve) = &x.curve else { return true };
            (0..=4).all(|k| {
                let p = curve.eval(x.range.0 + (x.range.1 - x.range.0) * k as f64 / 4.0);
                let uv = s.project(p);
                s.eval(uv.x, uv.y).dist(p) <= 1e-9
            })
        })
    })
}

/// Asserts the outright fillet `a` is the general one `b`: the same faces in the same order, each
/// on the same surface facing the same way, with the same names and loops, as many edges and
/// vertices, and the same volume and area.
fn assert_same(a: &Brep, b: &Brep, case: usize) {
    assert_eq!(a.face_count(), b.face_count(), "case {case}");
    for f in a.face_ids() {
        let (fa, fb) = (a.face(f), b.face(f));
        assert_eq!(fa.names, fb.names, "case {case} face {}", f.index());
        assert_eq!(fa.surface.kind(), fb.surface.kind(), "case {case}");
        assert_eq!(fa.reversed, fb.reversed, "case {case} face {}", f.index());
        let counts = |x: &Brep| -> Vec<usize> {
            x.face(f)
                .loops
                .iter()
                .map(|&lp| x.lp(lp).coedges.len())
                .collect()
        };
        assert_eq!(counts(a), counts(b), "case {case} face {}", f.index());
        assert!(
            same_surface(a, b, f) && same_surface(b, a, f),
            "case {case} face {}",
            f.index()
        );
    }
    assert_eq!(a.edge_ids().count(), b.edge_ids().count(), "case {case}");
    assert_eq!(
        a.vertex_ids().count(),
        b.vertex_ids().count(),
        "case {case}"
    );
    let (va, vb) = (measure::volume(a), measure::volume(b));
    assert!(
        (va - vb).abs() <= 1e-9 * vb,
        "case {case}: {va} against {vb}"
    );
    let (sa, sb) = (measure::area(a), measure::area(b));
    assert!(
        (sa - sb).abs() <= 1e-9 * sb,
        "case {case}: {sa} against {sb}"
    );
}

/// How far `c` lies inside the wall face `f` of `b`: from its plane, or in from its cylinder.
fn inside_wall(b: &Brep, f: FaceId, c: Point3) -> f64 {
    let face = b.face(f);
    match &face.surface {
        Surface::Plane(p) => {
            let n = if face.reversed { -p.frame.z } else { p.frame.z };
            (p.frame.origin - c).dot(n)
        }
        Surface::Cylinder(cy) => cy.radius - (c - cy.frame.origin).cross(cy.frame.z).norm(),
        s => panic!("a wall on {}", s.a_kind()),
    }
}

/// Asserts every round face of `out` lies on the rolling ball's surface: the point `r` in from it
/// along its normal, the ball's centre, lies `r` below the top and `r` inside the wall across its
/// contact; and that the volume is the body's less each edge's spandrel swept along it, by Pappus's
/// theorem about an arc's axis.
fn assert_rolling_ball(body: &Brep, out: &Brep, top: (Point3, Vec3), r: f64, case: usize) {
    let (o, n) = top;
    let round = |f: FaceId| out.face(f).names.iter().any(|nm| nm.feature == "fil");
    let (area, x) = (
        (1.0 - PI / 4.0) * r * r,
        r * (10.0 - 3.0 * PI) / (12.0 - 3.0 * PI),
    );
    let mut removed = 0.0;
    for f in out.face_ids().filter(|&f| round(f)) {
        let s = &out.face(f).surface;
        let lp = out.face(f).loops[0];
        // Across the round's contacts: the top, and its wall, the one face neither a round nor the
        // top.
        let wall = out
            .lp(lp)
            .coedges
            .iter()
            .map(|&c| out.coedge_face(out.partner(c).unwrap()))
            .find(|&g| {
                !round(g)
                    && !matches!(&out.face(g).surface, Surface::Plane(p)
                        if p.frame.z.cross(n).norm() < 1e-9)
            })
            .unwrap();
        for &c in &out.lp(lp).coedges {
            let x_ = out.edge(out.coedge(c).edge);
            let curve = x_.curve.as_ref().unwrap();
            for k in 0..=6 {
                let p = curve.eval(x_.range.0 + (x_.range.1 - x_.range.0) * k as f64 / 6.0);
                let uv = s.project(p);
                let centre = p - s.normal(uv.x, uv.y) * r;
                let below = (o - centre).dot(n);
                assert!((below - r).abs() <= 1e-8, "case {case}: {below}");
                let inside = inside_wall(out, wall, centre);
                assert!((inside - r).abs() <= 1e-8, "case {case}: {inside}");
            }
        }
        // The first coedge is the contact on the top, running the edge's length or sweep.
        let top_contact = out.edge(out.coedge(out.lp(lp).coedges[0]).edge);
        let along = top_contact.range.1 - top_contact.range.0;
        removed += match s {
            Surface::Cylinder(_) => area * along,
            Surface::Torus(t) => area * (t.major + r - x) * along,
            _ => panic!("case {case}: a round on {}", s.a_kind()),
        };
    }
    let (vb, vo) = (measure::volume(body), measure::volume(out));
    assert!(
        (vb - removed - vo).abs() <= 1e-9 * vb,
        "case {case}: {vb} less {removed} against {vo}"
    );
}

/// The edge through the middle of the straight side from corner 0 to corner 1 of the top of a
/// prism `h` high on `pts` drawn in `fr`.
fn top_edge(body: &Brep, fr: &Frame, pts: &[Vec2], h: f64) -> EdgeId {
    let mid = fr.to_world(Vec3::new(
        0.5 * (pts[0].x + pts[1].x),
        0.5 * (pts[0].y + pts[1].y),
        h,
    ));
    let (e, d) = measure::edge_at(body, mid).unwrap();
    assert!(d < 1e-6);
    e
}

#[test]
fn a_prisms_top_loop_is_rounded_outright_as_the_general_fillet_rounds_it() {
    let mut g = Lcg(0x5eed_1234);
    let cases = 60;
    let (before, unsearched_before) = (built(), unsearched());
    for case in 0..cases {
        let pts = polygon(&mut g);
        let rho = most(&pts) * g.range(0.3, 1.0);
        let profile = rounded_by(&pts, &vec![rho; pts.len()]);
        let r = rho * g.range(0.1, 0.9);
        let h = g.range(2.0, 10.0).max(1.5 * r);
        let fr = frame(&mut g);
        let body = sweep::extrude(&profile, &fr, h, "p").unwrap();
        let e = top_edge(&body, &fr, &pts, h);
        let ours = fillet_edges(&body, &[e], r, "fil").unwrap();
        let theirs = general(&body, e, r).unwrap();
        assert!(check::check(&ours).is_empty(), "case {case}");
        assert_straight_pcurves_exact(&ours);
        assert_same(&ours, &theirs, case);
        assert_rolling_ball(&body, &ours, (fr.origin + fr.z * h, fr.z), r, case);
    }
    // Every one a right prism on a convex top: shown free of faces passing through each other, and
    // the full check above agrees.
    assert_eq!(built() - before, cases);
    assert_eq!(unsearched() - unsearched_before, cases);
}

#[test]
fn corners_rounded_unevenly_and_walls_left_from_upright_fillets_are_rounded_outright() {
    // Each corner its own radius, and some top loops reached by filleting a sharp prism's
    // uprights first, whose walls are the fillet's faces.
    let mut g = Lcg(77);
    let (before, unsearched_before) = (built(), unsearched());
    let cases = 24;
    for case in 0..cases {
        let pts = polygon(&mut g);
        let top = most(&pts);
        let rho: Vec<f64> = pts.iter().map(|_| top * g.range(0.3, 1.0)).collect();
        let small = rho.iter().copied().fold(f64::INFINITY, f64::min);
        let r = small * g.range(0.1, 0.9);
        let h = g.range(2.0, 10.0).max(1.5 * r);
        let fr = frame(&mut g);
        let body = if case % 2 == 0 {
            sweep::extrude(&rounded_by(&pts, &rho), &fr, h, "p").unwrap()
        } else {
            // One radius for every upright, which the sharp prism's fillet takes in one call.
            let sharp = Profile::polygon(&pts, &["side"]);
            let prism = sweep::extrude(&sharp, &fr, h, "p").unwrap();
            let uprights: Vec<EdgeId> = pts
                .iter()
                .map(|p| {
                    let at = fr.to_world(Vec3::new(p.x, p.y, 0.5 * h));
                    measure::edge_at(&prism, at).unwrap().0
                })
                .collect();
            fillet_edges(&prism, &uprights, small, "up").unwrap()
        };
        let e = top_edge(&body, &fr, &pts, h);
        let ours = fillet_edges(&body, &[e], r, "fil").unwrap();
        let theirs = general(&body, e, r).unwrap();
        assert!(check::check(&ours).is_empty(), "case {case}");
        assert_straight_pcurves_exact(&ours);
        assert_same(&ours, &theirs, case);
        assert_rolling_ball(&body, &ours, (fr.origin + fr.z * h, fr.z), r, case);
    }
    assert_eq!(built() - before, cases);
    assert_eq!(unsearched() - unsearched_before, cases);
}

#[test]
fn what_the_closed_form_does_not_cover_goes_the_general_way() {
    // A wall no deeper than the radius, a radius no smaller than a corner's, and a profile with a
    // concave corner: each is left to the general fillet, whatever it makes of it.
    let fr = Frame::WORLD;
    let square = [
        Vec2::new(0.0, 0.0),
        Vec2::new(8.0, 0.0),
        Vec2::new(8.0, 8.0),
        Vec2::new(0.0, 8.0),
    ];
    let notched = [
        Vec2::new(0.0, 0.0),
        Vec2::new(8.0, 0.0),
        Vec2::new(8.0, 8.0),
        Vec2::new(4.0, 4.0),
        Vec2::new(0.0, 8.0),
    ];
    let before = built();
    let shallow = sweep::extrude(&rounded_by(&square, &[2.0; 4]), &fr, 0.8, "p").unwrap();
    let tight = sweep::extrude(&rounded_by(&square, &[1.0; 4]), &fr, 5.0, "p").unwrap();
    let concave = sweep::extrude(&rounded_by(&notched, &[1.0; 5]), &fr, 5.0, "p").unwrap();
    for (body, pts, h, r) in [
        (&shallow, &square[..], 0.8, 1.0),
        (&tight, &square[..], 5.0, 1.0),
        (&concave, &notched[..], 5.0, 0.5),
    ] {
        let e = top_edge(body, &fr, pts, h);
        let ours = fillet_edges(body, &[e], r, "fil");
        let theirs = general(body, e, r);
        match (ours, theirs) {
            (Ok(a), Ok(b)) => assert_same(&a, &b, 0),
            (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
            (a, b) => panic!("{:?} against {:?}", a.is_ok(), b.is_ok()),
        }
    }
    assert_eq!(built(), before);
}

#[test]
fn an_arcs_triangles_hold_it_and_polygons_are_as_far_apart_as_their_nearest_sides() {
    // Points along arcs of every sweep lie in one of the triangles that hold them, and the
    // distance between two segments, a segment and a triangle, and two that meet is the closed
    // form.
    let mut g = Lcg(5);
    for _ in 0..200 {
        let (rho, sweep, from) = (g.range(0.1, 9.0), g.range(0.01, 6.2), g.range(-3.0, 3.0));
        let c = Vec2::new(g.range(-5.0, 5.0), g.range(-5.0, 5.0));
        let at = |t: f64| c + Vec2::new(t.cos(), t.sin()) * rho;
        let corners = [at(from), at(from + sweep)];
        let segs = [Seg::Arc {
            centre: Vec3::new(c.x, c.y, 0.0),
            radius: rho,
            sweep,
        }];
        let convex = Convex {
            top_frame: &Frame::WORLD,
            corners: &corners,
            segs: &segs,
            depths: &[1.0],
            r: 0.0,
            ccw: true,
        };
        let pieces = convex.hulls(0);
        for k in 0..=50 {
            let p = at(from + sweep * k as f64 / 50.0);
            let held = pieces.iter().any(|tri| {
                let twice = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
                (0..3).all(|i| (tri[(i + 1) % 3] - tri[i]).cross(p - tri[i]) * twice >= -1e-12)
            });
            assert!(held, "{p:?} off the triangles of an arc of {sweep}");
        }
    }
    let v = Vec2::new;
    let seg = |a: Vec2, b: Vec2| [a, b, b];
    assert_eq!(
        apart(
            &seg(v(0.0, 0.0), v(2.0, 0.0)),
            &seg(v(1.0, 3.0), v(5.0, 3.0))
        ),
        3.0
    );
    assert_eq!(
        apart(
            &seg(v(0.0, 0.0), v(2.0, 0.0)),
            &seg(v(1.0, -1.0), v(1.0, 1.0))
        ),
        0.0
    );
    let tri = [v(0.0, 0.0), v(4.0, 0.0), v(0.0, 4.0)];
    assert!((apart(&tri, &seg(v(3.0, 3.0), v(9.0, 9.0))) - 2.0f64.sqrt()).abs() <= 1e-12);
    assert_eq!(apart(&tri, &seg(v(1.0, 1.0), v(1.5, 1.0))), 0.0);
}

/// The largest radius whose polygon of the sides moved in by it keeps `0.2` of every side.
fn widest(pts: &[Vec2]) -> f64 {
    let n = pts.len();
    (0..n)
        .map(|i| {
            let side = pts[i].dist(pts[(i + 1) % n]);
            let ends = (turn(pts, i) / 2.0).tan() + (turn(pts, (i + 1) % n) / 2.0).tan();
            0.8 * side / ends
        })
        .fold(f64::INFINITY, f64::min)
}

/// The volume a fillet of radius `r` takes off the top loop of a prism on the convex polygon `pts`
/// with corner `i` rounded by `rho[i] < r`, by its slices. At the height where the quarter circle of
/// radius `r` is `s` out from its centre the slice is the polygon moved in by `δ = r(1 − s)` with
/// each corner rounded by `sρ`: of area `A − δL + δ²Σ tan(θ/2) − s²Σ ρ²(tan(θ/2) − θ/2)`, `A` and
/// `L` the polygon's area and perimeter and `θ` its turn at each corner, against the prism's
/// `A − Σ ρ²(tan(θ/2) − θ/2)`. With `s = cos φ` up the height `r sin φ`, `∫ cos φ (1 − cos φ) =
/// 1 − π/4`, `∫ cos φ (1 − cos φ)² = 5/3 − π/2` and `∫ cos φ sin² φ = 1/3` over the quarter turn.
fn tight_removed(pts: &[Vec2], rho: &[f64], r: f64) -> f64 {
    let n = pts.len();
    let perimeter: f64 = (0..n).map(|i| pts[i].dist(pts[(i + 1) % n])).sum();
    let (mut tans, mut cut) = (0.0, 0.0);
    for (i, rh) in rho.iter().enumerate() {
        let th = turn(pts, i);
        let t = (th / 2.0).tan();
        tans += t;
        cut += rh * rh * (t - th / 2.0);
    }
    r * (r * (1.0 - PI / 4.0) * perimeter - r * r * (5.0 / 3.0 - PI / 2.0) * tans - cut / 3.0)
}

/// The edges of the top face's one loop: the face of `body` named `end`.
fn top_loop_edges(body: &Brep) -> Vec<EdgeId> {
    let top = body
        .face_ids()
        .find(|&f| body.face(f).names.iter().any(|nm| nm.face == "end"))
        .unwrap();
    let lp = body.face(top).loops[0];
    body.lp(lp)
        .coedges
        .iter()
        .map(|&c| body.coedge(c).edge)
        .collect()
}

#[test]
fn a_top_loop_whose_corners_are_tighter_than_the_ball_is_rounded_outright_as_the_general_fillet_rounds_it()
 {
    // Even and uneven corner radii all below the ball's, and walls left by filleting a sharp
    // prism's uprights; one edge picked, which picks the loop, or every edge of the loop in a
    // shuffled order, each naming its own round.
    let mut g = Lcg(0x7167_4e55);
    let cases = 24;
    let before = built();
    let mut matched = 0;
    for case in 0..cases {
        let pts = polygon(&mut g);
        let n = pts.len();
        let wide = widest(&pts);
        let top = most(&pts).min(wide / 1.2);
        let rho: Vec<f64> = if case % 3 == 0 {
            vec![top * g.range(0.3, 1.0); n]
        } else {
            (0..n).map(|_| top * g.range(0.3, 1.0)).collect()
        };
        let largest = rho.iter().copied().fold(0.0, f64::max);
        let r = g.range(1.1 * largest, wide);
        let h = g.range(2.0, 10.0).max(1.5 * r);
        let fr = frame(&mut g);
        let (body, rho) = if case % 3 == 2 {
            let sharp = Profile::polygon(&pts, &["side"]);
            let prism = sweep::extrude(&sharp, &fr, h, "p").unwrap();
            let uprights: Vec<EdgeId> = pts
                .iter()
                .map(|p| {
                    let at = fr.to_world(Vec3::new(p.x, p.y, 0.5 * h));
                    measure::edge_at(&prism, at).unwrap().0
                })
                .collect();
            let small = rho.iter().copied().fold(f64::INFINITY, f64::min);
            (
                fillet_edges(&prism, &uprights, small, "up").unwrap(),
                vec![small; n],
            )
        } else {
            (
                sweep::extrude(&rounded_by(&pts, &rho), &fr, h, "p").unwrap(),
                rho,
            )
        };
        let edges = if case % 2 == 0 {
            vec![top_edge(&body, &fr, &pts, h)]
        } else {
            let mut all = top_loop_edges(&body);
            let k = all.len();
            for i in 0..k {
                all.swap(i, i + (g.next() * (k - i) as f64) as usize % (k - i));
            }
            all
        };
        let ours = fillet_edges(&body, &edges, r, "fil").unwrap();
        set_off(true);
        let theirs = fillet_edges(&body, &edges, r, "fil");
        set_off(false);
        assert!(check::check(&ours).is_empty(), "case {case}");
        assert_straight_pcurves_exact(&ours);
        // The general way's boolean of its corner tools can fail to settle a crossing that the
        // closed form never has to look for; the result then stands on its own checks here.
        if let Ok(theirs) = theirs {
            assert_same(&ours, &theirs, case);
            matched += 1;
        }
        let (vb, vo) = (measure::volume(&body), measure::volume(&ours));
        let removed = tight_removed(&pts, &rho, r);
        assert!(
            (vb - removed - vo).abs() <= 1e-9 * vb,
            "case {case}: {vb} less {removed} against {vo}"
        );
    }
    assert_eq!(built() - before, cases);
    assert!(2 * matched >= cases, "{matched}");
}

#[test]
fn a_top_loop_with_corners_both_wider_and_tighter_than_the_ball_goes_the_general_way() {
    // Two corners of the square wider than the ball and two tighter, and every corner within the
    // tolerance of the ball: left to the general fillet, whatever it makes of them.
    let fr = Frame::WORLD;
    let square = [
        Vec2::new(0.0, 0.0),
        Vec2::new(8.0, 0.0),
        Vec2::new(8.0, 8.0),
        Vec2::new(0.0, 8.0),
    ];
    let before = built();
    for (rho, r) in [([0.5, 2.0, 0.5, 2.0], 1.0), ([1.0 - 5e-7; 4], 1.0)] {
        let body = sweep::extrude(&rounded_by(&square, &rho), &fr, 5.0, "p").unwrap();
        let e = top_edge(&body, &fr, &square, 5.0);
        let ours = fillet_edges(&body, &[e], r, "fil");
        let theirs = general(&body, e, r);
        match (ours, theirs) {
            (Ok(a), Ok(b)) => assert_same(&a, &b, 0),
            (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
            (a, b) => panic!("{:?} against {:?}", a.is_ok(), b.is_ok()),
        }
    }
    assert_eq!(built(), before);
}
