use super::*;
use crate::blend::fillet_conic;
use crate::blend::prism::set_off;
use crate::blend::prism::tests::{Lcg, frame, polygon, same_surface, unit};
use crate::blend::sew::tests::assert_straight_pcurves_exact;
use crate::math::Frame;
use crate::profile::Profile;
use crate::{measure, sweep};

/// The conic rounds the general way: each corner's tool built and sewn, or cut.
fn general(body: &Brep, edges: &[EdgeId], setback: f64, rho: f64) -> crate::Result<Brep> {
    set_off(true);
    let out = fillet_conic(body, edges, setback, rho, "blend");
    set_off(false);
    out
}

/// The outward normal of face `f` of `b` at the middle of its first edge.
fn outward_at(b: &Brep, f: FaceId) -> (Point3, Vec3) {
    let c = b.lp(b.face(f).loops[0]).coedges[0];
    let x = b.edge(b.coedge(c).edge);
    let p = x
        .curve
        .as_ref()
        .unwrap()
        .eval(0.5 * (x.range.0 + x.range.1));
    let s = &b.face(f).surface;
    let uv = s.project(p);
    let n = s.normal(uv.x, uv.y);
    (p, if b.face(f).reversed { -n } else { n })
}

/// Asserts `a` is the general result `b`: the same faces in the same order, each on the same
/// surface facing the same way out of the solid, with the same names and loops, and the same
/// volume and area.
fn assert_same(a: &Brep, b: &Brep, case: usize) {
    assert_eq!(a.face_count(), b.face_count(), "case {case}");
    for f in a.face_ids() {
        assert_eq!(a.face(f).names, b.face(f).names, "case {case}");
        assert_eq!(
            a.face(f).surface.kind(),
            b.face(f).surface.kind(),
            "case {case}"
        );
        let loops = |x: &Brep| -> Vec<usize> {
            x.face(f)
                .loops
                .iter()
                .map(|&lp| x.lp(lp).coedges.len())
                .collect()
        };
        assert_eq!(loops(a), loops(b), "case {case} face {}", f.index());
        assert!(
            same_surface(a, b, f) && same_surface(b, a, f),
            "case {case} face {}",
            f.index()
        );
        // The same way out: `a`'s normal at a point of its face against `b`'s there.
        let (p, na) = outward_at(a, f);
        let s = &b.face(f).surface;
        let uv = s.project(p);
        let nb = s.normal(uv.x, uv.y) * if b.face(f).reversed { -1.0 } else { 1.0 };
        assert!(na.dot(nb) > 0.999, "case {case} face {}", f.index());
    }
    assert_eq!(a.edge_ids().count(), b.edge_ids().count(), "case {case}");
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

/// The area the conic of middle weight `w` from `a` through pole `p` to `b` cuts from the corner
/// `p`: the control triangle's less the segment between the conic and its chord, the segment's by
/// Green's theorem along the conic, by Simpson's rule on 4000 steps of its smooth rational form.
fn corner_area(a: Vec2, p: Vec2, b: Vec2, w: f64) -> f64 {
    // The conic N(t)/W(t) and its derivative (N′W − NW′)/W².
    let f = |t: f64| {
        let (b0, b1, b2) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t) * w, t * t);
        let (d0, d1, d2) = (-2.0 * (1.0 - t), 2.0 * w * (1.0 - 2.0 * t), 2.0 * t);
        let (num, wt) = (b * b0 + p * b1 + a * b2, b0 + b1 + b2);
        let (dnum, dwt) = (b * d0 + p * d1 + a * d2, d0 + d1 + d2);
        let q = num * (1.0 / wt);
        let dq = (dnum * wt - num * dwt) * (1.0 / (wt * wt));
        0.5 * q.cross(dq)
    };
    let steps = 4000;
    let h = 1.0 / steps as f64;
    let mut sum = f(0.0) + f(1.0);
    for k in 1..steps {
        sum += f(k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    let along = sum * h / 3.0;
    // Closed by the chord from a back to b.
    let segment = (along + 0.5 * a.cross(b)).abs();
    let triangle = 0.5 * (p - a).cross(b - a).abs();
    triangle - segment
}

#[test]
fn a_prisms_uprights_take_conic_rounds_outright_as_the_general_blend_makes_them() {
    let mut g = Lcg(0xc0_71c5);
    let cases = 48;
    let before = built();
    for case in 0..cases {
        let pts = polygon(&mut g);
        let n = pts.len();
        let mut chosen: Vec<usize> = (0..n).filter(|_| g.next() < 0.5).collect();
        if chosen.is_empty() {
            chosen.push(case % n);
        }
        let side = |i: usize| pts[i].dist(pts[(i + 1) % n]);
        let most = chosen
            .iter()
            .map(|&i| 0.45 * side(i).min(side((i + n - 1) % n)))
            .fold(f64::INFINITY, f64::min);
        let setback = most * g.range(0.2, 1.0);
        let rho = g.range(0.25, 0.75);
        let h = g.range(2.0, 10.0);
        let fr = frame(&mut g);
        let body = sweep::extrude(&Profile::polygon(&pts, &["side"]), &fr, h, "p").unwrap();
        let edges: Vec<EdgeId> = chosen
            .iter()
            .map(|&i| {
                let at = fr.to_world(Vec3::new(pts[i].x, pts[i].y, h * g.range(0.2, 0.8)));
                measure::edge_at(&body, at).unwrap().0
            })
            .collect();
        let ours = fillet_conic(&body, &edges, setback, rho, "blend").unwrap();
        let theirs = general(&body, &edges, setback, rho).unwrap();
        assert!(check::check(&ours).is_empty(), "case {case}");
        assert_straight_pcurves_exact(&ours);
        assert_same(&ours, &theirs, case);
        // The prism's volume less each corner's area taken all the way up.
        let w = rho / (1.0 - rho);
        let area: f64 = (0..n).map(|i| pts[i].cross(pts[(i + 1) % n])).sum::<f64>() / 2.0;
        let taken: f64 = chosen
            .iter()
            .map(|&i| {
                let (din, dout) = (
                    unit(pts[i] - pts[(i + n - 1) % n]),
                    unit(pts[(i + 1) % n] - pts[i]),
                );
                corner_area(pts[i] - din * setback, pts[i], pts[i] + dout * setback, w)
            })
            .sum();
        let want = (area - taken) * h;
        let got = measure::volume(&ours);
        assert!(
            (got - want).abs() <= 1e-9 * want,
            "case {case}: {got} against {want}"
        );
    }
    let (b, u) = built();
    assert_eq!(b - before.0, cases);
    assert_eq!(u - before.1, cases);
}

#[test]
fn conic_rounds_the_closed_form_does_not_cover_go_the_general_way() {
    // An upright of a prism with a hole through it, and setbacks that leave no side between
    // them: neither is built outright, and each gives what the general way gives.
    let fr = Frame::WORLD;
    let square = [
        Vec2::new(0.0, 0.0),
        Vec2::new(8.0, 0.0),
        Vec2::new(8.0, 8.0),
        Vec2::new(0.0, 8.0),
    ];
    let before = built();
    let plain = sweep::extrude(&Profile::polygon(&square, &["side"]), &fr, 5.0, "p").unwrap();
    let bore = sweep::extrude(&Profile::circle(Vec2::new(4.0, 4.0), 2.0), &fr, 5.0, "b").unwrap();
    let holed = crate::boolean::difference(&plain, &bore).unwrap();
    let corner = |b: &Brep, x: f64, y: f64| measure::edge_at(b, Point3::new(x, y, 2.5)).unwrap().0;
    for (body, edges, setback) in [
        (&holed, vec![corner(&holed, 8.0, 0.0)], 1.0),
        (
            &plain,
            vec![corner(&plain, 8.0, 0.0), corner(&plain, 8.0, 8.0)],
            4.0,
        ),
    ] {
        let ours = fillet_conic(body, &edges, setback, 0.5, "blend");
        let theirs = general(body, &edges, setback, 0.5);
        match (ours, theirs) {
            (Ok(a), Ok(b)) => assert_same(&a, &b, 0),
            (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
            (a, b) => panic!("{:?} against {:?}", a.is_ok(), b.is_ok()),
        }
    }
    assert_eq!(built(), before);
}

#[test]
fn the_exact_parameter_curves_of_a_sewn_conic_round_give_the_projected_ones_solid() {
    // The general way, with the round's end sections and the walls' contacts on straight
    // parameter curves, against the same with every sewn edge projected.
    let mut g = Lcg(31);
    for case in 0..16 {
        let pts = polygon(&mut g);
        let n = pts.len();
        let i = case % n;
        let side = |k: usize| pts[k].dist(pts[(k + 1) % n]);
        let setback = 0.45 * side(i).min(side((i + n - 1) % n)) * g.range(0.2, 1.0);
        let fr = frame(&mut g);
        let h = g.range(2.0, 10.0);
        let body = sweep::extrude(&Profile::polygon(&pts, &["side"]), &fr, h, "p").unwrap();
        let at = fr.to_world(Vec3::new(pts[i].x, pts[i].y, 0.5 * h));
        let e = measure::edge_at(&body, at).unwrap().0;
        let exact = general(&body, &[e], setback, 0.6).unwrap();
        crate::blend::sew::set_projected(true);
        let rough = general(&body, &[e], setback, 0.6);
        crate::blend::sew::set_projected(false);
        let rough = rough.unwrap();
        assert_straight_pcurves_exact(&exact);
        assert_eq!(exact.face_count(), rough.face_count(), "case {case}");
        let (ea, ev) = measure::area_and_volume(&exact);
        let (ra, rv) = measure::area_and_volume(&rough);
        assert!(
            (ev - rv).abs() <= 1e-9 * rv,
            "case {case}: {ev} against {rv}"
        );
        assert!(
            (ea - ra).abs() <= 1e-9 * ra,
            "case {case}: {ea} against {ra}"
        );
    }
}
