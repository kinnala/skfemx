use std::f64::consts::PI;

use super::*;
use crate::blend::prism::set_off;
use crate::blend::prism::tests::{Lcg, frame, same_surface};
use crate::blend::sew::tests::assert_straight_pcurves_exact;
use crate::blend::{fillet, fillet_edges};
use crate::profile::Profile;
use crate::{boolean, measure, sweep};

/// A `w × d × t` plate in `fr` drilled through by holes of radius `rad` at `centres`, and each
/// hole's rim on the top, by a point on it.
fn drilled(
    fr: &Frame,
    (w, d, t): (f64, f64, f64),
    centres: &[Vec2],
    rad: f64,
) -> (Brep, Vec<Point3>) {
    let plate = Profile::rect(Vec2::new(w / 2.0, d / 2.0), w, d);
    let mut body = sweep::extrude(&plate, fr, t, "plate").unwrap();
    let below = Frame {
        origin: fr.origin - fr.z,
        ..*fr
    };
    for &c in centres {
        let rod = sweep::extrude(&Profile::circle(c, 2.0 * rad), &below, t + 2.0, "hole").unwrap();
        body = boolean::difference(&body, &rod).unwrap();
    }
    let rims = centres
        .iter()
        .map(|c| fr.to_world(Vec3::new(c.x + rad, c.y, t)))
        .collect();
    (body, rims)
}

/// The fillet the general way.
fn general(body: &Brep, edges: &[EdgeId], r: f64) -> crate::Result<Brep> {
    set_off(true);
    let out = fillet_edges(body, edges, r, "fil");
    set_off(false);
    out
}

fn assert_same(a: &Brep, b: &Brep, case: usize) {
    assert_eq!(a.face_count(), b.face_count(), "case {case}");
    for f in a.face_ids() {
        let (fa, fb) = (a.face(f), b.face(f));
        assert_eq!(fa.names, fb.names, "case {case} face {}", f.index());
        assert_eq!(fa.surface.kind(), fb.surface.kind(), "case {case}");
        assert_eq!(fa.reversed, fb.reversed, "case {case} face {}", f.index());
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

#[test]
fn rims_of_a_drilled_plate_are_rounded_outright_as_the_general_fillet_rounds_them() {
    let mut g = Lcg(0x41_4d5);
    let cases = 30;
    let before = built();
    for case in 0..cases {
        let n = 1 + (g.next() * 5.0) as usize;
        let pitch = g.range(5.0, 8.0);
        let (w, d, t) = (pitch * n as f64, g.range(6.0, 10.0), g.range(3.0, 6.0));
        let rad = pitch * g.range(0.15, 0.3);
        let r = t.min(rad) * g.range(0.15, 0.45);
        let centres: Vec<Vec2> = (0..n)
            .map(|i| Vec2::new(pitch * (i as f64 + 0.5), d / 2.0))
            .collect();
        let fr = frame(&mut g);
        let (body, rims) = drilled(&fr, (w, d, t), &centres, rad);
        // All the rims, or some of them.
        let some: Vec<Point3> = rims
            .iter()
            .enumerate()
            .filter(|(i, _)| case % 3 != 0 || i % 2 == 0)
            .map(|(_, p)| *p)
            .collect();
        let edges: Vec<EdgeId> = some
            .iter()
            .map(|&p| measure::edge_at(&body, p).unwrap().0)
            .collect();
        let ours = fillet_edges(&body, &edges, r, "fil").unwrap();
        let theirs = general(&body, &edges, r).unwrap();
        assert!(check::check(&ours).is_empty(), "case {case}");
        assert_straight_pcurves_exact(&ours);
        assert_same(&ours, &theirs, case);
        // Every round on the rolling ball's surface: its centre r below the top and r out from
        // the hole's wall.
        let (top, n_top) = (fr.origin + fr.z * t, fr.z);
        for f in ours.face_ids() {
            let Surface::Torus(tor) = &ours.face(f).surface else {
                continue;
            };
            let axis = tor.frame.origin;
            let lp = ours.face(f).loops[0];
            for &c in &ours.lp(lp).coedges {
                let x = ours.edge(ours.coedge(c).edge);
                let curve = x.curve.as_ref().unwrap();
                for k in 0..=6 {
                    let p = curve.eval(x.range.0 + (x.range.1 - x.range.0) * k as f64 / 6.0);
                    let s = &ours.face(f).surface;
                    let uv = s.project(p);
                    let centre = p - s.normal(uv.x, uv.y) * r;
                    let below = (top - centre).dot(n_top);
                    assert!((below - r).abs() <= 1e-8, "case {case}: {below}");
                    let out = (centre - axis).cross(n_top).norm() - rad;
                    assert!((out - r).abs() <= 1e-8, "case {case}: {out}");
                }
            }
        }
        // The volume: the plate's less each spandrel turned about its hole's axis (Pappus), its
        // centroid r(10 − 3π)/(12 − 3π) out from the wall.
        let spandrel = (1.0 - PI / 4.0) * r * r;
        let reach = rad + r * (10.0 - 3.0 * PI) / (12.0 - 3.0 * PI);
        let want = measure::volume(&body) - some.len() as f64 * 2.0 * PI * reach * spandrel;
        let got = measure::volume(&ours);
        assert!(
            (got - want).abs() <= 1e-9 * want,
            "case {case}: {got} against {want}"
        );
    }
    assert_eq!(built() - before, cases);
}

#[test]
fn rims_the_closed_form_does_not_cover_go_the_general_way() {
    // A plate thinner than the radius, a boss's rim rather than a hole's, and a rim beside a
    // block's edge: none is built outright, and each gives what the general way gives.
    let fr = Frame::WORLD;
    let before = built();
    let (thin, thin_rims) = drilled(&fr, (12.0, 12.0, 0.5), &[Vec2::new(6.0, 6.0)], 2.0);
    let plate = sweep::extrude(
        &Profile::rect(Vec2::new(6.0, 6.0), 12.0, 12.0),
        &fr,
        4.0,
        "plate",
    )
    .unwrap();
    let up = Frame {
        origin: Point3::new(0.0, 0.0, 4.0),
        ..fr
    };
    let rod = sweep::extrude(&Profile::circle(Vec2::new(6.0, 6.0), 4.0), &up, 3.0, "boss").unwrap();
    let bossed = boolean::union(&plate, &rod).unwrap();
    let cases: Vec<(Brep, Vec<EdgeId>, f64)> = vec![
        (
            thin.clone(),
            vec![measure::edge_at(&thin, thin_rims[0]).unwrap().0],
            1.0,
        ),
        (
            bossed.clone(),
            vec![
                measure::edge_at(&bossed, Point3::new(8.0, 6.0, 4.0))
                    .unwrap()
                    .0,
            ],
            0.5,
        ),
    ];
    for (body, edges, r) in &cases {
        let ours = fillet_edges(body, edges, *r, "fil");
        let theirs = general(body, edges, *r);
        match (ours, theirs) {
            (Ok(a), Ok(b)) => assert_same(&a, &b, 0),
            (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
            (a, b) => panic!("{:?} against {:?}", a.is_ok(), b.is_ok()),
        }
    }
    // Picked by names, the rim goes the same way.
    let (one, _) = drilled(&fr, (12.0, 12.0, 4.0), &[Vec2::new(6.0, 6.0)], 2.0);
    let named = fillet(&one, &[("hole.side", "plate.end")], 0.5, "fil").unwrap();
    assert!(check::check(&named).is_empty());
    assert_eq!(built(), before + 1);
}
