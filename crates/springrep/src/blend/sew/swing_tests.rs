//! The swing round a sharp concave edge, sewn: an L's convex edges all rounded, its inner upright
//! edge left sharp, against the tools' result and against the L's volume and area worked by hand.

use std::f64::consts::PI;

use super::super::{CornerOther, Edges, FORCE, FilletOptions, Method, Radius, fillet_with};
use crate::{
    Result, boolean, check,
    math::{Frame, Point3, Vec2, Vec3},
    measure,
    profile::Profile,
    sweep::extrude,
    topo::{Brep, EdgeId},
};

/// An L in `frame`, `h` tall: the arm `[0, a] × [0, w1]` and the arm `[0, w2] × [0, b]`, its inner
/// corner at `(w2, w1)`. With `union`, the two arms' boxes joined; otherwise its outline extruded.
struct L {
    a: f64,
    b: f64,
    w1: f64,
    w2: f64,
    h: f64,
}

impl L {
    fn body(&self, frame: &Frame, union: bool) -> Brep {
        let Self { a, b, w1, w2, h } = *self;
        if union {
            let arm = |x: f64, y: f64, id: &str| {
                extrude(
                    &Profile::rect(Vec2::new(x / 2.0, y / 2.0), x, y),
                    frame,
                    h,
                    id,
                )
                .unwrap()
            };
            return boolean::union(&arm(a, w1, "p"), &arm(w2, b, "q")).unwrap();
        }
        let points = [(0.0, 0.0), (a, 0.0), (a, w1), (w2, w1), (w2, b), (0.0, b)]
            .map(|(x, y)| Vec2::new(x, y));
        let names = ["e0", "e1", "e2", "e3", "e4", "e5"];
        extrude(&Profile::polygon(&points, &names), frame, h, "l").unwrap()
    }

    /// Every edge but the upright one at the inner corner.
    fn convex_edges(&self, body: &Brep, frame: &Frame) -> Vec<EdgeId> {
        let inner = frame.to_world(Vec3::new(self.w2, self.w1, 0.5 * self.h));
        let edges: Vec<EdgeId> = body
            .edge_ids()
            .filter(|&e| {
                let x = body.edge(e);
                let Some(c) = &x.curve else { return true };
                c.eval(c.project(inner, x.range.0, x.range.1)).dist(inner) > 1e-6
            })
            .collect();
        assert_eq!(edges.len(), 17);
        edges
    }

    /// The L rounded by `r` on every convex edge, the ball swinging round the inner edge: the
    /// opening of the L by a ball of radius r, the L's outline taken in by r (K, area `area`,
    /// perimeter `perimeter`, its inner corner a quarter circle of radius r about the edge) times
    /// its height taken in by r, grown by the ball again. K's reach is r, so for s ≤ r its
    /// parallel set has area A + P·s + π·s² (Steiner's formula for sets of positive reach,
    /// H. Federer, "Curvature measures", Trans. AMS 93, 1959), its turning a whole turn. The
    /// solid's slice at height t past K's top or bottom is K grown by √(r² − t²), whose integrals
    /// over [0, r] are π·r²/4 and 2r³/3. Its area is the volume's derivative in the growth s at r.
    fn rounded(&self, r: f64) -> (f64, f64) {
        let Self { a, b, w1, w2, h } = *self;
        let area = (a - 2.0 * r) * (w1 - 2.0 * r) + (w2 - 2.0 * r) * (b - 2.0 * r)
            - (w2 - 2.0 * r) * (w1 - 2.0 * r)
            + r * r * (1.0 - PI / 4.0);
        let perimeter = 2.0 * a + 2.0 * b - 10.0 * r + PI * r / 2.0;
        let (k, p) = (area, perimeter);
        let middle = h - 2.0 * r;
        let volume = middle * (k + p * r + PI * r * r)
            + 2.0 * (k * r + p * PI * r * r / 4.0 + 2.0 * PI * r.powi(3) / 3.0);
        let skin = middle * (p + 2.0 * PI * r) + 2.0 * (k + p * PI * r / 2.0 + 2.0 * PI * r * r);
        (volume, skin)
    }
}

fn with(method: Option<Method>, make: &dyn Fn() -> Result<Brep>) -> Result<Brep> {
    FORCE.set(method);
    let out = make();
    FORCE.set(None);
    out
}

fn sweep(body: &Brep, edges: &[EdgeId], r: f64) -> Result<Brep> {
    let options = FilletOptions::default().corner_other(CornerOther::Sweep);
    fillet_with(body, Edges::Ids(edges), Radius::Constant(r), &options, "f")
}

fn torus_faces(b: &Brep) -> usize {
    b.face_ids()
        .filter(|&f| b.face(f).surface.kind() == "torus")
        .count()
}

#[test]
fn an_l_rounded_on_every_convex_edge_sews_the_swing_round_its_inner_edge() {
    let l = L {
        a: 30.0,
        b: 24.0,
        w1: 10.0,
        w2: 12.0,
        h: 8.0,
    };
    let r = 1.75;
    let (volume, area) = l.rounded(r);
    for union in [false, true] {
        let frame = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let body = l.body(&frame, union);
        let edges = l.convex_edges(&body, &frame);
        let make = || sweep(&body, &edges, r);
        let sewn = with(Some(Method::Sewn), &make).unwrap();
        let tools = with(Some(Method::Tools), &make).unwrap();
        assert!(check::check(&sewn).is_empty(), "{:?}", check::check(&sewn));
        let (sa, sv) = measure::area_and_volume(&sewn);
        let (ta, tv) = measure::area_and_volume(&tools);
        assert!(
            (sv - tv).abs() <= 1e-9 * tv,
            "volume {sv} vs the tools' {tv}"
        );
        assert!((sa - ta).abs() <= 1e-9 * ta, "area {sa} vs the tools' {ta}");
        assert!(
            (sv - volume).abs() <= 1e-9 * volume,
            "volume {sv} vs {volume}"
        );
        assert!((sa - area).abs() <= 1e-9 * area, "area {sa} vs {area}");
        assert_eq!(sewn.name_counts(), tools.name_counts());
        assert_eq!(sewn.face_count(), tools.face_count());
        assert_eq!(torus_faces(&sewn), 2);
        super::tests::assert_straight_pcurves_exact(&sewn);
        // Left to choose, the blend sews it.
        let chosen = make().unwrap();
        assert_eq!(measure::area_and_volume(&chosen), (sa, sv));
    }
}

/// A fixed-seed linear congruential generator (Knuth's MMIX constants), for placements.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

#[test]
fn random_ls_sew_the_swing_as_the_tools_cut_it() {
    let mut rng = Lcg(0x5eed_1a5e);
    let (mut sewn_err, mut tools_err) = (0.0, 0.0);
    let (mut closer, mut further, mut level, mut unsewn) = (0, 0, 0, 0);
    let cases = 12;
    for case in 0..cases {
        let (w1, w2) = (rng.range(2.0, 6.0), rng.range(2.0, 6.0));
        let r = rng.range(0.1, 0.45) * w1.min(w2);
        let l = L {
            a: w2 + rng.range(1.5, 8.0) * r + r,
            b: w1 + rng.range(1.5, 8.0) * r + r,
            w1,
            w2,
            h: rng.range(2.5, 8.0) * r,
        };
        let z = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        let hint = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        let origin: Point3 = Vec3::new(
            rng.range(-40.0, 40.0),
            rng.range(-40.0, 40.0),
            rng.range(-40.0, 40.0),
        );
        let frame = Frame::new(origin, z, hint).unwrap();
        let body = l.body(&frame, case % 2 == 1);
        let edges = l.convex_edges(&body, &frame);
        let make = || sweep(&body, &edges, r);
        // Sewing may fall back to the tools on some placement; the blend is then the tools'.
        let Ok(sewn) = with(Some(Method::Sewn), &make) else {
            unsewn += 1;
            continue;
        };
        let tools = with(Some(Method::Tools), &make).unwrap();
        assert!(check::check(&sewn).is_empty(), "case {case}");
        assert_eq!(sewn.name_counts(), tools.name_counts(), "case {case}");
        let (volume, area) = l.rounded(r);
        let (sa, sv) = measure::area_and_volume(&sewn);
        let (ta, tv) = measure::area_and_volume(&tools);
        for (got, want) in [(sv, volume), (sa, area)] {
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "case {case}: {got} vs {want}"
            );
        }
        for ((s, t), want) in [((sv, tv), volume), ((sa, ta), area)] {
            let (es, et) = ((s - want).abs() / want, (t - want).abs() / want);
            sewn_err += es;
            tools_err += et;
            match es.total_cmp(&et) {
                std::cmp::Ordering::Less => closer += 1,
                std::cmp::Ordering::Greater => further += 1,
                std::cmp::Ordering::Equal => level += 1,
            }
        }
    }
    let n = (2 * (cases - unsewn)).max(1) as f64;
    eprintln!(
        "swing sewn against cut: mean relative error {:.2e} vs {:.2e}; sewn closer {closer}, \
         further {further}, level {level}; {unsewn} of {cases} not sewn",
        sewn_err / n,
        tools_err / n
    );
}
