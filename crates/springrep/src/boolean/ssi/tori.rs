//! Two tori whose axes are parallel, whose tubes have one radius `r` and whose centre circles lie
//! in one plane square to the axes, as two rounds of one radius along two arcs of a plate's
//! outline make where the arcs meet.
//!
//! A point at height `ζ` above that plane, `ρ₁` and `ρ₂` from the two axes, lies on both where
//! `(ρ₁ − a₁)² + ζ² = r² = (ρ₂ − a₂)² + ζ²`, `a₁` and `a₂` the major radii: so `ρ₂ − a₂ = σ(ρ₁ − a₁)`
//! with `σ` either sign, and each sign is a branch. Along a branch `ρ₁ − a₁ = r cos ψ` and
//! `ζ = r sin ψ`; the point is then where the circles of radii `ρ₁` and `ρ₂` about the two axes meet
//! in the plane at that height, on either side of the line through the axes. Each branch is so in
//! closed form however nearly the tori coincide, where a trace along the two surfaces could place
//! a point within the tolerance of both and still far along the band from the curve.
//!
//! The circles meet where `|ρ₁ − ρ₂| ≤ d ≤ ρ₁ + ρ₂`, `d` the distance between the axes, an interval
//! of `cos ψ`. Where it holds for every `ψ` the branch is two closed loops, one on each side of the
//! line through the axes. Where it ends, the two sides meet on that line, the circles touching, and
//! the branch is one loop over each interval of `ψ` it holds on: there the surfaces cross, their
//! normals apart. The tori touch only where the two branches cross, at `ψ = ±π/2` on both tubes'
//! tops and bottoms, both normals along the axes there, and those points come back as `points`.

use std::f64::consts::TAU;

use super::{Ssi, SsiCurve, parallel};
use crate::{
    geom::{Curve, IntersectionCurve, Surface, Torus},
    math::{Point3, Vec3},
    tol,
};

/// The intersection of `a` and `b`, two tori as the module describes; `None` for any other pair,
/// and where a branch only touches the other side or ends just where it would close, which the
/// trace is left to.
pub(super) fn intersect(a: &Surface, b: &Surface) -> Option<Ssi> {
    let (Surface::Torus(p), Surface::Torus(q)) = (a, b) else {
        return None;
    };
    let r = p.minor;
    if (q.minor - r).abs() > tol::LINEAR
        || p.major <= r + tol::LINEAR
        || q.major <= r + tol::LINEAR
        || !parallel(p.frame.z, q.frame.z)
    {
        return None;
    }
    let z = p.frame.z;
    let o1 = p.frame.origin;
    let apart = q.frame.origin - o1;
    if apart.dot(z).abs() > tol::LINEAR {
        return None;
    }
    let across = apart - z * apart.dot(z);
    let d = across.norm();
    // Tori about one axis are coaxial surfaces, with closed forms of their own.
    if d <= tol::LINEAR {
        return None;
    }
    let e = across * (1.0 / d);
    let f = z.cross(e);
    let (a1, a2) = (p.major, q.major);
    let mut curves = Vec::new();
    for sigma in [1.0, -1.0] {
        if !branch(p, q, sigma, (o1, e, f, z), d, (a1, a2, r), &mut curves)? {
            return None;
        }
    }
    // Where both branches cross, both tubes' tops or bottoms, if the centre circles meet.
    let mut points = Vec::new();
    if let Some((x, h)) = meet(a1, a2, d) {
        for zeta in [r, -r] {
            for side in [1.0, -1.0] {
                points.push(o1 + e * x + f * (side * h) + z * zeta);
            }
        }
    }
    Some(Ssi::Curves { curves, points })
}

/// Where circles of radii `r1` and `r2` about centres `d` apart meet: the distance `x` along the
/// line from the first centre to the second, and the distance `h` off it either side. `None`
/// where they do not meet.
fn meet(r1: f64, r2: f64, d: f64) -> Option<(f64, f64)> {
    let (inner, outer) = (d - (r1 - r2).abs(), r1 + r2 - d);
    (inner >= 0.0 && outer >= 0.0).then(|| touching(r1, r2, d))
}

/// [`meet`] where the circles are known to meet, as within an interval of a branch: a margin that
/// rounding takes below zero is zero, the circles touching.
fn touching(r1: f64, r2: f64, d: f64) -> (f64, f64) {
    // The margins, each zero where the circles touch, are written apart, so that `h`, which
    // falls as their square root, keeps its digits where they nearly touch:
    // r1 − x = (r2 − r1 + d)(r2 + r1 − d)/2d, and r1 + x = 2r1 − (r1 − x). Where r1 > r2 the first
    // factor is the inner margin; otherwise it is at least d.
    let outer = (r1 + r2 - d).max(0.0);
    let first = (r2 - r1 + d).max(0.0);
    let x = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
    let short = first * outer / (2.0 * d);
    let h2 = short * (2.0 * r1 - short);
    (x, h2.max(0.0).sqrt())
}

/// The branch `ρ₂ − a₂ = σ(ρ₁ − a₁)` of `p` and `q` fitted into `curves`. `false` where it only
/// touches across the line through the axes, or closes on it, which is left to the trace.
fn branch(
    p: &Torus,
    q: &Torus,
    sigma: f64,
    (o1, e, f, z): (Point3, Vec3, Vec3, Vec3),
    d: f64,
    (a1, a2, r): (f64, f64, f64),
    curves: &mut Vec<SsiCurve>,
) -> Option<bool> {
    // In c = cos ψ, ρ₁ = a₁ + rc and ρ₂ = a₂ + σrc: the circles meet where
    // |a₁ − a₂ + (1 − σ)rc| ≤ d and a₁ + a₂ + (1 + σ)rc ≥ d, each an interval of c.
    let (mut lo, mut hi) = (-1.0f64, 1.0f64);
    let mut within = |k: f64, m: f64, bound: f64| {
        // k + m·c ≤ bound
        if m.abs() <= f64::EPSILON {
            if k > bound {
                lo = 1.0;
                hi = -1.0;
            }
        } else if m > 0.0 {
            hi = hi.min((bound - k) / m);
        } else {
            lo = lo.max((bound - k) / m);
        }
    };
    let (dk, dm) = (a1 - a2, (1.0 - sigma) * r);
    within(dk, dm, d);
    within(-dk, -dm, d);
    within(-(a1 + a2), -(1.0 + sigma) * r, -d);
    let room = tol::LINEAR / r;
    if hi < lo - room {
        return Some(true);
    }
    // An interval that is all but a point, or that ends all but at ψ = 0 or π, where its two
    // sides would close through the line just as the tube's ends do, is left to the trace.
    if hi - lo <= room || (lo > -1.0 && lo + 1.0 <= room) || (hi < 1.0 && 1.0 - hi <= room) {
        return Some(false);
    }
    let at = |psi: f64, side: f64| {
        let (s, c) = psi.sin_cos();
        let c = c.clamp(lo, hi);
        let (x, h) = touching(a1 + r * c, a2 + sigma * r * c, d);
        o1 + e * x + f * (side * h) + z * (r * s)
    };
    let mut fit = |sample: &dyn Fn(f64) -> Point3| -> Option<()> {
        let c = IntersectionCurve::fit_sampled(
            sample,
            (0.0, TAU),
            Surface::Torus(p.clone()),
            Surface::Torus(q.clone()),
            true,
            24,
        )
        .ok()?;
        let range = c.approx.domain();
        curves.push(SsiCurve {
            curve: Curve::Intersection(Box::new(c)),
            range,
            closed: true,
            tangent: false,
        });
        Some(())
    };
    if lo <= -1.0 && hi >= 1.0 {
        // Two whole loops, one either side.
        for side in [1.0, -1.0] {
            fit(&|psi| at(psi, side))?;
        }
        return Some(true);
    }
    // The intervals of ψ, each with the circles touching at both ends: ψ from acos(hi) to
    // acos(lo), and its mirror below ψ = 0; one interval through ψ = 0 where c reaches 1, or
    // through π where it reaches −1. Over each the loop runs out along one side and back along
    // the other, ψ = ψa + (ψb − ψa)(1 − cos τ)/2, so that both sides meet smoothly at its ends.
    let spans: Vec<(f64, f64)> = if hi >= 1.0 {
        let b = lo.acos();
        vec![(-b, b)]
    } else if lo <= -1.0 {
        let a = hi.acos();
        vec![(a, TAU - a)]
    } else {
        let (a, b) = (hi.acos(), lo.acos());
        vec![(a, b), (-b, -a)]
    };
    for (pa, pb) in spans {
        let sample = |tau: f64| {
            let psi = pa + (pb - pa) * 0.5 * (1.0 - tau.cos());
            let side = if tau.sin() >= 0.0 { 1.0 } else { -1.0 };
            at(psi, side)
        };
        fit(&sample)?;
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        boolean::csi::signed_distance,
        math::{Frame, Vec2},
    };

    /// The rounds of radius 1 along two arcs of a plate 10 high meeting at a kink of `kink`: the
    /// first of radius 30 about the origin, the second of radius 6 leaving it at the angle π/6.
    fn rounds(kink: f64) -> (Surface, Surface, Point3, Vec2) {
        let (r1, r2, turn) = (30.0, 6.0, std::f64::consts::PI / 6.0);
        let v = Vec2::new(turn.cos(), turn.sin()) * r1;
        let c2 = v - Vec2::new((turn + kink).cos(), (turn + kink).sin()) * r2;
        let torus = |c: Vec2, major: f64| {
            Surface::Torus(Torus {
                frame: Frame::new(Point3::new(c.x, c.y, 9.0), Vec3::Z, Vec3::X).unwrap(),
                major,
                minor: 1.0,
            })
        };
        (
            torus(Vec2::ZERO, r1 - 1.0),
            torus(c2, r2 - 1.0),
            Point3::new(v.x, v.y, 9.0),
            c2,
        )
    }

    #[test]
    fn two_rounds_kinked_all_but_tangentially_cross_in_closed_form() {
        for kink in [1e-2, 5e-4, 1e-5] {
            let (a, b, v, c2) = rounds(kink);
            let Some(Ssi::Curves { curves, points }) = intersect(&a, &b) else {
                panic!("no closed form at {kink}");
            };
            // A point of the crease at the depth y into both walls, 1 − √(1 − ζ²) at the height ζ,
            // is where the circles of radii 30 − y and 6 − y meet on the plan. The point near
            // `near` is found from its height, which fixes y well low on the tubes, and from its
            // distance to the first axis, which fixes y well near their tops; the nearer of the
            // two is on the crease and bounds how far `near` is from it.
            let exact = |near: Point3| {
                let e = Vec3::new(c2.x, c2.y, 0.0) * (1.0 / c2.norm());
                let f = Vec3::Z.cross(e);
                let at = |y: f64, zeta: f64| {
                    let (x, h) = meet(30.0 - y, 6.0 - y, c2.norm()).unwrap();
                    [1.0, -1.0].map(|s| Point3::new(0.0, 0.0, 9.0 + zeta) + e * x + f * (s * h))
                };
                let zeta = near.z - 9.0;
                let by_height = at(1.0 - (1.0 - zeta * zeta).sqrt(), zeta);
                let y = 30.0 - Vec2::new(near.x, near.y).norm();
                let by_axis = at(y, (1.0 - (1.0 - y).powi(2)).max(0.0).sqrt());
                by_height
                    .into_iter()
                    .chain(by_axis)
                    .min_by(|p, q| p.dist(near).total_cmp(&q.dist(near)))
                    .unwrap()
            };
            // The crease's foot is the kink at the walls' contact height, on one of the curves.
            let mut through_foot = false;
            for c in &curves {
                for i in 0..=400 {
                    let t = c.range.0 + (c.range.1 - c.range.0) * i as f64 / 400.0;
                    let p = c.curve.eval(t);
                    assert!(signed_distance(&a, p).abs() < 1e-7, "{kink}");
                    assert!(signed_distance(&b, p).abs() < 1e-7, "{kink}");
                }
                through_foot |= (0..=4000).any(|i| {
                    let t = c.range.0 + (c.range.1 - c.range.0) * i as f64 / 4000.0;
                    c.curve.eval(t).dist(v) < 1e-3
                });
            }
            assert!(through_foot, "{kink}");
            // Every point of the branch through the foot within half the tolerance of the
            // closed form, however small the kink: on the outer half of the tubes, ζ from 0 up.
            for c in &curves {
                for i in 0..=400 {
                    let t = c.range.0 + (c.range.1 - c.range.0) * i as f64 / 400.0;
                    let p = c.curve.eval(t);
                    if p.dist(v) > 1.5 || p.z < 9.0 {
                        continue;
                    }
                    let q = exact(p);
                    let rho = Vec2::new(p.x, p.y).norm();
                    if rho < 29.0 || Vec2::new(p.x - c2.x, p.y - c2.y).norm() < 5.0 {
                        continue;
                    }
                    assert!(p.dist(q) < 1e-7, "{kink}: {p:?} {q:?}");
                }
            }
            // The tubes' tops and bottoms where the centre circles meet: four touching points.
            assert_eq!(points.len(), 4);
            for p in points {
                assert!(signed_distance(&a, p).abs() < 1e-12);
                assert!(signed_distance(&b, p).abs() < 1e-12);
            }
        }
    }
}
