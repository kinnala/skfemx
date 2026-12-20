//! A ball rolled round a cylinder standing obliquely on a plane: its centres run on the ellipse
//! where the plane and the cylinder, each moved by the radius, cross, and the round is the pipe
//! about that ellipse, its contacts the ellipse moved down to the plane and drawn in to the
//! cylinder.
//!
//! What the round adds is held to a figure worked in the test from the planes square to the
//! spine: about a plane curve every point near it lies in the plane square to it at its nearest
//! point, so the volume is `∮ |c′| (A − κ·Mₙ) dt`, `A` the region's area in that plane and `Mₙ`
//! its first moment towards the centre of curvature, the Jacobian of the tube's coordinates being
//! `|c′|(1 − κ·y)` (Pappus's centroid theorem for a varying section). Each region is bounded by
//! the plane's trace, the cylinder's and the ball's arc, and its area and moment are had by Green's
//! theorem round it, the cylinder's trace by Gauss–Legendre quadrature in its own angle (Davis and
//! Rabinowitz, Methods of Numerical Integration, 1984), the loop by the trapezoidal rule, which
//! converges geometrically on a smooth periodic integrand (Trefethen and Weideman, The
//! exponentially convergent trapezoidal rule, SIAM Review 56, 2014).

use std::f64::consts::{PI, TAU};

use crate::{
    blend::{fillet_edges, force_rolling},
    boolean::union,
    check,
    geom::{Curve, PIPE_FIT, Surface},
    math::{Frame, Point3, Vec2, Vec3},
    measure,
    mesh::{self, MeshOptions},
    numeric::gauss_fixed,
    primitive::block,
    profile::Profile,
    sweep::extrude,
};

/// The cylinder's radius, its axis's lean from upright, and the ball's radius.
const RHO: f64 = 3.0;
const LEAN: f64 = 20.0 * PI / 180.0;
const R: f64 = 1.0;

/// The cylinder's axis, through the origin in the plate's top, z = 0.
fn axis() -> Vec3 {
    Vec3::new(LEAN.sin(), 0.0, LEAN.cos())
}

/// The centres' ellipse: the plane z = R across the cylinder of RHO + R about the axis, its
/// point, first and second derivatives at `t`.
fn spine(t: f64) -> (Point3, Vec3, Vec3) {
    let (a, b) = ((RHO + R) / LEAN.cos(), RHO + R);
    let o = Vec3::new(R * LEAN.tan(), 0.0, R);
    let (s, c) = t.sin_cos();
    (
        o + Vec3::new(a * c, b * s, 0.0),
        Vec3::new(-a * s, b * c, 0.0),
        Vec3::new(-a * c, -b * s, 0.0),
    )
}

/// The area and the moment towards the centre of curvature of what the round adds in the plane
/// square to the spine at `t`, in that plane's coordinates `(α, β)` from the spine's point along
/// the plane's normal `n` and `m = n × T`: the region from the plane's contact `(−R, 0)` along
/// the plane's trace `α = −R` to the corner, where that meets the cylinder, back along the
/// cylinder's trace to its contact, and round the ball to the plane's contact. The cylinder's
/// trace is taken in polar form about the spine's point: along the ray at angle `ψ`, the nearer
/// root `λ` of `|w + λe|² = RHO²`, `w` and `e` the parts of the point and the ray square to the
/// axis, and `λ′` by differentiating that.
fn slice(t: f64) -> (f64, f64) {
    let (c, d, dd) = spine(t);
    let tan = d * (1.0 / d.norm());
    let n = Vec3::Z;
    let m = n.cross(tan);
    let to_centre = (dd - tan * dd.dot(tan)).dot(m).signum();
    let z = axis();
    let rad = |v: Vec3| v - z * v.dot(z);
    let w = rad(c);
    let ray = |psi: f64| n * psi.cos() + m * psi.sin();
    let reach = |psi: f64| {
        let e = rad(ray(psi));
        let (we, ee) = (w.dot(e), e.dot(e));
        let lambda = (-we - (we * we - ee * (w.dot(w) - RHO * RHO)).sqrt()) / ee;
        let de = rad(n * -psi.sin() + m * psi.cos());
        let q = w + e * lambda;
        (lambda, -lambda * q.dot(de) / q.dot(e))
    };
    let polar = |psi: f64| {
        let (l, dl) = reach(psi);
        let (s, co) = psi.sin_cos();
        (
            Vec2::new(co, s) * l,
            Vec2::new(co, s) * dl + Vec2::new(-s, co) * l,
        )
    };
    // Angles about the spine's point, in [0, 2π): the plane's contact lies at π.
    let angle = |p: Vec2| p.y.atan2(p.x).rem_euclid(TAU);
    // The corner: on the plane's trace, the nearer root of |w − R·rad(n) + β·rad(m)|² = RHO².
    let (u, v) = (w - rad(n) * R, rad(m));
    let (uv, vv) = (u.dot(v), v.dot(v));
    let disc = (uv * uv - vv * (u.dot(u) - RHO * RHO)).sqrt();
    let beta = [(-uv - disc) / vv, (-uv + disc) / vv]
        .into_iter()
        .min_by(|x, y| x.abs().total_cmp(&y.abs()))
        .unwrap();
    let corner = Vec2::new(-R, beta);
    let p0 = Vec2::new(-R, 0.0);
    let contact = -w * (1.0 / w.norm()) * R;
    let p1 = Vec2::new(contact.dot(n), contact.dot(m));
    // Green's theorem: A = ½∮(α dβ − β dα), ∫∫β dA = ∮ αβ dβ.
    let mut area = 0.0;
    let mut moment = 0.0;
    let mut along = |q: &dyn Fn(f64) -> (Vec2, Vec2), a: f64, b: f64| {
        for (sum, g) in [
            (
                &mut area,
                &(|p: Vec2, dp: Vec2| 0.5 * (p.x * dp.y - p.y * dp.x))
                    as &dyn Fn(Vec2, Vec2) -> f64,
            ),
            (&mut moment, &|p: Vec2, dp: Vec2| p.x * p.y * dp.y),
        ] {
            *sum += gauss_fixed(
                &mut |s| {
                    let (p, dp) = q(s);
                    g(p, dp)
                },
                a,
                b,
                24,
            );
        }
    };
    along(&|s| (p0 + (corner - p0) * s, corner - p0), 0.0, 1.0);
    along(&polar, angle(corner), angle(p1));
    along(
        &|a| {
            let (s, co) = a.sin_cos();
            (Vec2::new(co, s) * R, Vec2::new(-s, co) * R)
        },
        angle(p1),
        PI,
    );
    let sign = area.signum();
    (area * sign, moment * sign * to_centre)
}

/// `∮ |c′| (A − κ·Mₙ) dt` by the trapezoidal rule on `steps` even steps round the loop.
fn added(steps: usize) -> f64 {
    (0..steps)
        .map(|j| {
            let t = TAU * j as f64 / steps as f64;
            let (_, d, dd) = spine(t);
            let kappa = d.cross(dd).norm() / d.norm().powi(3);
            let (area, moment) = slice(t);
            d.norm() * (area - kappa * moment)
        })
        .sum::<f64>()
        * (TAU / steps as f64)
}

#[test]
fn a_ball_round_a_cylinder_leaning_on_a_plane_is_the_pipe_about_their_offsets_ellipse() {
    let base = Frame::new(Vec3::new(-20.0, -20.0, -10.0), Vec3::Z, Vec3::X).unwrap();
    let plate = block(&base, Vec3::new(40.0, 40.0, 10.0), "plate").unwrap();
    let foot = Frame::new(
        axis() * -6.0,
        axis(),
        Vec3::new(LEAN.cos(), 0.0, -LEAN.sin()),
    )
    .unwrap();
    let boss = extrude(
        &Profile::circle(Vec2::new(0.0, 0.0), 2.0 * RHO),
        &foot,
        14.0,
        "boss",
    )
    .unwrap();
    let body = union(&plate, &boss).unwrap();
    let edge = body
        .edge_ids()
        .find(|&e| matches!(body.edge(e).curve, Some(Curve::Ellipse(_))))
        .expect("the boss meets the plate's top in an ellipse");
    force_rolling(true);
    let out = fillet_edges(&body, &[edge], R, "round");
    force_rolling(false);
    let out = out.unwrap();
    assert!(check::check(&out).is_empty(), "{:?}", check::check(&out));
    let m = mesh::tessellate(&out, &MeshOptions::new(0.01, 0.2)).unwrap();
    let solid = out.solid_ids().next().unwrap();
    assert!(mesh::report(&out, &m, solid).watertight());

    // The round is the pipe about the spine, to its surface's fit along it; its contacts are
    // ellipses, exactly on the plate's top and on the cylinder.
    let rounds: Vec<_> = out
        .face_ids()
        .filter(|&f| out.face(f).names.iter().any(|n| n.feature == "round"))
        .collect();
    assert_eq!(rounds.len(), 1);
    let f = rounds[0];
    let Surface::Nurbs(s) = &out.face(f).surface else {
        panic!("a pipe's surface is a B-spline surface")
    };
    let off_spine = |p: Point3| {
        let mut best = f64::INFINITY;
        let mut t = 0.0;
        for j in 0..720 {
            let u = TAU * j as f64 / 720.0;
            let d = spine(u).0.dist(p);
            if d < best {
                (best, t) = (d, u);
            }
        }
        for _ in 0..50 {
            let (c, d, dd) = spine(t);
            let g = (c - p).dot(d);
            let dg = d.dot(d) + (c - p).dot(dd);
            t -= g / dg;
        }
        spine(t).0.dist(p)
    };
    let ((u0, u1), (v0, v1)) = s.domain();
    for i in 0..=40 {
        for j in 0..=8 {
            let p = s.eval(
                u0 + (u1 - u0) * i as f64 / 40.0,
                v0 + (v1 - v0) * j as f64 / 8.0,
            );
            assert!((off_spine(p) - R).abs() <= PIPE_FIT, "{p:?}");
        }
    }
    let mut contacts = 0;
    for &lp in &out.face(f).loops {
        for &c in &out.lp(lp).coedges {
            let x = out.edge(out.coedge(c).edge);
            let Some(Curve::Ellipse(_)) = &x.curve else {
                continue;
            };
            contacts += 1;
            let curve = x.curve.as_ref().unwrap();
            for k in 0..=32 {
                let p = curve.eval(x.range.0 + (x.range.1 - x.range.0) * k as f64 / 32.0);
                let radial = p - axis() * p.dot(axis());
                let on_cylinder = (radial.norm() - RHO).abs() <= 1e-12;
                assert!(p.z.abs() <= 1e-12 || on_cylinder, "{p:?}");
            }
        }
    }
    assert_eq!(contacts, 2);

    // What it adds, against the figure worked from its slices, settled between two step counts,
    // to what the pipe's surface's fit along the spine allows: it lies within `PIPE_FIT` of the
    // pipe, over a face no wider than half the ball's circle along the spine's length. (Found
    // 1.3e-8 off, of 5.12.)
    let (fine, coarse) = (added(256), added(128));
    assert!((fine - coarse).abs() < 1e-12, "{fine} {coarse}");
    let length = gauss_fixed(&mut |t| spine(t).1.norm(), 0.0, TAU, 64);
    let fit = PIPE_FIT * PI * R * length;
    let got = measure::volume(&out) - measure::volume(&body);
    assert!(
        (got - fine).abs() <= fit,
        "{got} {fine} off {:e}, the fit allowing {fit:e}",
        got - fine
    );
}
