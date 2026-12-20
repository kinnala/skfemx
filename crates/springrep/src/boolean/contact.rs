//! How two surfaces meet at a point already known to lie on both: whether they touch there only.
//!
//! Where the surfaces are tangent at the point, the gap between them is, to second order, the
//! quadratic form of the difference of their shape operators on the common tangent plane. When it
//! is definite the surfaces share the point alone: no intersection curve passes through it, and
//! within `reach` of it they lie within the tolerance of each other, so anything a trace finds there
//! is that point.

use super::csi;
use crate::{
    geom::Surface,
    math::{Point3, Vec2, Vec3},
    tol,
};

/// A point where two surfaces touch and share nothing else nearby.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Touch {
    pub p: Point3,
    /// How far from `p` the surfaces stay within the tolerance of each other.
    pub reach: f64,
}

/// The change of `s`'s unit normal along the tangent directions `e`, by central differences of the
/// parameters; at a pole, where they do not move along the surface, by [`pole_turn`].
fn normal_turn(s: &Surface, p: Point3, e: [Vec3; 2], flip: bool) -> Option<[Vec3; 2]> {
    let uv = s.project(p);
    let (_, su, sv) = s.d1(uv.x, uv.y);
    let (g11, g12, g22) = (su.dot(su), su.dot(sv), sv.dot(sv));
    let det = g11 * g22 - g12 * g12;
    let sign = if flip { -1.0 } else { 1.0 };
    // At a pole of a closed-form surface `∂u` is a rounding residue, though its metric stays
    // well-conditioned (the parameters are orthogonal there), and a step along the surface is
    // millions of turns of `u`: the normals read there are noise. The step is taken on the
    // surface itself instead. Where `∂u` comes out exactly zero, as a surface of revolution's can
    // where its meridian meets the axis, the metric is singular, and the step on the surface is
    // still taken: the spline's one-sided turn applies to a spline alone.
    if !matches!(s, Surface::Nurbs(_)) && (s.line_is_point(uv, false) || s.line_is_point(uv, true))
    {
        return smooth_pole_turn(s, p, uv, e).map(|t| t.map(|x| x * sign));
    }
    if det <= f64::EPSILON * g11 * g22 {
        return pole_turn(s, uv, e).map(|t| t.map(|x| x * sign));
    }
    let turn = |d: Vec3| {
        let (bu, bv) = (su.dot(d) * STEP, sv.dot(d) * STEP);
        let step = Vec2::new((g22 * bu - g12 * bv) / det, (g11 * bv - g12 * bu) / det);
        let (a, b) = (uv + step, uv - step);
        (s.normal(a.x, a.y) - s.normal(b.x, b.y)) * (sign / (2.0 * STEP))
    };
    Some([turn(e[0]), turn(e[1])])
}

/// The normal's turn along `e` at `p`, a pole of a closed-form surface at `uv`, from the normals
/// at the surface's points a step either side of `p` along each direction. `None` where the pole
/// is a conical point, as a cone's apex is, a spindle torus's dimple or the tip of a meridian
/// meeting its axis aslant: there the normal differs with the line leaving the pole, the surface
/// has no tangent plane and no gap form.
fn smooth_pole_turn(s: &Surface, p: Point3, uv: Vec2, e: [Vec3; 2]) -> Option<[Vec3; 2]> {
    let along_v = !s.line_is_point(uv, false);
    let n0 = s.normal(uv.x, uv.y);
    let smooth = (1..4).all(|k| {
        let w = if along_v {
            Vec2::new(uv.x, k as f64 / 3.0)
        } else {
            Vec2::new(uv.x + k as f64 * std::f64::consts::FRAC_PI_2, uv.y)
        };
        s.normal(w.x, w.y).cross(n0).norm() <= tol::TANGENT
    });
    if !smooth {
        return None;
    }
    // A surface of revolution whose meridian crosses its axis gives a point beside the pole a pair
    // of parameters from each half of the meridian, with the natural normal opposite at the two,
    // and the projection may give either: the normal is taken the way the pole's points, which
    // near a smooth pole it turns from by little.
    let at = |q: Point3| {
        let w = s.project(q);
        let n = s.normal(w.x, w.y);
        if n.dot(n0) < 0.0 { -n } else { n }
    };
    let turn = |d: Vec3| (at(p + d * STEP) - at(p - d * STEP)) * (0.5 / STEP);
    Some([turn(e[0]), turn(e[1])])
}

/// At a pole of a spline surface at `p`, the parameter lines leaving it into the patch, each as its
/// fixed parameter's value and a function giving its point at a parameter step from the pole along
/// it; `None` away from a pole.
fn pole_lines(s: &Surface, p: Point3) -> Option<Vec<(Vec2, Vec2)>> {
    let Surface::Nurbs(n) = s else { return None };
    let uv = s.project(p);
    let (q, su, sv) = s.d1(uv.x, uv.y);
    if q.dist(p) > tol::LINEAR || su.norm().min(sv.norm()) > 1e-9 * su.norm().max(sv.norm()) {
        return None;
    }
    let ((u0, u1), (v0, v1)) = n.domain();
    let free_u = su.norm() <= sv.norm();
    let mut out = Vec::new();
    for k in 0..=16 {
        let f = k as f64 / 16.0;
        out.push(if free_u {
            let inward = if uv.y - v0 > v1 - uv.y { -1.0 } else { 1.0 };
            (Vec2::new(u0 + (u1 - u0) * f, uv.y), Vec2::new(0.0, inward))
        } else {
            let inward = if uv.x - u0 > u1 - uv.x { -1.0 } else { 1.0 };
            (Vec2::new(uv.x, v0 + (v1 - v0) * f), Vec2::new(inward, 0.0))
        });
    }
    Some(out)
}

/// The touch at `p`, a pole of `s` on `other`: a surface need not curve as a quadratic form at its
/// pole (a patch closing on one point is curved by its own section in each half plane), so the gap
/// is measured along each line leaving the pole into the patch, a step from it. They touch only
/// there when every gap lies on one side, and stay within the tolerance out to the reach of the
/// least curved line.
fn pole_touch(s: &Surface, other: &Surface, p: Point3, lines: &[(Vec2, Vec2)]) -> Option<Touch> {
    let uv = other.project(p);
    let n_other = other.normal(uv.x, uv.y);
    let su = s.project(p);
    if s.normal(su.x, su.y).cross(n_other).norm() > tol::TANGENT {
        return None;
    }
    // A step of a micrometre along the surface.
    let h = 1e-3;
    let mut least = f64::INFINITY;
    let mut sign = 0.0;
    for &(at, inward) in lines {
        let (_, au, av) = s.d1(at.x, at.y);
        let speed = (au * inward.x + av * inward.y).norm();
        if speed == 0.0 {
            return None;
        }
        let w = at + inward * (h / speed);
        let q = s.eval(w.x, w.y);
        let gap = csi::signed_distance(other, q);
        let d = (q - p).norm();
        if gap.abs() <= f64::EPSILON * d || sign * gap < 0.0 {
            return None;
        }
        sign = gap.signum();
        least = least.min(2.0 * gap.abs() / (d * d));
    }
    Some(Touch {
        p,
        reach: (2.0 * tol::LINEAR / least).sqrt(),
    })
}

/// Steps of a tenth of a micrometre: the normals turn measurably, rounding does not.
const STEP: f64 = 1e-4;

/// The normal's turn along `e` at a pole of a spline surface, where one parameter is free. A patch
/// may meet its pole in a wedge, so no step crosses it: the turn is taken one-sided along two of
/// the lines leaving the pole into the patch, and being linear in the direction, is solved for
/// along `e` from those two.
fn pole_turn(s: &Surface, uv: Vec2, e: [Vec3; 2]) -> Option<[Vec3; 2]> {
    let Surface::Nurbs(n) = s else { return None };
    let ((u0, u1), (v0, v1)) = n.domain();
    let (_, su, sv) = s.d1(uv.x, uv.y);
    let free_u = su.norm() <= sv.norm();
    let n0 = s.normal(uv.x, uv.y);
    // A line leaving the pole at the free parameter's value `f`: its direction, and its point at
    // arc length `h`, to first order, as parameters.
    let leave = |f: f64, h: f64| -> Option<(Vec3, Vec2)> {
        let (at, inward) = if free_u {
            let inward = if uv.y - v0 > v1 - uv.y { -1.0 } else { 1.0 };
            (Vec2::new(f, uv.y), Vec2::new(0.0, inward))
        } else {
            let inward = if uv.x - u0 > u1 - uv.x { -1.0 } else { 1.0 };
            (Vec2::new(uv.x, f), Vec2::new(inward, 0.0))
        };
        let (_, au, av) = s.d1(at.x, at.y);
        let along = au * inward.x + av * inward.y;
        let speed = along.norm();
        (speed > 0.0).then(|| (along / speed, at + inward * (h / speed)))
    };
    let (lo, hi) = if free_u { (u0, u1) } else { (v0, v1) };
    let mut dirs = Vec::new();
    for f in [lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)] {
        let (d, a) = leave(f, STEP)?;
        let (_, b) = leave(f, 2.0 * STEP)?;
        let turn = (s.normal(a.x, a.y) * 4.0 - s.normal(b.x, b.y) - n0 * 3.0) / (2.0 * STEP);
        dirs.push((d, turn));
    }
    let [(da, ta), (db, tb)] = [dirs[0], dirs[1]];
    let (aa, ab, bb) = (da.dot(da), da.dot(db), db.dot(db));
    let det = aa * bb - ab * ab;
    if det <= 1e-12 * aa * bb {
        return None;
    }
    let along = |w: Vec3| {
        let (ra, rb) = (da.dot(w), db.dot(w));
        let (x, y) = ((bb * ra - ab * rb) / det, (aa * rb - ab * ra) / det);
        ta * x + tb * y
    };
    Some([along(e[0]), along(e[1])])
}

/// The gap form at `p` between tangent surfaces: the difference of their normals' turn along the
/// tangent plane, `b`'s normal taken the way `a`'s points, as its entries `[m11, m12, m22]` on the
/// tangent directions `e`. `a`'s height over `b` along `a`'s normal is `−½ wᵀMw` for a step `w`.
/// Also both normals at `p`.
#[allow(clippy::type_complexity)]
fn gap_matrix(a: &Surface, b: &Surface, p: Point3) -> Option<([f64; 3], [Vec3; 2], Vec3, Vec3)> {
    let (ua, ub) = (a.project(p), b.project(p));
    let (na, nb) = (a.normal(ua.x, ua.y), b.normal(ub.x, ub.y));
    if na.cross(nb).norm() > tol::TANGENT {
        return None;
    }
    let e0 = na.any_perpendicular().unit()?;
    let e = [e0, na.cross(e0)];
    let ta = normal_turn(a, p, e, false)?;
    let tb = normal_turn(b, p, e, na.dot(nb) < 0.0)?;
    let m = |i: usize, j: usize| (ta[i] - tb[i]).dot(e[j]);
    Some(([m(0, 0), 0.5 * (m(0, 1) + m(1, 0)), m(1, 1)], e, na, nb))
}

/// The eigenvalues, least first, of the symmetric form `[m11, m12, m22]`.
fn eigenvalues([m11, m12, m22]: [f64; 3]) -> (f64, f64) {
    let mean = 0.5 * (m11 + m22);
    let spread = (0.25 * (m11 - m22) * (m11 - m22) + m12 * m12).sqrt();
    (mean - spread, mean + spread)
}

/// The eigenvalues, least first, of the gap form at `p` between tangent surfaces
/// ([`gap_matrix`]). Also both normals at `p`.
fn gap_form(a: &Surface, b: &Surface, p: Point3) -> Option<((f64, f64), Vec3, Vec3)> {
    let (m, _, na, nb) = gap_matrix(a, b, p)?;
    Some((eigenvalues(m), na, nb))
}

/// How far either side of `q`, a point of both surfaces on a curve along `dir` where they are
/// tangent, they stay within the tolerance of each other: `√(2·tol/κ)` for the curvature `κ` of
/// the gap across the curve, measured a step off it each way; zero where they are not tangent.
pub(crate) fn band(a: &Surface, b: &Surface, q: Point3, dir: Vec3) -> f64 {
    let (ua, ub) = (a.project(q), b.project(q));
    let (na, nb) = (a.normal(ua.x, ua.y), b.normal(ub.x, ub.y));
    if na.cross(nb).norm() > tol::TANGENT {
        return 0.0;
    }
    let Some(across) = na.cross(dir).unit() else {
        return 0.0;
    };
    // A step of a micrometre: past the band of any surfaces that bend apart measurably.
    let h = 1e-3;
    let gap = [1.0, -1.0]
        .into_iter()
        .map(|side: f64| {
            let w = a.project(q + across * (side * h));
            csi::signed_distance(b, a.eval(w.x, w.y)).abs()
        })
        .fold(0.0, f64::max);
    if gap <= tol::LINEAR {
        return h;
    }
    (2.0 * tol::LINEAR / (2.0 * gap / (h * h))).sqrt()
}

/// How deep the surfaces pass through each other beside `q`, a point of a curve along `dir` where
/// they meet without crossing; `None` where they cross there. The gap is read a step `h` off the
/// curve each way, as [`band`] reads it.
///
/// Surfaces that cross at more than the tangent angle are more than [`tol::TANGENT`]` · h` apart
/// on both sides, `a` under `b` on one and over it on the other. Where the gap on one side is
/// within that, the surfaces are tangent there as seen from `q`, though their normals at `q`
/// itself, a little off the curve of contact, may differ by more: a round leaves the wall it is
/// tangent to along a line, lies in it to rounding on one side and bends away on the other, and
/// a trace of the two runs wherever beside that line rounding puts it. The depth there is nil.
///
/// Where `a` is on one side of `b` both ways, the two are tangent along a curve near `q` and
/// rounding has sunk one into the other: they cross along two curves either side of it and
/// nowhere pass through each other by more than the sliver between is deep. The gap across is
/// read as the parabola through its three values, nil at `q`: with the gaps `g₊` and `g₋` it
/// bends by `κ = (g₊ + g₋)/h²`, is least `d = (g₋ − g₊)/(2κh)` from `q`, and is `κd²/2` deep.
pub(crate) fn dip(a: &Surface, b: &Surface, q: Point3, dir: Vec3) -> Option<f64> {
    let ua = a.project(q);
    let across = a.normal(ua.x, ua.y).cross(dir).unit()?;
    let h = 1e-3;
    let gap = |side: f64| {
        let w = a.project(q + across * (side * h));
        csi::signed_distance(b, a.eval(w.x, w.y))
    };
    let (up, down) = (gap(1.0), gap(-1.0));
    if up.abs().min(down.abs()) <= tol::TANGENT * h {
        return Some(0.0);
    }
    if up * down < 0.0 {
        return None;
    }
    let bend = (up + down) / (h * h);
    let least = (down - up) / (2.0 * bend * h);
    Some(0.5 * bend.abs() * least * least)
}

/// How far from `p`, a point of both surfaces where they are tangent and cross, a point within the
/// tolerance of both can lie in every direction: `√(2·tol/|λ|)` for the gap form's eigenvalue `λ`
/// of largest size. Two branches of their intersection cross there, and a trace of either passes
/// the point only to within that reach. `None` where they are not tangent at `p`, or the gap form
/// is definite (they touch at `p` alone), nearly singular (they touch along a curve), or bends
/// apart by less than [`CROSSING_BEND`] (they lie along each other over a patch).
pub(crate) fn crossing_reach(a: &Surface, b: &Surface, p: Point3) -> Option<f64> {
    let ((l1, l2), _, _) = gap_form(a, b, p)?;
    let (least, most) = (l1.abs().min(l2.abs()), l1.abs().max(l2.abs()));
    // A form whose one eigenvalue is this small a share of the other is read off differences of
    // normals that only nearly agree along a curve of contact, not off two branches crossing.
    (l1 * l2 < 0.0 && least > 1e-3 * most && most >= CROSSING_BEND)
        .then(|| (2.0 * tol::LINEAR / most).sqrt())
}

/// The widest [`crossing_reach`] any point gives: that of the flattest gap taken to cross.
pub(crate) fn widest_crossing_reach() -> f64 {
    (2.0 * tol::LINEAR / CROSSING_BEND).sqrt()
}

/// The least bend of the gap, per mm, at which two tangent surfaces are taken to cross at a point:
/// flatter, they stay within the tolerance of each other for over a hundredth of a millimetre all
/// round, as two nearly flat faces of a milled floor do, and any vertex there would be taken as on
/// every curve through that patch.
const CROSSING_BEND: f64 = 1e-3;

/// A guard against rounding in the normals' differences, not a tolerance: an eigenvalue nearer
/// zero than this share of the other may be zero.
const ROUNDING: f64 = 1e-6;

/// Which side of `b` the surface `a` lies on near `p`, a point of both where they touch without
/// crossing: `Some(true)` where `a` bends away along `nb`, `b`'s natural normal at `p` as the face
/// asking reads it. A surface of revolution whose meridian crosses its axis has the opposite one on
/// the other half of its meridian, which a projection may give. `None` where the gap form changes
/// sign (they cross) or vanishes (they osculate, or coincide).
pub(crate) fn side_of(a: &Surface, b: &Surface, p: Point3, nb: Vec3) -> Option<bool> {
    let ((l1, l2), na, _) = gap_form(a, b, p)?;
    let big = l1.abs().max(l2.abs());
    if big == 0.0 || !big.is_finite() {
        return None;
    }
    let guard = ROUNDING * big;
    // A semidefinite form is a touch along the null direction's curve; off it, the other eigenvalue
    // alone gives the side.
    let below = if l1 >= -guard && l2 > guard {
        true
    } else if l2 <= guard && l1 < -guard {
        false
    } else {
        return None;
    };
    Some(below != (na.dot(nb) > 0.0))
}

/// The touch at `p`, which lies on both surfaces: `Some` where their normals are parallel within
/// [`tol::TANGENT`] and their gap is a definite quadratic form, reaching as far as the gap is
/// that form within the tolerance.
pub(crate) fn touch_at(a: &Surface, b: &Surface, p: Point3) -> Option<Touch> {
    for (s, other) in [(a, b), (b, a)] {
        if let Some(lines) = pole_lines(s, p) {
            return pole_touch(s, other, p, &lines);
        }
    }
    let (m, e, _, _) = gap_matrix(a, b, p)?;
    let (l1, l2) = eigenvalues(m);
    // Nearer zero than the guard the form may be only semidefinite, the surfaces touching along a
    // curve.
    let small = l1.abs().min(l2.abs());
    if l1 * l2 <= 0.0 || small <= ROUNDING * l1.abs().max(l2.abs()) {
        return None;
    }
    // The form is the gap only as far as the terms past the second leave it so. Where the surfaces
    // lie along each other, as the pieces of one envelope do where they meet, it is the rounding of
    // their normals, and the reach read off it can take in both faces and every place they cross.
    // So the reach is halved until, a reach off the point on each of eight bearings, the gap from
    // `a` to `b` is the form's within the tolerance.
    let ua = a.project(p);
    let holds = |r: f64| {
        (0..8).all(|k| {
            let (s, c) = (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
            let uv = a.project_near(p + (e[0] * c + e[1] * s) * r, ua);
            let q = a.eval(uv.x, uv.y);
            let (x, y) = ((q - p).dot(e[0]), (q - p).dot(e[1]));
            let form = 0.5 * (m[0] * x * x + 2.0 * m[1] * x * y + m[2] * y * y);
            (csi::signed_distance(b, q).abs() - form.abs()).abs() <= tol::LINEAR
        })
    };
    let mut reach = (2.0 * tol::LINEAR / small).sqrt();
    while !holds(reach) {
        reach *= 0.5;
        if reach <= tol::LINEAR {
            return None;
        }
    }
    Some(Touch { p, reach })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{Cylinder, Plane, Sphere};
    use crate::math::Frame;

    fn cyl(o: [f64; 3], z: [f64; 3], r: f64) -> Surface {
        let frame = Frame::from_axis(Vec3::from_array(o), Vec3::from_array(z)).unwrap();
        Surface::Cylinder(Cylinder { frame, radius: r })
    }

    #[test]
    fn a_plane_on_a_spline_sphere_s_pole_touches_it_there() {
        // The plane z = 2 meets the sphere of radius 2 at its pole, where the octant's parameters
        // do not move: the gap is (x² + y²)/4, so they stay within the tolerance for √(4·tol) mm.
        let sphere = crate::geom::octant(2.0);
        let frame = Frame::from_axis(Vec3::new(0.0, 0.0, 2.0), Vec3::Z).unwrap();
        let plane = Surface::Plane(Plane { frame });
        let t = touch_at(&plane, &sphere, Vec3::new(0.0, 0.0, 2.0)).expect("a point touch");
        let want = (4.0 * tol::LINEAR).sqrt();
        assert!((t.reach - want).abs() <= 1e-4 * want, "{}", t.reach);
    }

    #[test]
    fn a_cylinder_sunk_into_a_plane_dips_as_deep_as_it_is_sunk() {
        // The cylinder of radius 1 about y, its axis 1 − ε over the plane z = 0, crosses the
        // plane along x = ±√(2ε − ε²) and is ε deep between. Sunk by less than the step the gap
        // is read at reaches, both crossings are the edges of one sliver; sunk deeper, or tilted
        // through the plane, the cylinder changes sides across each crossing.
        let plane = Surface::Plane(Plane {
            frame: Frame::from_axis(Vec3::ZERO, Vec3::Z).unwrap(),
        });
        for sunk in [1e-13, 1e-10, 1e-8] {
            let c = cyl([0.0, 0.0, 1.0 - sunk], [0.0, 1.0, 0.0], 1.0);
            let x = (2.0 * sunk - sunk * sunk).sqrt();
            for (s, t) in [(&c, &plane), (&plane, &c)] {
                let got = dip(s, t, Vec3::new(x, 0.3, 0.0), Vec3::Y).expect("a sliver");
                assert!((got - sunk).abs() <= 1e-5 * sunk, "{sunk}: {got}");
            }
        }
        let deep = 1e-5_f64;
        let c = cyl([0.0, 0.0, 1.0 - deep], [0.0, 1.0, 0.0], 1.0);
        let x = (2.0 * deep - deep * deep).sqrt();
        assert!(dip(&c, &plane, Vec3::new(x, 0.3, 0.0), Vec3::Y).is_none());
        let through = cyl([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0);
        assert!(dip(&through, &plane, Vec3::new(1.0, 0.3, 0.0), Vec3::Y).is_none());
    }

    #[test]
    fn planes_crossing_within_the_tangent_angle_do_not_pass_through_each_other() {
        // Two planes through the y axis at an angle θ are θ·h apart a step h off it: tangent
        // along it where θ is within the tangent angle, and crossing there where it is not.
        let flat = Surface::Plane(Plane {
            frame: Frame::from_axis(Vec3::ZERO, Vec3::Z).unwrap(),
        });
        let tilted = |angle: f64| {
            let n = Vec3::new(angle.sin(), 0.0, angle.cos());
            Surface::Plane(Plane {
                frame: Frame::from_axis(Vec3::ZERO, n).unwrap(),
            })
        };
        let q = Vec3::new(0.0, 0.3, 0.0);
        assert_eq!(
            dip(&flat, &tilted(0.5 * tol::TANGENT), q, Vec3::Y),
            Some(0.0)
        );
        assert_eq!(dip(&flat, &tilted(2.0 * tol::TANGENT), q, Vec3::Y), None);
        assert_eq!(dip(&flat, &tilted(0.1), q, Vec3::Y), None);
    }

    #[test]
    fn crossed_cylinders_bulging_apart_touch_at_a_point() {
        // Radius 1 about x below z = 0 and radius 4 about y above it: the gap is x²/8 + y²/2, so
        // its smaller curvature is 1/4 and they stay within 1e-7 for √(2e-7 · 4) mm.
        let a = cyl([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], 1.0);
        let b = cyl([0.0, 0.0, 4.0], [0.0, 1.0, 0.0], 4.0);
        let t = touch_at(&a, &b, Point3::ZERO).expect("a point touch");
        assert!(
            (t.reach - (8e-7f64).sqrt()).abs() <= 1e-6 * t.reach,
            "{}",
            t.reach
        );
    }

    #[test]
    fn nested_cylinders_crossing_at_a_tangent_point_are_not_a_point_touch() {
        // Radius 1 about x and radius 4 about y, both below z = 0: the gap x²/8 − y²/2 changes
        // sign, so two curves cross at the point.
        let a = cyl([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], 1.0);
        let b = cyl([0.0, 0.0, -4.0], [0.0, 1.0, 0.0], 4.0);
        assert!(touch_at(&a, &b, Point3::ZERO).is_none());
    }

    #[test]
    fn a_plane_on_a_cylinder_touches_along_a_line_not_a_point() {
        let a = cyl([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], 1.0);
        let b = Surface::Plane(Plane {
            frame: Frame::from_axis(Point3::ZERO, Vec3::Z).unwrap(),
        });
        assert!(touch_at(&a, &b, Point3::ZERO).is_none());
    }

    // A ball of radius 1 inside a ball of radius 2, touching it at the point: the gap is
    // (1 − ½)·|w|²/2, which it stays to well within the tolerance out to √(4·tol).
    #[test]
    fn a_ball_inside_a_ball_touches_it_within_the_reach_of_its_form() {
        let ball = |r: f64| {
            Surface::Sphere(Sphere {
                frame: Frame::from_axis(Vec3::new(0.0, 0.0, r), Vec3::X).unwrap(),
                radius: r,
            })
        };
        let t = touch_at(&ball(1.0), &ball(2.0), Point3::ZERO).expect("a point touch");
        let want = (4.0 * tol::LINEAR).sqrt();
        assert!((t.reach - want).abs() <= 1e-4 * want, "{}", t.reach);
    }

    /// The polynomial `Σ a_k·x^k` on `[−1, 1]` as its Bernstein coefficients in `s = (x + 1)/2`.
    fn bernstein(a: &[f64]) -> Vec<f64> {
        let n = a.len() - 1;
        let choose =
            |n: usize, k: usize| (0..k).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64);
        // Its coefficients in s, from x = 2s − 1.
        let mut m = vec![0.0; n + 1];
        for (k, &ak) in a.iter().enumerate() {
            for (j, mj) in m.iter_mut().enumerate().take(k + 1) {
                *mj += ak * choose(k, j) * 2f64.powi(j as i32) * (-1f64).powi((k - j) as i32);
            }
        }
        (0..=n)
            .map(|i| (0..=i).map(|j| choose(i, j) / choose(n, j) * m[j]).sum())
            .collect()
    }

    // The patch z = ε·(x² + y²) + c·x³ over the plane z = 0, which it touches at the origin: the
    // form, 2ε both ways, gives a reach of √(tol/ε), but the cubic term parts the patch from the
    // form by c·r³ a distance r off, more than the tolerance past (tol/c)^⅓. The reach is cut to
    // where the form holds: between half that and that.
    #[test]
    fn a_touch_reaches_only_as_far_as_its_form_holds() {
        let (eps, c) = (1e-6, 1e-3);
        let gx = bernstein(&[0.0, 0.0, eps, c]);
        let hy = bernstein(&[0.0, 0.0, eps]);
        let mut ctrl = Vec::new();
        for (i, g) in gx.iter().enumerate() {
            for (j, h) in hy.iter().enumerate() {
                ctrl.push(Point3::new(
                    -1.0 + 2.0 * i as f64 / 3.0,
                    -1.0 + j as f64,
                    g + h,
                ));
            }
        }
        let patch = Surface::Nurbs(Box::new(
            crate::geom::NurbsSurface::new(
                (3, 2),
                (
                    vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                    vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                ),
                (4, 3),
                ctrl,
                None,
            )
            .unwrap(),
        ));
        let at = |x: f64, y: f64| patch.eval(0.5 * (x + 1.0), 0.5 * (y + 1.0));
        let p = at(0.3, -0.2);
        let want = eps * (0.09 + 0.04) + c * 0.027;
        assert!(p.dist(Point3::new(0.3, -0.2, want)) <= 1e-14, "{p:?}");
        let floor = Surface::Plane(Plane {
            frame: Frame::from_axis(Point3::ZERO, Vec3::Z).unwrap(),
        });
        let t = touch_at(&patch, &floor, Point3::ZERO).expect("a point touch");
        let holds = (tol::LINEAR / c).cbrt();
        assert!(
            t.reach <= holds && t.reach > 0.5 * holds,
            "{} {holds}",
            t.reach
        );
        assert!((tol::LINEAR / eps).sqrt() > 6.0 * holds);
    }

    #[test]
    fn a_ball_on_a_plane_touches_at_a_point_and_crossing_surfaces_do_not() {
        // Its axis along x, so the touching point lies on its equator, not at a pole.
        let ball = Surface::Sphere(Sphere {
            frame: Frame::from_axis(Vec3::new(0.0, 0.0, 2.0), Vec3::X).unwrap(),
            radius: 2.0,
        });
        let floor = Surface::Plane(Plane {
            frame: Frame::from_axis(Point3::ZERO, Vec3::Z).unwrap(),
        });
        let t = touch_at(&ball, &floor, Point3::ZERO).expect("a point touch");
        assert!((t.reach - (4e-7f64).sqrt()).abs() <= 1e-6 * t.reach);
        let wall = Surface::Plane(Plane {
            frame: Frame::from_axis(Point3::ZERO, Vec3::X).unwrap(),
        });
        assert!(touch_at(&ball, &wall, Point3::ZERO).is_none());
    }

    #[test]
    fn a_ball_on_a_plane_at_its_pole_touches_there() {
        // The ball's axis along z, so the point it rests on is its south pole, where `u` does not
        // move the point: the gap is (x² + y²)/4 all round, the reach √(4·tol), on frames away from
        // the origin where the pole's parameters round either way.
        for k in 0..6 {
            let at = Vec3::new(1.0, -2.0, 0.5) * (0.37 * k as f64);
            let z = Vec3::new(0.1 * k as f64, -0.2, 1.0).unit().unwrap();
            let ball = Surface::Sphere(Sphere {
                frame: Frame::from_axis(at + z * 2.0, z).unwrap(),
                radius: 2.0,
            });
            let floor = Surface::Plane(Plane {
                frame: Frame::from_axis(at, z).unwrap(),
            });
            let want = (4.0 * tol::LINEAR).sqrt();
            for (a, b) in [(&ball, &floor), (&floor, &ball)] {
                let t = touch_at(a, b, at).expect("a point touch");
                assert!((t.reach - want).abs() <= 1e-8 * want, "{k}: {}", t.reach);
                // The ball bends away from the floor along the floor's normal, up.
                assert_eq!(side_of(&ball, &floor, at, z), Some(true), "{k}");
            }
        }
    }

    #[test]
    fn a_plane_along_a_cones_generator_touches_it_along_the_line_not_at_its_apex() {
        // The plane through a generator, tangent to the cone all along it: at the apex, where the
        // cone has no tangent plane, they touch along that line, not at a point alone, and they
        // do not cross there.
        for k in 0..6 {
            let at = Vec3::new(1.0, -2.0, 0.5) * (0.37 * k as f64);
            let z = Vec3::new(0.1 * k as f64, -0.2, 1.0).unit().unwrap();
            let f = Frame::from_axis(at, z).unwrap();
            let a = 0.5f64;
            let cone = Surface::Cone(crate::geom::Cone {
                frame: f,
                radius: 0.0,
                half_angle: a,
            });
            // Tangent along u = 0: the normal there is cos a·x − sin a·z.
            let n = f.x * a.cos() - f.z * a.sin();
            let plane = Surface::Plane(Plane {
                frame: Frame::from_axis(at, n).unwrap(),
            });
            // And a wider cone on the same apex, its axis tilted away from that generator by as
            // much as its half angle is wider, tangent to the first along it from inside.
            let d = 0.2f64;
            let tilted = f.z * d.cos() - f.x * d.sin();
            let wider = Surface::Cone(crate::geom::Cone {
                frame: Frame::new(at, tilted, f.x * d.cos() + f.z * d.sin()).unwrap(),
                radius: 0.0,
                half_angle: a + d,
            });
            for (s, t) in [
                (&cone, &plane),
                (&plane, &cone),
                (&cone, &wider),
                (&wider, &cone),
            ] {
                let got = touch_at(s, t, at);
                assert!(got.is_none(), "{k} {} {}: {got:?}", s.kind(), t.kind());
                assert!(crossing_reach(s, t, at).is_none(), "{k}");
            }
        }
    }

    // The plane x = R − r is tangent to the torus about z at its inner equator, a saddle that
    // bends 1/r toward the plane along its tube and 1/(R − r) away along the equator: the gap form
    // is ±1/r there for R = 2r, and the two cross along z = ±y within √(2·tol·r). A torus a hundred
    // metres across bends apart from its plane by under a thousandth per millimetre: no crossing.
    #[test]
    fn a_plane_tangent_to_a_torus_inside_crosses_it_unless_the_torus_is_flat() {
        let reach = |r: f64| {
            let torus = Surface::Torus(crate::geom::Torus {
                frame: Frame::WORLD,
                major: 2.0 * r,
                minor: r,
            });
            let frame = Frame::from_axis(Point3::new(r, 0.0, 0.0), Vec3::X).unwrap();
            let plane = Surface::Plane(Plane { frame });
            crossing_reach(&torus, &plane, Point3::new(r, 0.0, 0.0))
        };
        let near = reach(1.0).expect("a crossing");
        let want = (2.0 * tol::LINEAR).sqrt();
        assert!((near - want).abs() <= 1e-6 * want, "{near} {want}");
        assert!(reach(5e4).is_none());
    }
}
