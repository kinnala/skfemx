//! A solid mapped by an affine map that need not keep its shape: stretched along axes, sheared or
//! mirrored.
//!
//! A similarity, a uniform scale times a rotation or a reflection, moves every face, edge and
//! parameter curve as it stands ([`Brep::transform_similar`]), so each surface keeps its kind: a
//! mirrored surface of revolution turns about the mirrored axis, its meridian mirrored; a mirrored
//! extrusion runs along the mirrored direction from its mirrored curve; a ruled surface lies
//! between its mirrored rails.
//!
//! Any other map is built face by face. A plane maps to a plane and a line to a line; a circle
//! maps to an ellipse, and each surface of revolution to the image of its exact rational form, so
//! nothing is approximated: its meridian's rational form crossed with the rational quadratic circle
//! (L. Piegl and W. Tiller, *The NURBS Book*, 2nd ed., Springer 1997, §7.5 and §8.5), whose control
//! points an affine map moves as it moves any point. An extrusion maps to the extrusion of its
//! mapped curve along its mapped direction, and a ruled surface to the one between its mapped
//! rails, an affine map keeping straight lines and the ratios along them.

use std::f64::consts::FRAC_1_SQRT_2;

use crate::{
    Error, Result,
    edit::tweak::face_box,
    geom::{
        BSpline, Curve, Ellipse, Extrusion, Line, NurbsCurve, NurbsSurface, Plane, Revolution,
        Ruled, Surface, spline_piece,
    },
    math::{Frame, Point3, Vec3, nearest_orthogonal},
    rays::Preimage,
    step,
    topo::{Brep, FaceId},
};

/// The rational quadratic circle of nine control points, a quarter to each pair of spans: each
/// point's cosine and sine factors and its weight.
const RING: [[f64; 3]; 9] = [
    [1.0, 0.0, 1.0],
    [1.0, 1.0, FRAC_1_SQRT_2],
    [0.0, 1.0, 1.0],
    [-1.0, 1.0, FRAC_1_SQRT_2],
    [-1.0, 0.0, 1.0],
    [-1.0, -1.0, FRAC_1_SQRT_2],
    [0.0, -1.0, 1.0],
    [1.0, -1.0, FRAC_1_SQRT_2],
    [1.0, 0.0, 1.0],
];

/// [`RING`]'s knots.
const RING_KNOTS: [f64; 12] = [
    0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
];

/// How far a map's rows may be from square to each other and of one length, as a share of that
/// length squared, for it to be moved as a similarity. A mirror or a rotation built in floating
/// point is some units in the last place off; the similarity it is then moved by lies within
/// about half this share of the map, far inside the construction rounding `rays::mapped` allows
/// an image, and within the tolerance for any solid inside the model size.
const SIMILAR: f64 = 1e-13;

/// The similarity `a.m` is, the cube root of its determinant's size times the orthogonal matrix
/// nearest it, where its rows are square to each other and of one length to within [`SIMILAR`].
fn similarity(a: &Affine) -> Option<[[f64; 3]; 3]> {
    let s = a.det().abs().cbrt();
    if !(s.is_finite() && s > 0.0) {
        return None;
    }
    let m = a.m.map(|row| row.map(|x| x / s));
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3).map(|k| m[i][k] * m[j][k]).sum();
            let want = if i == j { 1.0 } else { 0.0 };
            if (dot - want).abs().is_nan() || (dot - want).abs() > SIMILAR {
                return None;
            }
        }
    }
    nearest_orthogonal(&m).map(|q| q.map(|row| row.map(|x| x * s)))
}

/// `x ↦ m·x + t`, `m` given by rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub m: [[f64; 3]; 3],
    pub t: Vec3,
}

impl Affine {
    pub fn vector(&self, v: Vec3) -> Vec3 {
        let r = self.m.map(|row| row[0] * v.x + row[1] * v.y + row[2] * v.z);
        Vec3::new(r[0], r[1], r[2])
    }

    pub fn point(&self, p: Point3) -> Point3 {
        self.vector(p) + self.t
    }

    pub fn det(&self) -> f64 {
        let m = &self.m;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }
}

/// `b` mapped by `a`, which must be invertible.
///
/// A similarity, a uniform scale times a rotation or a reflection (a mirror), keeps every face's
/// kind of surface, and the solid's faces, edges and names as they are. Under any other map a
/// surface of revolution becomes the image of its exact rational form; one whose meridian is an
/// intersection curve, which has none, is refused, as is an edge on an intersection curve.
///
/// The image remembers `b` and the map, so that a point is classified against it by mapping it
/// back to `b` wherever that is proved to give the same answer (see `rays::mapped`).
pub fn affine(b: &Brep, a: &Affine) -> Result<Brep> {
    let det = a.det();
    if !det.is_finite() || det.abs() < 1e-12 {
        return Err(Error::InvalidInput(
            "an affine map that flattens the solid".into(),
        ));
    }
    let whole = b.face_ids().all(|f| b.face(f).shell.is_some());
    if let Some(m) = similarity(a) {
        // Moved exactly as it stands: nothing is healed, so the image holds `b`'s geometry moved
        // by the similarity built here, which it records.
        let mut out = b.clone();
        out.transform_similar(m, a.t)?;
        if whole && let Some(pre) = Preimage::of(b, &Affine { m, t: a.t }) {
            let _ = out.arena().preimage.set(pre);
        }
        return Ok(out);
    }
    let points: Vec<Point3> = b.vertex_ids().map(|v| a.point(b.vertex(v).point)).collect();
    let curves: Vec<Option<Curve>> = b
        .edge_ids()
        .map(|e| {
            let c = b.edge(e).curve.as_ref();
            c.map(|c| curve(c, a).map(|(c, _)| c)).transpose()
        })
        .collect::<Result<_>>()?;
    let surfaces: Vec<Surface> = b
        .face_ids()
        .filter(|&f| b.face(f).shell.is_some())
        .map(|f| surface(b, f, a))
        .collect::<Result<_>>()?;
    let out = step::rebuilt(
        b,
        points.clone(),
        curves.clone(),
        surfaces.clone(),
        det < 0.0,
    )?;
    // The image is `b` mapped only where every face of `b` is in a shell, as only those are
    // rebuilt, and where it holds exactly the geometry built here: healing, which moves geometry
    // that does not agree within the tolerance, left it as it was.
    let unmoved = out
        .vertex_ids()
        .map(|v| out.vertex(v).point)
        .eq(points.iter().copied())
        && out
            .edge_ids()
            .filter_map(|e| out.edge(e).curve.as_ref())
            .eq(curves.iter().flatten())
        && out
            .face_ids()
            .map(|f| &out.face(f).surface)
            .eq(surfaces.iter());
    if whole
        && unmoved
        && let Some(pre) = Preimage::of(b, a)
    {
        let _ = out.arena().preimage.set(pre);
    }
    Ok(out)
}

/// `c` mapped by `a`, with the map `t ↦ k·t + d` from its parameter to the image's, as `(k, d)`,
/// `k > 0`: a line's parameter is its length, which the map stretches, and an ellipse's starts
/// from its major axis, which the map turns; a spline keeps its own.
fn curve(c: &Curve, a: &Affine) -> Result<(Curve, (f64, f64))> {
    Ok(match c {
        Curve::Line(l) => {
            let d = a.vector(l.dir);
            let line = Line {
                origin: a.point(l.origin),
                dir: d
                    .unit()
                    .ok_or_else(|| Error::InvalidInput("a line mapped to a point".into()))?,
            };
            (Curve::Line(line), (d.norm(), 0.0))
        }
        Curve::Circle(ci) => ellipse(&ci.frame, ci.radius, ci.radius, a)?,
        Curve::Ellipse(e) => ellipse(&e.frame, e.major, e.minor, a)?,
        Curve::BSpline(s) => {
            let ctrl = s.control_points().iter().map(|&p| a.point(p)).collect();
            let s = if s.is_periodic() {
                BSpline::periodic(s.degree(), s.knots().to_vec(), ctrl)?
            } else {
                BSpline::new(s.degree(), s.knots().to_vec(), ctrl)?
            };
            (Curve::BSpline(s), (1.0, 0.0))
        }
        Curve::Nurbs(n) => {
            let n = NurbsCurve::new(
                n.degree(),
                n.knots().to_vec(),
                n.control_points().iter().map(|&p| a.point(p)).collect(),
                n.weights().map(<[f64]>::to_vec),
            )?;
            (Curve::Nurbs(Box::new(n)), (1.0, 0.0))
        }
        Curve::Intersection(_) => {
            return Err(Error::Unsupported(
                "an affine map of an edge on an intersection curve, other than a similarity".into(),
            ));
        }
    })
}

/// The image of `o + p·cos t·x + q·sin t·y` as an ellipse on its principal axes, its parameter
/// `t − t0` running the same way, and the map `(1, −t0)` to it.
fn ellipse(f: &Frame, p: f64, q: f64, a: &Affine) -> Result<(Curve, (f64, f64))> {
    let (u, w) = (a.vector(f.x * p), a.vector(f.y * q));
    let t0 = 0.5 * (2.0 * u.dot(w)).atan2(u.norm2() - w.norm2());
    let major = u * t0.cos() + w * t0.sin();
    let minor = w * t0.cos() - u * t0.sin();
    let frame = Frame::new(a.point(f.origin), major.cross(minor), major)?;
    let e = Ellipse {
        frame,
        major: major.norm(),
        minor: minor.norm(),
    };
    Ok((Curve::Ellipse(e), (1.0, -t0)))
}

/// A rail of a swept or ruled face mapped by `a`, with its parameter map (see [`curve`]).
fn rail(c: &Curve, a: &Affine, kind: &str) -> Result<(Curve, (f64, f64))> {
    match c {
        Curve::Intersection(_) => Err(Error::Unsupported(format!(
            "an affine map of a {kind} face on an intersection curve, other than a similarity"
        ))),
        c => curve(c, a),
    }
}

/// The image by `a` of the surface turned about the line through `origin` along the unit `axis`
/// from the rational curve of `degree` over `knots` with homogeneous control points `h`
/// (`[w·x, w·y, w·z, w]`): each control point turned through [`RING`] (Piegl and Tiller §8.5), the
/// turn starting from the curve itself and running right-handed about `axis`, as a surface of
/// revolution's `u` does.
fn turned_rational(
    origin: Point3,
    axis: Vec3,
    (degree, knots, h): (usize, Vec<f64>, Vec<[f64; 4]>),
    a: &Affine,
) -> Result<Surface> {
    let mut ctrl = Vec::with_capacity(9 * h.len());
    let mut weights = Vec::with_capacity(9 * h.len());
    for c in RING {
        for q in &h {
            let d = Vec3::new(q[0] / q[3], q[1] / q[3], q[2] / q[3]) - origin;
            let up = d.dot(axis);
            let out = d - axis * up;
            let p = origin + axis * up + out * c[0] + axis.cross(out) * c[1];
            ctrl.push(a.point(p));
            weights.push(c[2] * q[3]);
        }
    }
    Ok(Surface::Nurbs(Box::new(NurbsSurface::new(
        (2, degree),
        (RING_KNOTS.to_vec(), knots),
        (9, h.len()),
        ctrl,
        Some(weights),
    )?)))
}

/// The meridian of face `f`'s surface of revolution `r` as a rational curve over the face's span
/// of `v` with a margin ([`face_box`], which stops at a pole): its degree, knots and homogeneous
/// control points. A conic is taken whole, as [`RING`] over its own frame. A meridian on an
/// intersection curve has no exact rational form, and is refused.
fn meridian(b: &Brep, f: FaceId, r: &Revolution) -> Result<(usize, Vec<f64>, Vec<[f64; 4]>)> {
    let hom = |p: Point3, w: f64| [p.x * w, p.y * w, p.z * w, w];
    let conic = |fr: &Frame, p: f64, q: f64| {
        let h = RING
            .iter()
            .map(|c| hom(fr.origin + fr.x * (p * c[0]) + fr.y * (q * c[1]), c[2]))
            .collect();
        (2, RING_KNOTS.to_vec(), h)
    };
    let (_, (v0, v1)) = face_box(b, f);
    // A stretch of a spline, held to its domain; a periodic one's is first moved by whole periods
    // to start in it, and taken whole where it then runs past the domain's end.
    let stretch = |p: usize, knots: &[f64], h: Vec<[f64; 4]>, period: Option<f64>| {
        let (lo, hi) = (knots[p], knots[knots.len() - 1 - p]);
        let (mut t0, mut t1) = (v0, v1);
        if let Some(per) = period {
            let k = ((t0 - lo) / per).floor();
            (t0, t1) = (t0 - k * per, t1 - k * per);
            if t1 > hi {
                (t0, t1) = (lo, hi);
            }
        }
        let (t0, t1) = (t0.max(lo), t1.min(hi));
        let (t0, t1) = if t0 < t1 { (t0, t1) } else { (lo, hi) };
        let (knots, h) = spline_piece(p, knots, &h, (t0, t1));
        (p, knots, h)
    };
    Ok(match &r.curve {
        Curve::Line(l) => {
            if !(v0.is_finite() && v1.is_finite() && v0 < v1) {
                return Err(Error::Unsupported(
                    "an affine map of a face turned from a line it does not bound".into(),
                ));
            }
            let h = vec![
                hom(l.origin + l.dir * v0, 1.0),
                hom(l.origin + l.dir * v1, 1.0),
            ];
            (1, vec![v0, v0, v1, v1], h)
        }
        Curve::Circle(c) => conic(&c.frame, c.radius, c.radius),
        Curve::Ellipse(e) => conic(&e.frame, e.major, e.minor),
        Curve::BSpline(s) => {
            let h = s.control_points().iter().map(|&p| hom(p, 1.0)).collect();
            stretch(s.degree(), s.knots(), h, s.period())
        }
        Curve::Nurbs(n) => {
            let w = |i: usize| n.weights().map_or(1.0, |w| w[i]);
            let h = (n.control_points().iter().enumerate())
                .map(|(i, &p)| hom(p, w(i)))
                .collect();
            stretch(n.degree(), n.knots(), h, n.period())
        }
        Curve::Intersection(_) => {
            return Err(Error::Unsupported(
                "an affine map of a revolved face about an intersection curve, other than a \
                 similarity: its meridian has no exact rational form"
                    .into(),
            ));
        }
    })
}

fn surface(b: &Brep, f: FaceId, a: &Affine) -> Result<Surface> {
    let s = &b.face(f).surface;
    let revolved = |fr: &Frame, profile: (Vec<[f64; 2]>, Vec<f64>, Vec<f64>)| {
        let (ps, ws, knots) = profile;
        let mut ctrl = Vec::new();
        let mut weights = Vec::new();
        for c in RING {
            for (p, w) in ps.iter().zip(&ws) {
                let local = fr.x * (p[0] * c[0]) + fr.y * (p[0] * c[1]) + fr.z * p[1];
                ctrl.push(a.point(fr.origin + local));
                weights.push(c[2] * w);
            }
        }
        let u_knots = RING_KNOTS.to_vec();
        let degree_v = knots.len() - ps.len() - 1;
        Ok::<_, Error>(Surface::Nurbs(Box::new(NurbsSurface::new(
            (2, degree_v),
            (u_knots, knots),
            (9, ps.len()),
            ctrl,
            Some(weights),
        )?)))
    };
    let half_circle = |c: f64, r: f64| {
        let h = FRAC_1_SQRT_2;
        (
            vec![[0.0, -r], [r, -r], [r, 0.0], [r, r], [0.0, r]]
                .into_iter()
                .map(|p: [f64; 2]| [c + p[0], p[1]])
                .collect(),
            vec![1.0, h, 1.0, h, 1.0],
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        )
    };
    match s {
        Surface::Plane(p) => {
            let (x, y) = (a.vector(p.frame.x), a.vector(p.frame.y));
            Ok(Surface::Plane(Plane {
                frame: Frame::new(a.point(p.frame.origin), x.cross(y), x)?,
            }))
        }
        Surface::Cylinder(c) => {
            let (v0, v1) = heights(b, f, &c.frame, 1.0);
            revolved(
                &c.frame,
                (
                    vec![[c.radius, v0], [c.radius, v1]],
                    vec![1.0; 2],
                    vec![0.0, 0.0, 1.0, 1.0],
                ),
            )
        }
        Surface::Cone(c) => {
            let (sin, cos) = c.half_angle.sin_cos();
            let (v0, v1) = heights(b, f, &c.frame, cos);
            // Not past the apex, where the radius turns negative.
            let apex = -c.radius / sin;
            let (v0, v1) = if sin > 0.0 {
                (v0.max(apex), v1)
            } else {
                (v0, v1.min(apex))
            };
            let at = |v: f64| [(c.radius + v * sin).max(0.0), v * cos];
            revolved(
                &c.frame,
                (vec![at(v0), at(v1)], vec![1.0; 2], vec![0.0, 0.0, 1.0, 1.0]),
            )
        }
        Surface::Sphere(sp) => revolved(&sp.frame, half_circle(0.0, sp.radius)),
        Surface::Torus(t) => {
            let ps = RING
                .iter()
                .map(|c| [t.major + t.minor * c[0], t.minor * c[1]])
                .collect();
            let ws = RING.iter().map(|c| c[2]).collect();
            revolved(&t.frame, (ps, ws, RING_KNOTS.to_vec()))
        }
        Surface::Nurbs(n) => Ok(Surface::Nurbs(Box::new(NurbsSurface::new(
            n.degrees(),
            (n.knots().0.to_vec(), n.knots().1.to_vec()),
            n.counts(),
            n.control_points().iter().map(|&p| a.point(p)).collect(),
            n.weights().map(<[f64]>::to_vec),
        )?))),
        // `c(u) + v·dir` maps to `A·c(u) + v·|m·dir|·dir′`: the mapped curve, along the unit
        // `dir′`, `v` stretched.
        Surface::Extrusion(e) => {
            let (c, _) = rail(&e.curve, a, "swept")?;
            let dir = a.vector(e.dir).unit().ok_or_else(|| {
                Error::InvalidInput("an extrusion's direction mapped to nothing".into())
            })?;
            Ok(Surface::Extrusion(Box::new(Extrusion { curve: c, dir })))
        }
        // `(1 − v)·a(u) + v·b(u)` maps to the same mix of the mapped rails, each over its range
        // carried to the mapped curve's parameter.
        Surface::Ruled(r) => {
            let (ra, (ka, da)) = rail(&r.a, a, "ruled")?;
            let (rb, (kb, db)) = rail(&r.b, a, "ruled")?;
            Ok(Surface::Ruled(Box::new(Ruled {
                a: ra,
                a_range: (r.a_range.0 * ka + da, r.a_range.1 * ka + da),
                b: rb,
                b_range: (r.b_range.0 * kb + db, r.b_range.1 * kb + db),
            })))
        }
        Surface::Revolution(r) => {
            let axis = r.axis.unit().ok_or_else(|| {
                Error::InvalidInput("a surface of revolution about no direction".into())
            })?;
            turned_rational(r.origin, axis, meridian(b, f, r)?, a)
        }
    }
}

/// The span of `f` along `frame.z`, divided by `per` (a cone's `cos` of its half angle, so the
/// span is in its generator's arc length), with a margin either side.
fn heights(b: &Brep, f: FaceId, frame: &Frame, per: f64) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &l in &b.face(f).loops {
        for &c in &b.lp(l).coedges {
            let e = b.edge(b.coedge(c).edge);
            let n = 16;
            for k in 0..=n {
                let p = match &e.curve {
                    Some(c) => c.eval(e.range.0 + (e.range.1 - e.range.0) * k as f64 / n as f64),
                    None => b.vertex(e.start).point,
                };
                let h = (p - frame.origin).dot(frame.z) / per;
                lo = lo.min(h);
                hi = hi.max(h);
            }
        }
    }
    let pad = 0.05 * (hi - lo).max(1.0);
    (lo - pad, hi + pad)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{PI, TAU};

    use super::*;
    use crate::{
        check,
        math::Vec2,
        measure,
        profile::{NamedSegment, Profile, ProfileLoop, Segment},
        sweep::{extrude, revolve},
    };

    fn named(segment: Segment) -> NamedSegment {
        NamedSegment::new(segment, "s")
    }

    /// `segments` turned once about z, sketched in the plane through z and x.
    fn turned(segments: Vec<Segment>) -> Brep {
        let p = Profile {
            loops: vec![ProfileLoop {
                segments: segments.into_iter().map(named).collect(),
            }],
        };
        let frame = Frame::new(Point3::ZERO, -Vec3::Y, Vec3::X).unwrap();
        revolve(&p, &frame, Point3::ZERO, Vec3::Z, TAU, "r").unwrap()
    }

    fn maps() -> [Affine; 3] {
        let t = Vec3::new(1.0, -2.0, 0.5);
        [
            Affine {
                m: [[1.5, 0.0, 0.0], [0.0, 0.7, 0.0], [0.0, 0.0, 1.2]],
                t,
            },
            Affine {
                m: [[1.5, 0.6, 0.0], [0.0, 0.7, 0.0], [0.3, 0.0, 1.2]],
                t,
            },
            Affine {
                m: [[-1.5, 0.0, 0.4], [0.0, 0.7, 0.0], [0.0, 0.0, 1.2]],
                t,
            },
        ]
    }

    /// Each map scales every volume by its determinant, and keeps the solid valid.
    fn holds(b: &Brep, want: f64) {
        for a in maps() {
            let out = affine(b, &a).unwrap();
            assert!(check::check(&out).is_empty(), "{:?}", check::check(&out));
            let v = measure::volume(&out);
            let w = want * a.det().abs();
            assert!((v - w).abs() < 1e-6 * w, "{v} against {w} under {a:?}");
        }
    }

    #[test]
    fn a_ring_sheared_far_from_the_origin_keeps_its_volume_times_the_determinant() {
        // One vertex gives the ring no size to measure it to; its box does.
        let b = turned(vec![Segment::Circle {
            center: Vec2::new(2.0, 0.0),
            radius: 0.75,
            ccw: true,
        }]);
        let a = Affine {
            m: [[1.0, 0.7, -0.7], [-0.4, -1.7, -0.8], [-0.25, 0.7, -1.3]],
            t: Vec3::new(36.0, 20.0, 14.0),
        };
        let out = affine(&b, &a).unwrap();
        let want = 2.0 * PI * PI * 2.0 * 0.75 * 0.75 * a.det().abs();
        let v = measure::volume(&out);
        assert!((v - want).abs() < 1e-9 * want, "{v} against {want}");
    }

    #[test]
    fn a_stretched_cylinder_keeps_its_volume_times_the_determinant() {
        let b = extrude(&Profile::circle(Vec2::ZERO, 4.0), &Frame::WORLD, 3.0, "c").unwrap();
        holds(&b, PI * 4.0 * 3.0);
    }

    #[test]
    fn a_stretched_ball_keeps_its_volume_times_the_determinant() {
        let b = turned(vec![
            Segment::Arc {
                center: Vec2::ZERO,
                radius: 2.0,
                start: -PI / 2.0,
                sweep: PI,
            },
            Segment::Line {
                a: Vec2::new(0.0, 2.0),
                b: Vec2::new(0.0, -2.0),
            },
        ]);
        holds(&b, 4.0 / 3.0 * PI * 8.0);
    }

    #[test]
    fn a_stretched_ring_keeps_its_volume_times_the_determinant() {
        let b = turned(vec![Segment::Circle {
            center: Vec2::new(3.0, 0.0),
            radius: 1.0,
            ccw: true,
        }]);
        holds(&b, 2.0 * PI * PI * 3.0);
    }

    #[test]
    fn a_stretched_cone_to_a_point_keeps_its_volume_times_the_determinant() {
        let b = turned(vec![
            Segment::Line {
                a: Vec2::new(0.0, 0.0),
                b: Vec2::new(2.0, 0.0),
            },
            Segment::Line {
                a: Vec2::new(2.0, 0.0),
                b: Vec2::new(0.0, 3.0),
            },
            Segment::Line {
                a: Vec2::new(0.0, 3.0),
                b: Vec2::new(0.0, 0.0),
            },
        ]);
        holds(&b, PI * 4.0 * 3.0 / 3.0);
    }

    /// `∫₀¹ f` by five-point Gauss–Legendre quadrature, exact for a polynomial of degree up to 9
    /// (M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, 1964, 25.4.29).
    fn gauss(f: impl Fn(f64) -> f64) -> f64 {
        let (r, s) = ((10.0f64 / 7.0).sqrt(), 70f64.sqrt());
        let (near, far) = ((5.0 - 2.0 * r).sqrt() / 3.0, (5.0 + 2.0 * r).sqrt() / 3.0);
        let (wn, wf) = ((322.0 + 13.0 * s) / 900.0, (322.0 - 13.0 * s) / 900.0);
        let at = |x: f64| f(0.5 + 0.5 * x);
        0.5 * (128.0 / 225.0 * at(0.0) + wn * (at(near) + at(-near)) + wf * (at(far) + at(-far)))
    }

    /// The cubic Bézier through `ctrl`, as a spline in sketch coordinates.
    fn bezier(ctrl: [[f64; 2]; 4]) -> BSpline {
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let ctrl = ctrl.iter().map(|p| Vec3::new(p[0], p[1], 0.0)).collect();
        BSpline::new(3, knots, ctrl).unwrap()
    }

    /// `∫ g(x, y)·y′ dt` along a cubic Bézier: a polynomial of degree at most 9 where `g` is one of
    /// degree at most 2, so the quadrature is exact.
    fn along(s: &BSpline, g: impl Fn(f64, f64) -> f64) -> f64 {
        gauss(|t| {
            let [p, d, _] = s.eval_ders(t, 1);
            g(p.x, p.y) * d.y
        })
    }

    /// The meridian of the turned solid: from the axis out along the floor, up a cubic Bézier and
    /// back along the top to the axis.
    fn meridian_spline() -> BSpline {
        bezier([[3.0, 0.0], [4.5, 1.0], [1.0, 3.0], [2.0, 4.0]])
    }

    /// [`meridian_spline`]'s region turned once about z: one face a surface of revolution.
    fn turned_spline() -> Brep {
        turned(vec![
            Segment::Line {
                a: Vec2::new(0.0, 0.0),
                b: Vec2::new(3.0, 0.0),
            },
            Segment::Spline {
                curve: meridian_spline(),
                reversed: false,
            },
            Segment::Line {
                a: Vec2::new(2.0, 4.0),
                b: Vec2::new(0.0, 4.0),
            },
            Segment::Line {
                a: Vec2::new(0.0, 4.0),
                b: Vec2::new(0.0, 0.0),
            },
        ])
    }

    /// [`turned_spline`]'s volume by Pappus's theorem, `2π ∬ x dA`, the integral by Green's
    /// theorem `∮ x²/2 dy`, which only the spline adds to: the lines run along the axis or across
    /// it.
    fn turned_spline_volume() -> f64 {
        TAU * along(&meridian_spline(), |x, _| x * x / 2.0)
    }

    /// The side of [`extruded`]: from (4, 3) back to (0, 3), bulging up and then down.
    fn top_spline() -> BSpline {
        bezier([[4.0, 3.0], [3.0, 4.5], [1.0, 2.0], [0.0, 3.0]])
    }

    /// A profile of a line, half an ellipse, a spline and a line, extruded 2 along z: two of its
    /// faces extrusions.
    fn extruded() -> Brep {
        let p = Profile {
            loops: vec![ProfileLoop {
                segments: vec![
                    named(Segment::Line {
                        a: Vec2::new(0.0, 0.0),
                        b: Vec2::new(4.0, 0.0),
                    }),
                    named(Segment::Ellipse {
                        center: Vec2::new(4.0, 1.5),
                        rotation: 0.0,
                        major: 1.0,
                        minor: 1.5,
                        start: -PI / 2.0,
                        sweep: PI,
                    }),
                    named(Segment::Spline {
                        curve: top_spline(),
                        reversed: false,
                    }),
                    named(Segment::Line {
                        a: Vec2::new(0.0, 3.0),
                        b: Vec2::new(0.0, 0.0),
                    }),
                ],
            }],
        };
        extrude(&p, &Frame::WORLD, 2.0, "e").unwrap()
    }

    /// [`extruded`]'s volume: its profile's area by Green's theorem, `∮ x dy`, times its height.
    /// The half ellipse `(4 + cos t, 1.5 + 1.5·sin t)` adds `∫ (4 + cos t)·1.5·cos t dt` over
    /// `[−π/2, π/2]`, `12 + 3π/4`; the lines add nothing.
    fn extruded_volume() -> f64 {
        2.0 * (12.0 + 0.75 * PI + along(&top_spline(), |x, _| x))
    }

    /// The solid over the square `[0, 4]²` from `z = 0` up to the saddle `z = 1 + 3xy/16`, ruled
    /// between the line along x at `y = 0, z = 1` and the one from `(0, 4, 1)` to `(4, 4, 4)`. Its
    /// volume is `16 + (3/16)·8·8 = 28`.
    fn saddle() -> Brep {
        use crate::sew::{Piece, Span, sew};
        let v = Vec3::new;
        let rail = |o: Vec3, to: Vec3| Line::through(o, to).unwrap();
        let (a, la) = rail(v(0.0, 0.0, 1.0), v(4.0, 0.0, 1.0));
        let (b, lb) = rail(v(0.0, 4.0, 1.0), v(4.0, 4.0, 4.0));
        let top = Surface::Ruled(Box::new(Ruled {
            a: Curve::Line(a.clone()),
            a_range: (0.0, la),
            b: Curve::Line(b.clone()),
            b_range: (0.0, lb),
        }));
        let flat = |ps: &[Vec3]| {
            let spans = (0..ps.len())
                .map(|i| Span::line(ps[i], ps[(i + 1) % ps.len()]).unwrap())
                .collect();
            Piece::planar(vec![spans], "side").unwrap()
        };
        let (p00, p40, p44, p04) = (v(0., 0., 0.), v(4., 0., 0.), v(4., 4., 0.), v(0., 4., 0.));
        let (q00, q40, q44, q04) = (v(0., 0., 1.), v(4., 0., 1.), v(4., 4., 4.), v(0., 4., 1.));
        let pieces = [
            flat(&[p00, p04, p44, p40]),
            flat(&[p00, p40, q40, q00]),
            flat(&[p40, p44, q44, q40]),
            flat(&[p44, p04, q04, q44]),
            flat(&[p04, p00, q00, q04]),
            Piece::bounded(
                top,
                vec![vec![
                    Span::new(Curve::Line(a), 0.0, la),
                    Span::line(q40, q44).unwrap(),
                    Span::new(Curve::Line(b), lb, 0.0),
                    Span::line(q04, q00).unwrap(),
                ]],
                "top",
            ),
        ];
        sew(&pieces, crate::tol::LINEAR, "saddle").unwrap()
    }

    /// The reflection in the plane `n·p = c`, `n` a unit vector: `p ↦ p − 2(n·p − c)·n`.
    fn mirror(n: Vec3, c: f64) -> Affine {
        let n = n.unit().unwrap();
        let (n3, eye) = ([n.x, n.y, n.z], |i: usize, j: usize| f64::from(i == j));
        Affine {
            m: std::array::from_fn(|i| std::array::from_fn(|j| eye(i, j) - 2.0 * n3[i] * n3[j])),
            t: n * (2.0 * c),
        }
    }

    /// Mirrors in the plane x = 0, in the plane x − y = 2, and in a plane slanted to every axis.
    fn mirrors() -> [Affine; 3] {
        [
            mirror(Vec3::X, 0.0),
            mirror(Vec3::new(1.0, -1.0, 0.0), 2f64.sqrt()),
            mirror(Vec3::new(1.0, 2.0, 2.0), 1.5),
        ]
    }

    fn kinds(b: &Brep) -> Vec<&'static str> {
        b.face_ids().map(|f| b.face(f).surface.kind()).collect()
    }

    fn watertight(b: &Brep) -> bool {
        let mesh = crate::mesh::tessellate(b, &crate::mesh::MeshOptions::new(0.01, 0.2)).unwrap();
        let solid = b.solid_ids().next().unwrap();
        crate::mesh::report(b, &mesh, solid).watertight()
    }

    /// Each point of a grid over `b`'s box and around it lies on the same side of `b` as its image
    /// by `a` does of `out`: a mirror turns the faces round, but not which side a point is on.
    fn sides_agree(b: &Brep, out: &Brep, a: &Affine) {
        use crate::rays::Rays;
        let bx = measure::bbox(b);
        let (lo, d) = (bx.min, bx.max - bx.min);
        let (rb, ro) = (Rays::new(b).unwrap(), Rays::new(out).unwrap());
        let n = 6;
        // Off the grid's own fractions, so no point lies on a face of the box.
        let at = |k: usize| -0.15 + 1.3 * (k as f64 + 0.377) / n as f64;
        for (i, j, k) in (0..n * n * n).map(|x| (x / (n * n), x / n % n, x % n)) {
            let q = lo + Vec3::new(d.x * at(i), d.y * at(j), d.z * at(k));
            assert_eq!(rb.side(q), ro.side(a.point(q)), "{q:?} under {a:?}");
        }
    }

    fn sound(b: &Brep) {
        let issues = check::check(b);
        assert!(issues.is_empty(), "{issues:?}");
        assert!(watertight(b));
    }

    /// Every mirror keeps `b` sound, its volume and area, and each face's kind of surface, moves
    /// its centroid to the mirrored centroid, and mirrored again gives `b` back.
    fn mirrors_hold(b: &Brep, kind: &str) {
        sound(b);
        assert!(kinds(b).contains(&kind), "{:?}", kinds(b));
        let (area, volume) = (measure::area(b), measure::volume(b));
        let centre = measure::mass_properties(b).centre;
        let size = measure::bbox(b).diagonal();
        for a in mirrors() {
            let out = affine(b, &a).unwrap();
            sound(&out);
            sides_agree(b, &out, &a);
            assert_eq!(kinds(&out), kinds(b), "under {a:?}");
            let (ar, v) = (measure::area(&out), measure::volume(&out));
            assert!((v - volume).abs() <= 1e-9 * volume, "{v} against {volume}");
            assert!((ar - area).abs() <= 1e-9 * area, "{ar} against {area}");
            let c = measure::mass_properties(&out).centre;
            let want = a.point(centre);
            assert!(c.dist(want) <= 1e-9 * size, "{c:?} against {want:?}");
            let back = affine(&out, &a).unwrap();
            sound(&back);
            same(b, &back, 1e-9 * size);
        }
    }

    /// `b` and `c` the same solid entity by entity, their points within `tol`.
    fn same(b: &Brep, c: &Brep, tol: f64) {
        assert_eq!(kinds(b), kinds(c));
        assert!(b.vertex_ids().count() == c.vertex_ids().count());
        for v in b.vertex_ids() {
            assert!(b.vertex(v).point.dist(c.vertex(v).point) <= tol);
        }
        for e in b.edge_ids() {
            let (x, y) = (b.edge(e), c.edge(e));
            if let (Some(cx), Some(cy)) = (&x.curve, &y.curve) {
                let (mx, my) = (0.5 * (x.range.0 + x.range.1), 0.5 * (y.range.0 + y.range.1));
                assert!(cx.eval(mx).dist(cy.eval(my)) <= tol, "edge {e:?}");
            }
        }
        // Each face on the same surface, facing the same way, at the middle of each of its edges.
        let outward = |b: &Brep, f: FaceId, p: Point3| {
            let s = &b.face(f).surface;
            let uv = s.project(p);
            let n = s.normal(uv.x, uv.y);
            (s.eval(uv.x, uv.y), if b.face(f).reversed { -n } else { n })
        };
        for f in b.face_ids() {
            for &l in &b.face(f).loops {
                for &k in &b.lp(l).coedges {
                    let e = b.edge(b.coedge(k).edge);
                    let Some(curve) = &e.curve else { continue };
                    let p = curve.eval(0.5 * (e.range.0 + e.range.1));
                    let ((_, n), (q, m)) = (outward(b, f, p), outward(c, f, p));
                    assert!(q.dist(p) <= tol, "face {f:?}");
                    assert!(n.dot(m) > 0.9, "face {f:?}");
                }
            }
        }
        let (vb, vc) = (measure::volume(b), measure::volume(c));
        assert!((vb - vc).abs() <= 1e-9 * vb);
    }

    #[test]
    fn a_turned_spline_mirrors_to_a_surface_of_revolution() {
        let b = turned_spline();
        let want = turned_spline_volume();
        let v = measure::volume(&b);
        assert!((v - want).abs() <= 1e-9 * want, "{v} against {want}");
        mirrors_hold(&b, "revolution");
    }

    #[test]
    fn an_extruded_spline_and_ellipse_mirror_to_extrusions() {
        let b = extruded();
        let want = extruded_volume();
        let v = measure::volume(&b);
        assert!((v - want).abs() <= 1e-9 * want, "{v} against {want}");
        mirrors_hold(&b, "extrusion");
    }

    #[test]
    fn a_ruled_saddle_mirrors_to_a_ruled_surface() {
        let b = saddle();
        let v = measure::volume(&b);
        assert!((v - 28.0).abs() <= 1e-9 * 28.0, "{v}");
        mirrors_hold(&b, "ruled");
    }

    /// Each of [`maps`], none a similarity, scales `b`'s volume by its determinant's size, to
    /// `rel`, and keeps it sound.
    fn stretched_holds(b: &Brep, want: f64, rel: f64) {
        for a in maps() {
            assert!(similarity(&a).is_none());
            let out = affine(b, &a).unwrap();
            sound(&out);
            sides_agree(b, &out, &a);
            let v = measure::volume(&out);
            let w = want * a.det().abs();
            assert!((v - w).abs() <= rel * w, "{v} against {w} under {a:?}");
        }
    }

    #[test]
    fn a_turned_spline_stretched_keeps_its_volume_times_the_determinant() {
        stretched_holds(&turned_spline(), turned_spline_volume(), 1e-9);
    }

    #[test]
    fn an_extruded_spline_stretched_keeps_its_volume_times_the_determinant() {
        stretched_holds(&extruded(), extruded_volume(), 1e-9);
    }

    #[test]
    fn a_ruled_saddle_stretched_keeps_its_volume_times_the_determinant() {
        stretched_holds(&saddle(), 28.0, 1e-9);
    }

    #[test]
    fn crossed_rods_mirror_with_their_intersection_curves() {
        let rod = |o: Vec3, z: Vec3, x: Vec3, r: f64| {
            let f = Frame::new(o, z, x).unwrap();
            crate::primitive::cylinder(&f, r, 10.0, "rod").unwrap()
        };
        let upright = rod(Vec3::new(0.0, 0.0, -5.0), Vec3::Z, Vec3::X, 2.0);
        let across = rod(Vec3::new(-5.0, 0.5, 0.0), Vec3::X, Vec3::Y, 1.5);
        let b = crate::boolean::union(&upright, &across).unwrap();
        let on = |b: &Brep| {
            b.edge_ids()
                .any(|e| matches!(b.edge(e).curve, Some(Curve::Intersection(_))))
        };
        assert!(on(&b));
        mirrors_hold(&b, "cylinder");
        assert!(on(&affine(&b, &mirrors()[2]).unwrap()));
        // A stretch has no exact image of a traced curve to give it.
        let refused = affine(&b, &maps()[0]).unwrap_err();
        assert!(
            matches!(&refused, Error::Unsupported(m) if m.contains("intersection curve")),
            "{refused:?}"
        );
    }

    #[test]
    fn a_scaled_mirror_is_a_similarity_and_a_written_one_is_not() {
        let mut a = mirror(Vec3::new(1.0, 2.0, 2.0), 1.5);
        a.m = a.m.map(|row| row.map(|x| 2.5 * x));
        assert!(similarity(&a).is_some());
        let out = affine(&turned_spline(), &a).unwrap();
        sound(&out);
        assert!(kinds(&out).contains(&"revolution"));
        let (v, w) = (
            measure::volume(&out),
            turned_spline_volume() * 2.5f64.powi(3),
        );
        assert!((v - w).abs() <= 1e-9 * w, "{v} against {w}");
        // To nine digits: no similarity to within rounding, so mapped as any other map.
        a.m = a.m.map(|row| row.map(|x| (x * 1e9).round() / 1e9));
        assert!(similarity(&a).is_none());
    }
}
