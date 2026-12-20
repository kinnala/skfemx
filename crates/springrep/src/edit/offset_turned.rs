//! [`super::offset`] of a convex solid of revolution, built as one revolve of its meridian's
//! offset.
//!
//! A point's distance from a solid of revolution is its distance, in its own half plane through
//! the axis, from the solid's meridian region `M`: the nearest point of a ring about the axis lies
//! in the point's half plane. So the solid grown by `d` is the turn of the points of the half plane
//! within `d` of `M`. Where `M` together with its mirror in the axis is convex, those are bounded
//! by each meridian segment moved out by `d` along its normal (a line kept parallel, an arc's
//! radius grown), an arc of radius `d` about each corner where two segments meet at an angle, and
//! an arc about each point where a segment leaves the axis at an angle, as a cone's apex does; the
//! boundary of a convex set's parallel body (Schneider, *Convex Bodies: The Brunn–Minkowski
//! Theory*, 2nd ed., 2014, §4.2). Turned, they are the faces the general offset makes: each face
//! moved out, a torus about each convex edge and a sphere about a convex apex, named as every
//! grown solid is (see [`super::offset`]).
//!
//! A whole torus whose tube grows past its axis is the spindle torus about the same centre circle.

use crate::hash::HashMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::{
    boolean,
    error::{Error, Result},
    geom::{Curve, Surface},
    math::{Frame, Point3, Vec2, Vec3},
    pick::{concave_edges, convex_edges},
    primitive,
    profile::{NamedSegment, Profile, ProfileLoop, Segment},
    sweep::revolve,
    tol,
    topo::{Brep, EdgeId, FaceId, FaceName},
};

fn unsupported<T>(why: &str) -> Result<T> {
    Err(Error::Unsupported(why.into()))
}

/// The axis: a point on it, its unit direction and a unit direction square to it.
#[derive(Clone, Copy)]
struct Axis {
    origin: Point3,
    dir: Vec3,
    radial: Vec3,
}

impl Axis {
    fn on(&self, p: Point3, along: Vec3) -> bool {
        along.cross(self.dir).norm() <= 1e-9
            && (p - self.origin).cross(self.dir).norm() <= tol::LINEAR
    }

    fn height(&self, p: Point3) -> f64 {
        (p - self.origin).dot(self.dir)
    }

    /// The meridian point `(ρ, z)` of `p`.
    fn meridian(&self, p: Point3) -> Vec2 {
        let z = self.height(p);
        Vec2::new((p - self.origin - self.dir * z).norm(), z)
    }

    /// The point of the meridian half plane at `m`.
    fn point(&self, m: Vec2) -> Point3 {
        self.origin + self.radial * m.x + self.dir * m.y
    }
}

/// One face's meridian, run with the region on its left, its outward normal on its right.
#[derive(Clone, Copy, Debug)]
enum Piece {
    Line {
        a: Vec2,
        b: Vec2,
    },
    /// About `c`, counter-clockwise from angle `from` through `sweep`.
    Arc {
        c: Vec2,
        r: f64,
        from: f64,
        sweep: f64,
    },
}

impl Piece {
    /// The direction of the outward normal at the start and at the end.
    fn normal_angles(&self) -> (f64, f64) {
        match *self {
            Piece::Line { a, b } => {
                let t = b - a;
                let n = t.y.atan2(t.x) - FRAC_PI_2;
                (n, n)
            }
            Piece::Arc { from, sweep, .. } => (from, from + sweep),
        }
    }

    /// The piece moved out by `d`.
    fn moved(&self, d: f64) -> Segment {
        match *self {
            Piece::Line { a, b } => {
                let (n, _) = self.normal_angles();
                let off = Vec2::new(n.cos(), n.sin()) * d;
                Segment::Line {
                    a: a + off,
                    b: b + off,
                }
            }
            Piece::Arc { c, r, from, sweep } => Segment::Arc {
                center: c,
                radius: r + d,
                start: from,
                sweep,
            },
        }
    }
}

/// Where a face meets the meridian's ends or another face: a ring edge about the axis, or a point
/// on the axis.
#[derive(Clone, Copy, PartialEq, Debug)]
enum End {
    Ring(EdgeId),
    Axis(Vec2),
}

/// What a segment of the grown meridian is: a face of the solid moved out, the round about its
/// `i`th convex edge or about an apex, or the axis.
#[derive(Clone, Copy)]
enum Role {
    Face(FaceId),
    Edge(usize),
    Apex,
    Axis,
}

/// The axis `s` turns about, from its first edge that is a whole circle.
fn axis_of(s: &Brep) -> Option<Axis> {
    s.edge_ids().find_map(|e| match &s.edge(e).curve {
        Some(Curve::Circle(c)) => Some(Axis {
            origin: c.frame.origin,
            dir: c.frame.z,
            radial: c.frame.x,
        }),
        _ => None,
    })
}

/// The ends of face `f`'s meridian: its ring edges, and for a face with one ring, the point where
/// it meets the axis, a plane's centre or a cone's apex or sphere's pole.
fn face_ends(s: &Brep, ax: &Axis, f: FaceId) -> Result<Vec<End>> {
    let face = s.face(f);
    let mut rings = Vec::new();
    let mut poles = Vec::new();
    for &lp in &face.loops {
        for &c in &s.lp(lp).coedges {
            let e = s.coedge(c).edge;
            let edge = s.edge(e);
            let uses = s.edge_uses(e);
            match &edge.curve {
                None => poles.push(ax.meridian(s.vertex(edge.start).point)),
                _ if uses.len() == 2 && uses.iter().all(|&u| s.coedge_face(u) == f) => {}
                Some(Curve::Circle(circle))
                    if uses.len() == 2
                        && ax.on(circle.frame.origin, circle.frame.z)
                        && edge.start == edge.end
                        && (edge.range.1 - edge.range.0 - TAU).abs() <= tol::ANGULAR =>
                {
                    rings.push(End::Ring(e));
                }
                _ => return unsupported("an edge that is not a ring about the axis or a seam"),
            }
        }
    }
    match (rings.len(), poles.len(), &face.surface) {
        (2, 0, _) => Ok(rings),
        (1, 0, Surface::Plane(p)) => {
            rings.push(End::Axis(Vec2::new(0.0, ax.height(p.frame.origin))));
            Ok(rings)
        }
        (1, 1, Surface::Cone(_) | Surface::Sphere(_)) if poles[0].x <= tol::LINEAR => {
            rings.push(End::Axis(Vec2::new(0.0, poles[0].y)));
            Ok(rings)
        }
        _ => unsupported("a face that is not a band between two rings or a cap on the axis"),
    }
}

/// The meridian point of ring edge `e`.
fn ring_point(s: &Brep, ax: &Axis, e: EdgeId) -> Vec2 {
    match &s.edge(e).curve {
        Some(Curve::Circle(c)) => Vec2::new(c.radius, ax.height(c.frame.origin)),
        _ => unreachable!("a ring is a circle"),
    }
}

/// The outward normal of face `f` at meridian point `m`, in the meridian plane.
fn normal_at(s: &Brep, ax: &Axis, f: FaceId, m: Vec2) -> Vec2 {
    let face = s.face(f);
    let uv = crate::measure::face_params(s, f, ax.point(m));
    let n = face.surface.normal(uv.x, uv.y);
    let n = if face.reversed { -n } else { n };
    Vec2::new(n.dot(ax.radial), n.dot(ax.dir))
}

/// The angle of `p - c`.
fn angle(p: Vec2, c: Vec2) -> f64 {
    (p.y - c.y).atan2(p.x - c.x)
}

/// `a` brought into `[0, TAU)`.
fn wrap(a: f64) -> f64 {
    a.rem_euclid(TAU)
}

/// Face `f`'s meridian from `a` to `b`, run with the solid on its left, where it is a line or a
/// convex arc and its outward normal agrees.
fn piece(s: &Brep, ax: &Axis, f: FaceId, a: Vec2, b: Vec2) -> Result<Piece> {
    let face = s.face(f);
    let on_axis = |p: Point3, z: Vec3| ax.on(p, z);
    let (c, r) = match &face.surface {
        Surface::Plane(p) if p.frame.z.cross(ax.dir).norm() <= 1e-9 => {
            return line(s, ax, f, a, b);
        }
        Surface::Cylinder(cy) if on_axis(cy.frame.origin, cy.frame.z) => {
            return line(s, ax, f, a, b);
        }
        Surface::Cone(co) if on_axis(co.frame.origin, co.frame.z) => {
            return line(s, ax, f, a, b);
        }
        Surface::Sphere(sp)
            if (sp.frame.origin - ax.origin).cross(ax.dir).norm() <= tol::LINEAR =>
        {
            (Vec2::new(0.0, ax.height(sp.frame.origin)), sp.radius)
        }
        Surface::Torus(t) if on_axis(t.frame.origin, t.frame.z) => {
            (Vec2::new(t.major, ax.height(t.frame.origin)), t.minor)
        }
        _ => return unsupported("a face that is not turned about the axis"),
    };
    if (a.dist(c) - r).abs() > 10.0 * tol::LINEAR || (b.dist(c) - r).abs() > 10.0 * tol::LINEAR {
        return unsupported("a face's ends are off its circle");
    }
    let from = angle(a, c);
    let sweep = wrap(angle(b, c) - from);
    if sweep <= tol::ANGULAR {
        return unsupported("an arc of no length");
    }
    let mid = from + 0.5 * sweep;
    let m = c + Vec2::new(mid.cos(), mid.sin()) * r;
    if m.x <= tol::LINEAR {
        return unsupported("an arc through the axis");
    }
    // The arc runs counter-clockwise, the region on its left: its normal must point away from
    // its centre, and its middle must lie on the face (a torus's band runs either way round).
    if normal_at(s, ax, f, m).dot(Vec2::new(mid.cos(), mid.sin())) < 1.0 - 1e-9 {
        return unsupported("a face that is not convex outward");
    }
    if let Surface::Torus(_) = face.surface {
        let inside = boolean::face_domain(s, f)
            .interior_point()
            .ok_or_else(|| Error::Numerical("a face with no inside point".into()))?;
        let at = angle(ax.meridian(face.surface.eval(inside.x, inside.y)), c);
        if wrap(at - from) >= sweep {
            return unsupported("a torus band the other way round");
        }
    }
    Ok(Piece::Arc { c, r, from, sweep })
}

/// The line from `a` to `b` on face `f`, where the face's outward normal is on its right.
fn line(s: &Brep, ax: &Axis, f: FaceId, a: Vec2, b: Vec2) -> Result<Piece> {
    let len = a.dist(b);
    if len <= tol::LINEAR {
        return unsupported("a line of no length");
    }
    let t = (b - a) * (1.0 / len);
    let n = normal_at(s, ax, f, (a + b) * 0.5);
    if n.dot(Vec2::new(t.y, -t.x)) < 1.0 - 1e-9 {
        return unsupported("a face whose normal is not on the meridian's right");
    }
    Ok(Piece::Line { a, b })
}

/// The meridian of `s`, a chain of faces from the axis back to it with the solid on its left,
/// where `s` is one solid of revolution of such faces.
fn meridian(s: &Brep, ax: &Axis) -> Result<Vec<(FaceId, Piece, End, End)>> {
    let mut ends: HashMap<FaceId, Vec<End>> = HashMap::default();
    for f in s.face_ids() {
        ends.insert(f, face_ends(s, ax, f)?);
    }
    let caps: Vec<FaceId> = s
        .face_ids()
        .filter(|f| matches!(ends[f][..], [_, End::Axis(_)]))
        .collect();
    let [first, last] = caps[..] else {
        return unsupported("not two faces on the axis");
    };
    // Walk from one cap to the other, ring by ring.
    let walk = |start: FaceId| -> Result<Vec<(FaceId, Piece, End, End)>> {
        let mut out = Vec::new();
        let (mut f, mut from) = (start, ends[&start][1]);
        loop {
            let to = *ends[&f]
                .iter()
                .find(|&&e| e != from)
                .ok_or_else(|| Error::Numerical("a face with one end".into()))?;
            let point = |e: End| match e {
                End::Ring(r) => ring_point(s, ax, r),
                End::Axis(p) => p,
            };
            out.push((f, piece(s, ax, f, point(from), point(to))?, from, to));
            let End::Ring(ring) = to else {
                break;
            };
            let next = s
                .edge_uses(ring)
                .iter()
                .map(|&c| s.coedge_face(c))
                .find(|&g| g != f)
                .ok_or_else(|| Error::Numerical("a ring on one face".into()))?;
            (f, from) = (next, to);
            if out.len() > ends.len() {
                return unsupported("the faces do not form one chain");
            }
        }
        Ok(out)
    };
    let chain = walk(first).or_else(|_| walk(last))?;
    if chain.len() != ends.len() {
        return unsupported("faces off the meridian");
    }
    Ok(chain)
}

/// `s` grown by `d > 0` where it is a convex solid of revolution whose meridian runs from the axis
/// back to it through bands and caps of planes, cylinders, cones, spheres and tori, as the general
/// offset names it: each face moved out keeps its names, the round about the `i`th convex edge of
/// `s` is `<feature>.round_<i>` and the ball's cap about a convex apex `<feature>.corner`. An error
/// where `s` is not such a solid or the revolve fails.
pub(super) fn grown_turned(s: &Brep, d: f64, feature: &str) -> Result<Brep> {
    if s.solid_ids().count() != 1 || s.shell_ids().count() != 1 || s.has_tolerances() {
        return unsupported("not one solid of one shell held to the tolerance");
    }
    let Some(ax) = axis_of(s) else {
        return unsupported("no ring about an axis");
    };
    let chain = meridian(s, &ax)?;
    if !concave_edges(s)?.is_empty() {
        return unsupported("a concave edge");
    }
    let convex = convex_edges(s)?;

    // The normal turns counter-clockwise along the meridian, from below the axis's square to
    // above it: the meridian and its mirror bound a convex region.
    let mut segments: Vec<(Segment, Role)> = Vec::new();
    let (first_normal, _) = chain[0].1.normal_angles();
    let mut normal = first_normal;
    if normal < -FRAC_PI_2 - tol::ANGULAR {
        return unsupported("the meridian leaves the axis outward of square");
    }
    let start = match chain[0].2 {
        End::Axis(p) => p,
        End::Ring(_) => unreachable!("the meridian starts on the axis"),
    };
    if (normal + FRAC_PI_2) * d > 0.1 * tol::LINEAR {
        segments.push((
            Segment::Arc {
                center: start,
                radius: d,
                start: -FRAC_PI_2,
                sweep: normal + FRAC_PI_2,
            },
            Role::Apex,
        ));
    }
    for (k, &(f, piece, _, to)) in chain.iter().enumerate() {
        let (a0, a1) = piece.normal_angles();
        if k > 0 {
            let turn = (a0 - normal + PI).rem_euclid(TAU) - PI;
            let End::Ring(ring) = chain[k - 1].3 else {
                unreachable!("faces meet at rings");
            };
            match convex.iter().position(|&e| e == ring) {
                Some(i) if turn > 0.0 => segments.push((
                    Segment::Arc {
                        center: ring_point(s, &ax, ring),
                        radius: d,
                        start: normal,
                        sweep: turn,
                    },
                    Role::Edge(i),
                )),
                None if turn.abs() * d <= 0.1 * tol::LINEAR => {}
                _ => return unsupported("a ring whose turn and convexity disagree"),
            }
            normal += turn;
        }
        normal += a1 - a0;
        segments.push((piece.moved(d), Role::Face(f)));
        if let End::Axis(end) = to {
            if normal > FRAC_PI_2 + tol::ANGULAR {
                return unsupported("the meridian meets the axis outward of square");
            }
            if (FRAC_PI_2 - normal) * d > 0.1 * tol::LINEAR {
                segments.push((
                    Segment::Arc {
                        center: end,
                        radius: d,
                        start: normal,
                        sweep: FRAC_PI_2 - normal,
                    },
                    Role::Apex,
                ));
            }
            segments.push((
                Segment::Line {
                    a: Vec2::new(0.0, end.y + d),
                    b: Vec2::new(0.0, start.y - d),
                },
                Role::Axis,
            ));
        }
    }
    if normal - first_normal > PI + tol::ANGULAR {
        return unsupported("the meridian turns more than a half turn");
    }
    let wanted: Vec<Vec<FaceName>> = segments
        .iter()
        .map(|(_, role)| match *role {
            Role::Face(f) => s.face(f).names.iter().cloned().collect(),
            Role::Edge(i) => vec![FaceName::new(feature, format!("round_{i}"))],
            Role::Apex => vec![FaceName::new(feature, "corner")],
            Role::Axis => Vec::new(),
        })
        .collect();
    let profile = Profile {
        loops: vec![ProfileLoop {
            segments: segments
                .iter()
                .enumerate()
                .map(|(k, (seg, _))| NamedSegment::new(seg.clone(), format!("m{k}")))
                .collect(),
        }],
    };
    let frame = Frame {
        origin: ax.origin,
        x: ax.radial,
        y: ax.dir,
        z: ax.radial.cross(ax.dir),
    };
    let mut out = revolve(&profile, &frame, ax.origin, ax.dir, TAU, feature)?;
    for g in out.face_ids().collect::<Vec<_>>() {
        let names = out
            .face(g)
            .names
            .iter()
            .flat_map(|n| {
                n.face
                    .strip_prefix('m')
                    .and_then(|k| k.parse::<usize>().ok())
                    .filter(|_| n.feature == feature)
                    .map_or_else(|| vec![n.clone()], |k| wanted[k].clone())
            })
            .collect();
        out.set_face_names(g, names);
    }
    Ok(out)
}

/// A whole torus grown by `d` past its axis: the spindle torus about its centre circle, its face
/// named as the torus's. An error where `s` is not one torus face whose tube grows past the axis by
/// more than the tolerance.
pub(super) fn grown_torus(s: &Brep, d: f64, feature: &str) -> Result<Brep> {
    let mut faces = s.face_ids();
    let (Some(f), None) = (faces.next(), faces.next()) else {
        return unsupported("not one face");
    };
    let face = s.face(f);
    let Surface::Torus(t) = &face.surface else {
        return unsupported("not a torus");
    };
    if face.reversed
        || s.solid_ids().count() != 1
        || s.has_tolerances()
        || t.minor + d < t.major + 10.0 * tol::LINEAR
    {
        return unsupported("not a whole torus whose tube grows past its axis");
    }
    let mut out = primitive::spindle_torus(&t.frame, t.major, t.minor + d, feature)?;
    for g in out.face_ids().collect::<Vec<_>>() {
        out.set_face_names(g, face.names.clone());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Transform;

    /// The closed form agrees with every general way of growing `s`.
    fn same_as_general(fast: &Brep, s: &Brep, d: f64) {
        crate::edit::offset_convex::tests::assert_routes_agree(fast, s, d);
    }

    fn turned(s: &Brep, d: f64) {
        same_as_general(&grown_turned(s, d, "o").unwrap(), s, d);
    }

    /// The meridian `pts` (ρ, z), lines between them, turned about z.
    fn lathe(segments: Vec<Segment>) -> Brep {
        let profile = Profile {
            loops: vec![ProfileLoop {
                segments: segments
                    .into_iter()
                    .enumerate()
                    .map(|(k, s)| NamedSegment::new(s, format!("s{k}")))
                    .collect(),
            }],
        };
        let frame = Frame::new(Point3::ZERO, Vec3::Y, Vec3::X).unwrap();
        let mut b = revolve(&profile, &frame, Point3::ZERO, Vec3::Z, TAU, "t").unwrap();
        // The profile's frame puts z along its y.
        b.transform(&Transform::rotation(Point3::ZERO, Vec3::X, -FRAC_PI_2));
        b
    }

    fn line(a: [f64; 2], b: [f64; 2]) -> Segment {
        Segment::Line {
            a: Vec2::new(a[0], a[1]),
            b: Vec2::new(b[0], b[1]),
        }
    }

    #[test]
    fn cylinders_and_cones_grow_as_the_general_offset_grows_them() {
        let fr = Frame::WORLD;
        turned(&primitive::cylinder(&fr, 2.0, 5.0, "c").unwrap(), 1.0);
        turned(&primitive::cone(&fr, 3.0, 1.0, 5.0, "c").unwrap(), 0.7);
        turned(&primitive::cone(&fr, 1.0, 3.0, 2.0, "c").unwrap(), 2.5);
        // A convex apex: the general offset unites the pieces near each face, edge and corner.
        turned(&primitive::cone(&fr, 3.0, 0.0, 5.0, "c").unwrap(), 1.0);
        turned(&primitive::cone(&fr, 0.0, 2.0, 1.0, "c").unwrap(), 0.4);
        let mut c = primitive::cone(&fr, 3.2242466270112637, 0.0, 4.844536770214603, "c").unwrap();
        c.transform(&Transform::rotation(
            Point3::new(1.0, 2.0, 3.0),
            Vec3::new(0.3, 0.5, -0.8),
            2.0,
        ));
        c.transform(&Transform::translation(Vec3::new(-20.0, 13.0, 40.0)));
        turned(&c, 1.3);
    }

    #[test]
    fn caps_and_tangent_rings_grow_as_the_general_offset_grows_them() {
        // A cylinder under a hemisphere, tangent at their ring.
        let capsule = lathe(vec![
            line([0.0, 0.0], [2.0, 0.0]),
            line([2.0, 0.0], [2.0, 3.0]),
            Segment::Arc {
                center: Vec2::new(0.0, 3.0),
                radius: 2.0,
                start: 0.0,
                sweep: FRAC_PI_2,
            },
            line([0.0, 5.0], [0.0, 0.0]),
        ]);
        turned(&capsule, 0.6);
        // A cylinder with its top rim rounded, and a cone grown once and grown again.
        let rounded = lathe(vec![
            line([0.0, 0.0], [3.0, 0.0]),
            line([3.0, 0.0], [3.0, 2.0]),
            Segment::Arc {
                center: Vec2::new(2.0, 2.0),
                radius: 1.0,
                start: 0.0,
                sweep: FRAC_PI_2,
            },
            line([2.0, 3.0], [0.0, 3.0]),
            line([0.0, 3.0], [0.0, 0.0]),
        ]);
        turned(&rounded, 0.5);
        let cone = primitive::cone(&Frame::WORLD, 3.0, 0.0, 5.0, "c").unwrap();
        let once = grown_turned(&cone, 1.0, "o").unwrap();
        turned(&once, 0.5);
    }

    #[test]
    fn a_solid_of_revolution_that_is_not_convex_is_left_to_the_general_offset() {
        // A boss on a plate with a round at its root.
        let boss = lathe(vec![
            line([0.0, 0.0], [4.0, 0.0]),
            line([4.0, 0.0], [4.0, 1.0]),
            line([4.0, 1.0], [2.0, 1.0]),
            Segment::Arc {
                center: Vec2::new(2.0, 2.0),
                radius: 1.0,
                start: -FRAC_PI_2,
                sweep: -FRAC_PI_2,
            },
            line([1.0, 2.0], [1.0, 4.0]),
            line([1.0, 4.0], [0.0, 4.0]),
            line([0.0, 4.0], [0.0, 0.0]),
        ]);
        assert!(grown_turned(&boss, 0.5, "o").is_err());
        // A conical pit in a cylinder's base: its meridian leaves the axis outward of square.
        let pit = lathe(vec![
            line([0.0, 0.0], [2.0, -1.0]),
            line([2.0, -1.0], [2.0, 1.0]),
            line([2.0, 1.0], [0.0, 1.0]),
            line([0.0, 1.0], [0.0, 0.0]),
        ]);
        assert!(grown_turned(&pit, 0.5, "o").is_err());
        // A ring: its meridian does not reach the axis.
        let washer = lathe(vec![
            line([1.0, 0.0], [2.0, 0.0]),
            line([2.0, 0.0], [2.0, 1.0]),
            line([2.0, 1.0], [1.0, 1.0]),
            line([1.0, 1.0], [1.0, 0.0]),
        ]);
        assert!(grown_turned(&washer, 0.5, "o").is_err());
        let block = primitive::block(&Frame::WORLD, Vec3::new(1.0, 2.0, 3.0), "b").unwrap();
        assert!(grown_turned(&block, 0.5, "o").is_err());
    }

    #[test]
    fn a_torus_grown_past_its_axis_is_the_spindle_torus() {
        let t =
            primitive::torus(&Frame::WORLD, 3.2105578371652257, 1.3985792714543483, "t").unwrap();
        let d = 2.5;
        same_as_general(&grown_torus(&t, d, "o").unwrap(), &t, d);
        assert!(grown_torus(&t, 0.5, "o").is_err());
        assert!(grown_turned(&t, 0.5, "o").is_err());
    }
}
