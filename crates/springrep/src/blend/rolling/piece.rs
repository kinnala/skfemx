//! A segment of a rolling ball's blend that is a closed-form surface, built outright rather than
//! fitted: wherever the ball's centres run on a known curve, the one where its two faces, each
//! moved by its radius, cross.
//!
//! Between two faces each of which is the same in every plane square to one direction (two planes,
//! the direction their crossing's; or a plane and a cylinder or an extrusion along a direction the
//! plane holds; or two such cylinders or extrusions, a spline surface ruled along one direction
//! being an extrusion along it), every plane square to it meets the faces in
//! the same two curves, moved: the ball's centre runs on a line along it, its contacts on lines
//! too, and the round is the cylinder of the ball's radius about the centres' line ([`Tube`]).
//! Between two faces each turned about one axis (a plane square to it, or a cylinder, cone,
//! sphere, torus or surface of revolution about it), every half plane through the axis meets the
//! faces in the same two meridians, turned: the centre runs on a circle about the axis, the
//! contacts on circles about it, and the round is the torus of the centres' circle and the ball's
//! radius ([`Ring`]). These are the constant-radius blends of Rossignac and Requicha
//! (Constant-radius blending in solid modelling, Computers in Mechanical Engineering 3, 1984).
//! Between a plane and a cylinder whose axis is oblique to it, the centre runs on the ellipse
//! where the two, each moved by the radius, cross, found by their own intersection, and the round
//! is the pipe about it ([`Spun`]), stored as the pipe's B-spline surface, exact round it and
//! fitted along it ([`Pipe::fitted`]); its contacts are that ellipse moved back to the plane and
//! drawn in to the cylinder, ellipses. Its fold is certified by the spine's least radius of
//! curvature over the places it takes. Which edge of the chain the ball rolls along does not
//! matter: the ball touching those two faces is on that surface wherever the chain's planes cut
//! its path, so a segment that runs on through a chain vertex, from a line into a curve, is as
//! much one piece as one along a single line.
//!
//! The first section is found by Newton steps as anywhere, and the curve the centres run on put
//! through it. The piece is checked against the sections Newton finds at even steps across the
//! segment, which must lie on the same faces and on the piece to within what a fit is allowed.
//! The segment's face is then the cylinder, the torus or the pipe, its contacts lines, circles or
//! ellipses, and the arcs across it at its ends circles; on a cylinder or a torus each runs along
//! one of the surface's parameter lines, and on a pipe's fitted surface each is found by
//! projection. A section's place on the piece is its centre's: its height along the line, its
//! angle round the axis, or its parameter on the ellipse ([`Exact::at`]).

use super::{FIT, Ring, Roll, Section};
use crate::{
    boolean::ssi::{Ssi, intersect},
    geom::{Circle, Curve, Cylinder, Ellipse, Line, Pipe, Plane, Surface},
    math::{Aabb, Frame, Point3, Vec2, Vec3},
    tol,
    topo::{FaceId, PCurve},
};
use std::f64::consts::{PI, TAU};

#[cfg(test)]
mod tests;

/// A ball rolled between two faces each the same in every plane square to one direction: the
/// round is a cylinder about the centres' line.
#[derive(Clone, Debug)]
pub(super) struct Tube {
    /// The centres' line, `z` the way the chain runs along it, `x` towards contact 0, so a
    /// point's height along `z` is its place on the piece.
    frame: Frame,
    face: [FaceId; 2],
    /// Each contact's angle round the tube from `x` towards `y`, contact 0's nothing and contact
    /// 1's within a half turn of it.
    tube: [f64; 2],
}

/// A ball rolled between a plane and a cylinder whose axis is oblique to it: its centre lies on
/// the plane moved by the radius and on the cylinder moved by it, coaxial, whose crossing is an
/// ellipse, and the round is the pipe about that ellipse ([`Pipe`]). Its contact on the plane is
/// the ellipse moved back by the radius along the plane's normal; on the cylinder, the ellipse
/// drawn in towards the axis in the ratio of the two cylinders' radii, an affine map, which takes
/// an ellipse to an ellipse: a plane's section of the cylinder.
#[derive(Clone, Debug)]
pub(super) struct Spun {
    /// The centres' ellipse, its parameter the place, running the way the chain does.
    spine: Ellipse,
    /// Each contact's ellipse and the place less its own parameter there.
    contact: [(Ellipse, f64); 2],
    face: [FaceId; 2],
    /// The pipe's B-spline surface over the segment's places, once they are known: exact round the
    /// pipe and within a tenth of the tolerance of it along the spine ([`Pipe::fitted`]).
    surface: Option<Surface>,
}

/// A segment's closed-form surface: its place is a height along a [`Tube`], an angle round a
/// [`Ring`]'s axis, the spine's parameter along a [`Spun`] pipe.
#[derive(Clone, Debug)]
pub(super) enum Piece {
    Tube(Tube),
    Ring(Ring),
    Pipe(Box<Spun>),
}

/// The point of the ellipse `e` at `t`.
fn on_ellipse(e: &Ellipse, t: f64) -> Point3 {
    let f = &e.frame;
    f.origin + f.x * (e.major * t.cos()) + f.y * (e.minor * t.sin())
}

/// The value nearest `near` of the angle `a`, by whole turns.
fn unwrap(a: f64, near: f64) -> f64 {
    near + (a - near + PI).rem_euclid(TAU) - PI
}

impl Piece {
    /// Each contact's angle round the ball's section; a pipe's runs round no fixed frame.
    fn tube(&self) -> [f64; 2] {
        match self {
            Piece::Tube(t) => t.tube,
            Piece::Ring(r) => r.tube,
            Piece::Pipe(_) => [0.0, 0.0],
        }
    }

    pub(super) fn face(&self) -> [FaceId; 2] {
        match self {
            Piece::Tube(t) => t.face,
            Piece::Ring(r) => r.face,
            Piece::Pipe(p) => p.face,
        }
    }

    /// Whether the piece's surface is fitted along its spine, so that the parameter curves of its
    /// edges are found on it by projection rather than known.
    pub(super) fn projected(&self) -> bool {
        matches!(self, Piece::Pipe(_))
    }

    /// Whether the section's arc runs with the angle round the tube, or against it.
    fn sense(&self) -> f64 {
        let t = self.tube();
        if t[1] >= t[0] { 1.0 } else { -1.0 }
    }

    /// The place of the point `p`, near `near`: along a tube, its height; round a ring, its angle
    /// round the axis, by whole turns nearest `near`.
    fn place(&self, p: Point3, near: f64) -> f64 {
        match self {
            Piece::Tube(t) => (p - t.frame.origin).dot(t.frame.z),
            Piece::Ring(r) => {
                let d = p - r.frame.origin;
                unwrap(d.dot(r.frame.y).atan2(d.dot(r.frame.x)), near)
            }
            Piece::Pipe(pp) => {
                let e = &pp.spine;
                let q = e.frame.to_local(p);
                unwrap((q.y / e.minor).atan2(q.x / e.major), near)
            }
        }
    }

    /// The section at place `t`.
    pub(super) fn section(&self, t: f64, radius: f64) -> Section {
        match self {
            Piece::Tube(tb) => {
                let centre = tb.frame.origin + tb.frame.z * t;
                Section {
                    centre,
                    contact: tb.tube.map(|a| centre + tb.frame.radial(a) * radius),
                    face: tb.face,
                    radius: Some(radius),
                    feet: None,
                }
            }
            Piece::Ring(r) => r.section(t, radius),
            Piece::Pipe(pp) => Section {
                centre: on_ellipse(&pp.spine, t),
                contact: pp
                    .contact
                    .each_ref()
                    .map(|(e, shift)| on_ellipse(e, t - shift)),
                face: pp.face,
                radius: Some(radius),
                feet: None,
            },
        }
    }

    /// The surface the ball's section sweeps; its natural normal points away from the centres.
    pub(super) fn surface(&self, radius: f64) -> Surface {
        match self {
            Piece::Tube(t) => Surface::Cylinder(Cylinder {
                frame: t.frame,
                radius,
            }),
            Piece::Ring(r) => r.torus(radius),
            Piece::Pipe(pp) => pp
                .surface
                .clone()
                .expect("a pipe's surface is fitted once it is made"),
        }
    }

    /// Contact `k`'s curve, and the place less its parameter there.
    pub(super) fn contact(&self, k: usize, radius: f64) -> (Curve, f64) {
        match self {
            Piece::Tube(t) => (
                Curve::Line(Line {
                    origin: t.frame.origin + t.frame.radial(t.tube[k]) * radius,
                    dir: t.frame.z,
                }),
                0.0,
            ),
            Piece::Ring(r) => (r.about(r.contact[k]), 0.0),
            Piece::Pipe(pp) => (Curve::Ellipse(pp.contact[k].0.clone()), pp.contact[k].1),
        }
    }

    /// Contact `k`'s parameter curve on [`Piece::surface`], in the contact's own parameter.
    /// A pipe's are projected, from `seed`.
    pub(super) fn row(&self, k: usize, seed: &dyn Fn() -> Vec2) -> PCurve {
        let a = self.tube()[k];
        match self {
            Piece::Tube(_) => PCurve::Affine {
                origin: Vec2::new(a, 0.0),
                dir: Vec2::new(0.0, 1.0),
            },
            Piece::Ring(_) => PCurve::Affine {
                origin: Vec2::new(0.0, a),
                dir: Vec2::new(1.0, 0.0),
            },
            Piece::Pipe(_) => PCurve::Projected { seed: seed() },
        }
    }

    /// The arc of the section at place `t` from contact 0 to contact 1, as a circle whose
    /// parameter runs with the angle round the tube or against it, its range, and its parameter
    /// curve on [`Piece::surface`]: a pipe's, from the circle's start, projected.
    pub(super) fn arc(&self, t: f64, radius: f64) -> (Curve, (f64, f64), PCurve) {
        match self {
            Piece::Pipe(_) => {
                let sec = self.section(t, radius);
                let (a, b) = (sec.contact[0] - sec.centre, sec.contact[1] - sec.centre);
                let x = a.unit_or_zero();
                let z = a.cross(b).unit_or_zero();
                let y = z.cross(x);
                let turn = a.cross(b).norm().atan2(a.dot(b));
                let curve = Curve::Circle(Circle {
                    frame: Frame {
                        origin: sec.centre,
                        x,
                        y,
                        z,
                    },
                    radius,
                });
                let seed = self.uv(sec.contact[0], t);
                (curve, (0.0, turn), PCurve::Projected { seed })
            }
            Piece::Tube(tb) => {
                let sense = self.sense();
                let f = &tb.frame;
                let (x, y) = (f.x, f.y * sense);
                let curve = Curve::Circle(Circle {
                    frame: Frame {
                        origin: f.origin + f.z * t,
                        x,
                        y,
                        z: x.cross(y),
                    },
                    radius,
                });
                let pcurve = PCurve::Affine {
                    origin: Vec2::new(0.0, t),
                    dir: Vec2::new(sense, 0.0),
                };
                (curve, (tb.tube[0] * sense, tb.tube[1] * sense), pcurve)
            }
            Piece::Ring(r) => r.arc(t, radius),
        }
    }

    /// The parameter on [`Piece::arc`] at place `t` of its point `p`.
    pub(super) fn on_arc(&self, t: f64, radius: f64, p: Point3) -> f64 {
        let (curve, (t0, t1), _) = self.arc(t, radius);
        let Curve::Circle(c) = curve else {
            unreachable!("a section's arc is a circle")
        };
        let d = p - c.frame.origin;
        unwrap(d.dot(c.frame.y).atan2(d.dot(c.frame.x)), 0.5 * (t0 + t1))
    }

    /// The surface's parameters of its point `p`, near place `t` and the middle of the section.
    pub(super) fn uv(&self, p: Point3, t: f64) -> Vec2 {
        let tube = self.tube();
        let half = 0.5 * (tube[0] + tube[1]);
        match self {
            Piece::Tube(tb) => {
                let d = p - tb.frame.origin;
                let a = d.dot(tb.frame.y).atan2(d.dot(tb.frame.x));
                Vec2::new(unwrap(a, half), d.dot(tb.frame.z))
            }
            Piece::Ring(r) => {
                let u = self.place(p, t);
                let c = r.point(r.centre, u);
                let d = p - c;
                let a = d.dot(r.frame.z).atan2(d.dot(r.frame.radial(u)));
                Vec2::new(u, unwrap(a, half))
            }
            // The pipe's surface starts its circles half a turn from the face's middle, so that
            // lies halfway along `v`.
            Piece::Pipe(pp) => pp
                .surface
                .as_ref()
                .expect("a pipe's surface is fitted once it is made")
                .project_near(p, Vec2::new(t, 0.5)),
        }
    }

    /// The surface's parameters at place `t` halfway round the section.
    pub(super) fn middle(&self, t: f64, radius: f64) -> Vec2 {
        let tube = self.tube();
        let half = 0.5 * (tube[0] + tube[1]);
        match self {
            Piece::Tube(_) => Vec2::new(half, t),
            Piece::Ring(_) => Vec2::new(t, half),
            Piece::Pipe(_) => {
                let sec = self.section(t, radius);
                let mid = (sec.contact[0] + sec.contact[1] - sec.centre * 2.0).unit_or_zero();
                self.uv(sec.centre + mid * radius, t)
            }
        }
    }
}

/// A segment's piece, and the places on it of the sections at the segment's ends.
#[derive(Clone, Debug)]
pub(super) struct Exact {
    pub(super) piece: Piece,
    /// The segment's ends in the blend's parameter, and their places.
    ends: (f64, f64),
    places: (f64, f64),
}

impl Exact {
    /// The place of the section at blend parameter `u`, whose centre is `centre`.
    pub(super) fn at(&self, u: f64, centre: Point3) -> f64 {
        let ((a, b), (ta, tb)) = (self.ends, self.places);
        let near = ta + (tb - ta) * (u - a) / (b - a);
        self.piece.place(centre, near)
    }

    /// The place of the segment's end nearer blend parameter `u`.
    pub(super) fn end(&self, u: f64) -> f64 {
        if (u - self.ends.0).abs() <= (u - self.ends.1).abs() {
            self.places.0
        } else {
            self.places.1
        }
    }

    /// The place of the section at blend parameter `u`, found by `roll`.
    pub(super) fn at_u(&self, roll: &Roll, u: f64) -> crate::Result<f64> {
        if u == self.ends.0 {
            return Ok(self.places.0);
        }
        if u == self.ends.1 {
            return Ok(self.places.1);
        }
        Ok(self.at(u, roll.section(u, None)?.centre))
    }
}

/// How many even steps across a segment its piece is checked at, against Newton's sections.
const CHECKS: usize = 4;

/// The closed-form surface of `roll`'s ball from blend parameter `a` to `b`, where the sections
/// there lie on two faces whose section is constant (see the module's notes) and the surface's
/// sections agree with Newton's across it; `None` otherwise, where the segment is fitted.
///
/// A blend whose sections stand square to the centres' path rather than to its chain is held to
/// its piece as any is: along a tube or round a ring the centres' path is the tube's axis or the
/// ring's circle, and the planes square to it are the piece's own.
pub(super) fn exact_of(roll: &Roll, a: f64, b: f64) -> Option<Exact> {
    if !roll.shape.ball() || roll.limits || roll.exact.is_some() || b <= a {
        return None;
    }
    // A blend that dies out at an end shrinks there: its section is not the same all along.
    let near = 1e-9 * roll.total.max(1.0);
    if roll
        .vanish
        .iter()
        .flatten()
        .any(|end| end.s >= a - near && end.s <= b + near)
    {
        return None;
    }
    let mid = 0.5 * (a + b);
    let sec = roll.section(mid, None).ok()?;
    // Round a whole ring of circles every section is known already ([`super::ring_of`]).
    let piece = match &roll.ring {
        Some(ring) => Piece::Ring(ring.clone()),
        None => {
            let (_, along, _) = roll.frame(roll.place(mid)).ok()?;
            tube(roll, &sec, along)
                .or_else(|| ring(roll, &sec, along))
                .or_else(|| spun(roll, &sec, along))?
        }
    };
    // Checked against Newton's sections across the segment, each on the same faces inside it and
    // all where the piece puts them, their places running on the way the blend's parameter does.
    // Each is sought from the chain, not from the one before, which may lie far along it: the
    // plane square to a closed chain crosses it again across the loop, and Newton from a centre
    // there would settle on the ball there.
    let mut places = Vec::with_capacity(CHECKS + 1);
    let mut last = piece.place(sec.centre, 0.0);
    let middle = last;
    for j in (0..=CHECKS / 2).rev().chain(CHECKS / 2 + 1..=CHECKS) {
        if j == CHECKS / 2 + 1 {
            last = middle;
        }
        let u = a + (b - a) * j as f64 / CHECKS as f64;
        let found = roll.section(u, None).ok()?;
        let t = piece.place(found.centre, last);
        last = t;
        let made = piece.section(t, roll.radius);
        if j > 0 && j < CHECKS && found.face != sec.face {
            return None;
        }
        let miss = (0..2)
            .map(|k| found.contact[k].dist(made.contact[k]))
            .fold(found.centre.dist(made.centre), f64::max);
        if miss > FIT * tol::LINEAR {
            return None;
        }
        places.push((j, t));
    }
    places.sort_by_key(|p| p.0);
    if places.windows(2).any(|w| w[1].1 <= w[0].1) {
        return None;
    }
    let places = (places[0].1, places[CHECKS].1);
    let mut piece = piece;
    if let Piece::Pipe(pp) = &mut piece {
        pp.surface = Some(pipe_surface(pp, places, roll.radius, &sec)?);
    }
    Some(Exact {
        piece,
        ends: (a, b),
        places,
    })
}

/// The pipe of `radius` about `pp`'s spine over `places`, where it is certified not to fold, the
/// radius below the spine's least radius of curvature over those places
/// ([`crate::sweep::least_bend_radius`]), as its B-spline surface, its circles started half a turn
/// from the middle of `sec`'s arc so the face keeps clear of the surface's seam.
fn pipe_surface(pp: &Spun, places: (f64, f64), radius: f64, sec: &Section) -> Option<Surface> {
    let spine = Curve::Ellipse(pp.spine.clone());
    let pipe = Pipe::new(spine.clone(), places, radius)?;
    let least = crate::sweep::least_bend_radius(&spine, places, pipe.normal)?;
    if radius >= least {
        return None;
    }
    let t = pp.spine.frame.to_local(sec.centre);
    let t = (t.y / pp.spine.minor).atan2(t.x / pp.spine.major);
    let t = unwrap(t, 0.5 * (places.0 + places.1));
    let (c, _, m, _) = pipe.frame(t);
    let p = sec.centre + (sec.contact[0] + sec.contact[1] - sec.centre * 2.0).unit()? * radius;
    let angle = (p - c).dot(m).atan2((p - c).dot(pipe.normal));
    Some(Surface::Nurbs(Box::new(pipe.fitted(angle + PI)?)))
}

/// The [`Spun`] pipe through `sec`, the chain running along `dir` there, where one of its faces
/// is a plane and the other a cylinder whose axis is oblique to it: the ellipse where the plane
/// and the cylinder each moved by the ball's radius towards the centre cross, found by the
/// surfaces' own intersection, and its images on the two faces.
fn spun(roll: &Roll, sec: &Section, dir: Vec3) -> Option<Piece> {
    let r = roll.radius;
    let (kp, plane, cyl) = match (roll.surface(sec.face[0]), roll.surface(sec.face[1])) {
        (Surface::Plane(p), Surface::Cylinder(c)) => (0, p, c),
        (Surface::Cylinder(c), Surface::Plane(p)) => (1, p, c),
        _ => return None,
    };
    let n = plane.frame.z;
    let (o, z) = (cyl.frame.origin, cyl.frame.z);
    // Each surface moved by the radius towards the centre.
    let side = (sec.centre - plane.frame.origin).dot(n).signum();
    let moved = Plane {
        frame: Frame {
            origin: plane.frame.origin + n * (side * r),
            ..plane.frame
        },
    };
    let radial = |p: Point3| {
        let d = p - o;
        d - z * d.dot(z)
    };
    let out = (radial(sec.centre).norm() - cyl.radius).signum();
    let grown = cyl.radius + out * r;
    if grown <= tol::LINEAR {
        return None;
    }
    let offset = Cylinder {
        radius: grown,
        ..cyl.clone()
    };
    let reach = 10.0 * (grown + r + sec.centre.dist(o));
    let region = Aabb {
        min: sec.centre - Vec3::new(reach, reach, reach),
        max: sec.centre + Vec3::new(reach, reach, reach),
    };
    let crossing = intersect(
        &Surface::Plane(moved),
        &Surface::Cylinder(offset),
        &region,
        &mut Vec::new,
    )
    .ok()?;
    let Ssi::Curves { curves, .. } = crossing else {
        return None;
    };
    // The branch nearest the ball's centre: a plane cuts a cylinder in one ellipse. Where the
    // axis lies within a hair of along the plane, the intersection gives the two lines within a
    // tenth of the tolerance of that ellipse's long sides, and the round about the nearer is the
    // cylinder about it, held to its sections as any piece is.
    let mut lines = curves.iter().filter_map(|c| match &c.curve {
        Curve::Line(l) => Some(l),
        _ => None,
    });
    if let Some(near) = lines.next() {
        let off = |l: &Line| {
            let d = sec.centre - l.origin;
            (d - l.dir * d.dot(l.dir)).norm()
        };
        let line = lines.fold(near, |a, b| if off(b) < off(a) { b } else { a });
        if off(line) > FIT * tol::LINEAR {
            return None;
        }
        return tube_along(sec, line.dir, dir);
    }
    let mut spine = curves.into_iter().find_map(|c| match c.curve {
        Curve::Ellipse(e) => Some(e),
        _ => None,
    })?;
    let t = Curve::Ellipse(spine.clone()).project(sec.centre, 0.0, TAU);
    if on_ellipse(&spine, t).dist(sec.centre) > FIT * tol::LINEAR {
        return None;
    }
    // Its parameter run the way the chain does.
    let along = spine.frame.y * (spine.minor * t.cos()) - spine.frame.x * (spine.major * t.sin());
    if along.dot(dir) < 0.0 {
        spine.frame.y = -spine.frame.y;
        spine.frame.z = -spine.frame.z;
    }
    // On the plane, the spine moved back by the radius.
    let flat = Ellipse {
        frame: Frame {
            origin: spine.frame.origin - n * (side * r),
            ..spine.frame
        },
        ..spine.clone()
    };
    // On the cylinder, the spine drawn in to it about the axis, `c + U cos t + V sin t` with its
    // conjugate semi-diameters turned by `phi` to its axes, square to each other.
    let scale = cyl.radius / grown;
    let lin = |v: Vec3| z * v.dot(z) + (v - z * v.dot(z)) * scale;
    let c = o + lin(spine.frame.origin - o);
    let (u, v) = (
        lin(spine.frame.x) * spine.major,
        lin(spine.frame.y) * spine.minor,
    );
    let mut phi = 0.5 * (2.0 * u.dot(v)).atan2(u.dot(u) - v.dot(v));
    let axes = |phi: f64| {
        let (s, co) = phi.sin_cos();
        (u * co + v * s, v * co - u * s)
    };
    let (mut p, mut q) = axes(phi);
    if p.norm() < q.norm() {
        phi += 0.5 * PI;
        (p, q) = axes(phi);
    }
    let (x, y) = (p.unit()?, q.unit()?);
    let drawn = Ellipse {
        frame: Frame {
            origin: c,
            x,
            y,
            z: x.cross(y),
        },
        major: p.norm(),
        minor: q.norm(),
    };
    let mut contact = [(flat.clone(), 0.0), (drawn.clone(), phi)];
    if kp == 1 {
        contact.swap(0, 1);
    }
    Some(Piece::Pipe(Box::new(Spun {
        spine,
        contact,
        face: sec.face,
        surface: None,
    })))
}

/// Whether the direction `d` lies along the unit vector `z`.
fn along(d: Vec3, z: Vec3) -> bool {
    d.cross(z).norm() <= tol::ANGULAR
}

/// The [`Tube`] about the centres' line through `sec`, the chain running along `dir` there,
/// where both its faces are the same in every plane square to one direction.
fn tube(roll: &Roll, sec: &Section, dir: Vec3) -> Option<Piece> {
    let axis = |f: FaceId| match roll.surface(f) {
        Surface::Cylinder(c) => Some(c.frame.z),
        Surface::Extrusion(e) => e.dir.unit(),
        // A spline surface ruled along one direction is an extrusion along it in all but name.
        Surface::Nurbs(n) => n.ruled_along(),
        _ => None,
    };
    let normal = |f: FaceId| match roll.surface(f) {
        Surface::Plane(p) => Some(p.frame.z),
        _ => None,
    };
    let [f, g] = sec.face;
    let z = match (axis(f).or(axis(g)), normal(f), normal(g)) {
        (Some(z), ..) => z,
        (None, Some(m), Some(n)) => m.cross(n).unit()?,
        _ => return None,
    };
    let constant = |f: FaceId| match roll.surface(f) {
        Surface::Plane(p) => p.frame.z.dot(z).abs() <= tol::ANGULAR,
        _ => axis(f).is_some_and(|d| along(d, z)),
    };
    if !sec.face.iter().all(|&f| constant(f)) {
        return None;
    }
    tube_along(sec, z, dir)
}

/// The [`Tube`] about the line through `sec`'s centre along `z`, the chain running along `dir`.
fn tube_along(sec: &Section, z: Vec3, dir: Vec3) -> Option<Piece> {
    // The way the chain runs along the line, which must not stand square to it.
    let z = match z.dot(dir) {
        d if d > 0.1 => z,
        d if d < -0.1 => -z,
        _ => return None,
    };
    let x = (sec.contact[0] - sec.centre).unit()?;
    let x = (x - z * x.dot(z)).unit()?;
    let frame = Frame {
        origin: sec.centre,
        x,
        y: z.cross(x),
        z,
    };
    let d = sec.contact[1] - sec.centre;
    let t1 = d.dot(frame.y).atan2(d.dot(frame.x));
    Some(Piece::Tube(Tube {
        frame,
        face: sec.face,
        tube: [0.0, t1],
    }))
}

/// The [`Ring`] through `sec` about the axis both its faces are turned about, the chain running
/// along `dir` there.
fn ring(roll: &Roll, sec: &Section, dir: Vec3) -> Option<Piece> {
    let axis_of = |f: FaceId| match roll.surface(f) {
        Surface::Cylinder(c) => Some((c.frame.origin, c.frame.z)),
        Surface::Cone(c) => Some((c.frame.origin, c.frame.z)),
        Surface::Torus(t) => Some((t.frame.origin, t.frame.z)),
        Surface::Revolution(r) => Some((r.origin, r.axis.unit()?)),
        _ => None,
    };
    let [f, g] = sec.face;
    let (origin, axis) = match (axis_of(f).or(axis_of(g)), roll.surface(f), roll.surface(g)) {
        (Some(a), ..) => a,
        // A sphere's axis is any line through its centre: the plane's normal through it.
        (None, Surface::Sphere(s), Surface::Plane(p))
        | (None, Surface::Plane(p), Surface::Sphere(s)) => (s.frame.origin, p.frame.z),
        _ => return None,
    };
    let on = |p: Point3| (p - origin).cross(axis).norm() <= tol::LINEAR;
    let about = |f: FaceId| match roll.surface(f) {
        Surface::Plane(p) => along(p.frame.z, axis),
        Surface::Sphere(s) => on(s.frame.origin),
        _ => axis_of(f).is_some_and(|(o, d)| along(d, axis) && on(o)),
    };
    if !sec.face.iter().all(|&f| about(f)) {
        return None;
    }
    // The axis turned so the chain runs round it counter-clockwise, `x` out to the centre.
    let out = (sec.centre - origin - axis * (sec.centre - origin).dot(axis)).unit()?;
    let z = match axis.cross(out).dot(dir) {
        d if d > 0.1 => axis,
        d if d < -0.1 => -axis,
        _ => return None,
    };
    let frame = Frame {
        origin,
        x: out,
        y: z.cross(out),
        z,
    };
    let local = |p: Point3| {
        let d = p - origin;
        let h = d.dot(z);
        Vec2::new((d - z * h).norm(), h)
    };
    let centre = local(sec.centre);
    let contact = sec.contact.map(local);
    if centre.x <= roll.radius || contact.iter().any(|q| q.x <= tol::LINEAR) {
        return None;
    }
    let angle = |q: Vec2| (q.y - centre.y).atan2(q.x - centre.x);
    let t0 = angle(contact[0]);
    let t1 = unwrap(angle(contact[1]), t0);
    Some(Piece::Ring(Ring {
        frame,
        centre,
        contact,
        face: sec.face,
        tube: [t0, t1],
    }))
}
