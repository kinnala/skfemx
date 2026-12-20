//! A fillet running round a corner round smaller than itself and bent the same way: the corner of a
//! plate whose walls meet in a round of radius ρ, its rim filleted with r > ρ, or a pocket's floor
//! filleted past its corner rounds. The ball cannot follow the round: it rolls along each wall, both
//! pieces sharing one corner centre `c`, r from the plate and from both walls, inside the material
//! for a convex rim and outside it for a concave one. The corner axis is the line through `c`
//! square to the plate, and `T` the point where it meets the plate.
//!
//! With upright walls the corner is a family of quarter ellipses about the axis, each from a
//! point `b` of a base curve r below the plate (on the walls, square to the plate) up to `T`: a
//! rational biquadratic whose rows are the base curve, the base curve lifted by r and `T` three
//! times, weighted by the base curve's weights times the quarter ellipse's (1, √½, 1). It leaves the
//! base square to the plate, tangent to the wall there, and reaches `T` level with the plate.
//!
//! A straight piece along a flat wall is the same family over the wall's line, since a plane
//! through a point of its axis cuts it in such an ellipse: the corner continues it exactly from any
//! half plane, and takes over from the line where the wall meets the round. A piece along a
//! cylindrical wall is a torus, of the family only in the one half plane through the cylinder's
//! axis, where its section is the circle about `c` and its distance from `c` is least, so the two
//! share their tangent plane all along it. There the torus ends, and the corner's base runs on from
//! the round along the cylinder to that half plane. The base is the round's arc between its walls'
//! tangents with an arc of each cylindrical wall, all circles: the corner is exact.
//!
//! For a cone between tangent planes the base is the cone's arc at wall contact. The middle
//! row follows the cone's generators to the plate. In a section normal to either straight edge
//! the three poles at that end project to the two contacts and the intersection of their tangents.
//! With middle weight cos((π/2 − draft)/2) this is exactly the straight fillet's circular section.
//! The end of the patch therefore lies on the straight fillet; its transverse derivative runs
//! along the edge, so the join is tangent. The patch replaces a self-intersecting torus.
//!
//! The material between the corner, the walls and the plate is a solid, the corner tool, cut (or,
//! for a concave rim, added) with the piece before it as one tool.

use std::collections::BTreeSet;

use super::{Clip, Picked, outward, run};
use crate::boolean::domain::Where;
use crate::geom::bernstein::{binomial, halves};
use crate::{
    Error, Result, check,
    geom::{BallSection, Curve, Line, NurbsCurve, NurbsSurface, Surface, ball_strip},
    math::{Point3, Vec2, Vec3},
    tol,
    topo::{Brep, CoedgeSpec, EdgeId, FaceId, FaceName, PCurve, VertexId},
};

/// The marker feature of the corner tool's faces until the blend names them.
pub(super) const MARK: &str = "#corner";

/// A corner the fillet's ball cannot round: the round's arc it leaves out, how each piece beside
/// it ends, and the tool that cuts the corner.
pub(super) struct Swallowed {
    /// The picked arc, by index; none at a sharp corner the ball swings round, which has no
    /// round.
    pub arc: Option<usize>,
    /// Each piece's edge, its vertex at the corner, and the plane it ends on there.
    pub ends: [(EdgeId, VertexId, Clip); 2],
    /// The face of the plate, which both pieces and the corner tool lie against.
    pub plate: FaceId,
    /// The corner tool: its faces marked [`MARK`] `patch`, `plate`, and `face_<index>` for each
    /// body face it lies on, by its index in the body.
    pub tool: Brep,
}

fn unsupported<T>(why: &str) -> Result<T> {
    Err(Error::Unsupported(why.into()))
}

/// `uv` moved by whole periods to the image nearest `to`.
fn near(s: &Surface, uv: Vec2, to: Option<Vec2>) -> Vec2 {
    let Some(to) = to else { return uv };
    let shift = |x: f64, t: f64, per: Option<f64>| per.map_or(x, |p| x + ((t - x) / p).round() * p);
    Vec2::new(
        shift(uv.x, to.x, s.u_period()),
        shift(uv.y, to.y, s.v_period()),
    )
}

/// The rational quadratic arc of a circle about `centre` from `a` to `b` the short way: its middle
/// control point and weight.
fn arc_middle(centre: Point3, a: Point3, b: Point3) -> Option<(Point3, f64)> {
    let (u, v) = (a - centre, b - centre);
    let half = 0.5 * u.cross(v).norm().atan2(u.dot(v));
    let w = half.cos();
    let mid = (u + v).unit()?;
    (w > 1e-6).then(|| (centre + mid * (u.norm() / w), w))
}

/// A wall beside the round, in the plate's plane: a line through `p` with outward normal `n`, or a
/// circle about `centre` whose outward normal is `out` times the radial direction.
#[derive(Clone, Copy)]
enum Wall {
    Line { p: Vec2, n: Vec2 },
    Circle { centre: Vec2, radius: f64, out: f64 },
}

impl Wall {
    /// The wall moved `d` behind itself, against its outward normal.
    fn offset(self, d: f64) -> Wall {
        match self {
            Wall::Line { p, n } => Wall::Line { p: p - n * d, n },
            Wall::Circle {
                centre,
                radius,
                out,
            } => Wall::Circle {
                centre,
                radius: radius - out * d,
                out,
            },
        }
    }
}

/// Where two walls cross in their plane, the crossing nearest `near`.
fn crossing(a: Wall, b: Wall, near: Vec2) -> Option<Vec2> {
    let line_circle = |p: Vec2, n: Vec2, centre: Vec2, radius: f64| -> Vec<Vec2> {
        let along = Vec2::new(-n.y, n.x);
        let foot = p + along * (centre - p).dot(along);
        let h2 = radius * radius - (centre - foot).dot(centre - foot);
        if h2 < 0.0 {
            return Vec::new();
        }
        let h = h2.sqrt();
        vec![foot + along * h, foot - along * h]
    };
    let found: Vec<Vec2> = match (a, b) {
        (Wall::Line { p: p1, n: n1 }, Wall::Line { p: p2, n: n2 }) => {
            let det = n1.x * n2.y - n1.y * n2.x;
            if det.abs() <= 1e-12 {
                return None;
            }
            let (c1, c2) = (n1.dot(p1), n2.dot(p2));
            vec![Vec2::new(
                (c1 * n2.y - c2 * n1.y) / det,
                (n1.x * c2 - n2.x * c1) / det,
            )]
        }
        (Wall::Line { p, n }, Wall::Circle { centre, radius, .. })
        | (Wall::Circle { centre, radius, .. }, Wall::Line { p, n }) => {
            line_circle(p, n, centre, radius)
        }
        (
            Wall::Circle {
                centre: c1,
                radius: r1,
                ..
            },
            Wall::Circle {
                centre: c2,
                radius: r2,
                ..
            },
        ) => {
            let d = (c2 - c1).norm();
            if d <= 1e-12 {
                return None;
            }
            let x = (d * d + r1 * r1 - r2 * r2) / (2.0 * d);
            let h2 = r1 * r1 - x * x;
            if h2 < 0.0 {
                return None;
            }
            let e = (c2 - c1) / d;
            let f = Vec2::new(-e.y, e.x);
            let m = c1 + e * x;
            vec![m + f * h2.sqrt(), m - f * h2.sqrt()]
        }
    };
    found
        .into_iter()
        .min_by(|x, y| (*x - near).norm().total_cmp(&(*y - near).norm()))
}

/// One arc of the corner's base: its centre (r below the plate), its ends, and the body face it
/// lies on.
struct BaseArc {
    centre: Point3,
    from: Point3,
    to: Point3,
    face: FaceId,
}

/// The corners where two picked edges of one flat face, the plate, meet over a sharp edge square to
/// it that bends the other way: convex rounds over a concave edge, as along the top of an L where
/// its arms meet, or concave fills over a convex edge, as at a boss's foot round its corner. The
/// ball does not stop where the two pieces would miter: it swings round the sharp edge, touching
/// it, its centre on the arc of radius r about the edge, r off the plate on the ball's side. Each
/// piece ends on the plane through the sharp edge square to its own edge, and the corner tool is
/// what the swing leaves of the material or the air the ball stands in: the region within
/// `δ(s) = r − √(r² − s²)` of the sharp edge at `s` from the centres' plane, between those planes.
/// Its faces there are the pieces' end sections exactly, and its patch is the horn torus of radii
/// r and r about the edge, tangent to both pieces along them. A round takes the tool away, a fill
/// adds it, as the pieces are.
pub(super) fn sharp(
    body: &Brep,
    picked: &[Picked],
    radius: f64,
    balls_too: bool,
) -> Result<Vec<Swallowed>> {
    let r = radius;
    let mut out = Vec::new();
    // The swings on spheres, and whether one such corner was refused: its patch alone, sewing
    // cannot close it beside corners the pieces cut past each other, and cuts cannot place it, so
    // the swings on spheres are taken only where every such corner is one.
    let mut balls = Vec::new();
    let mut refused = false;
    for v in body.vertex_ids() {
        let Some(corner) = sharp_at(body, picked, v, r) else {
            continue;
        };
        // A swing too slight to part from the pieces run on to the plane between them is no
        // patch of its own: the pieces meet on that plane ([`slight_swing`]).
        if halfway(body, &corner, r).is_some() {
            continue;
        }
        if corner.ball.is_some() {
            if !balls_too {
                refused = true;
                continue;
            }
            match ball_swing(body, picked, v, &corner, r)? {
                Some(sw) => balls.push(sw),
                None => refused = true,
            }
            continue;
        }
        let Sharp {
            i,
            j,
            plate,
            p,
            n,
            m1,
            m2,
            ..
        } = corner;
        // The ball swings on the plate: its contacts there run round the quarter circle of radius
        // r about the corner, from the one wall's side to the other's. Where the plate gives way
        // short of them, as to a round beside it the pieces' contacts slide onto, the ball does
        // not swing on it, and the pieces are left to meet as they do elsewhere.
        if !swings_on(body, plate, p, (m1, m2), r) {
            continue;
        }
        // Each piece ends on the plane through the sharp edge square to its own edge, keeping
        // the side its edge leaves the corner to.
        let clip = |k: usize| Clip::Plane {
            origin: p,
            keep: keeping(
                body,
                picked[k].edge,
                v,
                n.cross(if k == i { m1 } else { m2 }),
            ),
        };
        out.push(Swallowed {
            arc: None,
            ends: [(picked[i].edge, v, clip(i)), (picked[j].edge, v, clip(j))],
            plate,
            tool: swing_tool(p, n, m1, m2, r)?,
        });
    }
    if !refused {
        out.extend(balls);
    }
    Ok(out)
}

/// A corner [`sharp`] reads: pieces `i` and `j` meeting at `p` on the plate `plate` over the
/// sharp edge along `along`, `n` the plate's normal away from the ball's side and `m1`, `m2` the
/// walls' normals into it, `walls` the two walls. A flat plate stands square to the edge; a
/// `ball` plate is a sphere, its center and radius.
struct Sharp {
    upright: EdgeId,
    i: usize,
    j: usize,
    plate: FaceId,
    walls: [FaceId; 2],
    p: Point3,
    n: Vec3,
    m1: Vec3,
    m2: Vec3,
    along: Vec3,
    ball: Option<(Point3, f64)>,
}

/// The corner at `v` where a ball of radius `r` swings round a sharp edge between two pieces bent
/// the other way, as [`sharp`] describes; none where `v` is no such corner. The edge is read as
/// sharp at the ball's size ([`run::bend`]).
fn sharp_at(body: &Brep, picked: &[Picked], v: VertexId, r: f64) -> Option<Sharp> {
    let at: Vec<EdgeId> = body
        .edge_ids()
        .filter(|&e| {
            let x = body.edge(e);
            !x.is_degenerate() && (x.start == v || x.end == v)
        })
        .collect();
    if at.len() != 3 {
        return None;
    }
    let here: Vec<usize> = (0..picked.len())
        .filter(|&i| at.contains(&picked[i].edge))
        .collect();
    let [i, j] = here[..] else { return None };
    let &c = at
        .iter()
        .find(|&&e| e != picked[i].edge && e != picked[j].edge)?;
    let &plate = picked[i]
        .faces
        .iter()
        .find(|f| picked[j].faces.contains(f))?;
    let wall = |k: usize| picked[k].faces.iter().copied().find(|&f| f != plate);
    let (Some(w1), Some(w2)) = (wall(i), wall(j)) else {
        return None;
    };
    let p = body.vertex(v).point;
    let ball = match &body.face(plate).surface {
        Surface::Plane(_) => None,
        Surface::Sphere(s) => Some((s.frame.origin, s.radius)),
        _ => return None,
    };
    let n = outward(body, plate, p);
    // A wall is a plane, or on a flat plate a cylinder about an axis square to it, as an arc of
    // the plate's outline makes: either way its section through the concave edge is that edge, so
    // the pieces' sections there, and the swing between them, are the same as between planes.
    let wall_normal = |f: FaceId| match &body.face(f).surface {
        Surface::Plane(_) => Some(outward(body, f, p)),
        Surface::Cylinder(c) if ball.is_none() && c.frame.z.cross(n).norm() <= tol::ANGULAR => {
            Some(outward(body, f, p))
        }
        _ => None,
    };
    let (Some(o1), Some(o2)) = (wall_normal(w1), wall_normal(w2)) else {
        return None;
    };
    let Some(Curve::Line(line)) = &body.edge(c).curve else {
        return None;
    };
    // On a flat plate the edge stands square to it; on a sphere it may lean.
    if ball.is_none() && line.dir.cross(n).norm() > tol::ANGULAR {
        return None;
    }
    let cc = body.coedge_ids().find(|&k| body.coedge(k).edge == c)?;
    // Rounds of convex edges about a concave one take what the ball swinging in the solid
    // leaves; fills of concave edges about a convex one, as at a boss's foot, add what the
    // ball swinging in the air leaves: the same, the plate's normal and the walls' turned over.
    let rounds = run::convex(body, picked[i].coedges[0]);
    if rounds.is_none()
        || run::convex(body, picked[j].coedges[0]) != rounds
        || run::bend(body, cc, Some(r)) != rounds.map(|c| !c)
    {
        return None;
    }
    let (n, m1, m2) = if rounds == Some(true) {
        (n, -o1, -o2)
    } else {
        (-n, o1, o2)
    };
    Some(Sharp {
        upright: c,
        i,
        j,
        plate,
        walls: [w1, w2],
        p,
        n,
        m1,
        m2,
        along: line.dir,
        ball,
    })
}

/// A straight upright between two walls square to the shared plane, at least one
/// cylindrical. Both rounds reach the upright one radius from the plane.
pub(super) fn curved_upright(
    body: &Brep,
    picked: &[Picked],
    v: VertexId,
    r: f64,
) -> Option<EdgeId> {
    let corner = sharp_at(body, picked, v, r)?;
    corner
        .walls
        .iter()
        .any(|&w| matches!(body.face(w).surface, Surface::Cylinder(_)))
        .then_some(corner.upright)
}

/// Where the ball of radius `r` swinging round the sharp edge at `v` ([`sharp`]) turns through so
/// little that it stays within the tolerance of the two pieces each run on to the plane halfway
/// round the swing: that plane, through the corner and square to the plate, as a point of it and
/// its normal. There the two pieces meet on that plane, and no patch lies between them.
///
/// Piece `k`'s ball centers run on past its end along its wall, a line for a flat wall and a
/// circle for a cylinder, tangent there to the circle of radius `r` about the edge that the
/// swing's centers keep to, and part from it the more the farther they run: they cross the plane
/// `r(1/cos(θ/2) − 1)` farther from the edge than the swing's for a flat wall, `θ` the turn, and
/// the cylinder's circle is crossed outright. The balls being of one radius, the farther
/// crossing bounds how far either piece run on lies from the swing. Both cross on the same side
/// of the swing's circle, so the two pieces' sections on the plane lie within that bound of each
/// other as well. With the default miter, the two pieces run on and
/// cross within the same bound of that plane, so it serves there too.
pub(super) fn slight_swing(
    body: &Brep,
    picked: &[Picked],
    v: VertexId,
    r: f64,
) -> Option<(Point3, Vec3)> {
    let corner = sharp_at(body, picked, v, r)?;
    Some((corner.p, halfway(body, &corner, r)?))
}

/// The normal of the plane halfway round the swing at `corner`, where the swing is slight enough
/// for [`slight_swing`]; none where it is not.
fn halfway(body: &Brep, corner: &Sharp, r: f64) -> Option<Vec3> {
    let &Sharp {
        walls,
        p,
        n,
        m1,
        m2,
        ball,
        ..
    } = corner;
    // On a sphere the swing's centers climb the edge, and the bound below does not hold.
    if ball.is_some() {
        return None;
    }
    let o = p - n * r;
    let w = (m1 + m2).unit()?;
    let past = |wall: FaceId, m: Vec3| -> Option<f64> {
        let center = o + m * r;
        let along = match &body.face(wall).surface {
            Surface::Plane(_) => r / m.dot(w),
            Surface::Cylinder(c) => {
                // |o + s·w − a|² = ρ², `a` the axis' point level with `o`.
                let a = c.frame.origin + c.frame.z * (o - c.frame.origin).dot(c.frame.z);
                let rho2 = (center - a).dot(center - a);
                let f = o - a;
                let b = w.dot(f);
                let disc = b * b - (f.dot(f) - rho2);
                if disc < 0.0 {
                    return None;
                }
                let root = disc.sqrt();
                [-b - root, -b + root]
                    .into_iter()
                    .min_by(|x, y| (x - r).abs().total_cmp(&(y - r).abs()))?
            }
            _ => return None,
        };
        Some((along - r).abs())
    };
    let off = past(walls[0], m1)?.max(past(walls[1], m2)?);
    if off > tol::LINEAR {
        return None;
    }
    n.cross(w).unit()
}

/// `normal`, or its reverse, toward the side edge `e` leaves its vertex `v` to: the side of a
/// plane through `v` a piece of the edge keeps.
pub(super) fn keeping(body: &Brep, e: EdgeId, v: VertexId, normal: Vec3) -> Vec3 {
    match super::leaving(body, e, v) {
        Some(d) if d.dot(normal) < 0.0 => -normal,
        _ => normal,
    }
}

/// The ball of radius `r` swinging round a sharp edge on a sphere.
///
/// The ball touches the edge, the line `p + t·a`, so its center lies `r` from it, `c = p + t·a +
/// r·m(φ)` with `m(φ) = cos φ·m₁ + sin φ·b` square to `a`, `φ` its turn from the first wall's
/// side; and it touches the sphere of center `o` and radius `R`, so `|c − o| = ρ`, `R + r` where
/// the ball stands outside it and `R − r` inside. With `A = a·(p − o)`, `e` the offset of `p − o`
/// square to `a`, of length `d₀` and at the turn `φ₀`, and `K = ρ² − d₀² − r²`, that is `(t + A)² =
/// D(φ) = K − 2r·d₀·cos(φ − φ₀)`, `a` taken the way that makes the contact nearer the corner
/// `t = −A + √D`. The contact is lowest, at `t*`, where the center lies farthest from that line,
/// at `φ₀`, and climbs either side of it, so the turn is a poor parameter there: the turns either
/// side give one contact, and where `φ₀` lies within the turn the strip folds over the edge. The
/// ball is placed instead by `u`,
/// with `t = t* + u²`, negative before `φ₀`: `sin((φ − φ₀)/2) = u·√((√D + √D*)/(4r·d₀))`, from
/// `(t + A)² − (t* + A)² = 4r·d₀·sin²((φ − φ₀)/2)`, which runs smoothly through the dip. Its
/// contact on the edge is then `p + (t* + u²)·a` exactly, and the strip's two sheets meet there
/// at the same `|u|`.
struct BallTurn {
    a: Vec3,
    m1: Vec3,
    b: Vec3,
    p: Point3,
    o: Point3,
    rho: f64,
    sign: f64,
    r: f64,
    /// `A`, `K`, `d₀` and `φ₀` above.
    lift: f64,
    k: f64,
    d0: f64,
    phi0: f64,
}

impl BallTurn {
    /// `√D` at the turn `φ`.
    fn root(&self, phi: f64) -> Option<f64> {
        let d = self.k - 2.0 * self.r * self.d0 * (phi - self.phi0).cos();
        (d >= 0.0).then(|| d.sqrt())
    }

    /// The parameter `u` of the turn `φ`.
    fn u_of(&self, phi: f64) -> Option<f64> {
        let (root, low) = (self.root(phi)?, self.root(self.phi0)?);
        Some(2.0 * (0.5 * (phi - self.phi0)).sin() * (self.r * self.d0 / (root + low)).sqrt())
    }

    /// The ball at the turn `φ`, its derivatives in `φ`, and its contact's parameter `t`.
    fn at(&self, phi: f64) -> Option<(BallSection, f64)> {
        let (sn, cs) = phi.sin_cos();
        let m = self.m1 * cs + self.b * sn;
        let dm = self.b * cs - self.m1 * sn;
        let t = -self.lift + self.root(phi)?;
        let c = self.p + self.a * t + m * self.r;
        let off = c - self.o;
        let lean = off.dot(self.a);
        if lean.abs() <= f64::EPSILON * off.norm() {
            return None;
        }
        // From `(c − o)·c′ = 0`.
        let dt = -self.r * off.dot(dm) / lean;
        let dc = self.a * dt + dm * self.r;
        // Toward the sphere's contact: in toward its center from outside, out from inside.
        let d2 = off * (-self.sign / self.rho);
        let dd2 = dc * (-self.sign / self.rho);
        Some((
            BallSection {
                c,
                dc,
                d1: -m,
                dd1: -dm,
                d2,
                dd2,
            },
            t,
        ))
    }

    /// The ball at the parameter `u`, its derivatives in `u`.
    fn at_u(&self, u: f64) -> Option<BallSection> {
        let low = self.root(self.phi0)?;
        let (r, d0) = (self.r, self.d0);
        // Through `√D`, which `φ` sets: iterate the half-angle from the dip's own until it holds.
        // Each step moves `√D` by about `r·d₀/(4·D)` of the last, far below one, as the sphere
        // the centers keep to is farther from its center than the ball is wide.
        let mut root = low;
        let mut half = f64::NAN;
        for _ in 0..64 {
            let sine = u * ((root + low) / (4.0 * r * d0)).sqrt();
            if sine.abs() > 1.0 {
                return None;
            }
            let next = sine.asin();
            let done = next == half;
            half = next;
            root = self.root(self.phi0 + 2.0 * half)?;
            if done {
                break;
            }
        }
        // Not settled to the bit: settled within the tolerance's share of the turn, or no ball.
        let sine = u * ((root + low) / (4.0 * r * d0)).sqrt();
        if !(sine.abs() <= 1.0 && 2.0 * r * (sine.asin() - half).abs() <= tol::LINEAR) {
            return None;
        }
        let phi = self.phi0 + 2.0 * half;
        let (sec, _) = self.at(phi)?;
        // `u = 2·sin(δ/2)·g`, `g = √(r·d₀/(√D + √D*))`, `δ = φ − φ₀`.
        let g = (r * d0 / (root + low)).sqrt();
        let droot = r * d0 * (2.0 * half).sin() / root;
        let dg = -0.5 * g * droot / (root + low);
        let du = half.cos() * g + 2.0 * half.sin() * dg;
        if du.abs() <= f64::EPSILON {
            return None;
        }
        let k = 1.0 / du;
        Some(BallSection {
            dc: sec.dc * k,
            dd1: sec.dd1 * k,
            dd2: sec.dd2 * k,
            ..sec
        })
    }
}

/// The swing round the sharp edge at `corner` on a sphere, the plate ([`sharp`]): none where the
/// ball cannot swing there as this builds it.
///
/// The ball keeps touching the edge and the sphere ([`BallTurn`]), its contact on the edge
/// dipping toward the sphere and climbing again as it turns from the one wall's side to the
/// other's. The strip of the ball's characteristic circles from the edge to the sphere
/// ([`ball_strip`]) is all of the boundary the swing leaves where those circles keep clear of
/// each other ([`regular`]); where they do not, near a contact that climbs to a peak inside the
/// turn, the swing is not built here. Where the line through the sphere's center along the edge
/// passes the corner on the ball's side of both walls, the dip lies within the turn: the strip's
/// two sheets, either side of it, meet on the edge in a crease, from the dip up to the lower of
/// the two ends, and the sheet of the higher end runs on along the edge from there to it, beside
/// the lower end's wall, which the ball leaves bare. Elsewhere the contact climbs from one end to
/// the other, and the strip is one sheet. Each piece
/// ends on the ball's own section where its wall contact comes to the edge: the plane through the
/// ball's center square to the center's path, which passes through the sphere's center and holds
/// the wall's normal, so it is a section of the piece's torus too, and the swing leaves the piece
/// there tangent to it.
fn ball_swing(
    body: &Brep,
    picked: &[Picked],
    v: VertexId,
    corner: &Sharp,
    r: f64,
) -> Result<Option<Swallowed>> {
    let &Sharp {
        i,
        j,
        plate,
        p,
        n,
        m1,
        m2,
        along,
        ball,
        ..
    } = corner;
    let Some((o, big)) = ball else {
        return Ok(None);
    };
    let Some(a) = along.unit() else {
        return Ok(None);
    };
    let flat = |m: Vec3| (m - a * m.dot(a)).unit();
    let (Some(m1), Some(m2)) = (flat(m1), flat(m2)) else {
        return Ok(None);
    };
    let Some(b) = flat(m2 - m1 * m1.dot(m2)) else {
        return Ok(None);
    };
    let turn = m1.cross(m2).norm().atan2(m1.dot(m2));
    // The ball's side is against `n`: outside the sphere where that leads away from its center.
    let sign = if (p - o).dot(n) < 0.0 { 1.0 } else { -1.0 };
    let rho = big + sign * r;
    let off = (p - o) - a * (p - o).dot(a);
    let d0 = off.norm();
    if d0 <= tol::LINEAR {
        return Ok(None);
    }
    let phi0 = off.dot(b).atan2(off.dot(m1));
    // `a` the way the contact nearer the corner is `t = −A + √D`: where it is the other root,
    // turned over.
    let k = rho * rho - d0 * d0 - r * r;
    let first = k - 2.0 * r * d0 * phi0.cos();
    if first < 0.0 {
        return Ok(None);
    }
    let lift = a.dot(p - o);
    let a = if (-lift + first.sqrt()).abs() <= (-lift - first.sqrt()).abs() {
        a
    } else {
        -a
    };
    let swing = BallTurn {
        a,
        m1,
        b,
        p,
        o,
        rho,
        sign,
        r,
        lift: a.dot(p - o),
        k,
        d0,
        phi0,
    };
    // The strip is the boundary only where the ball's circles do not cross their neighbours'
    // ([`regular`]); where they do, near a turn whose contact climbs to a peak, the balls hide
    // part of it.
    let Some((mid, _)) = swing.at(0.5 * turn) else {
        return Ok(None);
    };
    if !regular(r, r * d0, k, a.dot(mid.d2).signum(), -phi0, turn - phi0) {
        return Ok(None);
    }
    // The dip within the turn folds the strip; outside it the contact climbs from one end to the
    // other, and `u` keeps one sign. A dip whose contact is within the tolerance of an end's
    // still folds: the ball turns through it by more than the tolerance, though its contact on
    // the edge stands still, and the crease is then one point ([`ball_patch`]).
    let (Some((s0, _)), Some((s1, _)), Some((_, t_star))) =
        (swing.at(0.0), swing.at(turn), swing.at(phi0))
    else {
        return Ok(None);
    };
    let (Some(u0), Some(u1)) = (swing.u_of(0.0), swing.u_of(turn)) else {
        return Ok(None);
    };
    let fold = u0 < 0.0 && u1 > 0.0;
    let cuts = if fold {
        vec![u0, 0.0, u1]
    } else {
        vec![u0, u1]
    };
    let mut strips = Vec::with_capacity(cuts.len() - 1);
    for w in cuts.windows(2) {
        let Some(first) = swing.at_u(w[0]) else {
            return Ok(None);
        };
        // A ball the turn cannot place at some `u` of the fit leaves no strip to build.
        let lost = std::cell::Cell::new(false);
        let section = |u: f64| {
            swing.at_u(u).unwrap_or_else(|| {
                lost.set(true);
                first
            })
        };
        let Some(surface) = ball_strip(r, (w[0], w[1]), section) else {
            return Ok(None);
        };
        let middle = section(0.5 * (w[0] + w[1])).c;
        if lost.get() {
            return Ok(None);
        }
        strips.push((surface, middle));
    }
    let contacts: Vec<Point3> = [s0, s1].iter().map(|s| s.c + s.d2 * r).collect();
    let along: Vec<(Curve, (f64, f64))> = strips
        .iter()
        .zip(cuts.windows(2))
        .map(|((surface, _), w)| {
            (
                Curve::Nurbs(Box::new(surface.iso_curve(false, 1.0))),
                (w[0], w[1]),
            )
        })
        .collect();
    if !swings_onto(body, plate, &contacts, &along) {
        return Ok(None);
    }
    let Some((s_star, _)) = swing.at(phi0) else {
        return Ok(None);
    };
    let tool = ball_patch(&cuts, &strips, (s0, s_star, s1), p + a * t_star, a, r)?;
    // Each piece keeps the side of its end plane away from the swing: the first behind the
    // center's path where the turn starts, the second ahead of it where it ends.
    let clip = |s: &BallSection, ahead: bool, k: usize| -> Result<Clip> {
        let Some(d) = s.dc.unit() else {
            return unsupported("a swing whose center stops");
        };
        Ok(Clip::Plane {
            origin: s.c,
            keep: keeping(body, picked[k].edge, v, if ahead { d } else { -d }),
        })
    };
    Ok(Some(Swallowed {
        arc: None,
        ends: [
            (picked[i].edge, v, clip(&s0, false, i)?),
            (picked[j].edge, v, clip(&s1, true, j)?),
        ],
        plate,
        tool,
    }))
}

/// Whether the ball's circles along the swing of [`BallTurn`] keep clear of their neighbours'
/// over the turns `δ = φ − φ₀` from `from` to `to`, with `rd = r·d₀`, `k = K` and `bend` the sign
/// of `a·e₂` below: so that each point of the strip lies on the boundary of the balls next to it.
///
/// The circle at `φ` is where the ball meets the next, `d·c′ = 0` for the directions
/// `d = cos α·d₁ + sin α·e₂` from its center `c`, `e₂` the unit square to `d₁` toward the sphere.
/// A point `c + r·d` leaves the balls either side outside while `r·(d·c″) < |c′|²` (the envelope
/// of a family of spheres; G. Monge, *Application de l'analyse à la géométrie*, 1807, on canal
/// surfaces), where with `c = p + t·a − r·d₁`, `|c′|² = r² + t′²` and `d·c″ = r·cos α + B·sin α`,
/// `B = t″·(a·e₂)`. With `e₂` in the plane of `a` and `d₁′`, square to `c′ = t′·a + r·d₁′`,
/// `|a·e₂| = r/√(r² + t′²)`, and its sign holds along the turn: it changes only where the contact
/// on the sphere meets the one on the edge's line, or lies opposite it.
///
/// Where `B ≤ 0` the left side is greatest at `α = 0`, `r²`, short of `|c′|²` but at the dip,
/// where it is the fold at the edge. Where `B > 0` it is at most `r·√(r² + B²)`, so the circles
/// are clear where `r⁴·t″² < t′²·(2r² + t′²)·(r² + t′²)`: exact where the turning point
/// `α = atan(B/r)` lies on the strip's arc, as it does but where `B` is far larger than `r`. From
/// `(t + A)² = D = K − 2rd·cos δ`, `t′ = rd·sin δ/√D` and `t″ = rd·Q/D^{3/2}`, `Q = K·x − rd·(1 +
/// x²)`, `x = cos δ`, `s² = 1 − x²`: `B` has the sign of `bend·Q`, positive for `x` above the
/// lesser root `x₋` of `Q` with `bend > 0`, below it with `bend < 0`, and there the circles are
/// clear where `P(x) = s²·(2r²·D + rd²·s²)·(r²·D + rd²·s²) − r⁴·Q² > 0`. Over the stretch of
/// `x` the turn reaches on that side, that is certified in Bernstein form ([`positive`]). Where
/// the turn reaches `δ = π` with `bend < 0`, the peak, `P(−1) < 0` and it fails; where it reaches
/// the dip with `bend > 0`, `P(1) < 0` and it fails.
fn regular(r: f64, rd: f64, k: f64, bend: f64, from: f64, to: f64) -> bool {
    let disc = k * k - 4.0 * rd * rd;
    if k <= 0.0 || disc < 0.0 || bend == 0.0 {
        return false;
    }
    let low_root = 2.0 * rd / (k + disc.sqrt());
    // The stretch of `cos δ` over the turn: its ends', or out to `±1` where it passes `0` or `π`.
    let tau = std::f64::consts::TAU;
    let pi = std::f64::consts::PI;
    let passes = |at: f64| at + tau * ((from - at) / tau).ceil() <= to;
    let (mut lo, mut hi) = (from.cos().min(to.cos()), from.cos().max(to.cos()));
    if passes(pi) {
        lo = -1.0;
    }
    if passes(0.0) {
        hi = 1.0;
    }
    let (lo, hi) = if bend > 0.0 {
        (lo.max(low_root), hi)
    } else {
        (lo, hi.min(low_root))
    };
    if lo >= hi {
        return true;
    }
    let (r2, rd2) = (r * r, rd * rd);
    let s2 = [1.0, 0.0, -1.0];
    let d = [k, -2.0 * rd];
    let q = [-rd, k, -rd];
    let first = add(&scale(&d, 2.0 * r2), &scale(&s2, rd2));
    let second = add(&scale(&d, r2), &scale(&s2, rd2));
    let p = add(
        &times(&times(&s2, &first), &second),
        &scale(&times(&q, &q), -r2 * r2),
    );
    positive(&bernstein_over(&p, lo, hi), 52)
}

/// The sum of the polynomials with coefficients `a` and `b`, lowest first.
fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    (0..a.len().max(b.len()))
        .map(|i| a.get(i).unwrap_or(&0.0) + b.get(i).unwrap_or(&0.0))
        .collect()
}

/// The polynomial with coefficients `a` times `k`.
fn scale(a: &[f64], k: f64) -> Vec<f64> {
    a.iter().map(|x| x * k).collect()
}

/// The product of the polynomials with coefficients `a` and `b`.
fn times(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// The Bernstein coefficients over `[lo, hi]` of the polynomial with coefficients `a`, lowest
/// first: those of `a(lo + (hi − lo)·τ)` in `τ`, `cⱼ`, give `bⱼ = Σᵢ₌₀ʲ C(j, i)/C(n, i)·cᵢ` (R. T.
/// Farouki and V. T. Rajan, "Algorithms for polynomials in Bernstein form", CAGD 5, 1988).
fn bernstein_over(a: &[f64], lo: f64, hi: f64) -> Vec<f64> {
    let n = a.len() - 1;
    // Horner's scheme in polynomials: `a(lo + w·τ)`.
    let mut c = vec![0.0; a.len()];
    for &x in a.iter().rev() {
        c = add(&times(&c, &[lo, hi - lo]), &[x]);
        c.truncate(a.len());
    }
    (0..=n)
        .map(|j| {
            (0..=j)
                .map(|i| binomial(j, i) / binomial(n, i) * c[i])
                .sum()
        })
        .collect()
}

/// Whether the polynomial with Bernstein coefficients `b` is positive over its interval: it lies
/// within its coefficients' hull, so it is where they all are, and not where an end is not;
/// otherwise each half is weighed, down to `depth` halvings, past which a polynomial that comes
/// that near zero without crossing is not taken as clear.
fn positive(b: &[f64], depth: u32) -> bool {
    if b.iter().all(|&x| x > 0.0) {
        return true;
    }
    if b[0] <= 0.0 || b[b.len() - 1] <= 0.0 || depth == 0 {
        return false;
    }
    let [left, right] = halves(b, 0.5);
    positive(&left, depth - 1) && positive(&right, depth - 1)
}

/// Whether the sphere `plate` holds the swing's contacts on it: both `ends` on the face, and no
/// edge of its loops crossing the contact curves `along` between them. An edge on a circle, as
/// a plane cuts the sphere in, crosses a curve where the curve meets the circle's plane on its
/// arc ([`crate::boolean::csi::curve_surface`]); the seam bounds nothing. An edge of any other curve near the contacts, which this cannot
/// tell, is not taken to let the ball swing.
fn swings_onto(body: &Brep, plate: FaceId, ends: &[Point3], along: &[(Curve, (f64, f64))]) -> bool {
    let domain = crate::boolean::face_domain(body, plate);
    if ends.iter().any(|&q| domain.locate(q) == Where::Outside) {
        return false;
    }
    let apart = |a: &crate::math::Aabb, b: &crate::math::Aabb| {
        (0..3).any(|k| a.min[k] > b.max[k] + tol::LINEAR || b.min[k] > a.max[k] + tol::LINEAR)
    };
    let at_end = |q: Point3| ends.iter().any(|&e| e.dist(q) <= tol::LINEAR);
    body.face(plate).loops.iter().all(|&lp| {
        body.lp(lp).coedges.iter().all(|&c| {
            let id = body.coedge(c).edge;
            let e = body.edge(id);
            // A seam, which the face meets on both sides, bounds nothing.
            let seam = body
                .edge_uses(id)
                .iter()
                .all(|&u| body.coedge_face(u) == plate);
            let Some(curve) = e.curve.as_ref().filter(|_| !seam) else {
                return true;
            };
            let (lo, hi) = e.range;
            let edge_box = curve.bbox(lo, hi);
            along.iter().all(|(contact, range)| {
                if apart(&edge_box, &contact.bbox(range.0, range.1)) {
                    return true;
                }
                let Curve::Circle(ci) = curve else {
                    return false;
                };
                let plane = Surface::Plane(crate::geom::Plane { frame: ci.frame });
                let hits = crate::boolean::csi::curve_surface(contact, *range, &plane);
                !hits.on_surface
                    && hits.ts.iter().all(|&t| {
                        let q = contact.eval(t);
                        let local = ci.frame.to_local(q);
                        let off = (local.x.hypot(local.y) - ci.radius).abs();
                        let a = local.y.atan2(local.x);
                        let a = lo + (a - lo).rem_euclid(std::f64::consts::TAU);
                        at_end(q) || off > tol::LINEAR || a > hi + tol::ANGULAR
                    })
            })
        })
    })
}

/// The swing's patch alone as a sheet, its faces marked [`MARK`] `patch` and facing away from the
/// ball, as a corner tool's do ([`ball_swing`]): one face for each of `strips`, the strip between
/// consecutive `cuts` of the parameter `u` and the ball's center halfway along it. `ends` are the
/// balls at the first cut, at the dip and at the last; `low` the contact at the dip, on the edge
/// along `a`, where the contact at `u` is `low + u²·a`. Each face is bounded by its end arcs, its
/// side on the sphere and its side on the edge. With a fold, the two faces meet on the arc at
/// the dip and, on the edge, along the crease from the dip up to the lower end's contact, at
/// `u` and `−u`; the face of the higher end runs on along the edge from there to it, beside the
/// lower end's wall. Every side but the two end arcs, which the pieces' sections take, is an
/// iso-line of its faces' parameters, and carries them exactly.
fn ball_patch(
    cuts: &[f64],
    strips: &[(NurbsSurface, Point3)],
    ends: (BallSection, BallSection, BallSection),
    low: Point3,
    a: Vec3,
    r: f64,
) -> Result<Brep> {
    let fold = cuts.len() == 3;
    let (u0, u1) = (cuts[0], cuts[cuts.len() - 1]);
    let on_edge = |u: f64| low + a * (u * u);
    let mut b = Brep::new();
    // The two ends' contacts on the edge are one vertex where they lie within the tolerance, and
    // where they lie nearer than the reach at which the checker takes faces apart to meet
    // ([`check::REACH`]): the pieces' faces there would meet across the stretch between them.
    // That vertex stands halfway, its tolerance reaching both.
    let gap = on_edge(u0).dist(on_edge(u1));
    let (first_e, last_e) = if gap <= tol::LINEAR {
        let v = b.add_vertex(on_edge(u0));
        (v, v)
    } else if gap <= check::REACH * tol::LINEAR {
        let v = b.add_vertex(on_edge(u0) + (on_edge(u1) - on_edge(u0)) * 0.5);
        b.set_vertex_tolerance(v, 0.5 * gap + tol::LINEAR);
        (v, v)
    } else {
        (b.add_vertex(on_edge(u0)), b.add_vertex(on_edge(u1)))
    };
    let first_f = b.add_vertex(ends.0.c + ends.0.d2 * r);
    let last_f = b.add_vertex(ends.2.c + ends.2.d2 * r);
    let circle = |s: &BallSection| -> Result<(Curve, f64)> {
        let frame = crate::math::Frame::new(s.c, s.d1.cross(s.d2), s.d1)?;
        let psi = s.d1.cross(s.d2).norm().atan2(s.d1.dot(s.d2));
        Ok((Curve::Circle(crate::geom::Circle { frame, radius: r }), psi))
    };
    let (c0, psi0) = circle(&ends.0)?;
    let (c1, psi1) = circle(&ends.2)?;
    let first_arc = b.add_edge(c0, (0.0, psi0), first_e, first_f);
    let last_arc = b.add_edge(c1, (0.0, psi1), last_e, last_f);
    // The stretch of the edge from `τ₀` to `τ₁` of `|u|`, or of `u` itself without a fold: the
    // contact `low + τ²·a`, a quadratic, its control points at the ends and where their tangents
    // meet.
    let stretch =
        |b: &mut Brep, (t0, v0): (f64, VertexId), (t1, v1): (f64, VertexId)| -> Result<EdgeId> {
            if v0 == v1 {
                return Ok(b.add_degenerate_edge(v0, (t0, t1)));
            }
            let ctrl = vec![on_edge(t0), on_edge(t0) + a * (t0 * (t1 - t0)), on_edge(t1)];
            let knots = vec![t0, t0, t0, t1, t1, t1];
            let curve = crate::geom::BSpline::new(2, knots, ctrl)?;
            Ok(b.add_edge(Curve::BSpline(curve), (t0, t1), v0, v1))
        };
    let along_u = |sign: f64| PCurve::Affine {
        origin: Vec2::new(0.0, 0.0),
        dir: Vec2::new(sign, 0.0),
    };
    // Each face's side on the edge, as it runs with `u` rising: its edges, each with whether it
    // runs that way and its parameter curve.
    let mut sides: Vec<Vec<(EdgeId, bool, PCurve)>> = Vec::new();
    let mut inner_arc = None;
    if fold {
        let (ta, tb) = (-u0, u1);
        let lower_first = ta <= tb;
        let (lower_v, tl) = if lower_first {
            (first_e, ta)
        } else {
            (last_e, tb)
        };
        // The crease is one point where the lower end's contact lies within the tolerance of the
        // dip's: the two faces then meet there only, on the arc at the dip.
        let dip = if on_edge(tl).dist(low) <= tol::LINEAR {
            lower_v
        } else {
            b.add_vertex(low)
        };
        // A crease of one point is no edge the two faces share: each has its own degenerate
        // edge there, as a face has at a pole, its side on the edge running to the dip.
        let crease = stretch(&mut b, (0.0, dip), (tl, lower_v))?;
        let other_crease = if dip == lower_v {
            stretch(&mut b, (0.0, dip), (tl, lower_v))?
        } else {
            crease
        };
        let (higher_v, th) = if lower_first {
            (last_e, tb)
        } else {
            (first_e, ta)
        };
        // Where the two ends' contacts are one, the crease reaches both, and nothing runs on.
        let upper = if higher_v == lower_v {
            None
        } else {
            Some(stretch(&mut b, (tl, lower_v), (th, higher_v))?)
        };
        // The first face runs from `u₀` to nought, `u = −τ`, against `τ`; the second with it.
        let mut first = Vec::new();
        if let (false, Some(upper)) = (lower_first, upper) {
            first.push((upper, false, along_u(-1.0)));
        }
        first.push((crease, false, along_u(-1.0)));
        let mut second = vec![(other_crease, true, along_u(1.0))];
        if let (true, Some(upper)) = (lower_first, upper) {
            second.push((upper, true, along_u(1.0)));
        }
        sides.push(first);
        sides.push(second);
        // The arc at the dip, the faces' shared iso-line, exact at the node they share.
        let f_star = b.add_vertex(ends.1.c + ends.1.d2 * r);
        let arc = strips[1].0.iso_curve(true, 0.0);
        inner_arc = Some(b.add_edge(Curve::Nurbs(Box::new(arc)), (0.0, 1.0), dip, f_star));
    } else {
        let side = stretch(&mut b, (u0, first_e), (u1, last_e))?;
        sides.push(vec![(side, true, along_u(1.0))]);
    }
    for (k, (surface, middle)) in strips.iter().enumerate() {
        let (ua, ub) = (cuts[k], cuts[k + 1]);
        // Facing away from the ball where the surface's own normal does, read off the edge.
        let (q, su, sv) = surface.d1(0.5 * (ua + ub), 0.5);
        let away = su.cross(sv).dot(q - *middle) > 0.0;
        let face = b.add_face(
            Surface::Nurbs(Box::new(surface.clone())),
            !away,
            [FaceName::new(MARK, "patch")],
        );
        let (fa, fb) = match (fold, k) {
            (true, 0) => (first_f, b.edge(inner_arc.expect("a fold's arc")).end),
            (true, _) => (b.edge(inner_arc.expect("a fold's arc")).end, last_f),
            _ => (first_f, last_f),
        };
        let sphere_side = b.add_edge(
            Curve::Nurbs(Box::new(surface.iso_curve(false, 1.0))),
            (ua, ub),
            fa,
            fb,
        );
        let projected = |u: f64, v: f64| PCurve::Projected {
            seed: Vec2::new(u, v),
        };
        let at_dip = |u: f64| PCurve::Affine {
            origin: Vec2::new(u, 0.0),
            dir: Vec2::new(0.0, 1.0),
        };
        // Round the parameters counter-clockwise: along the edge, up the far arc, back along
        // the sphere, down the near arc. Each coedge with whether it runs with its edge, its
        // parameter curve, and where it starts and ends in the parameters.
        let mut round: Vec<(EdgeId, bool, PCurve, Vec2, Vec2)> = Vec::new();
        for (e, with, pc) in &sides[k] {
            let x = b.edge(*e);
            let (lo, hi) = x.range;
            let ends_u = |t: f64| match pc {
                PCurve::Affine { dir, .. } => dir.x * t,
                _ => t,
            };
            let (from, to) = if *with { (lo, hi) } else { (hi, lo) };
            round.push((
                *e,
                *with,
                pc.clone(),
                Vec2::new(ends_u(from), 0.0),
                Vec2::new(ends_u(to), 0.0),
            ));
        }
        let (far, far_pc) = match (fold, k) {
            (true, 0) => (inner_arc.expect("a fold's arc"), at_dip(0.0)),
            _ => (last_arc, projected(ub, 0.0)),
        };
        round.push((far, true, far_pc, Vec2::new(ub, 0.0), Vec2::new(ub, 1.0)));
        round.push((
            sphere_side,
            false,
            PCurve::Affine {
                origin: Vec2::new(0.0, 1.0),
                dir: Vec2::new(1.0, 0.0),
            },
            Vec2::new(ub, 1.0),
            Vec2::new(ua, 1.0),
        ));
        let (near, near_pc) = match (fold, k) {
            (true, 1) => (inner_arc.expect("a fold's arc"), at_dip(0.0)),
            _ => (first_arc, projected(ua, 1.0)),
        };
        round.push((near, false, near_pc, Vec2::new(ua, 1.0), Vec2::new(ua, 0.0)));
        // Reversed, the loop runs clockwise, each coedge from its other end.
        let mut coedges: Vec<CoedgeSpec> = round
            .into_iter()
            .map(|(edge, with, pc, from, to)| {
                let pcurve = match pc {
                    PCurve::Projected { .. } => PCurve::Projected {
                        seed: if away { from } else { to },
                    },
                    other => other,
                };
                CoedgeSpec {
                    edge,
                    reversed: if away { !with } else { with },
                    pcurve,
                }
            })
            .collect();
        if !away {
            coedges.reverse();
        }
        b.add_loop(face, coedges);
    }
    Ok(b)
}

/// Whether the plate `plate`, a plane, holds the contacts of a ball of radius `r` swinging round
/// the sharp edge through `p`: the arc of radius `r` about `p` from `m1` round to `m2`. It does
/// where both ends of the arc lie on the plate and no edge of the plate's loops crosses the arc
/// between them, worked exactly for lines and circles in the plate; with an edge of any other
/// curve, which this cannot tell, the ball is not taken to swing.
fn swings_on(body: &Brep, plate: FaceId, p: Point3, (m1, m2): (Vec3, Vec3), r: f64) -> bool {
    let Some(axis) = m1.cross(m2).unit() else {
        return false;
    };
    let side = axis.cross(m1);
    let turn = m1.dot(m2).clamp(-1.0, 1.0).acos();
    // A point of the arc's circle strictly within the turn, past the ends' rounding.
    let within = |q: Point3| {
        let a = (q - p).dot(side).atan2((q - p).dot(m1));
        a > tol::ANGULAR && a < turn - tol::ANGULAR
    };
    let domain = crate::boolean::face_domain(body, plate);
    if [m1, m2]
        .iter()
        .any(|&m| domain.locate(p + m * r) == Where::Outside)
    {
        return false;
    }
    let face = body.face(plate);
    face.loops.iter().all(|&lp| {
        body.lp(lp).coedges.iter().all(|&c| {
            let e = body.edge(body.coedge(c).edge);
            let (lo, hi) = e.range;
            let span = (hi - lo).abs() * 1e-12;
            match &e.curve {
                None => true,
                // |f + t·d|² = r², f from `p` to the line's origin, `d` its unit direction.
                Some(Curve::Line(l)) => {
                    let f = l.origin - p;
                    let b = f.dot(l.dir);
                    let disc = b * b - (f.dot(f) - r * r);
                    disc < 0.0
                        || [-b - disc.sqrt(), -b + disc.sqrt()].iter().all(|&t| {
                            t < lo - span || t > hi + span || !within(l.origin + l.dir * t)
                        })
                }
                // Two circles in the plate: the points `a` along from `p` toward the edge's
                // centre and `h` aside, both `r` from `p` and the edge's radius from its centre.
                Some(Curve::Circle(ci)) if ci.frame.z.cross(axis).norm() <= tol::ANGULAR => {
                    let to = ci.frame.origin - p;
                    let d = to.norm();
                    let big = ci.radius;
                    if d <= tol::LINEAR {
                        // About the same point: the arc itself where the radii are one.
                        return (big - r).abs() > tol::LINEAR;
                    }
                    if d > r + big || d < (r - big).abs() {
                        return true;
                    }
                    let u = to * (1.0 / d);
                    let a = (r * r - big * big + d * d) / (2.0 * d);
                    let h = (r * r - a * a).max(0.0).sqrt();
                    let aside = axis.cross(u);
                    [p + u * a + aside * h, p + u * a - aside * h]
                        .iter()
                        .all(|&q| {
                            let l = ci.frame.to_local(q);
                            let t = l.y.atan2(l.x);
                            let mid = 0.5 * (lo + hi);
                            let t = t
                                + ((mid - t) / std::f64::consts::TAU).round()
                                    * std::f64::consts::TAU;
                            t < lo - span || t > hi + span || !within(q)
                        })
                }
                Some(_) => false,
            }
        })
    })
}

/// The region the ball swinging round a sharp edge through `p` leaves, `n` the plate's normal
/// away from the ball's side, the walls facing into the ball's side along `m1` and `m2`: the
/// meridian between the edge, the plate and the arc of radius r about the centres' circle, turned
/// from `m1` to `m2`.
fn swing_tool(p: Point3, n: Vec3, m1: Vec3, m2: Vec3, r: f64) -> Result<Brep> {
    use crate::profile::{NamedSegment, Profile, ProfileLoop, Segment};
    let o = p - n * r;
    let seg = |segment, name: &str| NamedSegment::new(segment, name);
    let meridian = Profile {
        loops: vec![ProfileLoop {
            segments: vec![
                seg(
                    Segment::Arc {
                        center: Vec2::new(r, 0.0),
                        radius: r,
                        start: std::f64::consts::PI,
                        sweep: -std::f64::consts::FRAC_PI_2,
                    },
                    "patch",
                ),
                seg(
                    Segment::Line {
                        a: Vec2::new(r, r),
                        b: Vec2::new(0.0, r),
                    },
                    "plate",
                ),
                seg(
                    Segment::Line {
                        a: Vec2::new(0.0, r),
                        b: Vec2::new(0.0, 0.0),
                    },
                    "axis",
                ),
            ],
        }],
    };
    let sketch = crate::math::Frame::new(o, m1.cross(n), m1)?;
    let turn = m1.dot(m2).clamp(-1.0, 1.0).acos();
    let axis = if m1.cross(m2).dot(n) > 0.0 { n } else { -n };
    crate::sweep::revolve(&meridian, &sketch, o, axis, turn, MARK)
}

/// The corners in `picked` where a fillet of `radius` runs round a smaller round bent the same way,
/// each end of the round meeting a piece along a flat wall or a cylindrical one tangent to it.
/// `Err` names a corner of that kind that cannot be built.
pub(super) fn swallowed(body: &Brep, picked: &[Picked], radius: f64) -> Result<Vec<Swallowed>> {
    let mut out = Vec::new();
    for (ai, pk) in picked.iter().enumerate() {
        let e = body.edge(pk.edge);
        let Some(Curve::Circle(circle)) = &e.curve else {
            continue;
        };
        if e.start == e.end {
            continue;
        }
        // One face a plane square to the circle's axis, the other a cylinder or cone: the round of
        // a plate's corner.
        let axis = circle.frame.z;
        let (mut plate, mut round) = (None, None);
        for &f in &pk.faces {
            match &body.face(f).surface {
                Surface::Plane(p) if p.frame.z.cross(axis).norm() <= tol::ANGULAR => {
                    plate = Some(f)
                }
                Surface::Cylinder(c)
                    if c.frame.z.cross(axis).norm() <= tol::ANGULAR
                        && (c.radius - circle.radius).abs() <= tol::LINEAR =>
                {
                    round = Some(f)
                }
                Surface::Cone(c) if c.frame.z.cross(axis).norm() <= tol::ANGULAR => round = Some(f),
                _ => {}
            }
        }
        let (Some(plate), Some(round)) = (plate, round) else {
            continue;
        };
        let Some(convex) = run::convex(body, pk.coedges[0]) else {
            continue;
        };
        // A round bent the other way from the edge (a pocket's corner under its rim, a boss's
        // corner above its base) leaves the ball room to roll round it.
        let at = body.vertex(e.start).point;
        let radial_at =
            |p: Point3| (p - circle.frame.origin) - axis * (p - circle.frame.origin).dot(axis);
        if (outward(body, round, at).dot(radial_at(at)) > 0.0) != convex {
            continue;
        }
        let side = if convex { 1.0 } else { -1.0 };
        let n_plate = outward(body, plate, at);
        // With draft α the ball touches the wall r(1−sin α) below the plate.
        // Its centre projects onto the plate r cos α/(1+sin α) in from the rim.
        // Only when that setback exceeds the rim radius is the corner swallowed.
        let conical = matches!(body.face(round).surface, Surface::Cone(_));
        let sin = if conical {
            outward(body, round, at).dot(n_plate)
        } else {
            0.0
        };
        let cos = (1.0 - sin * sin).max(0.0).sqrt();
        if cos <= tol::ANGULAR {
            continue;
        }
        let setback = radius * cos / (1.0 + sin);
        if circle.radius >= setback - tol::LINEAR {
            continue;
        }
        let contact = circle.radius + setback * sin;
        if contact <= tol::LINEAR {
            return unsupported("a fillet reaching the apex of a drafted corner");
        }
        // The plate's plane, in which the walls are lines and circles.
        let frame = crate::math::Frame::from_axis(at, n_plate)?;
        let flat = |p: Point3| {
            let l = frame.to_local(p);
            Vec2::new(l.x, l.y)
        };
        let flat_dir = |d: Vec3| Vec2::new(d.dot(frame.x), d.dot(frame.y));
        // The piece on the plate at each end, and its wall, tangent to the round there.
        let mut ends = Vec::with_capacity(2);
        let mut walls = Vec::with_capacity(2);
        for v in [e.start, e.end] {
            let beside: Vec<&Picked> = picked
                .iter()
                .filter(|q| q.edge != pk.edge)
                .filter(|q| {
                    let x = body.edge(q.edge);
                    x.start == v || x.end == v
                })
                .collect();
            let [next] = beside[..] else {
                return unsupported(
                    "a fillet runs round a round smaller than itself where it does not meet one \
                     edge on the plate at each end",
                );
            };
            let Some(&wall) = next.faces.iter().find(|&&f| f != plate) else {
                return unsupported("a fillet's edge lies on the plate twice");
            };
            if !next.faces.contains(&plate) {
                return unsupported(
                    "a fillet runs round a round smaller than itself onto an edge off the plate",
                );
            }
            let p = body.vertex(v).point;
            let n = outward(body, wall, p);
            let shape = match (&body.edge(next.edge).curve, &body.face(wall).surface) {
                (Some(Curve::Line(_)), Surface::Plane(_)) => Wall::Line {
                    p: flat(p),
                    n: flat_dir(n) * (1.0 / cos),
                },
                (Some(Curve::Circle(_)), Surface::Cylinder(c))
                    if !conical && c.frame.z.cross(n_plate).norm() <= tol::ANGULAR =>
                {
                    let centre = flat(c.frame.origin);
                    let radial = flat(p) - centre;
                    Wall::Circle {
                        centre,
                        radius: c.radius,
                        out: if flat_dir(n).dot(radial) > 0.0 {
                            1.0
                        } else {
                            -1.0
                        },
                    }
                }
                _ => {
                    return unsupported(
                        "a fillet runs round a round smaller than itself next to a wall that is \
                         neither flat nor a cylinder square to the plate",
                    );
                }
            };
            // The wall is tangent to the round where they meet.
            if (n - outward(body, round, p)).norm() > tol::ANGULAR {
                return unsupported(
                    "a fillet runs round a round smaller than itself whose walls are not tangent to \
                     it",
                );
            }
            ends.push((next.edge, v, wall));
            walls.push(shape);
        }
        // From the wall contact plane to the plate.
        let lift = n_plate * (side * radius * (1.0 - sin));
        let round_centre = flat(circle.frame.origin);
        let Some(c2) = crossing(
            walls[0].offset(side * setback),
            walls[1].offset(side * setback),
            round_centre,
        ) else {
            return unsupported("a fillet's corner whose walls never come within its radius");
        };
        let t = frame.to_world(Vec3::new(c2.x, c2.y, 0.0));
        let c = t - lift;
        // The base: round the round between its walls' tangents, and along each cylindrical wall
        // to where it is nearest the corner centre.
        let low = |p: Point3| p - lift + radial_at(p) * (setback * sin / circle.radius);
        let (a1, a2) = (
            low(body.vertex(e.start).point),
            low(body.vertex(e.end).point),
        );
        let on_axis = |o: Point3, d: Vec3, p: Point3| o + d * (p - o).dot(d);
        let mut arcs = Vec::new();
        let mut base_ends = [a1, a2];
        for k in 0..2 {
            let (_, _, wall) = ends[k];
            let Surface::Cylinder(cyl) = &body.face(wall).surface else {
                continue;
            };
            let o = on_axis(cyl.frame.origin, cyl.frame.z, c);
            let Some(dir) = (c - o).unit() else {
                return unsupported("a fillet's corner centred on its wall's axis");
            };
            let foot = o + dir * cyl.radius;
            let a = [a1, a2][k];
            base_ends[k] = foot;
            let arc = if k == 0 {
                BaseArc {
                    centre: o,
                    from: foot,
                    to: a,
                    face: wall,
                }
            } else {
                BaseArc {
                    centre: o,
                    from: a,
                    to: foot,
                    face: wall,
                }
            };
            arcs.push((k, arc));
        }
        let mut base = Vec::new();
        if let Some(pos) = arcs.iter().position(|(k, _)| *k == 0) {
            base.push(arcs.remove(pos).1);
        }
        base.push(BaseArc {
            centre: circle.frame.origin - lift,
            from: a1,
            to: a2,
            face: round,
        });
        if let Some(pos) = arcs.iter().position(|(k, _)| *k == 1) {
            base.push(arcs.remove(pos).1);
        }
        // Carry the contact arc up the generators to the plate. This affine
        // map also carries the rational arc's middle control point.
        let top = |p: Point3| p + lift - radial_at(p) * (setback * sin / contact);
        let mut clips = Vec::with_capacity(2);
        for (k, (edge, v, _)) in ends.iter().enumerate() {
            let Some(m) = (top(base_ends[k]) - base_ends[k])
                .cross(base_ends[k] - t)
                .unit()
            else {
                return unsupported("a fillet's corner whose base touches its axis");
            };
            let x = body.edge(*edge);
            let mid = x.curve.as_ref().map_or(body.vertex(x.end).point, |cv| {
                cv.eval(0.5 * (x.range.0 + x.range.1))
            });
            let far = if (mid - body.vertex(*v).point).norm() > tol::LINEAR {
                mid
            } else {
                body.vertex(if x.start == *v { x.end } else { x.start })
                    .point
            };
            let keep = if (far - t).dot(m) >= 0.0 { m } else { -m };
            clips.push(Clip::Plane { origin: t, keep });
        }
        let tool = corner_tool(body, plate, &base, t, top, ((1.0 + sin) * 0.5).sqrt(), side)?;
        out.push(Swallowed {
            arc: Some(ai),
            ends: [
                (ends[0].0, ends[0].1, clips[0]),
                (ends[1].0, ends[1].1, clips[1]),
            ],
            plate,
            tool,
        });
    }
    Ok(out)
}

/// One face of the corner tool: its surface, which way is out of the tool, its name, and its loop as
/// edges walked one way (`true` along the edge's parameter), each with its pcurve.
pub(super) struct ToolFace {
    pub surface: Surface,
    /// Out of the solid, at `at`.
    pub out: Vec3,
    pub at: Point3,
    pub names: BTreeSet<FaceName>,
    /// The loop's edges, each with whether it runs along the loop and its pcurve if not projected.
    pub walk: Vec<(EdgeId, bool, Option<PCurve>)>,
}

fn mark(name: &str) -> BTreeSet<FaceName> {
    BTreeSet::from([FaceName::new(MARK, name)])
}

fn corner_tool(
    body: &Brep,
    plate: FaceId,
    base: &[BaseArc],
    t: Point3,
    top: impl Fn(Point3) -> Point3,
    s: f64,
    side: f64,
) -> Result<Brep> {
    let n_plate = outward(body, plate, t);
    let n = base.len();
    // The base as one rational quadratic, one span to each arc.
    let mut row: Vec<(Point3, f64)> = vec![(base[0].from, 1.0)];
    for arc in base {
        let Some((mid, w)) = arc_middle(arc.centre, arc.from, arc.to) else {
            return unsupported("a fillet's corner base that turns by a half turn");
        };
        row.push((mid, w));
        row.push((arc.to, 1.0));
    }
    let mut knots_u = vec![0.0; 3];
    for k in 1..n {
        knots_u.extend([k as f64, k as f64]);
    }
    knots_u.extend([n as f64; 3]);
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let mut ctrl = Vec::with_capacity(3 * row.len());
    let mut weights = Vec::with_capacity(3 * row.len());
    for &(q, wu) in &row {
        for (j, p) in [q, top(q), t].into_iter().enumerate() {
            ctrl.push(p);
            weights.push(wu * if j == 1 { s } else { 1.0 });
        }
    }
    let patch = NurbsSurface::new(
        (2, 2),
        (knots_u, knots.clone()),
        (row.len(), 3),
        ctrl,
        Some(weights),
    )?;
    let quad = |pts: [Point3; 3], wm: f64| {
        NurbsCurve::new(2, knots.clone(), pts.to_vec(), Some(vec![1.0, wm, 1.0]))
            .map(|c| Curve::Nurbs(Box::new(c)))
    };

    let mut tool = Brep::new();
    let base_pts: Vec<Point3> = std::iter::once(base[0].from)
        .chain(base.iter().map(|a| a.to))
        .collect();
    let vb: Vec<VertexId> = base_pts.iter().map(|&p| tool.add_vertex(p)).collect();
    let vtop: Vec<VertexId> = base_pts.iter().map(|&p| tool.add_vertex(top(p))).collect();
    let vt = tool.add_vertex(t);
    let mut lows = Vec::with_capacity(n);
    let mut tops = Vec::with_capacity(n);
    for (k, arc) in base.iter().enumerate() {
        let (mid, w) = arc_middle(arc.centre, arc.from, arc.to).expect("checked above");
        lows.push(tool.add_edge(
            quad([arc.from, mid, arc.to], w)?,
            (0.0, 1.0),
            vb[k],
            vb[k + 1],
        ));
        tops.push(tool.add_edge(
            quad([top(arc.from), top(mid), top(arc.to)], w)?,
            (0.0, 1.0),
            vtop[k],
            vtop[k + 1],
        ));
    }
    let (b0, bn) = (base_pts[0], base_pts[n]);
    let side1 = tool.add_edge(quad([b0, top(b0), t], s)?, (0.0, 1.0), vb[0], vt);
    let side2 = tool.add_edge(quad([bn, top(bn), t], s)?, (0.0, 1.0), vb[n], vt);
    let pole = tool.add_degenerate_edge(vt, (0.0, 1.0));
    let line =
        |tool: &mut Brep, p: Point3, q: Point3, vp: VertexId, vq: VertexId| -> Result<EdgeId> {
            let Some((l, len)) = Line::through(p, q) else {
                return unsupported("a fillet's corner with no room between its contacts");
            };
            Ok(tool.add_edge(Curve::Line(l), (0.0, len), vp, vq))
        };
    let mut ups = Vec::with_capacity(n + 1);
    for k in 0..=n {
        ups.push(line(
            &mut tool,
            base_pts[k],
            top(base_pts[k]),
            vb[k],
            vtop[k],
        )?);
    }
    let flat1 = line(&mut tool, t, top(b0), vt, vtop[0])?;
    let flat2 = line(&mut tool, t, top(bn), vt, vtop[n])?;

    let affine = |o: (f64, f64), d: (f64, f64)| {
        Some(PCurve::Affine {
            origin: Vec2::new(o.0, o.1),
            dir: Vec2::new(d.0, d.1),
        })
    };
    let plane_through = |p: Point3, nrm: Vec3| -> Result<Surface> {
        let frame = crate::math::Frame::from_axis(p, nrm)?;
        Ok(Surface::Plane(crate::geom::Plane { frame }))
    };
    let ends = [b0, bn];
    let trim_out = |k: usize| -> Result<Vec3> {
        let m = (top(ends[k]) - ends[k]).cross(ends[k] - t).unit_or_zero();
        // Out of the tool is towards the piece beside it, away from the other end.
        Ok(if (ends[1 - k] - t).dot(m) <= 0.0 {
            m
        } else {
            -m
        })
    };
    let c = t - n_plate * (top(b0) - b0).dot(n_plate);
    let toward_c = |p: Point3| (c - p).unit_or_zero();
    let mid_patch = patch.eval(0.5 * n as f64, 0.5);
    let index = |f: FaceId| {
        body.face_ids()
            .position(|g| g == f)
            .expect("a face of the body")
    };
    let mut walk = Vec::with_capacity(n + 3);
    for (k, &e) in lows.iter().enumerate() {
        walk.push((e, true, affine((k as f64, 0.0), (1.0, 0.0))));
    }
    walk.push((side2, true, affine((n as f64, 0.0), (0.0, 1.0))));
    walk.push((pole, true, affine((n as f64, 1.0), (-(n as f64), 0.0))));
    walk.push((side1, false, affine((0.0, 0.0), (0.0, 1.0))));
    let mut faces = vec![ToolFace {
        surface: Surface::Nurbs(Box::new(patch)),
        out: toward_c(mid_patch),
        at: mid_patch,
        names: mark("patch"),
        walk,
    }];
    for (k, arc) in base.iter().enumerate() {
        let (mid, _) = arc_middle(arc.centre, arc.from, arc.to).expect("checked above");
        let mid_arc =
            arc.centre + (mid - arc.centre).unit_or_zero() * (arc.from - arc.centre).norm();
        faces.push(ToolFace {
            surface: body.face(arc.face).surface.clone(),
            out: outward(body, arc.face, mid_arc) * side,
            at: (mid_arc + top(mid_arc)) * 0.5,
            names: mark(&format!("face_{}", index(arc.face))),
            walk: vec![
                (lows[k], true, None),
                (ups[k + 1], true, None),
                (tops[k], false, None),
                (ups[k], false, None),
            ],
        });
    }
    let mut top_walk: Vec<(EdgeId, bool, Option<PCurve>)> =
        tops.iter().map(|&e| (e, true, None)).collect();
    top_walk.push((flat2, false, None));
    top_walk.push((flat1, true, None));
    let centroid = base_pts
        .iter()
        .fold(t, |acc, &p| acc + (top(p) - t) / (n as f64 + 2.0));
    faces.push(ToolFace {
        surface: body.face(plate).surface.clone(),
        out: n_plate * side,
        at: centroid,
        names: mark("plate"),
        walk: top_walk,
    });
    faces.push(ToolFace {
        surface: plane_through(t, trim_out(0)?)?,
        out: trim_out(0)?,
        at: (b0 + top(b0) + t) / 3.0,
        names: BTreeSet::new(),
        walk: vec![
            (side1, false, None),
            (ups[0], true, None),
            (flat1, false, None),
        ],
    });
    faces.push(ToolFace {
        surface: plane_through(t, trim_out(1)?)?,
        out: trim_out(1)?,
        at: (bn + top(bn) + t) / 3.0,
        names: BTreeSet::new(),
        walk: vec![
            (side2, true, None),
            (flat2, true, None),
            (ups[n], false, None),
        ],
    });
    assemble(tool, faces, "a fillet's corner tool")
}

/// `tool`'s vertices and edges closed into one solid by `faces`, each loop turned to run
/// anticlockwise about its face's outward normal; `what` names it in an error.
pub(super) fn assemble(mut tool: Brep, faces: Vec<ToolFace>, what: &str) -> Result<Brep> {
    let mut ids = Vec::with_capacity(faces.len());
    for f in faces {
        let uv = f.surface.project(f.at);
        let natural = f.surface.normal(uv.x, uv.y);
        let reversed = natural.dot(f.out) < 0.0;
        // The loop runs with the tool on its left seen from outside: anticlockwise about `out`.
        let mut walk = f.walk;
        if newell(&tool, &walk).dot(f.out) < 0.0 {
            walk.reverse();
            for w in &mut walk {
                w.1 = !w.1;
            }
        }
        let id = tool.add_face(f.surface.clone(), reversed, f.names);
        let mut specs = Vec::with_capacity(walk.len());
        // Where the last coedge ended: each seed continues from it, so a loop across a periodic
        // surface's seam keeps one image of its parameters all the way round.
        let mut last: Option<Vec2> = None;
        for (e, along, pcurve) in walk {
            let x = tool.edge(e);
            let pcurve = match pcurve {
                Some(p) => p,
                None => {
                    let (t0, t1) = if along {
                        x.range
                    } else {
                        (x.range.1, x.range.0)
                    };
                    let at = |tt: f64| {
                        x.curve
                            .as_ref()
                            .map_or(tool.vertex(x.start).point, |cv| cv.eval(tt))
                    };
                    let seed = near(&f.surface, f.surface.project(at(t0)), last);
                    let mut uv = seed;
                    for k in 1..=16 {
                        let p = at(t0 + (t1 - t0) * k as f64 / 16.0);
                        uv = near(&f.surface, f.surface.project(p), Some(uv));
                    }
                    last = Some(uv);
                    PCurve::Projected { seed }
                }
            };
            specs.push(CoedgeSpec {
                edge: e,
                reversed: !along,
                pcurve,
            });
        }
        tool.add_loop(id, specs);
        ids.push(id);
    }
    let shell = tool.add_shell(ids);
    tool.add_solid(vec![shell]);
    let problems = check::check(&tool);
    if let Some(p) = problems.first() {
        return Err(Error::Numerical(format!("{what} does not check: {p}")));
    }
    Ok(tool)
}

/// The Newell normal of a loop walked through its edges' sample points: anticlockwise about it.
fn newell(tool: &Brep, walk: &[(EdgeId, bool, Option<PCurve>)]) -> Vec3 {
    let mut pts = Vec::new();
    for &(e, along, _) in walk {
        let x = tool.edge(e);
        let Some(c) = &x.curve else {
            pts.push(tool.vertex(x.start).point);
            continue;
        };
        for i in 0..8 {
            let s = i as f64 / 8.0;
            let s = if along { s } else { 1.0 - s };
            pts.push(c.eval(x.range.0 + (x.range.1 - x.range.0) * s));
        }
    }
    let mut n = Vec3::ZERO;
    for i in 0..pts.len() {
        let (p, q) = (pts[i], pts[(i + 1) % pts.len()]);
        n += p.cross(q);
    }
    n
}
