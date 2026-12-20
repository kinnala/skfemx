//! The fillet of a prism's whole top loop built outright.
//!
//! The prism's top is a plane face `T` with one loop, and every face across that loop is a wall
//! square to it: a plane through each straight edge, a cylinder about each circular arc's axis.
//! The loop is smooth (each edge leaves its vertex along the direction the one before arrives)
//! and every arc turns about a centre inside the top, so the top is convex. Rounding the loop by
//! `r` leaves:
//!
//! - the top, its loop the curve parallel to the old one `r` inside it: each line moved in by `r`,
//!   each arc about the same centre with its radius less `r`;
//! - each wall cut down by `r`, its top edge the old one moved down the wall by `r`;
//! - along each line, the cylinder of radius `r` about the line `r` in from the wall and `r` below
//!   the top; about each arc, the torus about the arc's axis whose tube of radius `r` runs round
//!   the circle `r` in from the wall and `r` below the top.
//!
//! A ball of radius `r` touching both the top and a wall square to it has its centre `r` from
//! each, so on the line or circle parallel to the edge `r` inside and `r` down, and the ball's
//! surface sweeps out the cylinder or the torus about that spine; it touches the top on the
//! spine's image in the top and the wall on its image on the wall (J. R. Rossignac and A. A. G.
//! Requicha, "Constant-radius blending in solid modelling", Computers in Mechanical Engineering 3,
//! 1984, pp. 65–73). Where two edges meet, smoothly, the two spines continue each other with the
//! same direction, and the two pieces share their end section: the quarter circle about the
//! spines' common point in the plane square to that direction.
//!
//! The curve parallel to the top's loop `r` inside it is the loop the rounds leave on the top. A
//! convex loop each of whose arcs has a radius greater than `r` has curvature at most `1/r` (a
//! line's is zero), so a disc of radius `r` rolls freely inside it (W. Blaschke, Kreis und Kugel,
//! 1916, §24; D. Koutroufiotis, "On Blaschke's rolling theorems", Archiv der Mathematik 23, 1972,
//! pp. 655–660): the parallel curve is the boundary of the top eroded by that disc, each line
//! moved in keeps its length, and each arc keeps its sweep with its radius less `r`, positive.
//! Every wall deeper than `r` keeps its bottom edge, and its two upright edges keep a length.
//!
//! Every new edge lies on its faces' parameter lines, so each parameter curve is exact and straight
//! but for the top's arcs: a contact on a cylinder or a torus runs along `u` or `v` at a fixed other
//! parameter, the end section runs along the cylinder's `u` or the torus's `v`, and a wall's cut
//! edge and shortened uprights run along its own parameters. Nothing projects them later.
//!
//! The result is held to the checker, as the general fillet's is: in full, or where the body is
//! the right prism on its top and every part of the result is well apart from those it does not
//! meet ([`Convex`]), in all but the search for faces passing through each other, which then has
//! nothing to find. A loop whose every corner is an arc tighter than `r`, which the ball cannot
//! follow, is built as the general fillet builds it by [`swallowed`]. Anything the construction
//! does not cover, or a result the checker refuses, is left to the general fillet.

use crate::hash::HashMap;
use std::collections::BTreeSet;
use std::f64::consts::FRAC_PI_2;

use super::Picked;
use crate::{
    check,
    geom::{Circle, Curve, Line, Surface, Torus},
    geom::{Cylinder as CylinderSurface, Plane},
    math::{Frame, Point3, Vec2, Vec3},
    tol,
    topo::{Brep, CoedgeId, CoedgeSpec, EdgeId, FaceId, FaceName, PCurve, VertexId},
};

/// How far two directions that must agree may differ: far inside what float rounding of a
/// profile's points leaves, far below [`tol::TANGENT`], which the tangent chain allows.
pub(super) const SAME: f64 = 1e-11;

#[cfg(test)]
thread_local! {
    /// Sends this thread's fillets the general way, so tests can hold the closed form to it.
    static OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// How many fillets this thread has built outright.
    static BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many of those were shown free of faces passing through each other.
    static UNSEARCHED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn set_off(off: bool) {
    OFF.set(off);
}

#[cfg(test)]
pub(super) fn built() -> usize {
    BUILT.get()
}

#[cfg(test)]
pub(super) fn unsearched() -> usize {
    UNSEARCHED.get()
}

#[cfg(test)]
pub(super) mod tests;

mod swallowed;

pub(super) fn off() -> bool {
    #[cfg(test)]
    {
        OFF.get()
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// One edge of the top's loop, run the way the top's loop runs it.
#[derive(Clone, Copy)]
enum Seg {
    /// From the loop's vertex before it, along unit `t`, `len` long.
    Line { t: Vec3, len: f64 },
    /// Counter-clockwise about the top's outward normal round `centre`, of `radius`, through
    /// `sweep`.
    Arc {
        centre: Point3,
        radius: f64,
        sweep: f64,
    },
}

/// A prism's top loop as [`top_loop`] reads it: the body, its top face and the top's plane and
/// outward normal, the loop's coedges, their start vertices, edges and walls, the direction
/// along the loop at each vertex, and each vertex's upright and its foot.
struct Loop<'a> {
    body: &'a Brep,
    /// The body's solid's outer shell, by index.
    outer: usize,
    top: FaceId,
    top_frame: Frame,
    n: Vec3,
    cs: &'a [CoedgeId],
    vs: &'a [VertexId],
    segs: &'a [Seg],
    walls: &'a [Wall],
    dirs: &'a [Vec3],
    uprights: &'a [EdgeId],
    feet: &'a [(VertexId, Point3)],
}

/// The face across one edge of the top's loop.
struct Wall {
    face: FaceId,
    /// The coedges of the wall's loop in its order from the top edge's: the top edge, down the
    /// upright at that edge's start in the top's loop, the bottom, and up the upright at its end.
    loop_: [CoedgeId; 4],
}

/// Whether `x` is a number greater than `floor`: false for NaN.
pub(super) fn exceeds(x: f64, floor: f64) -> bool {
    x > floor
}

/// The surface the plane face `f` lies on, and its outward unit normal.
pub(super) fn plane(b: &Brep, f: FaceId) -> Option<(Frame, Vec3)> {
    let face = b.face(f);
    let Surface::Plane(p) = &face.surface else {
        return None;
    };
    let n = if face.reversed { -p.frame.z } else { p.frame.z };
    Some((p.frame, n))
}

/// The straight parameter curve of the line from `origin` along `dir` on the plane of `frame`.
pub(super) fn on_plane(frame: &Frame, origin: Point3, dir: Vec3) -> PCurve {
    let l = frame.to_local(origin);
    PCurve::Affine {
        origin: Vec2::new(l.x, l.y),
        dir: Vec2::new(dir.dot(frame.x), dir.dot(frame.y)),
    }
}

/// The straight parameter curve `(u, v) + t·(du, dv)`.
pub(super) fn affine(u: f64, v: f64, du: f64, dv: f64) -> PCurve {
    PCurve::Affine {
        origin: Vec2::new(u, v),
        dir: Vec2::new(du, dv),
    }
}

pub(super) fn spec(edge: EdgeId, reversed: bool, pcurve: PCurve) -> CoedgeSpec {
    CoedgeSpec {
        edge,
        reversed,
        pcurve,
    }
}

/// A line edge from `a` to `b` by arc length.
pub(super) fn line(
    out: &mut Brep,
    a: (VertexId, Point3),
    b: (VertexId, Point3),
) -> Option<(EdgeId, Line)> {
    let len = a.1.dist(b.1);
    let dir = (b.1 - a.1).unit()?;
    let l = Line { origin: a.1, dir };
    Some((
        out.add_edge(Curve::Line(l.clone()), (0.0, len), a.0, b.0),
        l,
    ))
}

/// `body` with the whole loop of its top face rounded by `radius`, as [`super::blend`] rounds it,
/// built outright: `picked` are the loop's edges, piece `i` named `names[i]`. `None` wherever the
/// body is not such a prism, or the checker refuses what is built.
pub(super) fn top_loop(
    body: &Brep,
    picked: &[Picked],
    radius: f64,
    names: &[BTreeSet<FaceName>],
) -> Option<Brep> {
    if off() || picked.len() < 2 || body.has_tolerances() || !exceeds(radius, tol::LINEAR) {
        return None;
    }
    let r = radius;
    let mut solids = body.solid_ids();
    let (Some(solid), None) = (solids.next(), solids.next()) else {
        return None;
    };
    let [shell] = body.solid(solid).shells[..] else {
        return None;
    };
    // The top: the face every picked edge lies on, a plane of one loop of exactly those edges.
    let picked_edges: BTreeSet<EdgeId> = picked.iter().map(|pk| pk.edge).collect();
    if picked_edges.len() != picked.len() {
        return None;
    }
    let top = picked[0]
        .faces
        .into_iter()
        .find(|&f| picked.iter().all(|pk| pk.faces.contains(&f)))?;
    let [top_loop] = body.face(top).loops[..] else {
        return None;
    };
    let cs: Vec<CoedgeId> = body.lp(top_loop).coedges.clone();
    let n_seg = cs.len();
    if n_seg != picked.len()
        || cs
            .iter()
            .any(|&c| !picked_edges.contains(&body.coedge(c).edge))
    {
        return None;
    }
    let (top_frame, n) = plane(body, top)?;
    let o = top_frame.origin;
    let in_top = |p: Point3| (p - o).dot(n).abs() <= tol::LINEAR;

    // Each edge, its start vertex, and its wall.
    let vs: Vec<VertexId> = cs.iter().map(|&c| body.coedge_start(c)).collect();
    if vs.iter().collect::<BTreeSet<_>>().len() != n_seg {
        return None;
    }
    let pt = |k: usize| body.vertex(vs[k % n_seg]).point;
    let mut segs: Vec<Seg> = Vec::with_capacity(n_seg);
    let mut walls: Vec<Wall> = Vec::with_capacity(n_seg);
    // Each edge's direction where it leaves its start and where it reaches its end.
    let mut tangents: Vec<[Vec3; 2]> = Vec::with_capacity(n_seg);
    let mut tight = false;
    for (k, &c) in cs.iter().enumerate() {
        let co = body.coedge(c);
        let edge = body.edge(co.edge);
        let (p, q) = (pt(k), pt(k + 1));
        if !in_top(p) || !in_top(q) {
            return None;
        }
        let uses = body.edge_uses(co.edge);
        let [x, y] = uses[..] else { return None };
        let other = if x == c { y } else { x };
        let wf = body.coedge_face(other);
        if wf == top || body.face(wf).shell != Some(shell) {
            return None;
        }
        let wface = body.face(wf);
        let [wl] = wface.loops[..] else { return None };
        let wcs = &body.lp(wl).coedges;
        let [_, _, _, _] = wcs[..] else { return None };
        let j = wcs.iter().position(|&w| w == other)?;
        let loop_ = [0, 1, 2, 3].map(|i| wcs[(j + i) % 4]);
        walls.push(Wall { face: wf, loop_ });
        match edge.curve.as_ref()? {
            Curve::Line(_) => {
                let len = p.dist(q);
                let t = (q - p).unit()?;
                // The wall: a plane through the line, facing straight out of the top.
                let (wframe, wn) = plane(body, wf)?;
                let out_of_top = t.cross(n);
                if (wn - out_of_top).norm() > SAME
                    || (p - wframe.origin).dot(wn).abs() > tol::LINEAR
                {
                    return None;
                }
                segs.push(Seg::Line { t, len });
                tangents.push([t, t]);
            }
            Curve::Circle(circle) => {
                let centre = circle.frame.origin;
                let rho = circle.radius;
                // Counter-clockwise about the top's outward normal: the centre is inside the top.
                let up = circle.frame.z.dot(n);
                if circle.frame.z.cross(n).norm() > SAME || !in_top(centre) {
                    return None;
                }
                if (up > 0.0) == co.reversed {
                    return None;
                }
                // An arc no wider than the ball: the ball cannot follow it ([`swallowed`]).
                if !exceeds(rho - r, 10.0 * tol::LINEAR) {
                    tight = true;
                }
                let sweep = edge.range.1 - edge.range.0;
                if !(sweep > 0.0 && sweep < std::f64::consts::TAU) {
                    return None;
                }
                // The wall: the cylinder about the arc's axis through it, facing away from it.
                let Surface::Cylinder(cy) = &wface.surface else {
                    return None;
                };
                let off_axis = (centre - cy.frame.origin).cross(cy.frame.z).norm();
                if wface.reversed
                    || cy.frame.z.cross(n).norm() > SAME
                    || off_axis > tol::LINEAR
                    || (cy.radius - rho).abs() > tol::LINEAR
                {
                    return None;
                }
                let leave = n.cross(p - centre).unit()?;
                let arrive = n.cross(q - centre).unit()?;
                segs.push(Seg::Arc {
                    centre,
                    radius: rho,
                    sweep,
                });
                tangents.push([leave, arrive]);
            }
            _ => return None,
        }
    }
    // The loop is smooth, and no two edges in a row lie on one wall, which would merge.
    let mut dirs: Vec<Vec3> = Vec::with_capacity(n_seg);
    for k in 0..n_seg {
        let before = (k + n_seg - 1) % n_seg;
        let (a, b) = (tangents[before][1], tangents[k][0]);
        if a.dot(b) <= 0.0 || a.cross(b).norm() > SAME {
            return None;
        }
        let same_wall = match (segs[before], segs[k]) {
            (Seg::Line { .. }, Seg::Line { .. }) => true,
            (
                Seg::Arc {
                    centre: c0,
                    radius: r0,
                    ..
                },
                Seg::Arc {
                    centre: c1,
                    radius: r1,
                    ..
                },
            ) => c0.dist(c1) <= tol::LINEAR && (r0 - r1).abs() <= tol::LINEAR,
            _ => false,
        };
        if same_wall {
            return None;
        }
        // A line's own direction where there is one, so a line's two ends see one direction.
        dirs.push(match (segs[before], segs[k]) {
            (_, Seg::Line { t, .. }) | (Seg::Line { t, .. }, _) => t,
            _ => b,
        });
    }
    // Each vertex is where its two edges and one upright meet, the upright straight down the
    // walls, deeper than the radius; each wall's bottom stays below where the round reaches.
    let mut at_vertex: HashMap<VertexId, usize> = HashMap::default();
    for e in body.edge_ids() {
        let x = body.edge(e);
        for v in [x.start, x.end] {
            *at_vertex.entry(v).or_default() += 1;
        }
    }
    let mut uprights: Vec<EdgeId> = Vec::with_capacity(n_seg);
    let mut feet: Vec<(VertexId, Point3)> = Vec::with_capacity(n_seg);
    let mut depths: Vec<f64> = Vec::with_capacity(n_seg);
    for k in 0..n_seg {
        if at_vertex.get(&vs[k]) != Some(&3) {
            return None;
        }
        let before = (k + n_seg - 1) % n_seg;
        let down = walls[k].loop_[1];
        let up = walls[before].loop_[3];
        let e = body.coedge(down).edge;
        if body.coedge(up).edge != e || body.coedge_start(down) != vs[k] {
            return None;
        }
        let foot = body.coedge_end(down);
        let (p, f) = (pt(k), body.vertex(foot).point);
        let Some(Curve::Line(l)) = body.edge(e).curve.as_ref() else {
            return None;
        };
        let depth = (p - f).dot(n);
        if l.dir.cross(n).norm() > SAME || (f - p + n * depth).norm() > tol::LINEAR {
            return None;
        }
        if !exceeds(depth - r, 10.0 * tol::LINEAR) {
            return None;
        }
        uprights.push(e);
        feet.push((foot, f));
        depths.push(depth);
    }
    for (k, wall) in walls.iter().enumerate() {
        let bottom = body.coedge(wall.loop_[2]).edge;
        let depth_ok = |p: Point3| (pt(0) - p).dot(n) > r + 10.0 * tol::LINEAR;
        let x = body.edge(bottom);
        let (a, b) = (body.vertex(x.start).point, body.vertex(x.end).point);
        let level = (a - b).dot(n).abs() <= tol::LINEAR;
        let fine = match (segs[k], x.curve.as_ref()) {
            // A straight bottom between two feet below the round lies wholly below it.
            (Seg::Line { .. }, Some(Curve::Line(_))) => depth_ok(a) && depth_ok(b),
            // A circle about the wall's axis, square to it, lies at one depth.
            (Seg::Arc { centre, radius, .. }, Some(Curve::Circle(c))) => {
                c.frame.z.cross(n).norm() <= SAME
                    && (c.frame.origin - centre).cross(n).norm() <= tol::LINEAR
                    && (c.radius - radius).abs() <= tol::LINEAR
                    && level
                    && depth_ok(a)
            }
            _ => false,
        };
        if !fine {
            return None;
        }
    }
    if tight {
        let read = Loop {
            body,
            outer: body.solid(solid).outer,
            top,
            top_frame,
            n,
            cs: &cs,
            vs: &vs,
            segs: &segs,
            walls: &walls,
            dirs: &dirs,
            uprights: &uprights,
            feet: &feet,
        };
        return swallowed::top_loop(&read, picked, r, names);
    }
    let corners_2d: Vec<Vec2> = (0..n_seg)
        .map(|k| {
            let l = top_frame.to_local(pt(k));
            Vec2::new(l.x, l.y)
        })
        .collect();
    let convex = Convex {
        top_frame: &top_frame,
        corners: &corners_2d,
        segs: &segs,
        depths: &depths,
        r,
        ccw: top_frame.z.dot(n) > 0.0,
    };
    let crossing_free = convex.holds() && bottom_closes(body, top, &walls, n);

    // Build: the body's vertices but the loop's, and where each round leaves the top and its wall.
    let mut out = Brep::new();
    let corners: BTreeSet<VertexId> = vs.iter().copied().collect();
    let mut vmap: Vec<Option<VertexId>> = vec![None; body.vertex_ids().count()];
    for v in body.vertex_ids() {
        if !corners.contains(&v) {
            vmap[v.index()] = Some(out.add_vertex(body.vertex(v).point));
        }
    }
    // Into the top square to the loop at each vertex, and where the round leaves the top and the
    // wall there.
    let into: Vec<Vec3> = dirs.iter().map(|&t| n.cross(t)).collect();
    let on_top: Vec<(VertexId, Point3)> = (0..n_seg)
        .map(|k| {
            let p = pt(k) + into[k] * r;
            (out.add_vertex(p), p)
        })
        .collect();
    let on_wall: Vec<(VertexId, Point3)> = (0..n_seg)
        .map(|k| {
            let p = pt(k) - n * r;
            (out.add_vertex(p), p)
        })
        .collect();
    let gone: BTreeSet<EdgeId> = picked_edges.iter().chain(&uprights).copied().collect();
    let mut emap: Vec<Option<EdgeId>> = vec![None; body.edge_ids().count()];
    for e in body.edge_ids() {
        if gone.contains(&e) {
            continue;
        }
        let x = body.edge(e);
        let (s, t) = (vmap[x.start.index()]?, vmap[x.end.index()]?);
        emap[e.index()] = Some(match &x.curve {
            Some(c) => out.add_edge(c.clone(), x.range, s, t),
            None => out.add_degenerate_edge(s, x.range),
        });
    }
    // The radial direction each arc starts along, and the frame of its circles.
    let arc_frame = |k: usize, origin: Point3| Frame {
        origin,
        x: -into[k],
        y: n.cross(-into[k]),
        z: n,
    };
    // Each edge's contact on the top and on its wall, from vertex `k` to vertex `k + 1`.
    let mut top_edges: Vec<EdgeId> = Vec::with_capacity(n_seg);
    let mut wall_edges: Vec<EdgeId> = Vec::with_capacity(n_seg);
    let mut wall_lines: Vec<Option<Line>> = Vec::with_capacity(n_seg);
    let mut top_lines: Vec<Option<Line>> = Vec::with_capacity(n_seg);
    for (k, seg) in segs.iter().enumerate() {
        let next = (k + 1) % n_seg;
        match *seg {
            Seg::Line { .. } => {
                let (e, l) = line(&mut out, on_top[k], on_top[next])?;
                top_edges.push(e);
                top_lines.push(Some(l));
                let (e, l) = line(&mut out, on_wall[k], on_wall[next])?;
                wall_edges.push(e);
                wall_lines.push(Some(l));
            }
            Seg::Arc {
                centre,
                radius: rho,
                sweep,
            } => {
                let top = Circle {
                    frame: arc_frame(k, centre),
                    radius: rho - r,
                };
                let wall = Circle {
                    frame: arc_frame(k, centre - n * r),
                    radius: rho,
                };
                top_edges.push(out.add_edge(
                    Curve::Circle(top),
                    (0.0, sweep),
                    on_top[k].0,
                    on_top[next].0,
                ));
                top_lines.push(None);
                wall_lines.push(None);
                wall_edges.push(out.add_edge(
                    Curve::Circle(wall),
                    (0.0, sweep),
                    on_wall[k].0,
                    on_wall[next].0,
                ));
            }
        }
    }
    // Each end section, from the top down to the wall: the quarter circle about the spine's point
    // at vertex `k`, starting along the top's normal, in the plane square to the loop there.
    let sections: Vec<EdgeId> = (0..n_seg)
        .map(|k| {
            let frame = Frame {
                origin: pt(k) + into[k] * r - n * r,
                x: n,
                y: -into[k],
                z: dirs[k],
            };
            out.add_edge(
                Curve::Circle(Circle { frame, radius: r }),
                (0.0, FRAC_PI_2),
                on_top[k].0,
                on_wall[k].0,
            )
        })
        .collect();
    // Each upright from where the round leaves the wall to its foot, the way it ran.
    let mut new_uprights: Vec<(EdgeId, Line)> = Vec::with_capacity(n_seg);
    for k in 0..n_seg {
        let downward = body.edge(uprights[k]).start == vs[k];
        let foot = (vmap[feet[k].0.index()]?, feet[k].1);
        let edge = if downward {
            line(&mut out, on_wall[k], foot)?
        } else {
            line(&mut out, foot, on_wall[k])?
        };
        new_uprights.push(edge);
    }

    // The faces, in the body's order, then the rounds in the order picked.
    let wall_of: HashMap<FaceId, usize> =
        walls.iter().enumerate().map(|(k, w)| (w.face, k)).collect();
    let mut faces: Vec<FaceId> = Vec::with_capacity(body.face_count() + n_seg);
    for f in body.face_ids() {
        let face = body.face(f);
        let nf = out.add_face(face.surface.clone(), face.reversed, face.names.clone());
        faces.push(nf);
        if f == top {
            let specs = (0..n_seg)
                .map(|k| {
                    let pcurve = match &top_lines[k] {
                        Some(l) => on_plane(&top_frame, l.origin, l.dir),
                        None => {
                            let l = top_frame.to_local(on_top[k].1);
                            PCurve::Projected {
                                seed: Vec2::new(l.x, l.y),
                            }
                        }
                    };
                    spec(top_edges[k], false, pcurve)
                })
                .collect();
            out.add_loop(nf, specs);
        } else if let Some(&k) = wall_of.get(&f) {
            let next = (k + 1) % n_seg;
            let wall = &walls[k];
            let bottom = body.coedge(wall.loop_[2]);
            let ups = [&new_uprights[k], &new_uprights[next]];
            let specs = match &face.surface {
                Surface::Plane(Plane { frame }) => {
                    let cut = wall_lines[k].as_ref()?;
                    [
                        spec(wall_edges[k], true, on_plane(frame, cut.origin, cut.dir)),
                        spec(
                            ups[0].0,
                            body.coedge(wall.loop_[1]).reversed,
                            on_plane(frame, ups[0].1.origin, ups[0].1.dir),
                        ),
                        spec(
                            emap[bottom.edge.index()]?,
                            bottom.reversed,
                            bottom.pcurve.clone(),
                        ),
                        spec(
                            ups[1].0,
                            body.coedge(wall.loop_[3]).reversed,
                            on_plane(frame, ups[1].1.origin, ups[1].1.dir),
                        ),
                    ]
                }
                Surface::Cylinder(CylinderSurface { frame, .. }) => {
                    // The wall's angle at the loop's vertices, on the branch its own parameter
                    // curves take; the cut edge turns with the top's arc, along the wall's angle
                    // or against it as the wall's axis runs with the top's normal or against it.
                    let angle_at = |c: CoedgeId, at_start: bool| {
                        let x = body.edge(body.coedge(c).edge);
                        let rev = body.coedge(c).reversed;
                        let t = if at_start != rev {
                            x.range.0
                        } else {
                            x.range.1
                        };
                        body.coedge_uvs(c, &[t])[0].x
                    };
                    let u0 = angle_at(wall.loop_[1], true);
                    let u1 = angle_at(wall.loop_[3], false);
                    let sense = frame.z.dot(n).signum();
                    let height = (on_wall[k].1 - frame.origin).dot(frame.z);
                    let upright = |u: f64, l: &Line| {
                        affine(
                            u,
                            (l.origin - frame.origin).dot(frame.z),
                            0.0,
                            l.dir.dot(frame.z),
                        )
                    };
                    [
                        spec(wall_edges[k], true, affine(u0, height, sense, 0.0)),
                        spec(
                            ups[0].0,
                            body.coedge(wall.loop_[1]).reversed,
                            upright(u0, &ups[0].1),
                        ),
                        spec(
                            emap[bottom.edge.index()]?,
                            bottom.reversed,
                            bottom.pcurve.clone(),
                        ),
                        spec(
                            ups[1].0,
                            body.coedge(wall.loop_[3]).reversed,
                            upright(u1, &ups[1].1),
                        ),
                    ]
                }
                _ => return None,
            };
            out.add_loop(nf, specs.to_vec());
        } else {
            for &lp in &face.loops {
                let specs = body
                    .lp(lp)
                    .coedges
                    .iter()
                    .map(|&c| {
                        let co = body.coedge(c);
                        Some(spec(emap[co.edge.index()]?, co.reversed, co.pcurve.clone()))
                    })
                    .collect::<Option<Vec<_>>>()?;
                out.add_loop(nf, specs);
            }
            // The face is the body's exactly: its loops' coedges in their order, on edges of the
            // same curves and ranges between vertices at the same points, with the same pcurves.
            out.share_memo(nf, body.shared_memo(f));
        }
    }
    let piece_of: HashMap<EdgeId, usize> = cs
        .iter()
        .enumerate()
        .map(|(k, &c)| (body.coedge(c).edge, k))
        .collect();
    for (i, pk) in picked.iter().enumerate() {
        let k = piece_of[&pk.edge];
        let next = (k + 1) % n_seg;
        let p = pt(k);
        // Each round faces away from its spine, out of the solid; its loop runs back along its
        // contact on the top, down the section at the edge's start, along the contact on the wall
        // and up the section at its end.
        let (surface, pcurves) = match segs[k] {
            Seg::Line { t, len } => {
                let frame = Frame {
                    origin: p + into[k] * r - n * r,
                    x: n,
                    y: -into[k],
                    z: t,
                };
                (
                    Surface::Cylinder(CylinderSurface { frame, radius: r }),
                    [
                        affine(0.0, 0.0, 0.0, 1.0),
                        affine(0.0, 0.0, 1.0, 0.0),
                        affine(FRAC_PI_2, 0.0, 0.0, 1.0),
                        affine(0.0, len, 1.0, 0.0),
                    ],
                )
            }
            Seg::Arc {
                centre,
                radius: rho,
                sweep,
            } => (
                Surface::Torus(Torus {
                    frame: arc_frame(k, centre - n * r),
                    major: rho - r,
                    minor: r,
                }),
                [
                    affine(0.0, FRAC_PI_2, 1.0, 0.0),
                    affine(0.0, FRAC_PI_2, 0.0, -1.0),
                    affine(0.0, 0.0, 1.0, 0.0),
                    affine(sweep, FRAC_PI_2, 0.0, -1.0),
                ],
            ),
        };
        let nf = out.add_face(surface, false, names[i].iter().cloned());
        let [top_pc, start_pc, wall_pc, end_pc] = pcurves;
        out.add_loop(
            nf,
            vec![
                spec(top_edges[k], true, top_pc),
                spec(sections[k], false, start_pc),
                spec(wall_edges[k], false, wall_pc),
                spec(sections[next], true, end_pc),
            ],
        );
        faces.push(nf);
    }
    let sh = out.add_shell(faces);
    out.add_solid_of(vec![sh], body.solid(solid).outer);
    out.pair_radial();
    // Where the result is shown to be a convex solid whose faces meet only along the edges and at
    // the vertices they share, well apart elsewhere ([`Convex`]), the search for faces passing
    // through each other has nothing to find; everything else is checked as for any result.
    let issues = if crossing_free {
        check::check_structure(&out)
    } else {
        check::check(&out)
    };
    if !issues.is_empty() {
        return None;
    }
    #[cfg(test)]
    {
        BUILT.set(BUILT.get() + 1);
        if crossing_free {
            UNSEARCHED.set(UNSEARCHED.get() + 1);
        }
    }
    Some(out)
}

/// Whether the body is the right prism on its top: but for the top and the walls it has one face,
/// a plane facing straight away from the top, whose one loop is the walls' bottom edges.
fn bottom_closes(body: &Brep, top: FaceId, walls: &[Wall], n: Vec3) -> bool {
    if body.face_count() != walls.len() + 2 {
        return false;
    }
    let walled: BTreeSet<FaceId> = walls.iter().map(|w| w.face).collect();
    let Some(bottom) = body.face_ids().find(|&f| f != top && !walled.contains(&f)) else {
        return false;
    };
    let Some((_, nb)) = plane(body, bottom) else {
        return false;
    };
    let [lp] = body.face(bottom).loops[..] else {
        return false;
    };
    let edges: BTreeSet<EdgeId> = body
        .lp(lp)
        .coedges
        .iter()
        .map(|&c| body.coedge(c).edge)
        .collect();
    let bottoms: BTreeSet<EdgeId> = walls.iter().map(|w| body.coedge(w.loop_[2]).edge).collect();
    (nb + n).norm() <= SAME && body.lp(lp).coedges.len() == walls.len() && edges == bottoms
}

/// The least gap, in mm, the proof below holds between parts of the result: a thousand times
/// anything the checker reads as one point.
pub(super) const MARGIN: f64 = 100.0 * tol::LINEAR;

/// The top's loop and the walls' depths, to show the result convex and its faces well apart.
///
/// The body is the right prism `K × [−d, 0]` on the top's region `K`, a convex region whose loop
/// has curvature at most `1/ρ`, `ρ` the least arc radius, with `r < ρ` ([`bottom_closes`] and the
/// tests in [`top_loop`]). Its rounded form is `(K × [−d, 0]) ∩ ((K_r × (−∞, −r]) ⊕ B_r)`, `K_r`
/// the region eroded by the disc of radius `r` and `B_r` the ball: the disc rolls freely in `K`
/// (Blaschke), so `K_r ⊕ D_t = K_{r−t}` for `t ≤ r`, and the slice at height `z ∈ [−r, 0]` is
/// `K_s` with `s = r − √(r² − (z + r)²)`, the slices below `−r` are `K`. An intersection of convex
/// sets, it is convex, and its boundary is the top's slice `K_r`, the bottom's `K` and between them
/// the band of the curves `∂K_s`. Every point of the band is `γ(σ) + s·ν(σ)` at its height, `γ` the
/// loop by arc length and `ν` its inward normal, for one `σ` (the foot is unique, since the rolling
/// disc of radius `ρ > s` at each point of the loop lies in `K`), so the band is the one-to-one
/// image of `[0, P) × [−d, 0]`, `P` the loop's length. The walls and the rounds are the images of
/// the rectangles `[σ_k, σ_{k+1}] × [−d, −r]` and `× [−r, 0]`, the top and the bottom the two
/// slices: the faces meet only along the edges and at the vertices their cells share.
///
/// Faces that share no edge are moreover apart. The top lies `r` above every wall and `d` above
/// the bottom, the bottom `d − r` below every round. Two parts of the band over edges `i` and `j`
/// of the loop that are not next to each other have feet `γ(σ_i)`, `γ(σ_j)` on those edges; the
/// projection onto the loop of points within `s < ρ` of it inside `K` is Lipschitz with constant
/// `ρ/(ρ − s)` (H. Federer, "Curvature measures", Transactions of the AMS 93, 1959, Theorem 4.8
/// (8), the complement of `K`'s interior having reach `ρ`), so the two points are at least
/// `(1 − r/ρ)·|γ(σ_i) − γ(σ_j)|` apart, and that is at least `(1 − r/ρ)` times the distance between
/// convex polygons holding the two edges: a line itself, an arc pieces of at most a quarter turn
/// each held in the triangle of its ends and their tangents' meeting point. Those corners are
/// worked out to within rounding, some 1e-15 mm, ten orders below the gap asked for.
struct Convex<'a> {
    top_frame: &'a Frame,
    /// The loop's vertices in the top's plane.
    corners: &'a [Vec2],
    segs: &'a [Seg],
    depths: &'a [f64],
    r: f64,
    /// Whether the loop runs counter-clockwise in the top plane's own parameters.
    ccw: bool,
}

impl Convex<'_> {
    fn holds(&self) -> bool {
        let (r, n) = (self.r, self.segs.len());
        let d = self.depths[0];
        if r < MARGIN || self.depths.iter().any(|&x| (x - d).abs() > tol::LINEAR) || d - r < MARGIN
        {
            return false;
        }
        let mut turned = 0.0;
        let mut least = f64::INFINITY;
        for seg in self.segs {
            match *seg {
                Seg::Line { len, .. } => {
                    if len < MARGIN {
                        return false;
                    }
                }
                Seg::Arc {
                    radius: rho, sweep, ..
                } => {
                    if rho - r < MARGIN || (rho - r) * sweep < MARGIN {
                        return false;
                    }
                    turned += sweep;
                    least = least.min(rho);
                }
            }
        }
        // A smooth loop turning only one way, once round: a convex region's.
        if (turned - std::f64::consts::TAU).abs() > 1e-9 {
            return false;
        }
        let pieces: Vec<Vec<[Vec2; 3]>> = (0..n).map(|k| self.hulls(k)).collect();
        let shrink = if least.is_finite() {
            1.0 - r / least
        } else {
            1.0
        };
        for i in 0..n {
            for j in i + 2..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let gap = pieces[i]
                    .iter()
                    .flat_map(|a| pieces[j].iter().map(move |b| apart(a, b)))
                    .fold(f64::INFINITY, f64::min);
                if shrink * gap < MARGIN {
                    return false;
                }
            }
        }
        true
    }

    /// Convex polygons, as three points, that hold edge `k` of the loop.
    fn hulls(&self, k: usize) -> Vec<[Vec2; 3]> {
        let n = self.segs.len();
        let (a, b) = (self.corners[k], self.corners[(k + 1) % n]);
        match self.segs[k] {
            Seg::Line { .. } => vec![[a, b, b]],
            Seg::Arc {
                centre,
                radius: rho,
                sweep,
            } => {
                let l = self.top_frame.to_local(centre);
                let c = Vec2::new(l.x, l.y);
                // Counter-clockwise about the top's normal, which is the frame's or its opposite.
                let way = if self.ccw { 1.0 } else { -1.0 };
                let from = (a - c).y.atan2((a - c).x);
                let parts = (sweep / FRAC_PI_2).ceil().max(1.0) as usize;
                let step = sweep / parts as f64;
                let at = |t: f64| c + Vec2::new(t.cos(), t.sin()) * rho;
                (0..parts)
                    .map(|i| {
                        let (t0, t1) = (
                            from + way * step * i as f64,
                            from + way * step * (i + 1) as f64,
                        );
                        let mid = 0.5 * (t0 + t1);
                        // The tangents at the piece's ends meet `ρ / cos(step/2)` out along the
                        // middle; the triangle of the ends and that point holds the piece, and a
                        // hair further out still does.
                        let out = rho / (0.5 * step).cos() + tol::LINEAR;
                        [at(t0), c + Vec2::new(mid.cos(), mid.sin()) * out, at(t1)]
                    })
                    .collect()
            }
        }
    }
}

/// The distance between two convex polygons, each a triangle or a segment given with one end
/// twice: zero where they meet or one holds a corner of the other.
pub(super) fn apart(a: &[Vec2; 3], b: &[Vec2; 3]) -> f64 {
    if inside(a, b) || inside(b, a) {
        return 0.0;
    }
    let mut least = f64::INFINITY;
    for i in 0..3 {
        for j in 0..3 {
            least = least.min(segments_apart(
                (a[i], a[(i + 1) % 3]),
                (b[j], b[(j + 1) % 3]),
            ));
        }
    }
    least
}

/// Whether a corner of `a` lies inside the triangle `b`, or on it.
fn inside(a: &[Vec2; 3], b: &[Vec2; 3]) -> bool {
    let twice = (b[1] - b[0]).cross(b[2] - b[0]);
    if twice == 0.0 {
        return false;
    }
    a.iter()
        .any(|&p| (0..3).all(|i| (b[(i + 1) % 3] - b[i]).cross(p - b[i]) * twice >= 0.0))
}

/// The distance between two segments: zero where they cross or touch.
fn segments_apart((a, b): (Vec2, Vec2), (c, d): (Vec2, Vec2)) -> f64 {
    let side = |p: Vec2, q: Vec2, x: Vec2| (q - p).cross(x - p);
    let (d1, d2) = (side(a, b, c), side(a, b, d));
    let (d3, d4) = (side(c, d, a), side(c, d, b));
    if d1 * d2 <= 0.0 && d3 * d4 <= 0.0 && (d1 != 0.0 || d2 != 0.0 || d3 != 0.0 || d4 != 0.0) {
        return 0.0;
    }
    point_segment(a, (c, d))
        .min(point_segment(b, (c, d)))
        .min(point_segment(c, (a, b)))
        .min(point_segment(d, (a, b)))
}

fn point_segment(p: Vec2, (a, b): (Vec2, Vec2)) -> f64 {
    let ab = b - a;
    let len2 = ab.dot(ab);
    let t = if len2 > 0.0 {
        ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    p.dist(a + ab * t)
}
