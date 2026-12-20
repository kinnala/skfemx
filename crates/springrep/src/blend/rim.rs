//! The fillet of a hole's rim built outright.
//!
//! A rim is a whole circle where a plane face `T` meets a cylinder `H` about the circle's axis,
//! square to `T`, the hole going down into the solid from `T`. A ball of radius `r` touching both
//! has its centre `r` below `T` and `r` out from `H`, on the circle of radius `ρ + r` about the axis
//! `r` down, so the round is the torus of that circle and tube radius `r`, the part of it facing
//! up and in toward the axis: from where it touches `T`, on the circle of radius `ρ + r`, to where
//! it touches `H`, `r` down the hole (Rossignac and Requicha, 1984, as in [`super::prism`]). Rounding
//! leaves `T` with that wider circle as the hole's loop, `H` cut down by `r`, and the torus between,
//! closed by its own seam: the quarter circle through the cylinder's seam's vertex.
//!
//! Every new edge lies on its faces' parameter lines but for the circle on `T`: on the torus the
//! contacts run along `u` at fixed `v` and the seam along `v`, on the cylinder the contact runs
//! along its angle at its height and the seam along its axis.
//!
//! The result is held to the full check, as the general fillet's is; anything the construction does
//! not cover, or a result the checker refuses, is left to the general fillet.

use crate::hash::HashMap;
use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use super::Picked;
use super::prism::{SAME, affine, exceeds, line, off, plane, spec};
use crate::{
    check,
    geom::{Circle, Curve, Line, Surface, Torus},
    math::{Frame, Point3, Vec2, Vec3},
    tol,
    topo::{Brep, CoedgeId, EdgeId, FaceId, FaceName, PCurve, VertexId},
};

#[cfg(test)]
thread_local! {
    /// How many fillets of rims this thread has built outright.
    static BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn built() -> usize {
    BUILT.get()
}

/// One rim: the top's coedge on it, the hole's face and its loop from the rim's coedge (the rim,
/// down the seam, the bottom, up the seam), and the circle's centre, radius and the radial
/// direction to its vertex.
struct Rim {
    top_coedge: CoedgeId,
    hole: FaceId,
    loop_: [CoedgeId; 4],
    centre: Point3,
    radius: f64,
    x: Vec3,
}

/// `body` with the rims `picked` rounded by `radius`, as [`super::blend`] rounds them, built
/// outright, piece `i` named `names[i]`: `None` wherever a picked edge is not such a rim, or the
/// checker refuses what is built.
pub(super) fn rims(
    body: &Brep,
    picked: &[Picked],
    radius: f64,
    names: &[BTreeSet<FaceName>],
) -> Option<Brep> {
    if off() || picked.is_empty() || body.has_tolerances() || !exceeds(radius, tol::LINEAR) {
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
    // How many edges end at each vertex.
    let mut at_vertex: HashMap<VertexId, usize> = HashMap::default();
    for e in body.edge_ids() {
        let x = body.edge(e);
        *at_vertex.entry(x.start).or_default() += 1;
        if x.end != x.start {
            *at_vertex.entry(x.end).or_default() += 1;
        }
    }
    let mut top: Option<FaceId> = None;
    let mut rims: Vec<Rim> = Vec::with_capacity(picked.len());
    let mut holes: BTreeSet<FaceId> = BTreeSet::new();
    for pk in picked {
        let e = body.edge(pk.edge);
        let Some(Curve::Circle(circle)) = &e.curve else {
            return None;
        };
        if e.start != e.end || at_vertex.get(&e.start) != Some(&2) {
            return None;
        }
        // The plane and the cylinder, in either order.
        let k = (0..2).find(|&k| matches!(body.face(pk.faces[k]).surface, Surface::Plane(_)))?;
        let (t, h) = (pk.faces[k], pk.faces[1 - k]);
        let (tc, hc) = (pk.coedges[k], pk.coedges[1 - k]);
        if *top.get_or_insert(t) != t || !holes.insert(h) {
            return None;
        }
        let (top_frame, n) = plane(body, t)?;
        let centre = circle.frame.origin;
        let rho = circle.radius;
        if circle.frame.z.cross(n).norm() > SAME
            || (centre - top_frame.origin).dot(n).abs() > tol::LINEAR
        {
            return None;
        }
        // The top runs the rim clockwise about its normal, a hole in it; the hole's wall runs it
        // counter-clockwise.
        let ccw = |c: CoedgeId| (circle.frame.z.dot(n) > 0.0) != body.coedge(c).reversed;
        let [top_lp_coedge] = body.lp(body.coedge(tc).lp).coedges[..] else {
            return None;
        };
        if top_lp_coedge != tc || ccw(tc) || !ccw(hc) {
            return None;
        }
        // The wall: the cylinder about the rim's axis, of its radius, facing the axis.
        let hface = body.face(h);
        let Surface::Cylinder(cy) = &hface.surface else {
            return None;
        };
        if !hface.reversed
            || cy.frame.z.cross(n).norm() > SAME
            || (centre - cy.frame.origin).cross(cy.frame.z).norm() > tol::LINEAR
            || (cy.radius - rho).abs() > tol::LINEAR
            || hface.shell != Some(shell)
        {
            return None;
        }
        let [hl] = hface.loops[..] else { return None };
        let hcs = &body.lp(hl).coedges;
        let [_, _, _, _] = hcs[..] else { return None };
        let j = hcs.iter().position(|&c| c == hc)?;
        let loop_ = [0, 1, 2, 3].map(|i| hcs[(j + i) % 4]);
        // Down the seam from the rim's vertex, a line along the axis deeper than the radius, and
        // back up it; the bottom a circle about the axis, square to it, at the seam's foot.
        let seam = body.coedge(loop_[1]).edge;
        if body.coedge(loop_[3]).edge != seam || body.coedge_start(loop_[1]) != e.start {
            return None;
        }
        let Some(Curve::Line(l)) = body.edge(seam).curve.as_ref() else {
            return None;
        };
        let foot = body.coedge_end(loop_[1]);
        let p = body.vertex(e.start).point;
        let f = body.vertex(foot).point;
        let depth = (p - f).dot(n);
        if l.dir.cross(n).norm() > SAME
            || (f - p + n * depth).norm() > tol::LINEAR
            || !exceeds(depth - r, 10.0 * tol::LINEAR)
        {
            return None;
        }
        let bottom = body.edge(body.coedge(loop_[2]).edge);
        let Some(Curve::Circle(b)) = bottom.curve.as_ref() else {
            return None;
        };
        if bottom.start != foot
            || bottom.end != foot
            || b.frame.z.cross(n).norm() > SAME
            || (b.frame.origin - centre).cross(n).norm() > tol::LINEAR
            || (b.radius - rho).abs() > tol::LINEAR
        {
            return None;
        }
        rims.push(Rim {
            top_coedge: tc,
            hole: h,
            loop_,
            centre,
            radius: rho,
            x: (p - centre).unit()?,
        });
    }
    let top = top?;
    let (top_frame, n) = plane(body, top)?;

    // Build: the body's vertices but the rims', and for each rim where the round leaves the top
    // and the wall, on the radial line through the rim's vertex.
    let mut out = Brep::new();
    let gone_vertices: BTreeSet<VertexId> =
        picked.iter().map(|pk| body.edge(pk.edge).start).collect();
    let mut vmap: Vec<Option<VertexId>> = vec![None; body.vertex_ids().count()];
    for v in body.vertex_ids() {
        if !gone_vertices.contains(&v) {
            vmap[v.index()] = Some(out.add_vertex(body.vertex(v).point));
        }
    }
    let seams: Vec<EdgeId> = rims
        .iter()
        .map(|rim| body.coedge(rim.loop_[1]).edge)
        .collect();
    let gone_edges: BTreeSet<EdgeId> = picked
        .iter()
        .map(|pk| pk.edge)
        .chain(seams.iter().copied())
        .collect();
    let mut emap: Vec<Option<EdgeId>> = vec![None; body.edge_ids().count()];
    for e in body.edge_ids() {
        if gone_edges.contains(&e) {
            continue;
        }
        let x = body.edge(e);
        let (s, t) = (vmap[x.start.index()]?, vmap[x.end.index()]?);
        emap[e.index()] = Some(match &x.curve {
            Some(c) => out.add_edge(c.clone(), x.range, s, t),
            None => out.add_degenerate_edge(s, x.range),
        });
    }
    // Each rim's frame: about the axis, from the rim's vertex, counter-clockwise about the top's
    // normal.
    let frame_at = |rim: &Rim, origin: Point3| Frame {
        origin,
        x: rim.x,
        y: n.cross(rim.x),
        z: n,
    };
    struct Built {
        top_edge: EdgeId,
        wall_edge: EdgeId,
        seam_edge: EdgeId,
        new_seam: (EdgeId, Line),
        on_top: Point3,
    }
    let mut built: Vec<Built> = Vec::with_capacity(rims.len());
    for rim in &rims {
        let p = rim.centre + rim.x * rim.radius;
        let on_top = p + rim.x * r;
        let on_wall = p - n * r;
        let (a, w) = (out.add_vertex(on_top), out.add_vertex(on_wall));
        let top_edge = out.add_edge(
            Curve::Circle(Circle {
                frame: frame_at(rim, rim.centre),
                radius: rim.radius + r,
            }),
            (0.0, TAU),
            a,
            a,
        );
        let wall_edge = out.add_edge(
            Curve::Circle(Circle {
                frame: frame_at(rim, rim.centre - n * r),
                radius: rim.radius,
            }),
            (0.0, TAU),
            w,
            w,
        );
        // The torus's seam: the quarter circle about the spine's point there, from the top down to
        // the wall, starting along the top's normal.
        let seam_edge = out.add_edge(
            Curve::Circle(Circle {
                frame: Frame {
                    origin: p + rim.x * r - n * r,
                    x: n,
                    y: -rim.x,
                    z: n.cross(-rim.x),
                },
                radius: r,
            }),
            (0.0, FRAC_PI_2),
            a,
            w,
        );
        // The hole's seam from the round's contact down to its foot, or back, as it ran.
        let old = body.edge(body.coedge(rim.loop_[1]).edge);
        let foot = (
            vmap[body.coedge_end(rim.loop_[1]).index()]?,
            body.vertex(body.coedge_end(rim.loop_[1])).point,
        );
        let downward = old.start == body.coedge_start(rim.loop_[1]);
        let new_seam = if downward {
            line(&mut out, (w, on_wall), foot)?
        } else {
            line(&mut out, foot, (w, on_wall))?
        };
        built.push(Built {
            top_edge,
            wall_edge,
            seam_edge,
            new_seam,
            on_top,
        });
    }

    // The faces in the body's order, then the rounds in the order picked.
    let rim_of_top: HashMap<CoedgeId, usize> = rims
        .iter()
        .enumerate()
        .map(|(i, rim)| (rim.top_coedge, i))
        .collect();
    let rim_of_hole: HashMap<FaceId, usize> = rims
        .iter()
        .enumerate()
        .map(|(i, rim)| (rim.hole, i))
        .collect();
    let mut faces: Vec<FaceId> = Vec::with_capacity(body.face_count() + rims.len());
    for f in body.face_ids() {
        let face = body.face(f);
        let nf = out.add_face(face.surface.clone(), face.reversed, face.names.clone());
        faces.push(nf);
        let mut touched = false;
        if let Some(&i) = rim_of_hole.get(&f) {
            // The wall: the contact in the rim's place, along the wall's angle from where its seam
            // meets it, with the wall's axis or against it, at the contact's height; the seam cut.
            let Surface::Cylinder(cy) = &face.surface else {
                return None;
            };
            let rim = &rims[i];
            let b = &built[i];
            let at = |c: CoedgeId, end: bool| {
                let x = body.edge(body.coedge(c).edge);
                let rev = body.coedge(c).reversed;
                let t = if end != rev { x.range.1 } else { x.range.0 };
                body.coedge_uvs(c, &[t])[0].x
            };
            let u0 = at(rim.loop_[3], true);
            let sense = cy.frame.z.dot(n).signum();
            let height = |p: Point3| (p - cy.frame.origin).dot(cy.frame.z);
            let (seam, l) = &b.new_seam;
            let seam_pc = |u: f64| affine(u, height(l.origin), 0.0, l.dir.dot(cy.frame.z));
            let down = body.coedge(rim.loop_[1]);
            let up = body.coedge(rim.loop_[3]);
            let bottom = body.coedge(rim.loop_[2]);
            let specs = vec![
                spec(
                    b.wall_edge,
                    false,
                    affine(u0, height(rim.centre - n * r), sense, 0.0),
                ),
                spec(*seam, down.reversed, seam_pc(at(rim.loop_[1], false))),
                spec(
                    emap[bottom.edge.index()]?,
                    bottom.reversed,
                    bottom.pcurve.clone(),
                ),
                spec(*seam, up.reversed, seam_pc(u0)),
            ];
            out.add_loop(nf, specs);
            touched = true;
        } else {
            for &lp in &face.loops {
                let specs = body
                    .lp(lp)
                    .coedges
                    .iter()
                    .map(|&c| {
                        if let Some(&i) = rim_of_top.get(&c) {
                            touched = true;
                            let l = top_frame.to_local(built[i].on_top);
                            return Some(spec(
                                built[i].top_edge,
                                true,
                                PCurve::Projected {
                                    seed: Vec2::new(l.x, l.y),
                                },
                            ));
                        }
                        let co = body.coedge(c);
                        Some(spec(emap[co.edge.index()]?, co.reversed, co.pcurve.clone()))
                    })
                    .collect::<Option<Vec<_>>>()?;
                out.add_loop(nf, specs);
            }
        }
        // A face the rounds leave as it was is the body's exactly, with the same parameter curves.
        if !touched {
            out.share_memo(nf, body.shared_memo(f));
        }
    }
    let rim_of_edge: HashMap<EdgeId, usize> = picked
        .iter()
        .enumerate()
        .map(|(i, pk)| (pk.edge, i))
        .collect();
    for (i, pk) in picked.iter().enumerate() {
        let k = rim_of_edge[&pk.edge];
        let rim = &rims[k];
        let b = &built[k];
        // The torus about the axis, `u` from the rim's vertex, `v` from π/2 where it touches the top
        // to π where it touches the wall; it faces away from its spine, out of the solid. Its loop
        // runs along the top contact, down its seam at u = 2π, back along the wall contact and up
        // its seam at u = 0.
        let surface = Surface::Torus(Torus {
            frame: frame_at(rim, rim.centre - n * r),
            major: rim.radius + r,
            minor: r,
        });
        let nf = out.add_face(surface, false, names[i].iter().cloned());
        out.add_loop(
            nf,
            vec![
                spec(b.top_edge, false, affine(0.0, FRAC_PI_2, 1.0, 0.0)),
                spec(b.seam_edge, false, affine(TAU, FRAC_PI_2, 0.0, 1.0)),
                spec(b.wall_edge, true, affine(0.0, PI, 1.0, 0.0)),
                spec(b.seam_edge, true, affine(0.0, FRAC_PI_2, 0.0, 1.0)),
            ],
        );
        faces.push(nf);
    }
    let sh = out.add_shell(faces);
    out.add_solid_of(vec![sh], body.solid(solid).outer);
    out.pair_radial();
    if !check::check(&out).is_empty() {
        return None;
    }
    #[cfg(test)]
    BUILT.set(BUILT.get() + 1);
    Some(out)
}

#[cfg(test)]
mod tests;
