//! The fillet of a prism's whole top loop where every corner of the loop is rounded tighter than
//! the ball, built outright.
//!
//! The loop runs line, arc, line, arc, … round a convex top, each arc of radius `ρ < r` tangent to
//! the lines either side of it, every wall square to the top. The ball cannot follow such an arc,
//! and the general fillet rounds it as [`corner`](super::super::corner) describes: the ball rolls
//! along each line's wall, the two pieces either side of a corner share one corner centre `c`, `r`
//! below the top and `r` in from both walls, and the corner between them is the family of quarter
//! ellipses, one in each half plane through the upright axis through `c`, from a point `b` of the
//! arc moved down the wall by `r` up to the point `T = c + r·n` of the top above `c`: the rational
//! biquadratic whose rows are the lowered arc `(b₀, m, b₁)` with weights `(1, w, 1)`, `w` the
//! cosine of half the arc's sweep, the same moved up by `r`, and `T` three times, each row weighted
//! further by `(1, √½, 1)` across. Each line's round is the cylinder of radius `r` about the line
//! `r` in from its wall and `r` below the top, cut at each end by the upright plane through `c` and
//! the arc's end `b` there, in the quarter ellipse about `c` through `b` and `T`, which is also the
//! corner's own edge in that half plane. The round leaves the top along the line `r` in from the
//! wall between the two corners' points `T`, and the wall along the line moved down by `r`, all its
//! length. The result is:
//!
//! - the top, its loop the polygon of the lines moved in by `r`, its corners the points `T`;
//! - each wall cut down by `r`, a line's along its whole length, an arc's along the arc lowered;
//! - each line's cylinder, then the corner after it, as the general fillet orders them, the corner
//!   named for both lines beside it;
//! - each corner closing at `T` on a degenerate edge.
//!
//! The parameter curves are exact and straight wherever an edge runs along its face's parameter
//! lines: the top's and the cylinders' contacts, the walls' cut lines and uprights, and every edge
//! of a corner, whose lowered arc is the patch's `v = 0` row and whose ends are its `u = 0` and
//! `u = 1` columns, each the same rational quadratic. The cylinders' ends and the lowered arc on
//! its round wall, whose angle is not linear in the rational parameter, are projected, as the
//! general fillet projects them.
//!
//! The pieces are the general fillet's own, so where both are built they are the same solid; the
//! result is held to the full check, as the general fillet's is, and anything the construction
//! does not cover, or a result the checker refuses, goes the general way.

use crate::hash::HashMap;
use std::collections::BTreeSet;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use super::{Loop, MARGIN, Seg, affine, exceeds, line, on_plane, spec};
use crate::{
    blend::Picked,
    check,
    geom::{Curve, Line, NurbsCurve, NurbsSurface, Surface},
    geom::{Cylinder as CylinderSurface, Plane},
    math::{Frame, Point3, Vec2},
    tol,
    topo::{Brep, CoedgeId, EdgeId, FaceId, FaceName, PCurve, VertexId},
};

/// The knots of one rational quadratic span on `[0, 1]`.
fn span() -> Vec<f64> {
    vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
}

/// The rational quadratic from `a` through the middle pole `m` of weight `w` to `b`, on `[0, 1]`.
fn quad(a: Point3, m: Point3, w: f64, b: Point3) -> Option<Curve> {
    NurbsCurve::new(2, span(), vec![a, m, b], Some(vec![1.0, w, 1.0]))
        .ok()
        .map(|c| Curve::Nurbs(Box::new(c)))
}

/// One corner of the loop: the arc lowered by `r` from `from` through the pole `mid` of weight `w`
/// to `to`, and the corner's centre `c` and its point `t` on the top.
struct Corner {
    from: Point3,
    mid: Point3,
    w: f64,
    to: Point3,
    c: Point3,
    t: Point3,
}

/// `body`'s top loop, every corner of it tighter than `r`, rounded as [`super::top_loop`] rounds
/// it; `None` wherever the loop is not as this module describes or the checker refuses the result.
pub(super) fn top_loop(
    l: &Loop,
    picked: &[Picked],
    r: f64,
    names: &[BTreeSet<FaceName>],
) -> Option<Brep> {
    let (body, n, segs) = (l.body, l.n, l.segs);
    let m = segs.len();
    if m % 2 != 0 {
        return None;
    }
    let pt = |k: usize| body.vertex(l.vs[k % m]).point;
    let lift = n * r;
    // Line and arc in turn, each arc tighter than the ball, run the way its edge runs, turning
    // less than a half turn; the loop turns once round.
    let mut turned = 0.0;
    let mut corners: Vec<Option<Corner>> = Vec::with_capacity(m);
    for k in 0..m {
        let Seg::Arc {
            centre,
            radius: rho,
            sweep,
        } = segs[k]
        else {
            corners.push(None);
            continue;
        };
        if !matches!(segs[(k + 1) % m], Seg::Line { .. })
            || !exceeds(r - rho, 10.0 * tol::LINEAR)
            || body.coedge(l.cs[k]).reversed
            || !exceeds(PI - sweep, 0.0)
        {
            return None;
        }
        turned += sweep;
        let below = centre - lift;
        let (from, to) = (pt(k) - lift, pt(k + 1) - lift);
        let (u, v) = (from - below, to - below);
        let half = 0.5 * u.cross(v).norm().atan2(u.dot(v));
        let w = half.cos();
        if !exceeds(w, 1e-6) {
            return None;
        }
        // Out along the middle of the arc; the corner centre lies the other way from the arc's
        // centre, where it is `r` from both walls: each step along the middle moves `w` square to
        // either wall.
        let out = (u + v).unit()?;
        let c = below - out * ((r - rho) / w);
        corners.push(Some(Corner {
            from,
            mid: below + out * (rho / w),
            w,
            to,
            c,
            t: c + lift,
        }));
    }
    if (turned - TAU).abs() > 1e-9 {
        return None;
    }
    let corner = |k: usize| corners[k % m].as_ref();
    // Along each line, where the round leaves the top: from the corner before's `T` to the next's,
    // along the cylinder's axis from the line's start.
    let into: Vec<_> = l.dirs.iter().map(|&t| n.cross(t)).collect();
    let mut along: Vec<(f64, f64)> = vec![(0.0, 0.0); m];
    for k in 0..m {
        if let Seg::Line { t, len } = segs[k] {
            let o = pt(k) + into[k] * r;
            let (Some(before), Some(after)) = (corner(k + m - 1), corner(k + 1)) else {
                return None;
            };
            let (v0, v1) = ((before.t - o).dot(t), (after.t - o).dot(t));
            if !(exceeds(v0, MARGIN) && exceeds(v1 - v0, MARGIN) && exceeds(len - v1, MARGIN)) {
                return None;
            }
            along[k] = (v0, v1);
        }
    }

    // Build: the body's vertices but the loop's, each corner's `T` and where each round leaves the
    // wall at each vertex of the loop.
    let mut out = Brep::new();
    let loop_vertices: BTreeSet<VertexId> = l.vs.iter().copied().collect();
    let mut vmap: Vec<Option<VertexId>> = vec![None; body.vertex_ids().count()];
    for v in body.vertex_ids() {
        if !loop_vertices.contains(&v) {
            vmap[v.index()] = Some(out.add_vertex(body.vertex(v).point));
        }
    }
    let on_wall: Vec<(VertexId, Point3)> = (0..m)
        .map(|k| {
            let p = pt(k) - lift;
            (out.add_vertex(p), p)
        })
        .collect();
    let tops: Vec<Option<VertexId>> = corners
        .iter()
        .map(|c| c.as_ref().map(|c| out.add_vertex(c.t)))
        .collect();
    let picked_edges: BTreeSet<EdgeId> = picked.iter().map(|pk| pk.edge).collect();
    let gone: BTreeSet<EdgeId> = picked_edges.iter().chain(l.uprights).copied().collect();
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
    // Each line's contact on the top and on its wall, each corner's lowered arc, both from vertex
    // `k` to vertex `k + 1`, and each corner's pole.
    let mut top_lines: Vec<Option<(EdgeId, Line)>> = Vec::with_capacity(m);
    let mut wall_edges: Vec<EdgeId> = Vec::with_capacity(m);
    let mut wall_lines: Vec<Option<Line>> = Vec::with_capacity(m);
    let mut poles: Vec<Option<EdgeId>> = Vec::with_capacity(m);
    for k in 0..m {
        let next = (k + 1) % m;
        match segs[k] {
            Seg::Line { t, .. } => {
                let (v0, v1) = along[k];
                let l = Line {
                    origin: pt(k) + into[k] * r,
                    dir: t,
                };
                let (a, b) = (tops[(k + m - 1) % m]?, tops[next]?);
                top_lines.push(Some((
                    out.add_edge(Curve::Line(l.clone()), (v0, v1), a, b),
                    l,
                )));
                let (e, l) = line(&mut out, on_wall[k], on_wall[next])?;
                wall_edges.push(e);
                wall_lines.push(Some(l));
                poles.push(None);
            }
            Seg::Arc { .. } => {
                let c = corner(k)?;
                top_lines.push(None);
                wall_lines.push(None);
                wall_edges.push(out.add_edge(
                    quad(c.from, c.mid, c.w, c.to)?,
                    (0.0, 1.0),
                    on_wall[k].0,
                    on_wall[next].0,
                ));
                poles.push(Some(out.add_degenerate_edge(tops[k]?, (0.0, 1.0))));
            }
        }
    }
    // At each vertex, the corner's end: the quarter ellipse about its centre from where the round
    // leaves the wall up to its `T`.
    let mut ends: Vec<EdgeId> = Vec::with_capacity(m);
    for k in 0..m {
        let at = if corners[k].is_some() {
            k
        } else {
            (k + m - 1) % m
        };
        let (c, tv) = (corner(at)?, tops[at]?);
        let b = on_wall[k].1;
        ends.push(out.add_edge(
            quad(b, b + lift, FRAC_1_SQRT_2, c.t)?,
            (0.0, 1.0),
            on_wall[k].0,
            tv,
        ));
    }
    // Each upright from where the round leaves the wall to its foot, the way it ran.
    let mut new_uprights: Vec<(EdgeId, Line)> = Vec::with_capacity(m);
    for k in 0..m {
        let downward = body.edge(l.uprights[k]).start == l.vs[k];
        let foot = (vmap[l.feet[k].0.index()]?, l.feet[k].1);
        new_uprights.push(if downward {
            line(&mut out, on_wall[k], foot)?
        } else {
            line(&mut out, foot, on_wall[k])?
        });
    }

    // The faces, in the body's order, then the rounds in the order picked.
    let wall_of: HashMap<FaceId, usize> = l
        .walls
        .iter()
        .enumerate()
        .map(|(k, w)| (w.face, k))
        .collect();
    let mut faces: Vec<FaceId> = Vec::with_capacity(body.face_count() + m);
    for f in body.face_ids() {
        let face = body.face(f);
        let nf = out.add_face(face.surface.clone(), face.reversed, face.names.clone());
        faces.push(nf);
        if f == l.top {
            let specs = (0..m)
                .filter_map(|k| top_lines[k].as_ref())
                .map(|(e, ln)| spec(*e, false, on_plane(&l.top_frame, ln.origin, ln.dir)))
                .collect();
            out.add_loop(nf, specs);
        } else if let Some(&k) = wall_of.get(&f) {
            let next = (k + 1) % m;
            let wall = &l.walls[k];
            let bottom = body.coedge(wall.loop_[2]);
            let ups = [&new_uprights[k], &new_uprights[next]];
            let (cut, up0, up1) = match &face.surface {
                Surface::Plane(Plane { frame }) => {
                    let cut = wall_lines[k].as_ref()?;
                    (
                        on_plane(frame, cut.origin, cut.dir),
                        on_plane(frame, ups[0].1.origin, ups[0].1.dir),
                        on_plane(frame, ups[1].1.origin, ups[1].1.dir),
                    )
                }
                Surface::Cylinder(CylinderSurface { frame, .. }) => {
                    // The wall's angle at the loop's vertices, on the branch its own parameter
                    // curves take; the lowered arc is projected from its start, the arc's end.
                    let angle_at = |c: CoedgeId, at_start: bool| {
                        let x = body.edge(body.coedge(c).edge);
                        let t = if at_start != body.coedge(c).reversed {
                            x.range.0
                        } else {
                            x.range.1
                        };
                        body.coedge_uvs(c, &[t])[0].x
                    };
                    let u0 = angle_at(wall.loop_[1], true);
                    let u1 = angle_at(wall.loop_[3], false);
                    let height = (on_wall[k].1 - frame.origin).dot(frame.z);
                    let upright = |u: f64, l: &Line| {
                        affine(
                            u,
                            (l.origin - frame.origin).dot(frame.z),
                            0.0,
                            l.dir.dot(frame.z),
                        )
                    };
                    (
                        PCurve::Projected {
                            seed: Vec2::new(u1, height),
                        },
                        upright(u0, &ups[0].1),
                        upright(u1, &ups[1].1),
                    )
                }
                _ => return None,
            };
            out.add_loop(
                nf,
                vec![
                    spec(wall_edges[k], true, cut),
                    spec(ups[0].0, body.coedge(wall.loop_[1]).reversed, up0),
                    spec(
                        emap[bottom.edge.index()]?,
                        bottom.reversed,
                        bottom.pcurve.clone(),
                    ),
                    spec(ups[1].0, body.coedge(wall.loop_[3]).reversed, up1),
                ],
            );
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
    let piece_of: HashMap<EdgeId, usize> =
        l.cs.iter()
            .enumerate()
            .map(|(k, &c)| (body.coedge(c).edge, k))
            .collect();
    let index_of: HashMap<usize, usize> = picked
        .iter()
        .enumerate()
        .map(|(i, pk)| (piece_of[&pk.edge], i))
        .collect();
    for (i, pk) in picked.iter().enumerate() {
        let k = piece_of[&pk.edge];
        let Seg::Line { t, len } = segs[k] else {
            continue;
        };
        let next = (k + 1) % m;
        // The line's round faces away from its axis, out of the solid; its loop runs back along
        // its contact on the top, down its end at the corner before, along its contact on the wall
        // and up its end at the corner after.
        let frame = Frame {
            origin: pt(k) + into[k] * r - lift,
            x: n,
            y: -into[k],
            z: t,
        };
        let nf = out.add_face(
            Surface::Cylinder(CylinderSurface { frame, radius: r }),
            false,
            names[i].iter().cloned(),
        );
        let (v0, _) = along[k];
        out.add_loop(
            nf,
            vec![
                spec(top_lines[k].as_ref()?.0, true, affine(0.0, 0.0, 0.0, 1.0)),
                spec(
                    ends[k],
                    true,
                    PCurve::Projected {
                        seed: Vec2::new(0.0, v0),
                    },
                ),
                spec(wall_edges[k], false, affine(FRAC_PI_2, 0.0, 0.0, 1.0)),
                spec(
                    ends[next],
                    false,
                    PCurve::Projected {
                        seed: Vec2::new(FRAC_PI_2, len),
                    },
                ),
            ],
        );
        faces.push(nf);
        // The corner after the line, which the general fillet joins to it, named for both lines
        // beside it.
        let c = corner(next)?;
        let j = index_of[&((next + 1) % m)];
        let rows = [(c.from, 1.0), (c.mid, c.w), (c.to, 1.0)];
        let mut ctrl = Vec::with_capacity(9);
        let mut weights = Vec::with_capacity(9);
        for (q, wu) in rows {
            ctrl.extend([q, q + lift, c.t]);
            weights.extend([wu, wu * FRAC_1_SQRT_2, wu]);
        }
        let patch =
            NurbsSurface::new((2, 2), (span(), span()), (3, 3), ctrl, Some(weights)).ok()?;
        // Along the arc and up to `T`, its natural normal `S_u × S_v` is the loop's direction
        // across the top's normal at the arc: out of the solid.
        let patch = Surface::Nurbs(Box::new(patch));
        if patch.normal(0.5, 0.5).dot(patch.eval(0.5, 0.5) - c.c) <= 0.0 {
            return None;
        }
        let nf = out.add_face(patch, false, names[i].union(&names[j]).cloned());
        out.add_loop(
            nf,
            vec![
                spec(wall_edges[next], false, affine(0.0, 0.0, 1.0, 0.0)),
                spec(ends[(next + 1) % m], false, affine(1.0, 0.0, 0.0, 1.0)),
                spec(poles[next]?, false, affine(1.0, 1.0, -1.0, 0.0)),
                spec(ends[next], true, affine(0.0, 0.0, 0.0, 1.0)),
            ],
        );
        faces.push(nf);
    }
    let sh = out.add_shell(faces);
    out.add_solid_of(vec![sh], l.outer);
    out.pair_radial();
    if !check::check(&out).is_empty() {
        return None;
    }
    #[cfg(test)]
    super::BUILT.set(super::BUILT.get() + 1);
    Some(out)
}
