//! Conic rounds of a prism's upright edges built outright.
//!
//! The prism is a right prism on a convex polygon: two plane caps square to its axis and a plane
//! wall up each side. A conic round of the upright edge at a corner, set back `s` along both
//! walls, takes from the prism the region between the corner and the conic section from the point
//! `s` back along the incoming side, with the corner as middle pole, to the point `s` on along
//! the outgoing side, carried the prism's height: what cutting [`super::section_blend`]'s tool
//! away leaves. So the result is the right prism on the polygon with each such corner replaced by
//! its conic: each cap's loop takes the conic in place of the corner, each wall is cut back to
//! the round's contact, and the round is the conic extruded up the axis between the caps.
//!
//! The rational quadratic with positive weights lies within its control polygon's hull, leaves
//! its ends along the polygon's legs and turns one way between (L. Piegl and W. Tiller, The NURBS
//! Book, 2nd ed., 1997, sections 7.2–7.3), so each conic is tangent to both sides at its ends and
//! bulges toward the corner: the new outline turns one way all round, once, and bounds a convex
//! region `K'`. The result is the right prism `K' × [0, h]`, a convex solid: its caps lie `h`
//! apart, every wall and round reaches both caps, and the walls and rounds are the part of the
//! band `∂K' × [0, h]` over their own pieces of `∂K'`, which meet only where they end. Two of
//! those that are not next to each other are as far apart as their pieces of `∂K'`, at least the
//! distance between the convex polygons that hold them, a side itself, a conic its control
//! triangle. Where that and every edge's length are well above the tolerance, the search for
//! faces passing through each other has nothing to find, and only the rest of the check is made.
//!
//! Each new edge runs along its faces' parameter lines but for the conics on the caps: a wall's
//! edges are lines on a plane, and on the round, `curve(u) + v·axis`, the contacts run along `v`
//! at the conic's ends and the caps' conics along `u` at the caps' heights.

use crate::hash::HashMap;
use std::collections::BTreeSet;

use super::super::prism::{MARGIN, SAME, affine, apart, exceeds, line, off, on_plane, plane, spec};
use crate::{
    check,
    geom::{Curve, Extrusion, Line, NurbsCurve, Surface},
    math::{Point3, Vec2, Vec3},
    tol,
    topo::{Brep, CoedgeId, CoedgeSpec, EdgeId, FaceId, FaceName, PCurve, VertexId},
};

#[cfg(test)]
thread_local! {
    /// How many conic rounds this thread has built outright, and how many of those were shown
    /// free of faces passing through each other.
    static BUILT: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
pub(super) fn built() -> (usize, usize) {
    BUILT.get()
}

/// `s` with each of `edges`, upright edges of a right prism on a convex polygon, rounded by the
/// conic of middle weight `w` from the points `setback` along each wall, as
/// [`super::section_blend`] rounds them, its faces named under `feature`; `None` wherever `s` is
/// not such a prism or the checker refuses what is built.
pub(super) fn conic(
    s: &Brep,
    edges: &[EdgeId],
    setback: f64,
    w: f64,
    feature: &str,
) -> Option<Brep> {
    if off() || edges.is_empty() || s.has_tolerances() || !(w > 0.0 && w.is_finite()) {
        return None;
    }
    let mut solids = s.solid_ids();
    let (Some(solid), None) = (solids.next(), solids.next()) else {
        return None;
    };
    let [shell] = s.solid(solid).shells[..] else {
        return None;
    };
    // The axis, along the first edge; the caps square to it, the top facing along it.
    let Some(Curve::Line(first)) = s.edge(edges[0]).curve.as_ref() else {
        return None;
    };
    let d = first.dir;
    let mut caps: Vec<(FaceId, bool)> = Vec::new();
    let mut walls: BTreeSet<FaceId> = BTreeSet::new();
    for f in s.face_ids() {
        let (_, n) = plane(s, f)?;
        if s.face(f).loops.len() != 1 || s.face(f).shell != Some(shell) {
            return None;
        }
        if n.cross(d).norm() <= SAME {
            caps.push((f, n.dot(d) > 0.0));
        } else if n.dot(d).abs() <= SAME {
            walls.insert(f);
        } else {
            return None;
        }
    }
    let [(c0, up0), (c1, up1)] = caps[..] else {
        return None;
    };
    if up0 == up1 {
        return None;
    }
    let (top, bottom) = if up0 { (c0, c1) } else { (c1, c0) };
    let (top_frame, _) = plane(s, top)?;
    let (bottom_frame, _) = plane(s, bottom)?;
    let h = (top_frame.origin - bottom_frame.origin).dot(d);
    // The top's loop runs counter-clockwise about the axis: corner `j` at its coedge `j`'s start,
    // side `j` from corner `j` to corner `j + 1`, on wall `j`.
    let [top_lp] = s.face(top).loops[..] else {
        return None;
    };
    let tcs: Vec<CoedgeId> = s.lp(top_lp).coedges.clone();
    let n = tcs.len();
    if n < 3 || walls.len() != n || s.face_count() != n + 2 {
        return None;
    }
    let corner_top: Vec<VertexId> = tcs.iter().map(|&c| s.coedge_start(c)).collect();
    let pt = |j: usize| s.vertex(corner_top[j % n]).point;
    // Each wall's loop: its top edge's coedge, back from corner j + 1 to corner j, then down
    // corner j, along the bottom, and up corner j + 1.
    let mut wall_loops: Vec<[CoedgeId; 4]> = Vec::with_capacity(n);
    let mut wall_faces: Vec<FaceId> = Vec::with_capacity(n);
    for (j, &c) in tcs.iter().enumerate() {
        let e = s.coedge(c).edge;
        let Some(Curve::Line(_)) = s.edge(e).curve.as_ref() else {
            return None;
        };
        let [x, y] = s.edge_uses(e)[..] else {
            return None;
        };
        let other = if x == c { y } else { x };
        let wf = s.coedge_face(other);
        if !walls.contains(&wf) {
            return None;
        }
        let [wl] = s.face(wf).loops[..] else {
            return None;
        };
        let wcs = &s.lp(wl).coedges;
        let [_, _, _, _] = wcs[..] else { return None };
        let k = wcs.iter().position(|&w| w == other)?;
        let lp = [0, 1, 2, 3].map(|i| wcs[(k + i) % 4]);
        if s.coedge_start(lp[1]) != corner_top[j] || s.coedge_end(lp[3]) != corner_top[(j + 1) % n]
        {
            return None;
        }
        wall_loops.push(lp);
        wall_faces.push(wf);
    }
    // The uprights: corner j's is wall j's down edge and wall j − 1's up edge, a line along the
    // axis `h` long from the bottom cap; corner j's foot is its bottom vertex.
    let mut uprights: Vec<EdgeId> = Vec::with_capacity(n);
    let mut feet: Vec<VertexId> = Vec::with_capacity(n);
    for j in 0..n {
        let down = wall_loops[j][1];
        let up = wall_loops[(j + n - 1) % n][3];
        let e = s.coedge(down).edge;
        if s.coedge(up).edge != e {
            return None;
        }
        let Some(Curve::Line(l)) = s.edge(e).curve.as_ref() else {
            return None;
        };
        let foot = s.coedge_end(down);
        let along = pt(j) - s.vertex(foot).point;
        if l.dir.cross(d).norm() > SAME || (along - d * h).norm() > tol::LINEAR {
            return None;
        }
        uprights.push(e);
        feet.push(foot);
    }
    // The bottom's loop is the walls' bottom edges.
    let [bottom_lp] = s.face(bottom).loops[..] else {
        return None;
    };
    let bcs: Vec<CoedgeId> = s.lp(bottom_lp).coedges.clone();
    let bottoms: BTreeSet<EdgeId> = wall_loops.iter().map(|lp| s.coedge(lp[2]).edge).collect();
    if bcs.len() != n || bcs.iter().any(|&c| !bottoms.contains(&s.coedge(c).edge)) {
        return None;
    }
    // The outline in the top's plane: each side's direction and length, and every corner convex.
    let dirs: Vec<Vec3> = (0..n)
        .map(|j| (pt(j + 1) - pt(j)).unit())
        .collect::<Option<_>>()?;
    let lens: Vec<f64> = (0..n).map(|j| pt(j).dist(pt(j + 1))).collect();
    // Turning left at every corner, once round in all: a convex polygon.
    let mut turned = 0.0;
    for j in 0..n {
        let (a, b) = (dirs[(j + n - 1) % n], dirs[j]);
        let turn = a.cross(b).dot(d);
        if turn <= SAME {
            return None;
        }
        turned += turn.atan2(a.dot(b));
    }
    if (turned - std::f64::consts::TAU).abs() > 1e-9 {
        return None;
    }
    // The corners rounded, each once.
    let corner_of: HashMap<EdgeId, usize> =
        uprights.iter().enumerate().map(|(j, &e)| (e, j)).collect();
    let mut chosen: Vec<Option<usize>> = vec![None; n];
    for (i, e) in edges.iter().enumerate() {
        let j = *corner_of.get(e)?;
        if chosen[j].is_some() {
            return None;
        }
        chosen[j] = Some(i);
    }
    // Every side keeps a length past the setbacks at its ends.
    for j in 0..n {
        let taken = setback
            * (f64::from(u8::from(chosen[j].is_some()))
                + f64::from(u8::from(chosen[(j + 1) % n].is_some())));
        if !exceeds(lens[j] - taken, 10.0 * tol::LINEAR) {
            return None;
        }
    }
    if !(setback > 10.0 * tol::LINEAR && h > 10.0 * tol::LINEAR) {
        return None;
    }

    // Build. Where each side starts and ends: at its corners, or set back from a rounded one.
    let mut out = Brep::new();
    let gone: BTreeSet<VertexId> = (0..n)
        .filter(|&j| chosen[j].is_some())
        .flat_map(|j| [corner_top[j], feet[j]])
        .collect();
    let mut vmap: Vec<Option<VertexId>> = vec![None; s.vertex_ids().count()];
    for v in s.vertex_ids() {
        if !gone.contains(&v) {
            vmap[v.index()] = Some(out.add_vertex(s.vertex(v).point));
        }
    }
    // For each corner, on top and below: where the incoming side ends and the outgoing one starts.
    let mut ends: Vec<[[(VertexId, Point3); 2]; 2]> = Vec::with_capacity(n);
    for j in 0..n {
        let at = |v: VertexId| (vmap[v.index()], s.vertex(v).point);
        let corner = |up: bool| if up { corner_top[j] } else { feet[j] };
        let mut pair = |up: bool| -> Option<[(VertexId, Point3); 2]> {
            if chosen[j].is_some() {
                let p = s.vertex(corner(up)).point;
                let a = p - dirs[(j + n - 1) % n] * setback;
                let b = p + dirs[j] * setback;
                Some([(out.add_vertex(a), a), (out.add_vertex(b), b)])
            } else {
                let (v, p) = at(corner(up));
                Some([(v?, p); 2])
            }
        };
        let below = pair(false)?;
        let above = pair(true)?;
        ends.push([below, above]);
    }
    let cut: BTreeSet<EdgeId> = (0..n)
        .filter(|&j| chosen[j].is_some() || chosen[(j + 1) % n].is_some())
        .flat_map(|j| {
            [
                s.coedge(wall_loops[j][0]).edge,
                s.coedge(wall_loops[j][2]).edge,
            ]
        })
        .chain((0..n).filter(|&j| chosen[j].is_some()).map(|j| uprights[j]))
        .collect();
    let mut emap: Vec<Option<EdgeId>> = vec![None; s.edge_ids().count()];
    for e in s.edge_ids() {
        if cut.contains(&e) {
            continue;
        }
        let x = s.edge(e);
        let (a, b) = (vmap[x.start.index()]?, vmap[x.end.index()]?);
        emap[e.index()] = Some(out.add_edge(x.curve.clone()?, x.range, a, b));
    }
    // Each cut side, below and on top, run the way its edge ran: from its start's outgoing end to
    // its end's incoming end.
    let mut sides: Vec<[Option<(EdgeId, Line)>; 2]> = vec![[None, None]; n];
    for j in 0..n {
        if chosen[j].is_none() && chosen[(j + 1) % n].is_none() {
            continue;
        }
        for (level, k) in [(0usize, 2usize), (1, 0)] {
            let e = s.coedge(wall_loops[j][k]).edge;
            let from = ends[j][level][1];
            let to = ends[(j + 1) % n][level][0];
            // The edge ran from corner j to corner j + 1, or back.
            let forward = s.edge(e).start == if level == 1 { corner_top[j] } else { feet[j] };
            sides[j][level] = Some(if forward {
                line(&mut out, from, to)?
            } else {
                line(&mut out, to, from)?
            });
        }
    }
    // Each round's contacts up the walls, from the bottom, and its conics: from the outgoing
    // side's contact through the corner to the incoming side's, as the section blend draws them.
    let weights = vec![1.0, w, 1.0];
    let conic = |a: Point3, corner: Point3, b: Point3| -> Option<NurbsCurve> {
        NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![b, corner, a],
            Some(weights.clone()),
        )
        .ok()
    };
    struct Round {
        contacts: [(EdgeId, Line); 2],
        conics: [EdgeId; 2],
        curve: NurbsCurve,
    }
    let mut rounds: Vec<Option<Round>> = (0..n).map(|_| None).collect();
    for j in 0..n {
        if chosen[j].is_none() {
            continue;
        }
        let [below, above] = ends[j];
        let contact_a = line(&mut out, below[0], above[0])?;
        let contact_b = line(&mut out, below[1], above[1])?;
        let foot = s.vertex(feet[j]).point;
        let curve = conic(below[0].1, foot, below[1].1)?;
        let top_curve = conic(above[0].1, pt(j), above[1].1)?;
        let low = out.add_edge(
            Curve::Nurbs(Box::new(curve.clone())),
            (0.0, 1.0),
            below[1].0,
            below[0].0,
        );
        let high = out.add_edge(
            Curve::Nurbs(Box::new(top_curve)),
            (0.0, 1.0),
            above[1].0,
            above[0].0,
        );
        rounds[j] = Some(Round {
            contacts: [contact_a, contact_b],
            conics: [low, high],
            curve,
        });
    }

    // The faces in the body's order, then the rounds in the order asked.
    let wall_of: HashMap<FaceId, usize> = wall_faces
        .iter()
        .enumerate()
        .map(|(j, &f)| (f, j))
        .collect();
    let side_of: HashMap<EdgeId, usize> = (0..n)
        .flat_map(|j| {
            [
                (s.coedge(wall_loops[j][0]).edge, j),
                (s.coedge(wall_loops[j][2]).edge, j),
            ]
        })
        .collect();
    let mut faces: Vec<FaceId> = Vec::with_capacity(n + 2 + edges.len());
    for f in s.face_ids() {
        let face = s.face(f);
        let nf = out.add_face(face.surface.clone(), face.reversed, face.names.clone());
        faces.push(nf);
        let Surface::Plane(pl) = &face.surface else {
            return None;
        };
        let frame = pl.frame;
        // A side's coedge as it now runs, cut back or kept.
        let side_spec = |c: CoedgeId, level: usize| -> Option<CoedgeSpec> {
            let co = s.coedge(c);
            let j = side_of[&co.edge];
            Some(match &sides[j][level] {
                Some((e, l)) => spec(*e, co.reversed, on_plane(&frame, l.origin, l.dir)),
                None => spec(emap[co.edge.index()]?, co.reversed, co.pcurve.clone()),
            })
        };
        let seed = |p: Point3| {
            let l = frame.to_local(p);
            PCurve::Projected {
                seed: Vec2::new(l.x, l.y),
            }
        };
        let specs = if f == top {
            // Counter-clockwise: into each rounded corner along its incoming side, across its
            // conic against the conic's run, out along the outgoing side.
            let mut specs = Vec::with_capacity(n + edges.len());
            for (j, &c) in tcs.iter().enumerate() {
                if let Some(round) = &rounds[j] {
                    specs.push(spec(round.conics[1], true, seed(ends[j][1][0].1)));
                }
                specs.push(side_spec(c, 1)?);
            }
            specs
        } else if f == bottom {
            // Clockwise about the axis: each rounded corner after the outgoing side, its conic
            // along its run.
            let mut specs = Vec::with_capacity(n + edges.len());
            for &c in &bcs {
                specs.push(side_spec(c, 0)?);
                let j = side_of[&s.coedge(c).edge];
                if let Some(round) = &rounds[j] {
                    specs.push(spec(round.conics[0], false, seed(ends[j][0][1].1)));
                }
            }
            specs
        } else {
            let j = *wall_of.get(&f)?;
            let next = (j + 1) % n;
            let lp = wall_loops[j];
            // An upright kept, or the round's contact in its place, which runs up the wall.
            let upright = |c: CoedgeId, k: usize, round: Option<&Round>| {
                let co = s.coedge(c);
                Some(match round {
                    Some(r) => {
                        let (e, l) = &r.contacts[k];
                        let up = s.coedge_end(c) == corner_top[if k == 0 { next } else { j }];
                        spec(*e, !up, on_plane(&frame, l.origin, l.dir))
                    }
                    None => spec(emap[co.edge.index()]?, co.reversed, co.pcurve.clone()),
                })
            };
            vec![
                side_spec(lp[0], 1)?,
                upright(lp[1], 1, rounds[j].as_ref())?,
                side_spec(lp[2], 0)?,
                upright(lp[3], 0, rounds[next].as_ref())?,
            ]
        };
        out.add_loop(nf, specs);
    }
    for &e in edges {
        let j = corner_of[&e];
        let round = rounds[j].as_ref()?;
        let surface = Surface::Extrusion(Box::new(Extrusion {
            curve: Curve::Nurbs(Box::new(round.curve.clone())),
            dir: d,
        }));
        // The conic runs from the outgoing side's contact (u = 0) to the incoming side's (u = 1)
        // against the outline, so the surface's own normal points into the solid. Its loop runs
        // up the outgoing contact, along the top conic, down the incoming contact and back along
        // the bottom conic.
        let nf = out.add_face(surface, true, [FaceName::new(feature, "round")]);
        let [(a, _), (b, _)] = &round.contacts;
        out.add_loop(
            nf,
            vec![
                spec(*b, false, affine(0.0, 0.0, 0.0, 1.0)),
                spec(round.conics[1], false, affine(0.0, h, 1.0, 0.0)),
                spec(*a, true, affine(1.0, 0.0, 0.0, 1.0)),
                spec(round.conics[0], true, affine(0.0, 0.0, 1.0, 0.0)),
            ],
        );
        faces.push(nf);
    }
    let sh = out.add_shell(faces);
    out.add_solid_of(vec![sh], s.solid(solid).outer);
    out.pair_radial();

    // The new outline's pieces in order round it, each held in a convex polygon in the top's
    // plane: a side as it is left, a conic its control triangle.
    let flat = |p: Point3| {
        let l = top_frame.to_local(p);
        Vec2::new(l.x, l.y)
    };
    let mut pieces: Vec<[Vec2; 3]> = Vec::new();
    let mut shortest = h;
    for j in 0..n {
        if chosen[j].is_some() {
            let [a, b] = ends[j][1];
            pieces.push([flat(a.1), flat(pt(j)), flat(b.1)]);
            shortest = shortest.min(setback);
        }
        let (from, to) = (ends[j][1][1].1, ends[(j + 1) % n][1][0].1);
        pieces.push([flat(from), flat(to), flat(to)]);
        shortest = shortest.min(from.dist(to));
    }
    let m = pieces.len();
    let apart_enough = shortest >= MARGIN
        && (0..m).all(|i| {
            (i + 2..m)
                .filter(|&k| !(i == 0 && k == m - 1))
                .all(|k| apart(&pieces[i], &pieces[k]) >= MARGIN)
        });
    let issues = if apart_enough {
        check::check_structure(&out)
    } else {
        check::check(&out)
    };
    if !issues.is_empty() {
        return None;
    }
    #[cfg(test)]
    {
        let (b, u) = BUILT.get();
        BUILT.set((b + 1, u + usize::from(apart_enough)));
    }
    Some(out)
}

#[cfg(test)]
mod tests;
