//! A section blend's face sewn into the solid, where cutting its tool away would take nothing but
//! the sliver along its edge.
//!
//! The tool is a prism along the edge, run through the whole solid, on a loop that holds the
//! edge's corner. Seen along the edge, the solid's faces other than the edge's two and the planes
//! it ends on all lie clear of that loop's hull, and the end planes' and the two faces' edges do
//! too, but for the edge itself and the four edges at its ends. Then the tool meets the solid
//! only between the edge's two faces and its end planes, and what the cut leaves is the solid with
//! the blend face sewn in from end plane to end plane ([`sew`](super::super::sew)). The blend
//! face's ends on the planes are its section carried along the edge onto them: a map that keeps
//! lines and ratios, so a rational Bézier section goes to the rational Bézier on the mapped
//! control points with the same weights (L. Piegl and W. Tiller, The NURBS Book, 2nd ed., 1997,
//! section 4.2, invariance under affine maps).

use std::collections::BTreeSet;

use super::super::{Picked, run, sew, strip::Strip};
use crate::{
    geom::{Curve, NurbsCurve, Surface},
    math::{Frame, Point3, Vec2, Vec3},
    profile::{Profile, ProfileLoop, Segment},
    sweep::extrude_unchecked,
    tol,
    topo::{Brep, CoedgeSpec, EdgeId, FaceId, FaceName, PCurve, VertexId},
};

/// The convex hull of `pts`, counter-clockwise, by Andrew's monotone chain (A. M. Andrew,
/// "Another efficient algorithm for convex hulls in two dimensions", Information Processing
/// Letters 9, 1979, pp. 216–219).
fn hull(mut pts: Vec<Vec2>) -> Vec<Vec2> {
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    pts.dedup_by(|a, b| a.dist(*b) <= 1e-12);
    if pts.len() < 3 {
        return pts;
    }
    let turn = |o: Vec2, a: Vec2, b: Vec2| (a - o).cross(b - o);
    let mut out: Vec<Vec2> = Vec::with_capacity(2 * pts.len());
    for pass in 0..2 {
        let floor = out.len();
        let ordered: Box<dyn Iterator<Item = &Vec2>> = if pass == 0 {
            Box::new(pts.iter())
        } else {
            Box::new(pts.iter().rev())
        };
        for &p in ordered {
            while out.len() >= floor + 2 && turn(out[out.len() - 2], out[out.len() - 1], p) <= 0.0 {
                out.pop();
            }
            out.push(p);
        }
        out.pop();
    }
    out
}

/// Whether the convex hulls of `a` and `b` lie more than `gap` apart: some side of one has all of
/// the other beyond it (the separating axis theorem for convex polygons).
fn apart(a: &[Vec2], b: &[Vec2], gap: f64) -> bool {
    let sides = |h: &[Vec2]| -> Vec<Vec2> {
        (0..h.len())
            .filter_map(|i| {
                let d = h[(i + 1) % h.len()] - h[i];
                let n = Vec2::new(d.y, -d.x);
                (n.norm() > 0.0).then(|| n * (1.0 / n.norm()))
            })
            .collect()
    };
    let (ha, hb) = (hull(a.to_vec()), hull(b.to_vec()));
    sides(&ha).into_iter().chain(sides(&hb)).any(|n| {
        let span = |h: &[Vec2]| {
            h.iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                    (lo.min(p.dot(n)), hi.max(p.dot(n)))
                })
        };
        let ((alo, ahi), (blo, bhi)) = (span(&ha), span(&hb));
        blo - ahi > gap || alo - bhi > gap
    })
}

/// Points whose hull holds edge `e` of `b`: its ends and, on a rational curve of positive
/// weights, its control points; `None` on a curve of any other kind.
fn edge_hull(b: &Brep, e: EdgeId) -> Option<Vec<Point3>> {
    let x = b.edge(e);
    let mut out = vec![b.vertex(x.start).point, b.vertex(x.end).point];
    match x.curve.as_ref()? {
        Curve::Line(_) => {}
        Curve::Nurbs(n) if n.weights().is_none_or(|w| w.iter().all(|&w| w > 0.0)) => {
            out.extend_from_slice(n.control_points());
        }
        _ => return None,
    }
    Some(out)
}

fn edges_of(b: &Brep, f: FaceId) -> impl Iterator<Item = EdgeId> + '_ {
    b.face(f)
        .loops
        .iter()
        .flat_map(move |&lp| b.lp(lp).coedges.iter().map(move |&c| b.coedge(c).edge))
}

/// A plane face's outward unit normal and a point of it.
fn plane(b: &Brep, f: FaceId) -> Option<(Vec3, Point3)> {
    let face = b.face(f);
    let Surface::Plane(p) = &face.surface else {
        return None;
    };
    Some((
        if face.reversed { -p.frame.z } else { p.frame.z },
        p.frame.origin,
    ))
}

/// One edge's blend face, ready to sew: the strip, the edge as picked, the strip's names, the
/// frame its section is drawn in, the points whose hull holds that section's loop there, and the
/// points (the edge's corner, its two contacts and the blend section's control points) whose
/// hull holds everything the cut changes, as seen along the edge.
pub(super) struct Piece {
    picked: Picked,
    strip: Strip,
    names: BTreeSet<FaceName>,
    frame: Frame,
    held: Vec<Vec2>,
    sliver: Vec<Point3>,
}

/// The blend face that cutting the prism on `lp` along `frame.z` from `s` would leave on its
/// convex edge `e` between planes: the loop's points lie in `frame`'s xy plane, its corners are
/// `held`, and `sliver` is the edge's corner and its two contacts; the face is named under
/// `feature`. `None` where the prism may meet the solid anywhere but along `e` between the
/// planes at its ends.
#[allow(clippy::too_many_arguments)]
pub(super) fn piece(
    s: &Brep,
    e: EdgeId,
    frame: &Frame,
    len: f64,
    lp: &ProfileLoop,
    held: &[Vec2],
    sliver: [Vec2; 3],
    feature: &str,
) -> Option<Piece> {
    let d = frame.z;
    let flat = |p: Point3| {
        let l = frame.to_local(p);
        Vec2::new(l.x, l.y)
    };
    let gap = 10.0 * tol::LINEAR;
    // The blend's section, a rational Bézier of positive weights, lies within its control points'
    // hull.
    let section = lp.segments.iter().find_map(|sg| match &sg.segment {
        Segment::Bezier { ctrl, weights } if weights.iter().all(|&w| w > 0.0) => {
            Some((ctrl.clone(), weights.clone()))
        }
        _ => None,
    })?;
    let held: Vec<Vec2> = held.iter().chain(&section.0).copied().collect();
    let held = &held[..];
    let x = s.edge(e);
    let coedges: [_; 2] = s.edge_uses(e).try_into().ok()?;
    if run::convex(s, coedges[0]) != Some(true) {
        return None;
    }
    let faces = coedges.map(|c| s.coedge_face(c));
    let (na, nb) = (plane(s, faces[0])?.0, plane(s, faces[1])?.0);
    // Each end of the edge: the plane it ends on, and that plane's two edges at the end.
    let mut ends: Vec<(VertexId, FaceId, [EdgeId; 2])> = Vec::new();
    for v in [x.start, x.end] {
        let here: Vec<EdgeId> = s
            .edge_ids()
            .filter(|&g| {
                let y = s.edge(g);
                g != e && !y.is_degenerate() && (y.start == v || y.end == v)
            })
            .collect();
        let [g, h] = here[..] else { return None };
        let mut others: Vec<FaceId> = [g, h]
            .iter()
            .flat_map(|&k| s.edge_uses(k).iter().map(|&c| s.coedge_face(c)))
            .filter(|f| !faces.contains(f))
            .collect();
        others.sort_unstable();
        others.dedup();
        let [end] = others[..] else { return None };
        let (n, _) = plane(s, end)?;
        if n.dot(d).abs() < 1e-3 {
            return None;
        }
        ends.push((v, end, [g, h]));
    }
    if ends[0].1 == ends[1].1 {
        return None;
    }
    let own: BTreeSet<FaceId> = faces
        .iter()
        .copied()
        .chain(ends.iter().map(|x| x.1))
        .collect();
    let near: BTreeSet<EdgeId> = std::iter::once(e)
        .chain(ends.iter().flat_map(|x| x.2))
        .collect();
    for f in s.face_ids() {
        let edges: Vec<EdgeId> = if own.contains(&f) {
            // The two faces and the end planes: each edge on its own, but for those at the edge.
            for g in edges_of(s, f).filter(|g| !near.contains(g)) {
                let pts: Vec<Vec2> = edge_hull(s, g)?.into_iter().map(flat).collect();
                if !apart(held, &pts, gap) {
                    return None;
                }
            }
            continue;
        } else {
            edges_of(s, f).collect()
        };
        // A plane face, or a surface swept along the edge, lies within its boundary's hull as seen
        // along the edge.
        match &s.face(f).surface {
            Surface::Plane(_) => {}
            Surface::Extrusion(x) if x.dir.cross(d).norm() <= 1e-12 * x.dir.norm() => {}
            _ => return None,
        }
        let mut pts = Vec::new();
        for g in edges {
            pts.extend(edge_hull(s, g)?.into_iter().map(flat));
        }
        if !apart(held, &pts, gap) {
            return None;
        }
    }

    // The tool, as the cut would make it, for its blend face's surface and contacts; only that face
    // is kept, in a solid the sewing checks.
    let tool = extrude_unchecked(
        &Profile {
            loops: vec![lp.clone()],
        },
        frame,
        len,
        feature,
    )
    .ok()?;
    let mut swept = tool
        .face_ids()
        .filter(|&f| matches!(tool.face(f).surface, Surface::Extrusion(_)));
    let (Some(blend), None) = (swept.next(), swept.next()) else {
        return None;
    };
    let face = tool.face(blend);
    // Onto end plane `k`, along the edge.
    let onto = |k: usize, p: Point3| {
        let (n, o) = plane(s, ends[k].1).expect("checked a plane");
        p + d * (n.dot(o - p) / n.dot(d))
    };
    // The tool face's two contacts, on face 0 then face 1, each with the way the face's loop
    // runs it along the edge.
    let mut contacts: [Option<(Curve, f64, PCurve)>; 2] = [None, None];
    let [lp0] = face.loops[..] else { return None };
    for &c in &tool.lp(lp0).coedges {
        let co = tool.coedge(c);
        let edge = tool.edge(co.edge);
        let Some(Curve::Line(l)) = &edge.curve else {
            continue;
        };
        let k = (0..2).find(|&k| {
            let (n, o) = plane(s, faces[k]).expect("checked a plane");
            n.dot(l.origin - o).abs() <= gap && n.dot(l.dir).abs() <= 1e-9
        })?;
        let sense = l.dir.dot(d) * if co.reversed { -1.0 } else { 1.0 };
        if contacts[k].is_some() {
            return None;
        }
        contacts[k] = Some((Curve::Line(l.clone()), sense, co.pcurve.clone()));
    }
    let [Some((line0, sense0, along0)), Some((line1, sense1, along1))] = contacts else {
        return None;
    };
    if sense0 * sense1 >= 0.0 {
        return None;
    }
    // The strip: its corners on each end plane, by face; its contacts; its ends.
    let mut strip = Brep::new();
    let on = |line: &Curve, k: usize| {
        let Curve::Line(l) = line else {
            unreachable!("a contact is a line")
        };
        onto(k, l.origin)
    };
    let corners: Vec<[Point3; 2]> = (0..2).map(|k| [on(&line0, k), on(&line1, k)]).collect();
    let vs: Vec<[VertexId; 2]> = corners
        .iter()
        .map(|c| c.map(|p| strip.add_vertex(p)))
        .collect();
    let param = |line: &Curve, p: Point3| {
        let Curve::Line(l) = line else {
            unreachable!("a contact is a line")
        };
        (p - l.origin).dot(l.dir)
    };
    let mut lines = Vec::new();
    for (j, line) in [&line0, &line1].into_iter().enumerate() {
        let (t0, t1) = (param(line, corners[0][j]), param(line, corners[1][j]));
        let edge = if t0 <= t1 {
            strip.add_edge(line.clone(), (t0, t1), vs[0][j], vs[1][j])
        } else {
            strip.add_edge(line.clone(), (t1, t0), vs[1][j], vs[0][j])
        };
        if (t1 - t0).abs() <= gap {
            return None;
        }
        lines.push(edge);
    }
    // Each end: the section carried onto the plane, from whichever face's corner the section
    // starts at.
    let mut arcs = Vec::new();
    for k in 0..2 {
        let ctrl: Vec<Point3> = section
            .0
            .iter()
            .map(|q| onto(k, frame.to_world(Vec3::new(q.x, q.y, 0.0))))
            .collect();
        let deg = ctrl.len() - 1;
        let mut knots = vec![0.0; deg + 1];
        knots.extend(vec![1.0; deg + 1]);
        let (first, last) = (ctrl[0], ctrl[deg]);
        let curve = NurbsCurve::new(deg, knots, ctrl, Some(section.1.clone())).ok()?;
        let at = |p: Point3| (0..2).find(|&j| corners[k][j].dist(p) <= gap);
        let (Some(a), Some(b)) = (at(first), at(last)) else {
            return None;
        };
        if a == b {
            return None;
        }
        let exact = along_extrusion(&face.surface, &curve);
        arcs.push((
            strip.add_edge(
                Curve::Nurbs(Box::new(curve)),
                (0.0, 1.0),
                vs[k][a],
                vs[k][b],
            ),
            a,
            exact,
        ));
    }
    // Round the loop the way the tool's face runs: along contact 0 the way it runs it, across
    // the end it reaches, back along contact 1, and across the other end.
    let low = if (corners[1][0] - corners[0][0]).dot(d) > 0.0 {
        0
    } else {
        1
    };
    let (from, to) = if sense0 > 0.0 {
        (low, 1 - low)
    } else {
        (1 - low, low)
    };
    let surface = face.surface.clone();
    // Each coedge: its edge, whether it runs against it, where it starts, its use, and the
    // tool's own parameters along it where they hold for the edge's curve as they are.
    let own = |pc: PCurve| matches!(pc, PCurve::Affine { .. }).then_some(pc);
    let runs = [
        (
            lines[0],
            strip.edge(lines[0]).start != vs[from][0],
            corners[from][0],
            sew::Use::Contact(0),
            own(along0),
        ),
        (
            arcs[to].0,
            arcs[to].1 != 0,
            corners[to][0],
            sew::Use::Cross,
            arcs[to].2.clone(),
        ),
        (
            lines[1],
            strip.edge(lines[1]).start != vs[to][1],
            corners[to][1],
            sew::Use::Contact(1),
            own(along1),
        ),
        (
            arcs[from].0,
            arcs[from].1 != 1,
            corners[from][1],
            sew::Use::Cross,
            arcs[from].2.clone(),
        ),
    ];
    let uses: Vec<(EdgeId, sew::Use)> = runs.iter().map(|r| (r.0, r.3)).collect();
    let specs: Vec<CoedgeSpec> = runs
        .into_iter()
        .map(|(edge, reversed, start, _, pcurve)| CoedgeSpec {
            edge,
            reversed,
            pcurve: pcurve.unwrap_or_else(|| PCurve::Projected {
                seed: surface.project(start),
            }),
        })
        .collect();
    let f = strip.add_face(surface.clone(), face.reversed, face.names.clone());
    strip.add_loop(f, specs);
    // The tool's blend face faces out of the tool, toward the solid's inside.
    let p = strip.vertex(vs[0][0]).point;
    let uv = surface.project(p);
    let n = surface.normal(uv.x, uv.y);
    let inward = if face.reversed { -n } else { n };
    if inward.dot(na + nb) >= 0.0 {
        return None;
    }
    let picked = Picked {
        edge: e,
        pairs: BTreeSet::new(),
        faces,
        coedges,
    };
    Some(Piece {
        picked,
        strip: Strip { face: strip, uses },
        names: face.names.clone(),
        frame: *frame,
        held: held.to_vec(),
        sliver: sliver
            .iter()
            .chain(&section.0)
            .map(|q| frame.to_world(Vec3::new(q.x, q.y, 0.0)))
            .collect(),
    })
}

/// How far a control point of a carried section may lie from where the extrusion's own would be
/// carried to, in mm: far inside the tolerance, and far outside rounding.
const CARRIED: f64 = 1e-11;

/// The straight parameter curve on the extrusion `s` of `curve`, the extrusion's own curve carried
/// along the extrusion's direction: of the same degree and knots, with the same weights, each
/// control point the extrusion curve's in the same order, or the reverse on mirrored knots, moved
/// by the same multiple `v` of the direction. A rational curve moved by a vector is the curve on
/// its control points so moved, with the same weights and parameter (L. Piegl and W. Tiller, The
/// NURBS Book, 2nd ed., 1997, section 4.2), so `curve(t)` is the surface's point `(t, v)`, or
/// `(a + b − t, v)` reversed over the knots' span `[a, b]`; a control point off by at most
/// [`CARRIED`] moves the curve by at most that, its points being the control points' weighted
/// means. `None` where it is not such a curve.
fn along_extrusion(s: &Surface, curve: &NurbsCurve) -> Option<PCurve> {
    if !sew::exact_pcurves() {
        return None;
    }
    let Surface::Extrusion(x) = s else {
        return None;
    };
    let Curve::Nurbs(own) = &x.curve else {
        return None;
    };
    let (theirs, ours) = (own.control_points(), curve.control_points());
    if own.degree() != curve.degree() || theirs.len() != ours.len() || ours.is_empty() {
        return None;
    }
    let weights = |w: Option<&[f64]>, i: usize| w.map_or(1.0, |w| w[i]);
    let n = ours.len();
    let knots = own.knots();
    let (a, b) = (knots[0], knots[knots.len() - 1]);
    let fits = |at: &dyn Fn(usize) -> usize| -> Option<f64> {
        let v = (ours[0] - theirs[at(0)]).dot(x.dir);
        (0..n)
            .all(|i| {
                let j = at(i);
                let (wo, wt) = (weights(curve.weights(), i), weights(own.weights(), j));
                (wo - wt).abs() <= 1e-12 * wt.abs()
                    && (ours[i] - (theirs[j] + x.dir * v)).norm() <= CARRIED
            })
            .then_some(v)
    };
    if knots == curve.knots()
        && let Some(v) = fits(&|i| i)
    {
        return Some(PCurve::Affine {
            origin: Vec2::new(0.0, v),
            dir: Vec2::new(1.0, 0.0),
        });
    }
    let mirrored = knots
        .iter()
        .rev()
        .zip(curve.knots())
        .all(|(k, c)| a + b - k == *c);
    let v = fits(&|i| n - 1 - i).filter(|_| mirrored)?;
    Some(PCurve::Affine {
        origin: Vec2::new(a + b, v),
        dir: Vec2::new(-1.0, 0.0),
    })
}

/// `s` with every piece's blend face sewn in, each built on `s` alone: what cutting their tools
/// one after another would leave, where all run along one direction and none comes near what
/// another changes (each one's section loop clear of the hull of every other's changes, seen
/// along the edges); `None` otherwise, or where the sewing fails.
pub(super) fn sewn(s: &Brep, pieces: Vec<Piece>, feature: &str) -> Option<Brep> {
    let gap = 10.0 * tol::LINEAR;
    for (i, a) in pieces.iter().enumerate() {
        let flat = |p: Point3| {
            let l = a.frame.to_local(p);
            Vec2::new(l.x, l.y)
        };
        for (j, b) in pieces.iter().enumerate() {
            if i == j {
                continue;
            }
            if b.frame.z.cross(a.frame.z).norm() > 1e-12 {
                return None;
            }
            let theirs: Vec<Vec2> = b.sliver.iter().map(|&p| flat(p)).collect();
            if !apart(&a.held, &theirs, gap) {
                return None;
            }
        }
    }
    let n = pieces.len();
    let mut picked = Vec::with_capacity(n);
    let mut strips = Vec::with_capacity(n);
    let mut names = Vec::with_capacity(n);
    for p in pieces {
        picked.push(p.picked);
        strips.push(Some(p.strip));
        names.push(p.names);
    }
    let hosts: Vec<usize> = (0..n).collect();
    sew::sewn_strips(s, &picked, strips, &hosts, &vec![true; n], &names, feature).ok()
}
