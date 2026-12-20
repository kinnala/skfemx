//! Chamfers of a convex polyhedron built outright, as the polyhedron its planes and the chamfers'
//! planes bound.
//!
//! A chamfer of a straight edge between two planes, set back `d` on both, takes the sliver between
//! the edge and its bevel plane, the plane through the two lines `d` from the edge on its faces.
//! On a convex polyhedron whose every vertex but the edge's two lies on the kept side of that
//! plane, the plane meets the solid in the sliver's face alone, and the chamfer is the solid cut by
//! the plane. Chamfers of different sizes are taken each from the solid and kept where all keep
//! the solid, so they are the solid cut by all their planes; chamfers of one size are made
//! together, which is the same where none shares a vertex with another or reaches what another
//! takes. The solid so cut is the convex polyhedron of the faces' planes and the bevel planes,
//! each face the polygon its plane keeps of the others' half-spaces (I. E. Sutherland and G. W.
//! Hodgman, "Reentrant polygon clipping", Communications of the ACM 17, 1974, pp. 32–42).

use crate::hash::HashMap;
use std::collections::BTreeSet;

use crate::{
    geom::{Curve, Line, Plane, Surface},
    math::{Frame, Point3, Vec3},
    measure, tol,
    topo::{Brep, CoedgeSpec, EdgeId, FaceId, FaceName, PCurve, VertexId},
};

/// A plane bounding the polyhedron: its outward unit normal, its offset (`n·x ≤ c` inside), and
/// the face it carries.
struct Bound {
    n: Vec3,
    c: f64,
    surface: Surface,
    reversed: bool,
    names: BTreeSet<FaceName>,
}

/// A chamfer's sliver: its distance, its bevel plane's outward unit normal and offset, its
/// corners, and the edge's two vertices.
struct Sliver {
    d: f64,
    m: Vec3,
    c: f64,
    corners: Vec<Point3>,
    ends: [VertexId; 2],
}

/// The plane face `f`'s outward unit normal and offset.
fn outward(s: &Brep, f: FaceId) -> Option<(Vec3, f64)> {
    let face = s.face(f);
    let Surface::Plane(p) = &face.surface else {
        return None;
    };
    let n = if face.reversed { -p.frame.z } else { p.frame.z };
    Some((n, n.dot(p.frame.origin)))
}

/// The vertices at either end of `e` and those of the edges leaving each, but `e`.
fn ends(s: &Brep, e: EdgeId) -> Option<[(VertexId, [EdgeId; 2]); 2]> {
    let x = s.edge(e);
    let at = |v: VertexId| -> Option<(VertexId, [EdgeId; 2])> {
        let here: Vec<EdgeId> = s
            .edge_ids()
            .filter(|&g| g != e && (s.edge(g).start == v || s.edge(g).end == v))
            .collect();
        let [a, b] = here[..] else { return None };
        Some((v, [a, b]))
    };
    Some([at(x.start)?, at(x.end)?])
}

/// `s` with each of `edges` chamfered at its own distance as [`super::chamfer_distances`] makes
/// it, built outright; `None` unless `s` is one convex polyhedron, every edge is between two of
/// its faces with only its own two vertices beyond its bevel plane, and no two edges of one
/// distance share a vertex or reach each other's slivers. `feature` names the bevel faces.
pub(super) fn chamfered(s: &Brep, edges: &[(EdgeId, f64)], feature: &str) -> Option<Brep> {
    let mut solids = s.solid_ids();
    let (Some(solid), None) = (solids.next(), solids.next()) else {
        return None;
    };
    let [shell] = s.solid(solid).shells[..] else {
        return None;
    };
    let scale = measure::loose_bbox(s).diagonal().max(1.0);
    let margin = 1e-6 * scale;
    let points: Vec<Point3> = s.vertex_ids().map(|v| s.vertex(v).point).collect();
    let mut bounds: Vec<Bound> = Vec::new();
    for &f in &s.shell(shell).faces {
        let face = s.face(f);
        let (n, c) = outward(s, f)?;
        if face.loops.len() != 1 || points.iter().any(|p| n.dot(*p) > c + tol::LINEAR) {
            return None;
        }
        bounds.push(Bound {
            n,
            c,
            surface: face.surface.clone(),
            reversed: face.reversed,
            names: face.names.clone(),
        });
    }
    if s.edge_ids()
        .any(|e| !matches!(s.edge(e).curve, Some(Curve::Line(_))))
    {
        return None;
    }
    // Each edge's bevel plane, and the sliver's corners: its two vertices and where the plane
    // crosses the edges leaving them.
    let mut slivers: Vec<Sliver> = Vec::new();
    for &(e, d) in edges {
        if !(d.is_finite() && d > tol::LINEAR) {
            return None;
        }
        let x = s.edge(e);
        let faces: Vec<FaceId> = s.edge_uses(e).iter().map(|&c| s.coedge_face(c)).collect();
        let [f, g] = faces[..] else { return None };
        let ((nf, _), (ng, _)) = (outward(s, f)?, outward(s, g)?);
        let (p, q) = (s.vertex(x.start).point, s.vertex(x.end).point);
        let u = (q - p).unit()?;
        // Along each face away from the edge, square to it.
        let into = |n: Vec3, other: Vec3| {
            let a = u.cross(n);
            if a.dot(other) < 0.0 { a } else { -a }
        };
        let (af, ag) = (into(nf, ng), into(ng, nf));
        let (tf, tg) = (p + af * d, p + ag * d);
        let mut m = (tf - tg).cross(u).unit()?;
        if m.dot(nf + ng) < 0.0 {
            m = -m;
        }
        let c = m.dot(tf);
        let [(v0, out0), (v1, out1)] = ends(s, e)?;
        let mut corners = vec![p, q];
        for (v, out) in [(v0, out0), (v1, out1)] {
            for g in out {
                let y = s.edge(g);
                let w = if y.start == v { y.end } else { y.start };
                let (a, b) = (s.vertex(v).point, s.vertex(w).point);
                let (ha, hb) = (m.dot(a) - c, m.dot(b) - c);
                if ha <= margin || hb >= -margin {
                    return None;
                }
                corners.push(a + (b - a) * (ha / (ha - hb)));
            }
        }
        for v in s.vertex_ids() {
            if v != v0 && v != v1 && m.dot(s.vertex(v).point) > c - margin {
                return None;
            }
        }
        slivers.push(Sliver {
            d,
            m,
            c,
            corners,
            ends: [v0, v1],
        });
    }
    for (i, a) in slivers.iter().enumerate() {
        for b in &slivers[i + 1..] {
            if a.d != b.d {
                continue;
            }
            if a.ends.iter().any(|v| b.ends.contains(v))
                || b.corners.iter().any(|&p| a.m.dot(p) > a.c - margin)
                || a.corners.iter().any(|&p| b.m.dot(p) > b.c - margin)
            {
                return None;
            }
        }
    }
    for (k, &Sliver { m, c, .. }) in slivers.iter().enumerate() {
        let frame = Frame::new(m * c, m, m.any_perpendicular()).ok()?;
        bounds.push(Bound {
            n: m,
            c,
            surface: Surface::Plane(Plane { frame }),
            reversed: false,
            names: BTreeSet::from([FaceName::new(feature, format!("bevel_{k}"))]),
        });
    }
    polyhedron(&bounds, scale, margin)
}

/// The convex polyhedron the planes `bounds` bound, a face on each plane that keeps a polygon of
/// the others' half-spaces; `None` where its corners do not come out each where exactly three of
/// the planes meet, clear of every other by `margin`.
fn polyhedron(bounds: &[Bound], scale: f64, margin: f64) -> Option<Brep> {
    let mut b = Brep::new();
    let mut vertices: Vec<VertexId> = Vec::new();
    let mut vertex = |b: &mut Brep, p: Point3| -> VertexId {
        match vertices
            .iter()
            .find(|&&v| b.vertex(v).point.dist(p) <= margin)
        {
            Some(&v) => v,
            None => {
                let v = b.add_vertex(p);
                vertices.push(v);
                v
            }
        }
    };
    let mut rings: Vec<(usize, Vec<VertexId>)> = Vec::new();
    for (k, bound) in bounds.iter().enumerate() {
        // A square on the plane far larger than the solid, clipped by every other half-space.
        let (x, y) = (
            bound.n.any_perpendicular(),
            bound.n.cross(bound.n.any_perpendicular()),
        );
        let o = bound.n * bound.c;
        let r = 1e3 * scale;
        let mut ring: Vec<Point3> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .iter()
            .map(|&(i, j)| o + x * (i * r) + y * (j * r))
            .collect();
        // Counter-clockwise about the outward normal.
        if (ring[1] - ring[0]).cross(ring[2] - ring[1]).dot(bound.n) < 0.0 {
            ring.reverse();
        }
        for (j, other) in bounds.iter().enumerate() {
            if j == k || ring.is_empty() {
                continue;
            }
            let h = |p: Point3| other.n.dot(p) - other.c;
            let mut kept = Vec::with_capacity(ring.len() + 1);
            for i in 0..ring.len() {
                let (p, q) = (ring[i], ring[(i + 1) % ring.len()]);
                let (hp, hq) = (h(p), h(q));
                if hp <= 0.0 {
                    kept.push(p);
                }
                if (hp < 0.0 && hq > 0.0) || (hp > 0.0 && hq < 0.0) {
                    kept.push(p + (q - p) * (hp / (hp - hq)));
                }
            }
            ring = kept;
        }
        // Points within the margin of each other are one corner.
        let mut ids: Vec<VertexId> = Vec::new();
        for p in ring {
            let v = vertex(&mut b, p);
            if ids.last() != Some(&v) && ids.first() != Some(&v) || ids.is_empty() {
                ids.push(v);
            }
        }
        if ids.len() >= 3 {
            rings.push((k, ids));
        }
    }
    // Every corner where exactly three planes meet, clear of the rest.
    for &v in &vertices {
        let p = b.vertex(v).point;
        let on = bounds
            .iter()
            .filter(|bd| (bd.n.dot(p) - bd.c).abs() <= margin)
            .count();
        if on != 3 || bounds.iter().any(|bd| bd.n.dot(p) - bd.c > margin) {
            return None;
        }
    }
    let mut edges: HashMap<(VertexId, VertexId), EdgeId> = HashMap::default();
    let mut uses: HashMap<EdgeId, usize> = HashMap::default();
    let mut faces = Vec::new();
    for (k, ids) in rings {
        let bound = &bounds[k];
        let f = b.add_face(bound.surface.clone(), bound.reversed, bound.names.clone());
        let mut specs = Vec::new();
        for i in 0..ids.len() {
            let (p0, p1) = (ids[i], ids[(i + 1) % ids.len()]);
            let key = if p0 < p1 { (p0, p1) } else { (p1, p0) };
            let edge = match edges.get(&key) {
                Some(&e) => e,
                None => {
                    let (line, len) = Line::through(b.vertex(key.0).point, b.vertex(key.1).point)?;
                    let e = b.add_edge(Curve::Line(line), (0.0, len), key.0, key.1);
                    edges.insert(key, e);
                    e
                }
            };
            *uses.entry(edge).or_default() += 1;
            specs.push(CoedgeSpec {
                edge,
                reversed: key.0 != p0,
                pcurve: PCurve::Projected {
                    seed: bound.surface.project(b.vertex(p0).point),
                },
            });
        }
        b.add_loop(f, specs);
        faces.push(f);
    }
    if uses.values().any(|&n| n != 2) {
        return None;
    }
    let shell = b.add_shell(faces);
    b.add_solid(vec![shell]);
    crate::check::check(&b).is_empty().then_some(b)
}
