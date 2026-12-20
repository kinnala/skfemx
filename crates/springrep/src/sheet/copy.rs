//! Sheets copied from faces: the faces of a solid as a sheet, and a sheet turned over.

use crate::{
    boolean::csi::curve_distance,
    check,
    error::{Error, Result, invalid},
    hash::{HashMap, HashSet},
    tol,
    topo::{Brep, CoedgeId, CoedgeSpec, EdgeId, FaceId, PCurve, VertexId},
};

/// A sheet of copies of `faces` of `s`, each keeping its surface, its outward normal and its names:
/// faces that share an edge in `s` share it in the sheet, and each edge only one of them uses is on
/// the sheet's boundary. Each piece of faces joined edge to edge is a shell. The sheet's face `i` is
/// the copy of `faces[i]`.
pub fn from_faces(s: &Brep, faces: &[FaceId]) -> Result<Brep> {
    if faces.is_empty() {
        return invalid("a sheet needs at least one face");
    }
    let mut seen = faces.to_vec();
    seen.sort();
    seen.dedup();
    if seen.len() != faces.len() {
        return invalid("a sheet takes each face once");
    }
    copied(s, faces, false)
}

/// `sheet` turned over: the same faces with their outward normals and their loops reversed, so
/// that its front is the side that was its back. Face `i` is the copy of face `i` of `sheet`.
pub fn flipped(sheet: &Brep) -> Result<Brep> {
    let faces: Vec<FaceId> = sheet.face_ids().collect();
    copied(sheet, &faces, true)
}

/// Copies of `faces` of `s` as a checked sheet, each turned over when `flip`.
pub(super) fn copied(s: &Brep, faces: &[FaceId], flip: bool) -> Result<Brep> {
    let mut out = Brep::new();
    let mut vertices: HashMap<VertexId, VertexId> = HashMap::default();
    let mut edges: HashMap<EdgeId, EdgeId> = HashMap::default();
    let mut vertex = |out: &mut Brep, v: VertexId| {
        *vertices.entry(v).or_insert_with(|| {
            let w = out.add_vertex(s.vertex(v).point);
            out.set_vertex_tolerance(w, s.vertex_tolerance(v));
            w
        })
    };
    let mut copies = Vec::with_capacity(faces.len());
    for &f in faces {
        let face = s.face(f);
        let g = out.add_face(
            face.surface.clone(),
            face.reversed != flip,
            face.names.iter().cloned(),
        );
        copies.push(g);
        for &lp in &face.loops {
            let mut specs = Vec::new();
            for &c in &s.lp(lp).coedges {
                let co = s.coedge(c);
                let edge = match edges.get(&co.edge) {
                    Some(&e) => e,
                    None => {
                        let x = s.edge(co.edge);
                        let start = vertex(&mut out, x.start);
                        let end = vertex(&mut out, x.end);
                        let e = match &x.curve {
                            Some(curve) => out.add_edge(curve.clone(), x.range, start, end),
                            None => out.add_degenerate_edge(start, x.range),
                        };
                        out.set_edge_tolerance(e, s.edge_tolerance(co.edge));
                        edges.insert(co.edge, e);
                        e
                    }
                };
                specs.push(CoedgeSpec {
                    edge,
                    reversed: co.reversed != flip,
                    pcurve: pcurve(s, c, flip, false),
                });
            }
            if flip {
                specs.reverse();
            }
            out.add_loop(g, specs);
        }
    }
    finish(out, &copies)
}

/// A sheet like [`from_faces`], joining whole edges of different bodies where their ends and
/// quarter points meet within `tolerance` (default [`tol::LINEAR`]). The first curve is kept and
/// the edges and vertices at a join carry the gap it closes.
///
/// Face `i` copies `faces[i]`. Each shell faces the way its first face does. A face turned over
/// to agree with it has `reversed` opposite to its source.
pub fn from_faces_of(faces: &[(&Brep, FaceId)], tolerance: Option<f64>) -> Result<Brep> {
    if faces.is_empty() {
        return invalid("a sheet needs at least one face");
    }
    let tolerance = tolerance.unwrap_or(tol::LINEAR);
    if !tolerance.is_finite() || tolerance < 0.0 {
        return invalid("a joining tolerance that is not a finite length");
    }
    let mut out = Brep::new();
    let mut bodies: HashMap<*const Brep, Body> = HashMap::default();
    let mut uses: HashMap<EdgeId, Vec<(usize, bool)>> = HashMap::default();
    for (i, &(s, f)) in faces.iter().enumerate() {
        let body = bodies.entry(std::ptr::from_ref(s)).or_default();
        if !body.faces.insert(f) {
            return invalid("a sheet takes each face once");
        }
        for &lp in &s.face(f).loops {
            for &c in &s.lp(lp).coedges {
                let co = s.coedge(c);
                let copy = body.edge(&mut out, s, co.edge, tolerance);
                uses.entry(copy.edge)
                    .or_default()
                    .push((i, co.reversed ^ copy.reversed));
            }
        }
    }
    let flip = turns(faces.len(), uses)?;
    let mut copies = Vec::with_capacity(faces.len());
    for (i, &(s, f)) in faces.iter().enumerate() {
        let body = &bodies[&std::ptr::from_ref(s)];
        let face = s.face(f);
        let g = out.add_face(
            face.surface.clone(),
            face.reversed ^ flip[i],
            face.names.iter().cloned(),
        );
        copies.push(g);
        for &lp in &face.loops {
            let mut specs = Vec::new();
            for &c in &s.lp(lp).coedges {
                let co = s.coedge(c);
                let copy = body.edges[&co.edge];
                specs.push(CoedgeSpec {
                    edge: copy.edge,
                    reversed: co.reversed ^ copy.reversed ^ flip[i],
                    pcurve: pcurve(s, c, flip[i], copy.project),
                });
            }
            if flip[i] {
                specs.reverse();
            }
            out.add_loop(g, specs);
        }
    }
    finish(out, &copies)
}

#[derive(Clone, Copy)]
struct EdgeCopy {
    edge: EdgeId,
    reversed: bool,
    project: bool,
}

#[derive(Default)]
struct Body {
    faces: HashSet<FaceId>,
    vertices: HashMap<VertexId, VertexId>,
    edges: HashMap<EdgeId, EdgeCopy>,
}

impl Body {
    fn vertex(&mut self, out: &mut Brep, s: &Brep, v: VertexId, tolerance: f64) -> VertexId {
        if let Some(&w) = self.vertices.get(&v) {
            return w;
        }
        let p = s.vertex(v).point;
        let mut t = s.vertex_tolerance(v);
        let w = match out.vertex_ids().find(|&w| {
            tol::within(p.dist(out.vertex(w).point), tolerance, p)
                && !self.vertices.values().any(|&u| u == w)
        }) {
            Some(w) => {
                t = t
                    .max(out.vertex_tolerance(w))
                    .max(p.dist(out.vertex(w).point));
                w
            }
            None => out.add_vertex(p),
        };
        out.set_vertex_tolerance(w, t);
        self.vertices.insert(v, w);
        w
    }

    fn edge(&mut self, out: &mut Brep, s: &Brep, e: EdgeId, tolerance: f64) -> EdgeCopy {
        if let Some(&copy) = self.edges.get(&e) {
            return copy;
        }
        let x = s.edge(e);
        let start = self.vertex(out, s, x.start, tolerance);
        let end = self.vertex(out, s, x.end, tolerance);
        let mut t = s.edge_tolerance(e);
        if let Some(curve) = &x.curve {
            for edge in out.edge_ids() {
                let y = out.edge(edge);
                if !((start, end) == (y.start, y.end) || (start, end) == (y.end, y.start))
                    || self.edges.values().any(|c| c.edge == edge)
                {
                    continue;
                }
                let Some(kept) = &y.curve else { continue };
                let (lo, hi) = y.range;
                let mut gap = 0.0_f64;
                for u in [0.25, 0.5, 0.75] {
                    let p = kept.eval(lo + (hi - lo) * u);
                    gap = gap.max(curve_distance(curve, x.range, p).0);
                }
                if !tol::within(gap, tolerance, out.vertex(start).point) {
                    continue;
                }
                let reversed = if start == end {
                    kept.d1(lo).1.dot(curve.d1(x.range.0).1) < 0.0
                } else {
                    start != y.start
                };
                for (v, w) in [(x.start, start), (x.end, end)] {
                    gap = gap.max(s.vertex(v).point.dist(out.vertex(w).point));
                }
                t = t.max(out.edge_tolerance(edge)).max(gap);
                out.set_edge_tolerance(edge, t);
                for v in [start, end] {
                    out.set_vertex_tolerance(v, out.vertex_tolerance(v).max(t));
                }
                let copy = EdgeCopy {
                    edge,
                    reversed,
                    project: true,
                };
                self.edges.insert(e, copy);
                return copy;
            }
        }
        let edge = match &x.curve {
            Some(curve) => out.add_edge(curve.clone(), x.range, start, end),
            None => out.add_degenerate_edge(start, x.range),
        };
        out.set_edge_tolerance(edge, t);
        let copy = EdgeCopy {
            edge,
            reversed: false,
            project: false,
        };
        self.edges.insert(e, copy);
        copy
    }
}

fn turns(n: usize, uses: HashMap<EdgeId, Vec<(usize, bool)>>) -> Result<Vec<bool>> {
    let mut neighbours = vec![Vec::new(); n];
    for users in uses.values() {
        match users.as_slice() {
            &[(a, u), (b, v)] => {
                neighbours[a].push((b, u == v));
                neighbours[b].push((a, u == v));
            }
            [_] => {}
            _ => return invalid("a sheet edge has more than two uses"),
        }
    }
    let mut flip = vec![false; n];
    let mut seen = vec![false; n];
    for first in 0..n {
        if seen[first] {
            continue;
        }
        seen[first] = true;
        let mut stack = vec![first];
        while let Some(i) = stack.pop() {
            for &(j, turn) in &neighbours[i] {
                let want = flip[i] ^ turn;
                if !seen[j] {
                    flip[j] = want;
                    seen[j] = true;
                    stack.push(j);
                } else if flip[j] != want {
                    return invalid("the faces of a sheet cannot agree on a front");
                }
            }
        }
    }
    Ok(flip)
}

fn pcurve(s: &Brep, c: CoedgeId, flip: bool, project: bool) -> PCurve {
    let co = s.coedge(c);
    if project || (flip && matches!(co.pcurve, PCurve::Projected { .. })) {
        // A meridian can cross a pole even when it has no angular travel.
        let ts = check::coedge_params(s, c, 32);
        let seed = s.coedge_uvs(c, &ts)[if flip { 32 } else { 0 }];
        PCurve::Projected { seed }
    } else {
        co.pcurve.clone()
    }
}

fn finish(mut out: Brep, copies: &[FaceId]) -> Result<Brep> {
    // Shells: faces joined through the edges two of them use.
    let mut group: Vec<usize> = (0..copies.len()).collect();
    fn root(group: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while group[r] != r {
            r = group[r];
        }
        group[i] = r;
        r
    }
    for e in out.edge_ids() {
        let users: Vec<usize> = out
            .edge_uses(e)
            .iter()
            .map(|&c| out.coedge_face(c).index())
            .collect();
        for w in users.windows(2) {
            let (a, b) = (root(&mut group, w[0]), root(&mut group, w[1]));
            group[a] = b;
        }
    }
    let mut shells: Vec<(usize, Vec<FaceId>)> = Vec::new();
    for (i, &g) in copies.iter().enumerate() {
        let r = root(&mut group, i);
        match shells.iter_mut().find(|(k, _)| *k == r) {
            Some((_, fs)) => fs.push(g),
            None => shells.push((r, vec![g])),
        }
    }
    for (_, fs) in shells {
        out.add_shell(fs);
    }
    let issues = check::check_sheet(&out);
    if !issues.is_empty() {
        return Err(Error::InvalidResult(
            issues.into_iter().map(|i| i.message).collect(),
        ));
    }
    Ok(out)
}
