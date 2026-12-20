//! The closest distance between two sets of faces, edges and vertices, from the exact geometry.
//!
//! Both sides are meshed, and the closest pair of mesh pieces gives the distance to within the two
//! meshes' deflections. Every pair of pieces that close to it seeds a Newton search for a
//! stationary point of the exact distance between the surfaces, curves and points they come from,
//! and a result counts only where both its points lie on their face or edge. The true minimum lies
//! in the basin of one of those seeds, so the least result is exact. Where a surface's nearest
//! point lies outside its face, the face's minimum is on its boundary, which its edges' pieces
//! cover. Whether a point lies on its face, and whether one solid holds another, are asked of the
//! exact faces, as the booleans ask them: the meshes only seed the search. Solids that share
//! material are at distance zero: a vertex of one, or the middle of an edge, clearly inside the
//! other says so before either is meshed, and a corner of one's mesh clearly inside the other
//! before the search.
//!
//! A whole arena that is one solid in closed form, a solid torus or a solid proved convex, is not
//! meshed where the answer has a closed form (see `Form`): its nearest point to a point, a ball's
//! distance from it, two convex polyhedra a plane parts or that meet, two convex solids turned
//! about one axis, and two cylinders side by side. Nor is anything a ball is measured against
//! whose faces lie on planes, spheres and cylinders and whose edges are lines and circles: the
//! ball's centre's nearest point of it has a closed form (see `ball_from`).

use crate::hash::HashMap;
use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use crate::{
    boolean::{
        classify,
        csi::signed_distance,
        domain::{Cells, Domain, DomainOf, Run, Where},
        face_domain,
    },
    error::Result,
    geom::{Curve, Surface},
    math::{Aabb, Point3, Vec2, Vec3},
    mesh::{
        self,
        bvh::{Bvh, on_segment, on_triangle, segment_triangle, segments},
    },
    rays::{Rays, Region, Ring},
    tol,
    topo::{Brep, EdgeId, FaceId, SolidId, VertexId},
};

/// What one side of a distance is: faces, edges, vertices and solids of one arena. A face brings
/// its edges and vertices, an edge its vertices, and a solid its faces, and counts its inside too.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Selection {
    pub faces: Vec<FaceId>,
    pub edges: Vec<EdgeId>,
    pub vertices: Vec<VertexId>,
    pub solids: Vec<SolidId>,
}

impl Selection {
    /// Every solid of the arena, inside and boundary.
    pub fn body(b: &Brep) -> Selection {
        Selection {
            solids: b.solid_ids().collect(),
            ..Selection::default()
        }
    }

    pub fn face(f: FaceId) -> Selection {
        Selection {
            faces: vec![f],
            ..Selection::default()
        }
    }

    pub fn faces(faces: impl IntoIterator<Item = FaceId>) -> Selection {
        Selection {
            faces: faces.into_iter().collect(),
            ..Selection::default()
        }
    }

    pub fn edge(e: EdgeId) -> Selection {
        Selection {
            edges: vec![e],
            ..Selection::default()
        }
    }

    pub fn edges(edges: impl IntoIterator<Item = EdgeId>) -> Selection {
        Selection {
            edges: edges.into_iter().collect(),
            ..Selection::default()
        }
    }

    pub fn vertex(v: VertexId) -> Selection {
        Selection {
            vertices: vec![v],
            ..Selection::default()
        }
    }
}

/// The closest distance between two selections, and a point of each at that distance.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Closest {
    pub distance: f64,
    pub on_a: Point3,
    pub on_b: Point3,
}

/// Which entity a mesh piece or a candidate point belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Entity {
    Face(FaceId),
    Edge(EdgeId),
    Vertex(VertexId),
}

/// A piece of one side's mesh: a face's triangle, an edge's segment between two curve parameters,
/// or a vertex.
#[derive(Clone, Copy, Debug)]
enum Piece {
    Tri(FaceId, [Point3; 3]),
    Seg(EdgeId, [Point3; 2]),
    Pt(VertexId, Point3),
}

impl Piece {
    fn entity(&self) -> Entity {
        match *self {
            Piece::Tri(f, _) => Entity::Face(f),
            Piece::Seg(e, _) => Entity::Edge(e),
            Piece::Pt(v, _) => Entity::Vertex(v),
        }
    }

    fn bbox(&self) -> Aabb {
        let mut bb = Aabb::EMPTY;
        match self {
            Piece::Tri(_, p) => p.iter().for_each(|&q| bb.add(q)),
            Piece::Seg(_, p) => p.iter().for_each(|&q| bb.add(q)),
            Piece::Pt(_, p) => bb.add(*p),
        }
        bb
    }
}

/// What a selection names, expanded: a face with its edges, an edge with its vertices.
struct Extent<'a> {
    b: &'a Brep,
    faces: Vec<FaceId>,
    edges: Vec<EdgeId>,
    vertices: Vec<VertexId>,
    /// The faces of the selected solids, for whether a point lies inside one.
    solid_faces: Vec<FaceId>,
    /// The arena's own memo of the selection's mesh pieces, where the selection is every solid of
    /// the arena or every face.
    kept: Option<&'a OnceLock<Result<Arc<Meshed>>>>,
}

/// A side's solids' exact faces, each with its box widened by the tolerance: worked out when a
/// point is first asked about, and kept for one distance.
type Domains = OnceCell<Vec<(Domain, Aabb)>>;

/// A selection's mesh pieces, and the hierarchy of their boxes.
#[derive(Debug)]
pub(crate) struct Meshed {
    pieces: Vec<Piece>,
    /// Over each piece's box, in the pieces' order.
    tree: Bvh,
    bbox: Aabb,
    deflection: f64,
}

/// One side: what it names, and its mesh.
struct Side<'a> {
    on: Extent<'a>,
    mesh: Arc<Meshed>,
}

impl<'a> Extent<'a> {
    fn new(b: &'a Brep, sel: &Selection) -> Extent<'a> {
        let mut solid_faces: Vec<FaceId> =
            sel.solids.iter().flat_map(|&s| b.solid_faces(s)).collect();
        solid_faces.sort();
        solid_faces.dedup();
        let mut faces = sel.faces.clone();
        faces.extend(&solid_faces);
        faces.sort();
        faces.dedup();
        let mut edges = sel.edges.clone();
        for &f in &faces {
            for &lp in &b.face(f).loops {
                edges.extend(b.lp(lp).coedges.iter().map(|&co| b.coedge(co).edge));
            }
        }
        edges.sort();
        edges.dedup();
        let mut vertices = sel.vertices.clone();
        for &e in &edges {
            vertices.extend([b.edge(e).start, b.edge(e).end]);
        }
        vertices.sort();
        vertices.dedup();

        let mut solids = sel.solids.clone();
        solids.sort();
        solids.dedup();
        let bare = sel.edges.is_empty() && sel.vertices.is_empty();
        let kept = if bare && sel.faces.is_empty() && b.solid_ids().eq(solids.iter().copied()) {
            Some(&b.arena().solids)
        } else if bare && sel.solids.is_empty() && b.face_ids().eq(faces.iter().copied()) {
            Some(&b.arena().faces)
        } else {
            None
        };
        Extent {
            b,
            faces,
            edges,
            vertices,
            solid_faces,
            kept,
        }
    }

    /// The exact faces of this side's solids.
    fn domains<'d>(&self, kept: &'d Domains) -> Vec<(&'d Domain, Aabb)> {
        let pad = Vec3::new(tol::LINEAR, tol::LINEAR, tol::LINEAR);
        let build = || {
            let padded = |f: FaceId| {
                let bb = crate::measure::face_box(self.b, f);
                Aabb {
                    min: bb.min - pad,
                    max: bb.max + pad,
                }
            };
            self.solid_faces
                .iter()
                .map(|&f| (face_domain(self.b, f), padded(f)))
                .collect()
        };
        kept.get_or_init(build)
            .iter()
            .map(|(d, bb)| (d, *bb))
            .collect()
    }

    /// Face `f`'s exact domain, where it is a face of this side's solids and theirs are worked out.
    fn domain<'d>(&self, kept: &'d Domains, f: FaceId) -> Option<&'d Domain> {
        let i = self.solid_faces.binary_search(&f).ok()?;
        Some(&kept.get()?[i].0)
    }

    /// A vertex of `other`, or the middle of one of its edges, that one of this side's solids
    /// holds, farther than the tolerance from the surface of every face of the solids whose box
    /// reaches it: a point of `other` inside this side, so the two share it. A few of those in
    /// the solids' box are asked; where none is held, `None`. Neither side is meshed for it.
    fn holds_point(&self, other: &Extent, kept: &Domains) -> Option<Point3> {
        if self.solid_faces.is_empty() {
            return None;
        }
        let mut bb = Aabb::EMPTY;
        for &f in &self.solid_faces {
            bb.union(&crate::measure::face_box(self.b, f));
        }
        let within = |bb: &Aabb, p: Point3| (0..3).all(|k| p[k] >= bb.min[k] && p[k] <= bb.max[k]);
        let ends = other.vertices.iter().map(|&v| other.b.vertex(v).point);
        let mids = other.edges.iter().filter_map(|&e| {
            let e = other.b.edge(e);
            let c = e.curve.as_ref()?;
            Some(c.eval(0.5 * (e.range.0 + e.range.1)))
        });
        let inside: Vec<Point3> = ends.chain(mids).filter(|&p| within(&bb, p)).collect();
        if inside.is_empty() {
            return None;
        }
        let faces = self.domains(kept);
        let n = inside.len();
        let tries = n.min(HELD_TRIES);
        (0..tries).map(|k| inside[k * n / tries]).find(|&p| {
            let clear = |(d, bb): &(&Domain, Aabb)| {
                !within(bb, p) || signed_distance(&d.surface, p).abs() > tol::LINEAR
            };
            faces.iter().all(clear) && classify::contains(&faces, p) == Some(true)
        })
    }
}

impl Meshed {
    fn new(on: &Extent) -> Result<Meshed> {
        let b = on.b;
        let seed = mesh::seed_mesh(b)?;
        let (m, opt) = (&seed.mesh, &seed.options);
        let tri = |t: &[u32; 3]| t.map(|i| m.positions[i as usize]);
        let mut pieces = Vec::new();
        for (f, range) in &m.faces {
            if on.faces.binary_search(f).is_ok() {
                pieces.extend(
                    m.triangles[range.clone()]
                        .iter()
                        .map(|t| Piece::Tri(*f, tri(t))),
                );
            }
        }
        for &e in &on.edges {
            let edge = b.edge(e);
            let Some(c) = &edge.curve else { continue };
            let (t0, t1) = edge.range;
            let ts = mesh::edge_params(c, t0, t1, opt);
            for w in ts.windows(2) {
                pieces.push(Piece::Seg(e, [c.eval(w[0]), c.eval(w[1])]));
            }
        }
        for &v in &on.vertices {
            pieces.push(Piece::Pt(v, b.vertex(v).point));
        }
        let boxes: Vec<Aabb> = pieces.iter().map(Piece::bbox).collect();
        let mut bbox = Aabb::EMPTY;
        boxes.iter().for_each(|bb| bbox.union(bb));
        Ok(Meshed {
            pieces,
            tree: Bvh::of_boxes(boxes),
            bbox,
            deflection: opt.linear,
        })
    }
}

impl<'a> Side<'a> {
    fn new(b: &'a Brep, sel: &Selection) -> Result<Side<'a>> {
        Side::meshed(Extent::new(b, sel))
    }

    fn meshed(on: Extent<'a>) -> Result<Side<'a>> {
        let build = || Meshed::new(&on).map(Arc::new);
        let mesh = match on.kept {
            Some(kept) => kept.get_or_init(build).clone()?,
            None => build()?,
        };
        Ok(Side { on, mesh })
    }

    /// The exact geometry an entity lies on.
    fn geo(&self, e: Entity) -> Geo<'a> {
        match e {
            Entity::Face(f) => Geo::Surface(&self.on.b.face(f).surface),
            Entity::Edge(id) => {
                let edge = self.on.b.edge(id);
                let (t0, t1) = edge.range;
                match &edge.curve {
                    Some(c) => Geo::Curve(c, t0.min(t1), t0.max(t1)),
                    None => Geo::Point(self.on.b.vertex(edge.start).point),
                }
            }
            Entity::Vertex(v) => Geo::Point(self.on.b.vertex(v).point),
        }
    }
}

impl Side<'_> {
    /// Whether one of this side's solids holds `inner`'s, given that their boundaries do not meet:
    /// then every point of `inner`'s boundary is in or every one is out, and one of its mesh's
    /// corners, which lie on its exact boundary, says which. The solid's own classifier decides,
    /// on the exact faces: a corner within the mesh's deflection of this side's boundary falls
    /// either side of the mesh, as a dowel a hair smaller than its hole does all round. The point,
    /// in both, where it holds.
    fn holds(&self, inner: &Side, kept: &Domains, rays: Option<&Rays>) -> Option<Point3> {
        if self.on.solid_faces.is_empty() {
            return None;
        }
        // Only a solid whose box holds the other's can hold it.
        let (outer, within) = (self.mesh.bbox, inner.mesh.bbox);
        let pad = self.mesh.deflection + inner.mesh.deflection;
        if (0..3).any(|k| within.min[k] < outer.min[k] - pad || within.max[k] > outer.max[k] + pad)
        {
            return None;
        }
        // A corner no ray decides lies on this side's boundary within rounding: the next is asked.
        let first = |contains: &dyn Fn(Point3) -> Option<bool>| {
            corners(&inner.mesh.pieces)
                .take(16)
                .find_map(|p| contains(p).map(|inside| inside.then_some(p)))
                .flatten()
        };
        match rays {
            Some(rays) => first(&|p| rays.parity(p)),
            None => {
                let faces = self.on.domains(kept);
                first(&|p| classify::contains(&faces, p))
            }
        }
    }

    /// A corner of `other`'s mesh that one of this side's solids holds, farther from this side's
    /// mesh than the mesh can lie from the faces: inside by more than
    /// the tolerance, where the classifier is exact, so the two share material there. A few
    /// corners spread over those in this side's box are asked; where none is held, `None`.
    fn holds_corner(&self, other: &Side, kept: &Domains, rays: Option<&Rays>) -> Option<Point3> {
        if self.on.solid_faces.is_empty() {
            return None;
        }
        let (bb, pad) = (self.mesh.bbox, self.mesh.deflection);
        let boxed = |p: Point3| (0..3).all(|k| p[k] >= bb.min[k] - pad && p[k] <= bb.max[k] + pad);
        let inside: Vec<Point3> = corners(&other.mesh.pieces).filter(|&p| boxed(p)).collect();
        if inside.is_empty() {
            return None;
        }
        let clear = 2.0 * self.mesh.deflection + tol::LINEAR;
        let mut hits = Vec::new();
        let mut is_clear = |p: Point3| {
            self.mesh
                .tree
                .within(&Aabb { min: p, max: p }, clear, &mut hits);
            hits.iter().all(|&i| gap(p, &self.mesh.pieces[i]) > clear)
        };
        let n = inside.len();
        let tries = n.min(HELD_TRIES);
        let held = |p: Point3| match rays {
            Some(rays) => rays.parity(p) == Some(true),
            None => classify::contains(&self.on.domains(kept), p) == Some(true),
        };
        (0..tries)
            .map(|k| inside[k * n / tries])
            .find(|&p| is_clear(p) && held(p))
    }
}

/// Corners of a side's mesh asked whether the other side's solid holds them: enough, spread over
/// the side, that solids sharing a fair part of their volume show it.
const HELD_TRIES: usize = 16;

/// The corners of mesh pieces, every one on its entity's exact geometry.
fn corners(pieces: &[Piece]) -> impl Iterator<Item = Point3> + '_ {
    pieces.iter().flat_map(|p| match *p {
        Piece::Tri(_, t) => t.to_vec(),
        Piece::Seg(_, s) => s.to_vec(),
        Piece::Pt(_, q) => vec![q],
    })
}

/// How far point `p` lies from mesh piece `x`.
fn gap(p: Point3, x: &Piece) -> f64 {
    match x {
        Piece::Tri(_, t) => p.dist(on_triangle(p, t)),
        Piece::Seg(_, s) => p.dist(on_segment(p, s[0], s[1])),
        Piece::Pt(_, q) => p.dist(*q),
    }
}

/// The exact geometry under one side of a candidate, with its free parameters.
#[derive(Clone, Copy)]
enum Geo<'a> {
    Point(Point3),
    /// A curve over its edge's range.
    Curve(&'a Curve, f64, f64),
    Surface(&'a Surface),
}

/// A point, its first derivatives by each free parameter, and its second.
type Jet = (Point3, [Vec3; 2], [[Vec3; 2]; 2]);

impl Geo<'_> {
    fn dim(&self) -> usize {
        match self {
            Geo::Point(_) => 0,
            Geo::Curve(..) => 1,
            Geo::Surface(_) => 2,
        }
    }

    fn eval(&self, x: &[f64]) -> Jet {
        let z = Vec3::ZERO;
        match *self {
            Geo::Point(p) => (p, [z; 2], [[z; 2]; 2]),
            Geo::Curve(c, ..) => {
                let (p, d, dd) = c.d2(x[0]);
                (p, [d, z], [[dd, z], [z, z]])
            }
            // The surface gives first derivatives; the second come in closed form on the analytic
            // surfaces, and elsewhere from their central differences, which only steer the
            // search: the gradient it stops on is exact.
            Geo::Surface(s) => {
                let (u, v) = (x[0], x[1]);
                let (p, su, sv) = s.d1(u, v);
                if let Some(second) = analytic_second(s, u, v) {
                    return (p, [su, sv], second);
                }
                let (hu, hv) = (1e-6 * (1.0 + u.abs()), 1e-6 * (1.0 + v.abs()));
                let (_, su1, sv1) = s.d1(u + hu, v);
                let (_, su0, sv0) = s.d1(u - hu, v);
                let (_, su2, sv2) = s.d1(u, v + hv);
                let (_, su3, sv3) = s.d1(u, v - hv);
                let suu = (su1 - su0) * (0.5 / hu);
                let svv = (sv2 - sv3) * (0.5 / hv);
                let suv = ((sv1 - sv0) * (0.5 / hu) + (su2 - su3) * (0.5 / hv)) * 0.5;
                (p, [su, sv], [[suu, suv], [suv, svv]])
            }
        }
    }

    /// Keeps a curve's parameter in its range.
    /// A curve's parameter kept in its edge's range: held at an end, or, on an edge that closes
    /// on itself, carried round to the other.
    fn clamp(&self, x: &mut [f64]) {
        if let Geo::Curve(_, lo, hi) = *self {
            x[0] = match self.closes() {
                Some(period) => lo + (x[0] - lo).rem_euclid(period),
                None => x[0].clamp(lo, hi),
            };
        }
    }

    /// The period of a curve whose range runs once round it, an edge whose two ends are one
    /// point: a foot just past that point is past neither end.
    fn closes(&self) -> Option<f64> {
        let Geo::Curve(c, lo, hi) = *self else {
            return None;
        };
        c.period().filter(|&w| hi - lo >= w * (1.0 - 1e-12))
    }

    /// The parameters of the point of the geometry nearest `p`, near it.
    fn seed(&self, p: Point3) -> [f64; 2] {
        match *self {
            Geo::Point(_) => [0.0; 2],
            Geo::Curve(c, lo, hi) => [c.project(p, lo, hi), 0.0],
            Geo::Surface(s) => {
                let uv = s.project(p);
                [uv.x, uv.y]
            }
        }
    }
}

/// The second partial derivatives of an analytic surface at `(u, v)`, `[[Suu, Suv], [Suv, Svv]]`,
/// from its closed form (see [`Surface::d1`]): along `u` each turns about the axis, so the radial
/// direction `e(u)` turns into `t(u) = de/du` and that into `−e(u)`.
fn analytic_second(s: &Surface, u: f64, v: f64) -> Option<[[Vec3; 2]; 2]> {
    let z = Vec3::ZERO;
    let turn = |f: &crate::math::Frame| {
        let (su, cu) = u.sin_cos();
        (f.x * cu + f.y * su, f.y * cu - f.x * su)
    };
    Some(match s {
        Surface::Plane(_) => [[z, z], [z, z]],
        Surface::Cylinder(c) => {
            let (e, _) = turn(&c.frame);
            [[e * -c.radius, z], [z, z]]
        }
        Surface::Cone(c) => {
            let (e, t) = turn(&c.frame);
            let (sa, _) = c.half_angle.sin_cos();
            [[e * -(c.radius + v * sa), t * sa], [t * sa, z]]
        }
        Surface::Sphere(b) => {
            let (e, t) = turn(&b.frame);
            let (sv, cv) = v.sin_cos();
            let r = b.radius;
            let uv = t * (-r * sv);
            [[e * (-r * cv), uv], [uv, (e * cv + b.frame.z * sv) * -r]]
        }
        Surface::Torus(t) => {
            let (e, d) = turn(&t.frame);
            let (sv, cv) = v.sin_cos();
            let uv = d * (-t.minor * sv);
            [
                [e * -(t.major + t.minor * cv), uv],
                [uv, (e * cv + t.frame.z * sv) * -t.minor],
            ]
        }
        _ => return None,
    })
}

/// A stationary point of the distance between `a` and `b` near the seeds, by Newton's method with
/// a damping that keeps each step downhill; the points and their distance.
fn descend(a: Geo, b: Geo, sa: [f64; 2], sb: [f64; 2]) -> (Point3, Point3, [f64; 4]) {
    let (da, db) = (a.dim(), b.dim());
    let n = da + db;
    let mut z = [sa[0], sa[1], sb[0], sb[1]];
    let split = |z: &[f64; 4]| ([z[0], z[1]], [z[2], z[3]]);
    let value = |z: &[f64; 4]| {
        let (xa, xb) = split(z);
        let (p, ..) = a.eval(&xa);
        let (q, ..) = b.eval(&xb);
        let r = p - q;
        0.5 * r.dot(r)
    };
    // Variables in order: a's first `da`, then b's first `db`, at their slots in `z`.
    let slot = |i: usize| if i < da { i } else { 2 + i - da };
    let mut damp = 0.0;
    for _ in 0..200 {
        let (xa, xb) = split(&z);
        let (p, pd, pdd) = a.eval(&xa);
        let (q, qd, qdd) = b.eval(&xb);
        let r = p - q;
        let f = 0.5 * r.dot(r);
        let col = |i: usize| if i < da { pd[i] } else { -qd[i - da] };
        let mut g = [0.0; 4];
        let mut h = [[0.0; 4]; 4];
        for i in 0..n {
            g[i] = r.dot(col(i));
            for j in 0..n {
                let second = match (i < da, j < da) {
                    (true, true) => r.dot(pdd[i][j]),
                    (false, false) => -r.dot(qdd[i - da][j - da]),
                    _ => 0.0,
                };
                h[i][j] = col(i).dot(col(j)) + second;
            }
        }
        // A curve parameter held at an end of its range by a gradient pushing past it stays.
        let mut free = [true; 4];
        for (i, f) in free.iter_mut().enumerate().take(n) {
            let geo = if i < da { a } else { b };
            if let Geo::Curve(_, lo, hi) = geo
                && geo.closes().is_none()
            {
                let x = z[slot(i)];
                if (x <= lo && g[i] > 0.0) || (x >= hi && g[i] < 0.0) {
                    *f = false;
                }
            }
        }
        let scale = (0..n).map(|i| h[i][i].abs()).fold(1e-300, f64::max);
        let mut improved = false;
        for _ in 0..30 {
            let Some(step) = solve(&h, &g, &free, n, damp * scale) else {
                damp = (damp * 10.0).max(1e-12);
                continue;
            };
            let mut next = z;
            for i in 0..n {
                next[slot(i)] -= step[i];
            }
            let (mut na, mut nb) = split(&next);
            a.clamp(&mut na);
            b.clamp(&mut nb);
            let next = [na[0], na[1], nb[0], nb[1]];
            if value(&next) < f {
                let moved = (0..4).map(|k| (next[k] - z[k]).abs()).fold(0.0, f64::max);
                z = next;
                damp *= 0.1;
                improved = moved > 1e-15 * (1.0 + z.iter().fold(0.0f64, |m, x| m.max(x.abs())));
                break;
            }
            damp = (damp * 10.0).max(1e-12);
        }
        if !improved {
            break;
        }
    }
    let (xa, xb) = split(&z);
    (a.eval(&xa).0, b.eval(&xb).0, z)
}

/// `(H + λ·I)⁻¹ g` over the free variables, by Cholesky; `None` where that is not positive
/// definite, which more damping cures.
#[allow(clippy::needless_range_loop)]
fn solve(
    h: &[[f64; 4]; 4],
    g: &[f64; 4],
    free: &[bool; 4],
    n: usize,
    lambda: f64,
) -> Option<[f64; 4]> {
    let idx: Vec<usize> = (0..n).filter(|&i| free[i]).collect();
    let m = idx.len();
    let mut out = [0.0; 4];
    if m == 0 {
        return Some(out);
    }
    let mut l = [[0.0; 4]; 4];
    for i in 0..m {
        for j in 0..=i {
            let mut s = h[idx[i]][idx[j]] + if i == j { lambda } else { 0.0 };
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = [0.0; 4];
    for i in 0..m {
        let mut s = g[idx[i]];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = [0.0; 4];
    for i in (0..m).rev() {
        let mut s = y[i];
        for k in i + 1..m {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    for i in 0..m {
        out[idx[i]] = x[i];
    }
    Some(out)
}

/// The closest points of two mesh pieces, and their distance.
fn piece_distance(a: &Piece, b: &Piece) -> (f64, Point3, Point3) {
    match (a, b) {
        (Piece::Pt(_, p), Piece::Pt(_, q)) => (p.dist(*q), *p, *q),
        (Piece::Pt(_, p), Piece::Seg(_, s)) => {
            let q = on_segment(*p, s[0], s[1]);
            (p.dist(q), *p, q)
        }
        (Piece::Seg(..), Piece::Pt(..)) => flip(piece_distance(b, a)),
        (Piece::Pt(_, p), Piece::Tri(_, t)) => {
            let q = on_triangle(*p, t);
            (p.dist(q), *p, q)
        }
        (Piece::Tri(..), Piece::Pt(..)) => flip(piece_distance(b, a)),
        (Piece::Seg(_, s), Piece::Seg(_, u)) => segments(s[0], s[1], u[0], u[1]),
        (Piece::Seg(_, s), Piece::Tri(_, t)) => segment_triangle(s[0], s[1], t),
        (Piece::Tri(..), Piece::Seg(..)) => flip(piece_distance(b, a)),
        (Piece::Tri(_, s), Piece::Tri(_, t)) => {
            let mut best = (f64::INFINITY, s[0], t[0]);
            for k in 0..3 {
                let x = segment_triangle(s[k], s[(k + 1) % 3], t);
                if x.0 < best.0 {
                    best = x;
                }
                let y = flip(segment_triangle(t[k], t[(k + 1) % 3], s));
                if y.0 < best.0 {
                    best = y;
                }
            }
            best
        }
    }
}

fn flip((d, p, q): (f64, Point3, Point3)) -> (f64, Point3, Point3) {
    (d, q, p)
}

fn offer(answer: &mut Option<Closest>, c: Closest) {
    if answer.is_none_or(|a| c.distance < a.distance) {
        *answer = Some(c);
    }
}

/// Whether the distance between two pieces takes long enough to be worth keeping: a triangle
/// against a triangle or a segment.
fn is_costly(a: &Piece, b: &Piece) -> bool {
    matches!(
        (a, b),
        (Piece::Tri(..), Piece::Tri(..) | Piece::Seg(..)) | (Piece::Seg(..), Piece::Tri(..))
    )
}

/// The most pairs of pieces whose distance is kept from finding the closest pair to gathering
/// the near ones.
const KNOWN_PAIRS: usize = 1 << 19;

/// Seeds per pair of entities kept for the exact search, spread apart: a pair can have several
/// minima (a point on a torus's axis has a ring of them), and two large faces held parallel bring
/// thousands of pieces all equally close.
const SEEDS_PER_PAIR: usize = 32;

/// The closest distance between selection `sa` of `a` and `sb` of `b`, and a point of each at it.
pub fn closest(a: &Brep, sa: &Selection, b: &Brep, sb: &Selection) -> Result<Closest> {
    if let Some(c) = closed_form(a, sa, b, sb) {
        return Ok(c);
    }
    let (on_a, on_b) = (Extent::new(a, sa), Extent::new(b, sb));
    let (kept_a, kept_b) = (Domains::new(), Domains::new());
    // A ball against anything whose faces' and edges' nearest points have closed forms.
    if let Some((c, r)) = ball_of(b, sb)
        && let Some((distance, on_a, on_b)) = ball_from(&on_a, &kept_a, c, r)
    {
        return Ok(Closest {
            distance,
            on_a,
            on_b,
        });
    }
    if let Some((c, r)) = ball_of(a, sa)
        && let Some((distance, on_b, on_a)) = ball_from(&on_b, &kept_b, c, r)
    {
        return Ok(Closest {
            distance,
            on_a,
            on_b,
        });
    }
    // Solids that share a point are no distance apart, whatever else of them lies where.
    let held = on_b
        .holds_point(&on_a, &kept_b)
        .or_else(|| on_a.holds_point(&on_b, &kept_a));
    if let Some(p) = held {
        return Ok(Closest {
            distance: 0.0,
            on_a: p,
            on_b: p,
        });
    }
    between(
        &Side::meshed(on_a)?,
        &Side::meshed(on_b)?,
        [&kept_a, &kept_b],
        None,
    )
}

/// The centre and radius of the ball that selection `sel` of `b` is: the whole arena, one solid
/// whose faces all lie on spheres and that is proved convex with one region, a ball (see
/// [`Form::ball`]).
fn ball_of(b: &Brep, sel: &Selection) -> Option<(Point3, f64)> {
    let spheres = b
        .face_ids()
        .all(|f| matches!(b.face(f).surface, Surface::Sphere(_)));
    if !spheres {
        return None;
    }
    Form::of(b, sel)?.ball()
}

/// The distance between extent `on` and the ball about `c` of radius `r`, a nearest point of `on`
/// and one of the ball; where they meet, a point of both, twice. `None`, for the search, where
/// [`extent_nearest`] has no answer, or `c` lies so near `on`'s boundary that whether its solids
/// hold `c` is not asked.
///
/// The ball is the points within `r` of `c`, so a point `x` lies within `t` of it exactly where
/// `|x − c| ≤ t + r`: the distance from any set to the ball is the distance of `c` from the set
/// less `r`, or none where that is no more than `r`. The set is the extent's faces, edges and
/// vertices, and its solids' insides. Where `c` is nearer the boundary than `r`, the nearest
/// boundary point lies in the ball; else, a solid that holds `c` meets the ball at `c`, and where
/// none does, `c` is as far from the set as from its boundary. Whether a solid holds `c` is asked
/// of the exact faces as [`Extent::holds_point`] asks it, of a point clear of every face's surface
/// by more than the tolerance.
fn ball_from(on: &Extent, kept: &Domains, c: Point3, r: f64) -> Option<(f64, Point3, Point3)> {
    let (d, q) = extent_nearest(on, kept, c)?;
    if d <= r {
        return Some((0.0, q, q));
    }
    if !on.solid_faces.is_empty() {
        let faces = on.domains(kept);
        let within = |bb: &Aabb| (0..3).all(|k| c[k] >= bb.min[k] && c[k] <= bb.max[k]);
        let clear = |(dom, bb): &(&Domain, Aabb)| {
            !within(bb) || signed_distance(&dom.surface, c).abs() > tol::LINEAR
        };
        if !faces.iter().all(clear) {
            return None;
        }
        if classify::contains(&faces, c)? {
            return Some((0.0, c, c));
        }
    }
    Some((d - r, q, c + (q - c) * (r / d)))
}

/// The point of extent `on`'s faces, edges and vertices nearest `p`, and its distance, from closed
/// forms; `None` where a face lies on a surface other than a plane, a sphere or a cylinder, in a
/// frame that is not square, an edge on a curve other than a line or a circle, or `p` lies at a
/// sphere's centre or on a cylinder's axis, where the nearest points are not alone.
///
/// The nearest point `q` lies inside a face, inside an edge, or at a vertex. Inside a face, it is
/// nearest `p` of the face's points about it, so `p − q` is square to the surface there: `q` is a
/// stationary point of the distance from `p` over the surface. Those are the foot on a plane; the
/// two points of a sphere on the line through its centre and `p`; and the two points of a
/// cylinder in the plane square to its axis through `p`, on the line through the axis and `p`.
/// Each that the face's exact domain does not put outside the face is a candidate. Each edge's
/// point nearest `p` (see [`on_edge`]) is one, and each vertex. Every candidate is a point of the
/// extent, to within the tolerance the search's own results keep to their faces, and `q` is one
/// of them, so the nearest candidate is the answer.
fn extent_nearest(on: &Extent, kept: &Domains, p: Point3) -> Option<(f64, Point3)> {
    let b = on.b;
    // Every surface and curve one of the kinds, first: no domain is worked out for nothing.
    for &f in &on.faces {
        match &b.face(f).surface {
            Surface::Plane(_) => {}
            Surface::Sphere(s) if square(&s.frame) && s.radius > 0.0 => {}
            Surface::Cylinder(s) if square(&s.frame) && s.radius > 0.0 => {}
            _ => return None,
        }
    }
    let mut curves = Vec::with_capacity(on.edges.len());
    for &e in &on.edges {
        let edge = b.edge(e);
        // A pole has no curve, and its vertex stands for it.
        let Some(c) = &edge.curve else { continue };
        match c {
            Curve::Line(_) => {}
            Curve::Circle(ci) if orthonormal(&ci.frame) && ci.radius > 0.0 => {}
            _ => return None,
        }
        let (t0, t1) = edge.range;
        curves.push((c, t0.min(t1), t0.max(t1)));
    }
    let mut feet: Vec<(FaceId, Point3)> = Vec::new();
    for &f in &on.faces {
        match &b.face(f).surface {
            Surface::Plane(s) => {
                let n = s.frame.x.cross(s.frame.y).unit()?;
                feet.push((f, p - n * (p - s.frame.origin).dot(n)));
            }
            Surface::Sphere(s) => {
                let o = s.frame.origin;
                let w = p - o;
                if w.norm() <= ALONE * (s.radius + w.norm()) {
                    return None;
                }
                let u = w.unit()?;
                feet.push((f, o + u * s.radius));
                feet.push((f, o - u * s.radius));
            }
            Surface::Cylinder(s) => {
                let (o, z) = (s.frame.origin, s.frame.z);
                let w = p - o;
                let (along, x, out) = across(z, w);
                if x <= ALONE * (s.radius + w.norm()) {
                    return None;
                }
                let foot = o + z * along;
                feet.push((f, foot + out * s.radius));
                feet.push((f, foot - out * s.radius));
            }
            _ => unreachable!("every face's surface was checked"),
        }
    }
    let mut best = (f64::INFINITY, p);
    let offer = |best: &mut (f64, Point3), q: Point3| {
        let d = p.dist(q);
        if d < best.0 {
            *best = (d, q);
        }
    };
    for &(c, t0, t1) in &curves {
        offer(&mut best, on_edge(c, t0, t1, p));
    }
    for &v in &on.vertices {
        offer(&mut best, b.vertex(v).point);
    }
    // A foot no nearer than the best so far cannot better it, and its face is not asked.
    if !on.solid_faces.is_empty() {
        on.domains(kept);
    }
    let mut built: BTreeMap<FaceId, Domain> = BTreeMap::new();
    for (f, q) in feet {
        if p.dist(q) >= best.0 {
            continue;
        }
        let dom = match on.domain(kept, f) {
            Some(dom) => dom,
            None => &*built.entry(f).or_insert_with(|| face_domain(b, f)),
        };
        if !matches!(dom.locate(q), Where::Outside) {
            offer(&mut best, q);
        }
    }
    best.0.is_finite().then_some(best)
}

/// How near, as a share of its size, a point may come to a sphere's centre or a cylinder's axis
/// before [`extent_nearest`] leaves it to the search: there the direction to it is rounding.
const ALONE: f64 = 1e-9;

/// Whether a frame's three axes are unit and square to each other, within rounding.
fn square(f: &crate::math::Frame) -> bool {
    orthonormal(f)
        && (f.z.norm() - 1.0).abs() <= 1e-9
        && f.x.dot(f.z).abs() <= 1e-9
        && f.y.dot(f.z).abs() <= 1e-9
}

/// Where `sa` of `a` and `sb` of `b` are each a whole arena that is one solid in closed form (see
/// [`Form`]), one of them a ball, the closest distance between them and a point of each at it;
/// `None` otherwise, for the search.
///
/// A ball about `c` of radius `r` is the points within `r` of `c`, so a point of a solid `X` lies
/// within `t` of the ball exactly where it lies within `t + r` of `c`: the distance between the
/// two is the distance of `c` from `X` less `r`, or nothing where that is no more than `r`. The
/// search's least result is that distance, the exact minimum over the two solids' points, and
/// so is this. Where the nearest points are not alone (a ball about a torus's axis), the search
/// gives one pair of them and this maybe another, each at the distance.
pub(crate) fn closed_form(a: &Brep, sa: &Selection, b: &Brep, sb: &Selection) -> Option<Closest> {
    // Two solids turned about one axis, or two cylinders side by side (see `turned_gap`).
    if let (Some(xa), Some(xb)) = (turned_axis(a), turned_axis(b)) {
        let scale = 1.0 + xa.0.max_abs().max(xb.0.max_abs());
        let coaxial = off_line(xa.0, xa.1, xb.0) <= LINED_UP * scale;
        if !(parallel(xa.1, xb.1, LINED_UP) && (coaxial || !(xa.2 || xb.2))) {
            return None;
        }
        let (fa, fb) = (Form::of(a, sa)?, Form::of(b, sb)?);
        let (distance, on_a, on_b) = turned_gap(&fa, &fb)?;
        return Some(Closest {
            distance,
            on_a,
            on_b,
        });
    }
    // Only a ball's faces all lie on spheres, and a polyhedron's on planes; a form takes a proof,
    // which is not sought for a pair that cannot be one of the two kinds.
    let all = |x: &Brep, on: fn(&Surface) -> bool| x.face_ids().all(|f| on(&x.face(f).surface));
    let sphere = |s: &Surface| matches!(s, Surface::Sphere(_));
    let plane = |s: &Surface| matches!(s, Surface::Plane(_));
    let balls = all(a, sphere) || all(b, sphere);
    if !balls && !(all(a, plane) && all(b, plane)) {
        return None;
    }
    let (fa, fb) = (Form::of(a, sa)?, Form::of(b, sb)?);
    if !balls {
        let (distance, on_a, on_b) = polyhedra_gap(&fa, &fb)?;
        return Some(Closest {
            distance,
            on_a,
            on_b,
        });
    }
    if let Some((c, r)) = fa.ball() {
        let (distance, on_b, on_a) = fb.ball_gap(c, r);
        return Some(Closest {
            distance,
            on_a,
            on_b,
        });
    }
    let (c, r) = fb.ball()?;
    let (distance, on_a, on_b) = fa.ball_gap(c, r);
    Some(Closest {
        distance,
        on_a,
        on_b,
    })
}

/// The distance between two convex polyhedra that a plane parts by more than the tolerance, and a
/// nearest point of each; or, where no such plane is found, none, where [`polyhedra_meet`] finds
/// a point of both, and it twice. `None` where either is not a convex polyhedron, or neither is
/// found, for the search.
///
/// Two convex polyhedra are apart exactly where a plane parts them, and then one square to a face
/// normal of one of them or to the cross product of an edge direction of each does (the theorem
/// of the separating axis: Gottschalk, Lin and Manocha, "OBBTree: A Hierarchical Structure for
/// Rapid Interference Detection", SIGGRAPH 1996); their vertices' extents along it then leave a
/// gap. Apart, their nearest points `x` and `y` include a vertex of one or lie on an edge of each:
/// were `x` inside a face or an edge of `A` and `y` inside a face of `B`, the distance, affine
/// along any segment of `A`'s face or edge through `x` while `y` keeps its foot in `B`'s face,
/// would fall one way or stay level, and level it slides `x` to an edge or a vertex, or `y` to an
/// edge, at the same distance. So the least of each vertex's distance from the other solid (see
/// [`convex_nearest`]) and of the distances between their edges is the distance.
fn polyhedra_gap(fa: &Form, fb: &Form) -> Option<(f64, Point3, Point3)> {
    let (ra, ea, va) = fa.polyhedron()?;
    let (rb, eb, vb) = fb.polyhedron()?;
    let normal = |r: &Region| match *r {
        Region::Half { out, .. } => out,
        _ => unreachable!("a polyhedron's regions are half-spaces"),
    };
    let direction = |(c, ..): &(Curve, f64, f64)| match c {
        Curve::Line(l) => l.dir,
        _ => unreachable!("a polyhedron's edges are straight"),
    };
    let mut axes: Vec<Vec3> = ra.iter().chain(rb).map(normal).collect();
    for x in ea {
        for y in eb {
            axes.extend(direction(x).cross(direction(y)).unit());
        }
    }
    let span = |vs: &[Point3], n: Vec3| {
        vs.iter()
            .map(|v| v.dot(n))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            })
    };
    let parted = axes.iter().any(|&n| {
        let ((a0, a1), (b0, b1)) = (span(va, n), span(vb, n));
        b0 - a1 > tol::LINEAR || a0 - b1 > tol::LINEAR
    });
    if !parted {
        return polyhedra_meet(fa, fb).map(|p| (0.0, p, p));
    }
    let mut best = (f64::INFINITY, Point3::ZERO, Point3::ZERO);
    let mut offer = |(d, x, y): (f64, Point3, Point3)| {
        if d < best.0 {
            best = (d, x, y);
        }
    };
    for &v in va {
        let (d, q) = fb.nearest(v);
        offer((d, v, q));
    }
    for &v in vb {
        let (d, q) = fa.nearest(v);
        offer((d, q, v));
    }
    for (x, x0, x1) in ea {
        for (y, y0, y1) in eb {
            offer(segments(x.eval(*x0), x.eval(*x1), y.eval(*y0), y.eval(*y1)));
        }
    }
    Some(best)
}

/// A point of two convex polyhedra that meet, to rounding; `None` where none is found, for the
/// search.
///
/// Where `A` and `B` meet, `A ∩ B` is a bounded convex polyhedron, and has a corner `w`: a point
/// where the planes of three faces of `A` and `B` with independent normals meet. Where three of
/// those are `A`'s, `w` is a vertex of `A`, and so for `B`. Where two are `A`'s, `w` lies on the
/// line of an edge of `A` that one face plane of `B` crosses there, or, where two are `B`'s too,
/// on the lines of an edge of each, which meet there; and so with `A` and `B` swapped. So `w` is a
/// vertex of one, a point where an edge of one passes through the plane of a face of the other,
/// or a point where edges of both meet: each of those is asked. A point counts where its distance
/// from each solid (see [`convex_nearest`]) adds up to no more than [`ROUNDING`] over the size of
/// the coordinates: the solids are then no farther apart than that, rounding, and none is the
/// distance to rounding.
fn polyhedra_meet(fa: &Form, fb: &Form) -> Option<Point3> {
    let (ra, ea, va) = fa.polyhedron()?;
    let (rb, eb, vb) = fb.polyhedron()?;
    let scale = va
        .iter()
        .chain(vb)
        .fold(1.0, |m: f64, v| m.max(v.max_abs()));
    let hair = ROUNDING * scale;
    let ends = |(c, t0, t1): &(Curve, f64, f64)| (c.eval(*t0), c.eval(*t1));
    // Where each edge of one passes through the plane of each face of the other, from one side
    // to the other.
    let through = |edges: &'_ [(Curve, f64, f64)], regions: &'_ [Region]| {
        let mut found = Vec::new();
        for e in edges {
            let (x0, x1) = ends(e);
            for r in regions {
                let Region::Half { origin, out } = *r else {
                    continue;
                };
                let (s0, s1) = ((x0 - origin).dot(out), (x1 - origin).dot(out));
                if (s0 < 0.0 && s1 > 0.0) || (s0 > 0.0 && s1 < 0.0) {
                    found.push(x0.lerp(x1, s0 / (s0 - s1)));
                }
            }
        }
        found
    };
    // Where an edge of each meets one of the other.
    let crossings = || {
        let mut found = Vec::new();
        for x in ea {
            let (x0, x1) = ends(x);
            for y in eb {
                let (y0, y1) = ends(y);
                let (d, p, q) = segments(x0, x1, y0, y1);
                if d <= hair {
                    found.push(p.lerp(q, 0.5));
                }
            }
        }
        found
    };
    let held = |p: &Point3| {
        let near = |rs: &[Region]| rs.iter().all(|r| r.outside(*p) <= hair);
        near(ra) && near(rb) && fa.nearest(*p).0 + fb.nearest(*p).0 <= hair
    };
    va.iter()
        .chain(vb)
        .copied()
        .find(held)
        .or_else(|| crossings().into_iter().find(held))
        .or_else(|| through(ea, rb).into_iter().find(held))
        .or_else(|| through(eb, ra).into_iter().find(held))
}

/// How far, as a sine, two axes (or an axis and a plane's normal) read off the surfaces may turn
/// from each other, and, over the size of the coordinates, how far an axis's point may lie off the
/// other axis, for `turned_gap` to be worth asking: it decides nothing, and spares the proof of
/// convexity for a pair it could not answer.
const LINED_UP: f64 = 1e-9;

/// How far, as a sine, two regions' axes (or an axis and a plane's normal) may turn from each
/// other, and, over the size of the coordinates, how far a region's point may lie off an axis, for
/// [`turned_gap`] to take them as one axis: a few dozen units in the last place, the rounding of
/// the figures a solid's frames are made from.
const ROUNDING: f64 = 64.0 * f64::EPSILON;

/// Whether the units `u` and `d` are parallel or opposite, to within the sine `sine`.
fn parallel(u: Vec3, d: Vec3, sine: f64) -> bool {
    u.cross(d).norm() <= sine
}

/// How far `p` lies from the line through `o` along the unit `u`.
fn off_line(o: Point3, u: Vec3, p: Point3) -> f64 {
    let w = p - o;
    (w - u * w.dot(u)).norm()
}

/// A point of the axis and the unit axis of a solid whose faces all lie on cylinders and cones
/// about one axis and on planes square to it, at least one face curved, and whether a cone is
/// among them; `None` for any other. Read off the faces' surfaces to within [`LINED_UP`], it only
/// says whether [`turned_gap`] may answer the solid, and costs no proof.
fn turned_axis(b: &Brep) -> Option<(Point3, Vec3, bool)> {
    let mut axis: Option<(Point3, Vec3)> = None;
    let mut cone = false;
    for f in b.face_ids() {
        let (o, z) = match &b.face(f).surface {
            Surface::Plane(_) => continue,
            Surface::Cylinder(c) => (c.frame.origin, c.frame.z.unit()?),
            Surface::Cone(c) => {
                cone = true;
                (c.frame.origin, c.frame.z.unit()?)
            }
            _ => return None,
        };
        match axis {
            None => axis = Some((o, z)),
            Some((o0, u)) => {
                let scale = 1.0 + o0.max_abs().max(o.max_abs());
                if !parallel(u, z, LINED_UP) || off_line(o0, u, o) > LINED_UP * scale {
                    return None;
                }
            }
        }
    }
    let (o, u) = axis?;
    let square = |f: FaceId| match &b.face(f).surface {
        Surface::Plane(p) => p.frame.z.unit().is_some_and(|n| parallel(u, n, LINED_UP)),
        _ => true,
    };
    b.face_ids().all(square).then_some((o, u, cone))
}

/// A solid cylinder: the disc of `radius` about the axis through `foot` along the unit `u`,
/// swept from `lo` to `hi` along `u`, both measured from the reference point `o` the axes of a
/// pair are put to.
#[derive(Clone, Copy, Debug)]
struct Rod {
    /// Where the rod's axis passes through the plane through `o` square to `u`.
    foot: Point3,
    radius: f64,
    lo: f64,
    hi: f64,
}

impl Rod {
    /// The rod a convex solid's regions bound, where they are one tube and two half-spaces whose
    /// planes stand square to it on either side, the tube's axis along `u` to within [`ROUNDING`];
    /// heights are measured along `u` from `o`.
    fn of(regions: &[Region], o: Point3, u: Vec3) -> Option<Rod> {
        let mut tube = None;
        let (mut lo, mut hi) = (None, None);
        for r in regions {
            match *r {
                Region::Tube {
                    origin,
                    axis,
                    radius,
                } if tube.is_none() && parallel(u, axis, ROUNDING) => {
                    let w = origin - o;
                    tube = Some((origin - u * w.dot(u), radius));
                }
                Region::Half { origin, out } if parallel(u, out, ROUNDING) => {
                    let h = (origin - o).dot(u);
                    let side = if out.dot(u) > 0.0 { &mut hi } else { &mut lo };
                    if side.replace(h).is_some() {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        let ((foot, radius), lo, hi) = (tube?, lo?, hi?);
        (lo < hi).then_some(Rod {
            foot,
            radius,
            lo,
            hi,
        })
    }
}

/// The distance between two convex solids turned about one axis, or two rods side by side, and
/// a nearest point of each; where they meet, a point of both, twice. `None` for any other pair,
/// and where the figures leave the answer to rounding, for the search.
///
/// Two rods `A = D_A × I_A` and `B = D_B × I_B` whose axes run along `u`, each a disc square to
/// `u` swept over an interval along it, are products over the plane square to `u` and the line
/// along it, so the square of the distance between them is the square of the discs' distance plus
/// that of the intervals', each taken where the other is: `|a − b|² = |a⊥ − b⊥|² + (a·u − b·u)²`,
/// and the two terms are free of each other. Discs of radii `r` and `s` with centres `c` apart are
/// `max(0, c − r − s)` apart, and intervals are as far apart as the gap between their ends.
///
/// Solids turned about one axis are their meridians, the region of the half-plane through the
/// axis that they sweep round it. Points at radii `ρ₁` and `ρ₂` from the axis and heights `z₁`
/// and `z₂` along it, turned `θ` apart, are `ρ₁² + ρ₂² − 2ρ₁ρ₂ cos θ + (z₁ − z₂)²` apart squared, at
/// least `(ρ₁ − ρ₂)² + (z₁ − z₂)²` and that at `θ = 0`: so the solids are as far apart as their
/// meridians (see [`meridian`] and [`polygons_gap`]).
///
/// Each solid here is the intersection `K` of its faces' regions (see [`Form::Convex`]). The
/// regions of both are taken along the first's axis, from which their own axes and planes'
/// normals turn by no more than [`ROUNDING`] as a sine, and for solids turned about it, about that
/// axis, off which their points lie by no more than that over the coordinates' size. So each
/// region taken differs from the region given by a turn and a shift that move its points within
/// the solid by a few dozen units in the last place of the figures, and the distance, which moves
/// no more than either solid does, by as much.
fn turned_gap(fa: &Form, fb: &Form) -> Option<(f64, Point3, Point3)> {
    let (
        Form::Convex {
            regions: ra,
            vertices: va,
            ..
        },
        Form::Convex {
            regions: rb,
            vertices: vb,
            ..
        },
    ) = (fa, fb)
    else {
        return None;
    };
    let (o, u) = ra.iter().find_map(|r| match *r {
        Region::Tube { origin, axis, .. } => Some((origin, axis)),
        Region::Cone { apex, axis, .. } => Some((apex, axis)),
        _ => None,
    })?;
    if let (Some(x), Some(y)) = (Rod::of(ra, o, u), Rod::of(rb, o, u)) {
        return Some(rods_gap(&x, &y, u));
    }
    let scale = va
        .iter()
        .chain(vb)
        .fold(1.0 + o.max_abs(), |m, v| m.max(v.max_abs()));
    let (pa, pb) = (meridian(ra, o, u, scale)?, meridian(rb, o, u, scale)?);
    let (d, x, y) = polygons_gap(&pa, &pb)?;
    let e = u.any_perpendicular();
    let at = |p: Vec2| o + u * p.y + e * p.x;
    Some((d, at(x), at(y)))
}

/// The distance between two rods whose axes run along the unit `u` (see [`turned_gap`]), and a
/// nearest point of each; where they meet, a point of both, twice.
fn rods_gap(x: &Rod, y: &Rod, u: Vec3) -> (f64, Point3, Point3) {
    // Across: the discs' centres `c` apart along `out`, and the radii from `x`'s axis toward
    // `y`'s at which each disc's nearest point lies, the same where they meet.
    let w = y.foot - x.foot;
    let w = w - u * w.dot(u);
    let c = w.norm();
    let out = if c > 0.0 {
        w / c
    } else {
        u.any_perpendicular()
    };
    let across = c - x.radius - y.radius;
    let (rx, ry) = if across > 0.0 {
        (x.radius, c - y.radius)
    } else if c <= (x.radius - y.radius).abs() {
        // One disc holds the other's centre and all of it: the smaller's centre lies in both.
        let t = if x.radius <= y.radius { 0.0 } else { c };
        (t, t)
    } else {
        // The discs cross: the middle of their overlap along the line of centres, at least
        // `c − s` and at most `r` from `x`'s centre, so within both.
        let t = 0.5 * (x.radius + c - y.radius);
        (t, t)
    };
    // Along: the gap between the intervals, and the heights of the nearest points.
    let (zx, zy) = if y.lo > x.hi {
        (x.hi, y.lo)
    } else if x.lo > y.hi {
        (x.lo, y.hi)
    } else {
        let z = 0.5 * (x.lo.max(y.lo) + x.hi.min(y.hi));
        (z, z)
    };
    let along = (zy - zx).abs();
    let d = across.max(0.0).hypot(along);
    let p = x.foot + out * rx + u * zx;
    let q = if d == 0.0 {
        p
    } else {
        x.foot + out * ry + u * zy
    };
    (d, p, q)
}

/// The meridian of a convex solid turned about the axis through `o` along the unit `u`: the
/// region of the half-plane through the axis that the solid sweeps round it, at radius `x` from
/// the axis and height `y` along it from `o`, as the corners of a convex polygon in turn
/// counterclockwise; `None` where a region is not turned about that axis (see [`ROUNDING`]) or the
/// polygon is not clear.
///
/// Each region is turned about the axis, so its meridian is a half-plane of the half-plane
/// `x ≥ 0`: a tube's `x ≤ r`; a half-space's `±(y − h) ≤ 0`; a cone's, its apex at height `a` and
/// opening along `±u` at the half angle `α`, `x cos α ∓ (y − a) sin α ≤ 0`, which holds only on
/// the apex's side of the nappe (its sine and cosine are positive), so it is the solid cone with
/// the points behind the apex left out. The meridian of their intersection is the intersection of
/// those, a convex polygon, the solid being bounded: its corners are the points where two of the
/// lines meet that every half-plane holds.
fn meridian(regions: &[Region], o: Point3, u: Vec3, scale: f64) -> Option<Vec<Vec2>> {
    let on_axis = |p: Point3| off_line(o, u, p) <= ROUNDING * scale;
    let height = |p: Point3| (p - o).dot(u);
    // Each as `(n, c)`: the points `p` with `n·p ≤ c`, `n` a unit.
    let mut lines = vec![(Vec2::new(-1.0, 0.0), 0.0)];
    for r in regions {
        lines.push(match *r {
            Region::Tube {
                origin,
                axis,
                radius,
            } if parallel(u, axis, ROUNDING) && on_axis(origin) => (Vec2::new(1.0, 0.0), radius),
            Region::Half { origin, out } if parallel(u, out, ROUNDING) => {
                let s = out.dot(u).signum();
                (Vec2::new(0.0, s), s * height(origin))
            }
            Region::Cone {
                apex,
                axis,
                cos,
                sin,
            } if parallel(u, axis, ROUNDING) && on_axis(apex) => {
                let s = axis.dot(u).signum();
                let n = Vec2::new(cos, -s * sin);
                let n = n / n.norm();
                (n, n.y * height(apex))
            }
            _ => return None,
        });
    }
    // Where two lines meet at the sine `det`, rounding moves the point by the figures' rounding
    // over `det`: a corner that far outside a half-plane is one on its line, and corners that
    // near each other are one.
    let hair = ROUNDING * scale;
    let mut corners: Vec<(Vec2, f64)> = Vec::new();
    for (i, &(n, c)) in lines.iter().enumerate() {
        for &(m, k) in &lines[i + 1..] {
            let det = n.cross(m);
            if det.abs() <= 1e-12 {
                continue;
            }
            let p = Vec2::new(c * m.y - k * n.y, n.x * k - m.x * c) / det;
            let slack = hair / det.abs();
            let held = lines.iter().all(|&(l, h)| l.dot(p) - h <= slack);
            if held && corners.iter().all(|&(q, s)| q.dist(p) > slack.max(s)) {
                corners.push((p, slack));
            }
        }
    }
    if corners.len() < 3 {
        return None;
    }
    let mid = corners.iter().fold(Vec2::ZERO, |m, &(p, _)| m + p) / corners.len() as f64;
    corners.sort_by(|(p, _), (q, _)| {
        let (a, b) = (*p - mid, *q - mid);
        a.y.atan2(a.x).total_cmp(&b.y.atan2(b.x))
    });
    // A clear convex polygon: every corner turns left, and every edge lies along one of the lines,
    // so that no corner was lost to rounding.
    let n = corners.len();
    let clear = (0..n).all(|i| {
        let ((p, s), (q, t), (r, _)) = (corners[i], corners[(i + 1) % n], corners[(i + 2) % n]);
        let slack = s.max(t);
        let along =
            |&(l, h): &(Vec2, f64)| (l.dot(p) - h).abs() <= slack && (l.dot(q) - h).abs() <= slack;
        (q - p).cross(r - q) > 0.0 && lines.iter().any(along)
    });
    clear.then(|| corners.into_iter().map(|(p, _)| p).collect())
}

/// The distance between two convex polygons, their corners in turn counterclockwise, and a nearest
/// point of each; where they meet, a point of both, twice. `None` where neither of those is clear.
///
/// Two convex polygons are apart exactly where the line of one's edges parts them (the separating
/// axis theorem; Gottschalk, Lin and Manocha 1996, as in [`polyhedra_gap`]). Apart, a nearest pair
/// includes a corner of one: were both points inside edges, the distance, affine along one edge
/// while the other point keeps its foot, would fall one way or stay level, and level it slides a
/// point to a corner. So the least distance of a corner of each from the other's edges is the
/// distance. Where no edge parts them, they meet, and the part of one the other's edges' half-planes
/// keep (Sutherland and Hodgman, "Reentrant Polygon Clipping", CACM 1974) holds a point of both.
fn polygons_gap(p: &[Vec2], q: &[Vec2]) -> Option<(f64, Vec2, Vec2)> {
    fn edges(x: &[Vec2]) -> impl Iterator<Item = (Vec2, Vec2)> + '_ {
        let n = x.len();
        (0..n).map(move |i| (x[i], x[(i + 1) % n]))
    }
    // The outward normal of an edge of a counterclockwise polygon, and how far the other polygon's
    // nearest corner lies past it.
    let parts = |x: &[Vec2], y: &[Vec2]| {
        edges(x).any(|(a, b)| {
            let n = Vec2::new(b.y - a.y, a.x - b.x);
            let reach = x
                .iter()
                .map(|v| n.dot(*v))
                .fold(f64::NEG_INFINITY, f64::max);
            y.iter().all(|v| n.dot(*v) > reach)
        })
    };
    if parts(p, q) || parts(q, p) {
        let foot = |v: Vec2, (a, b): (Vec2, Vec2)| {
            let e = b - a;
            let t = ((v - a).dot(e) / e.dot(e)).clamp(0.0, 1.0);
            a + e * t
        };
        let mut best = (f64::INFINITY, p[0], q[0]);
        for &v in p {
            for e in edges(q) {
                let w = foot(v, e);
                if v.dist(w) < best.0 {
                    best = (v.dist(w), v, w);
                }
            }
        }
        for &v in q {
            for e in edges(p) {
                let w = foot(v, e);
                if v.dist(w) < best.0 {
                    best = (v.dist(w), w, v);
                }
            }
        }
        return Some(best);
    }
    // Clip `p` by each edge of `q` in turn, keeping what lies on its inner side or on it.
    let mut kept = p.to_vec();
    for (a, b) in edges(q) {
        let n = Vec2::new(b.y - a.y, a.x - b.x);
        let side = |v: Vec2| n.dot(v - a);
        let mut next = Vec::with_capacity(kept.len() + 1);
        for (s, t) in edges(&kept) {
            let (fs, ft) = (side(s), side(t));
            if fs <= 0.0 {
                next.push(s);
            }
            if (fs < 0.0 && ft > 0.0) || (fs > 0.0 && ft < 0.0) {
                next.push(s.lerp(t, fs / (fs - ft)));
            }
        }
        kept = next;
        if kept.is_empty() {
            return None;
        }
    }
    let m = kept.iter().fold(Vec2::ZERO, |m, &v| m + v) / kept.len() as f64;
    Some((0.0, m, m))
}

/// How far a foot on one of a convex solid's regions may stand outside the others and still count
/// as a point of the solid: a hair above rounding, far below the tolerance.
const IN_REGIONS: f64 = 1e-3 * tol::LINEAR;

/// A whole arena that is one solid in closed form: its nearest point to any point is worked out
/// directly, where the search meshes it and seeds Newton's method from the mesh.
#[derive(Debug)]
enum Form {
    /// A solid torus (see [`crate::rays::ring`]), which is exactly the points within the minor
    /// radius of the core circle.
    Ring(Ring),
    /// A solid proved convex, which is the intersection `K` of its faces' regions, to within the
    /// tolerance its edges keep to its faces (see [`crate::rays::convex_regions`]).
    Convex {
        regions: Vec<Region>,
        /// Each edge, a straight segment or an arc of a circle, as its curve and range.
        edges: Vec<(Curve, f64, f64)>,
        vertices: Vec<Point3>,
    },
}

impl Form {
    /// The form of selection `sel` of `b`, where it names the arena's one solid and nothing
    /// else, and that solid is of a form.
    fn of(b: &Brep, sel: &Selection) -> Option<Form> {
        let whole = sel.faces.is_empty()
            && sel.edges.is_empty()
            && sel.vertices.is_empty()
            && sel.solids.len() == 1
            && b.solid_ids().eq(sel.solids.iter().copied());
        if !whole {
            return None;
        }
        // Only the surfaces a form's faces lie on: a torus's, or those a convex solid's can.
        let mut seen = 0;
        for f in b.face_ids() {
            seen |= match b.face(f).surface {
                Surface::Torus(_) => 1,
                Surface::Plane(_)
                | Surface::Sphere(_)
                | Surface::Cylinder(_)
                | Surface::Cone(_) => 2,
                _ => return None,
            };
        }
        match seen {
            1 => crate::rays::ring(b).map(Form::Ring),
            2 => Form::convex(b),
            _ => None,
        }
    }

    fn convex(b: &Brep) -> Option<Form> {
        let mut edges = Vec::new();
        for e in b.edge_ids() {
            let edge = b.edge(e);
            // A pole has no curve, and its vertex stands for it.
            let Some(c) = &edge.curve else { continue };
            match c {
                Curve::Line(_) => {}
                Curve::Circle(ci) if orthonormal(&ci.frame) && ci.radius > 0.0 => {}
                _ => return None,
            }
            let (t0, t1) = edge.range;
            edges.push((c.clone(), t0.min(t1), t0.max(t1)));
        }
        let regions = crate::rays::convex_regions(b)?;
        let vertices = b.vertex_ids().map(|v| b.vertex(v).point).collect();
        Some(Form::Convex {
            regions,
            edges,
            vertices,
        })
    }

    /// The regions, edges and vertices of a convex polyhedron: a convex solid whose regions are
    /// all half-spaces and whose edges are all straight.
    #[allow(clippy::type_complexity)]
    fn polyhedron(&self) -> Option<(&[Region], &[(Curve, f64, f64)], &[Point3])> {
        let Form::Convex {
            regions,
            edges,
            vertices,
        } = self
        else {
            return None;
        };
        let flat = regions.iter().all(|r| matches!(r, Region::Half { .. }))
            && edges.iter().all(|(c, ..)| matches!(c, Curve::Line(_)));
        flat.then_some((regions, edges, vertices))
    }

    /// The ball's centre and radius, where the solid is a ball: convex, with one region.
    fn ball(&self) -> Option<(Point3, f64)> {
        match self {
            Form::Convex { regions, .. } => match regions[..] {
                [Region::Ball { centre, radius }] => Some((centre, radius)),
                _ => None,
            },
            Form::Ring(_) => None,
        }
    }

    /// The distance between this solid and the ball about `c` of radius `r`, and a nearest point
    /// of this solid and one of the ball; where they meet, a point of both, twice.
    fn ball_gap(&self, c: Point3, r: f64) -> (f64, Point3, Point3) {
        let (d, q) = self.nearest(c);
        if d <= r {
            // `q` lies in this solid and within `r` of `c`: in both.
            return (0.0, q, q);
        }
        (d - r, q, c + (q - c) * (r / d))
    }

    /// The point of the solid nearest `p`, and its distance: `p` itself, at none, inside.
    fn nearest(&self, p: Point3) -> (f64, Point3) {
        match self {
            Form::Ring(t) => {
                // The core circle's point nearest `p`, in the half-plane through the axis and `p`;
                // from a point on the axis every point of the circle is as near, and one is taken.
                let (.., out) = across(t.axis, p - t.centre);
                let core = t.centre + out * t.major;
                let d = p.dist(core);
                if d <= t.minor {
                    return (0.0, p);
                }
                (d - t.minor, core + (p - core) * (t.minor / d))
            }
            Form::Convex {
                regions,
                edges,
                vertices,
            } => convex_nearest(regions, edges, vertices, p),
        }
    }
}

/// `w` split along the unit `axis` and across it: its length along it, its distance from it, and
/// the unit direction square to the axis toward it. Taking off the share along the axis leaves
/// rounding of `w`'s size in every coordinate, the share along the axis among them, so it is taken
/// off again; where what is left is no more than rounding, `w` lies on the axis, from which every
/// direction square to it is as near, and one is taken.
fn across(axis: Vec3, w: Vec3) -> (f64, f64, Vec3) {
    let along = w.dot(axis);
    let mut radial = w - axis * along;
    radial = radial - axis * radial.dot(axis);
    let x = radial.norm();
    if x <= 1e-12 * w.norm() {
        return (along, x, axis.any_perpendicular());
    }
    (along, x, radial * (1.0 / x))
}

/// Whether a frame's x and y are unit and square to each other, within rounding.
fn orthonormal(f: &crate::math::Frame) -> bool {
    (f.x.norm() - 1.0).abs() <= 1e-9
        && (f.y.norm() - 1.0).abs() <= 1e-9
        && f.x.dot(f.y).abs() <= 1e-9
}

/// The point of the convex solid with faces' regions `regions`, edges `edges` and vertices
/// `vertices` nearest `p`, and its distance.
///
/// Inside every region, `p` is in the solid. Otherwise the nearest point `q` of `K` lies on its
/// boundary, the solid's faces, edges and vertices. Inside a face, on the surface of region `R`,
/// `K` is `R` near `q`, so `p − q` points along `R`'s outward normal, which makes `q` the nearest
/// point of the convex `R` to `p` (the projection onto a convex set, which that normal fixes): the
/// foot on a plane; the point of a sphere toward `p`; of a cylinder straight out from its axis
/// toward `p`; of a cone, on the generator in the half-plane through its axis and `p`, or its
/// apex behind that. Each foot all the regions hold, to within [`IN_REGIONS`], is a candidate, and
/// so is the point of each edge nearest `p` and each vertex. Each candidate is a point of the
/// solid, to within the tolerance, and `q` is one of them, so the nearest candidate is the answer.
fn convex_nearest(
    regions: &[Region],
    edges: &[(Curve, f64, f64)],
    vertices: &[Point3],
    p: Point3,
) -> (f64, Point3) {
    if regions.iter().all(|r| r.outside(p) <= 0.0) {
        return (0.0, p);
    }
    let mut best = (f64::INFINITY, p);
    let mut offer = |q: Point3| {
        let d = p.dist(q);
        if d < best.0 {
            best = (d, q);
        }
    };
    for r in regions {
        if r.outside(p) <= 0.0 {
            continue;
        }
        let Some(q) = foot(r, p) else { continue };
        if regions.iter().all(|other| other.outside(q) <= IN_REGIONS) {
            offer(q);
        }
    }
    for (c, t0, t1) in edges {
        offer(on_edge(c, *t0, *t1, p));
    }
    for &v in vertices {
        offer(v);
    }
    best
}

/// The nearest point of a region to `p`, which lies outside it: on its surface, or a cone's apex.
fn foot(r: &Region, p: Point3) -> Option<Point3> {
    Some(match *r {
        Region::Half { origin, out } => p - out * (p - origin).dot(out),
        Region::Ball { centre, radius } => centre + (p - centre).unit()? * radius,
        Region::Tube {
            origin,
            axis,
            radius,
        } => {
            let (along, _, out) = across(axis, p - origin);
            origin + axis * along + out * radius
        }
        Region::Cone {
            apex,
            axis,
            cos,
            sin,
        } => {
            // In the half-plane through the axis and `p`: `a` along the axis, `x` across it, and
            // the generator running from the apex along `(cos, sin)`.
            let (a, x, out) = across(axis, p - apex);
            let s = a * cos + x * sin;
            if s <= 0.0 {
                return Some(apex);
            }
            apex + axis * (s * cos) + out * (s * sin)
        }
    })
}

/// The point of the segment or circular arc `c` over `[t0, t1]` nearest `p`. Round a circle the
/// squared distance is a constant less a multiple of `cos(t − θ)`, `θ` the angle of `p`'s foot in
/// the circle's plane, so it falls toward `θ` from either side: the arc's nearest point is at `θ`
/// where the arc holds it, else at the nearer end.
fn on_edge(c: &Curve, t0: f64, t1: f64, p: Point3) -> Point3 {
    match c {
        Curve::Circle(ci) => {
            let w = p - ci.frame.origin;
            let (x, y) = (w.dot(ci.frame.x), w.dot(ci.frame.y));
            if x != 0.0 || y != 0.0 {
                let theta = t0 + (y.atan2(x) - t0).rem_euclid(std::f64::consts::TAU);
                if theta <= t1 {
                    return c.eval(theta);
                }
            }
            let (a, z) = (c.eval(t0), c.eval(t1));
            if p.dist(a) <= p.dist(z) { a } else { z }
        }
        _ => on_segment(p, c.eval(t0), c.eval(t1)),
    }
}

/// An arena prepared for asking which of its points is nearest a point: its faces, edges and
/// vertices, meshed once; or, for a solid in closed form, that form alone.
pub struct Nearest<'a> {
    /// The selection, meshed; none for a solid in closed form.
    side: Option<Side<'a>>,
    /// Whether the selection's solids are every face of the arena, so that whether they hold a
    /// point is asked of the arena's rays, whose search is kept with the arena.
    by_rays: bool,
    /// The closed form of the arena's one solid, where the selection is all of it.
    form: Option<Form>,
}

impl<'a> Nearest<'a> {
    /// The arena's boundary alone: a point inside a solid is as far as its nearest wall.
    pub fn boundary(b: &'a Brep) -> Result<Nearest<'a>> {
        let faces = Selection {
            faces: b.face_ids().collect(),
            ..Selection::default()
        };
        Nearest::new(Side::new(b, &faces)?)
    }

    /// The faces, edges, vertices and solids `selection` names: the nearest point of one face, say,
    /// wherever the rest of the arena lies.
    pub fn of(b: &'a Brep, selection: &Selection) -> Result<Nearest<'a>> {
        Nearest::new(Side::new(b, selection)?)
    }

    /// The arena's solids, insides counted in: a point a solid holds is its own nearest point.
    ///
    /// A solid in closed form, a solid torus or a solid proved convex, is neither meshed nor given
    /// rays: its nearest point to any point is worked out directly.
    pub fn solid(b: &'a Brep) -> Result<Nearest<'a>> {
        let selection = Selection::body(b);
        if let Some(form) = Form::of(b, &selection) {
            return Ok(Nearest {
                side: None,
                by_rays: false,
                form: Some(form),
            });
        }
        Nearest::new(Side::new(b, &selection)?)
    }

    fn new(side: Side<'a>) -> Result<Nearest<'a>> {
        let on = &side.on;
        let whole = !on.solid_faces.is_empty() && on.solid_faces.len() == on.b.face_count();
        // Prepared once here: each query then finds the arena's search kept.
        let by_rays = whole && Rays::new(on.b).is_ok();
        Ok(Nearest {
            side: Some(side),
            by_rays,
            form: None,
        })
    }

    /// The nearest point to `p`, as `on_b`, and its distance; `on_a` is `p`.
    pub fn to(&self, p: Point3) -> Result<Closest> {
        let side_b = match (&self.side, &self.form) {
            (Some(side), _) => side,
            (None, Some(form)) => {
                let (distance, on_b) = form.nearest(p);
                return Ok(Closest {
                    distance,
                    on_a: p,
                    on_b,
                });
            }
            (None, None) => unreachable!("a nearest query has a mesh or a closed form"),
        };
        let mut point = Brep::new();
        let v = point.add_vertex(p);
        let side = Side::new(&point, &Selection::vertex(v))?;
        let rays = if self.by_rays {
            Some(Rays::new(side_b.on.b)?)
        } else {
            None
        };
        between(
            &side,
            side_b,
            [&Domains::new(), &Domains::new()],
            rays.as_ref(),
        )
    }
}

/// The distances of pairs of pieces, one of each side by its place, worked out once.
type Known = HashMap<(usize, usize), (f64, Point3, Point3)>;

/// A pair of pieces near each other: their distance, their entities, and their closest points.
type Near = (f64, (Entity, Entity), Point3, Point3);

/// The least distance between a piece of `a` and a piece of `b`, and what the costly pairs
/// weighed on the way came to, `most` of them at most: they are the near ones [`near_pairs`]
/// gathers next.
/// Whether parameters `x` of a face's surface fall inside the face, by its exact domain `dom`.
fn holds<T: Run, C: Cells>(dom: &DomainOf<T, C>, x: [f64; 2]) -> bool {
    let p = dom.surface.eval(x[0], x[1]);
    !matches!(dom.locate(p), Where::Outside)
}

fn closest_pieces(a: &Meshed, b: &Meshed, most: usize) -> (f64, Known) {
    let mut known = Known::default();
    let best = a.tree.least(&b.tree, |i, j| {
        let found = piece_distance(&a.pieces[i], &b.pieces[j]);
        if known.len() < most && is_costly(&a.pieces[i], &b.pieces[j]) {
            known.insert((i, j), found);
        }
        found.0
    });
    (best, known)
}

/// Every pair of a piece of `a` and a piece of `b` within `reach` of each other, in the order of
/// `a`'s pieces. A pair in `known` is not worked out again.
fn near_pairs(a: &Meshed, b: &Meshed, reach: f64, known: &Known) -> Vec<Near> {
    let boxes = a.tree.boxes();
    let mut hits = Vec::new();
    let mut near = Vec::new();
    for (i, x) in a.pieces.iter().enumerate() {
        b.tree.within(&boxes[i], reach, &mut hits);
        for &j in &hits {
            let y = &b.pieces[j];
            let kept = is_costly(x, y).then(|| known.get(&(i, j))).flatten();
            let (d, p, q) = kept.copied().unwrap_or_else(|| piece_distance(x, y));
            if d <= reach {
                near.push((d, (x.entity(), y.entity()), p, q));
            }
        }
    }
    near
}

/// [`closest`] between two sides already expanded and meshed, each with its solids' faces;
/// `rays`, where given, are side `b`'s arena's, whose solids are all its faces, and say whether
/// they hold a point and give its faces' domains.
fn between(
    side_a: &Side,
    side_b: &Side,
    [kept_a, kept_b]: [&Domains; 2],
    rays: Option<&Rays>,
) -> Result<Closest> {
    let (a, b) = (side_a.on.b, side_b.on.b);
    let (pa, pb) = (&side_a.mesh.pieces, &side_b.mesh.pieces);
    if pa.is_empty() || pb.is_empty() {
        return Err(crate::Error::InvalidInput(
            "a distance needs something on each side".into(),
        ));
    }
    let (best, known) = closest_pieces(&side_a.mesh, &side_b.mesh, KNOWN_PAIRS);
    let (defl_a, defl_b) = (side_a.mesh.deflection, side_b.mesh.deflection);
    let margin = 2.0 * (defl_a + defl_b) + tol::LINEAR;
    // Solids that share material are no distance apart. Boundaries farther apart than the meshes
    // can err meet nowhere, so only a solid holding the other can; nearer, a corner of one inside
    // the other shows the overlap before the search below, which would find it on the crossing.
    let apart = best > margin;
    let held = if apart {
        side_b
            .holds(side_a, kept_b, rays)
            .or_else(|| side_a.holds(side_b, kept_a, None))
    } else {
        side_b
            .holds_corner(side_a, kept_b, rays)
            .or_else(|| side_a.holds_corner(side_b, kept_a, None))
    };
    if let Some(p) = held {
        return Ok(Closest {
            distance: 0.0,
            on_a: p,
            on_b: p,
        });
    }
    // Every pair the exact minimum could lie between.
    let reach = best + margin;
    let spread = 4.0 * (defl_a + defl_b);
    // Nearest first, so the closest pair of pieces always seeds its entities: on parts smaller
    // than the meshes' deflection every pair lies within reach and spread of every other.
    let mut near_pairs = near_pairs(&side_a.mesh, &side_b.mesh, reach, &known);
    near_pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    let mut seeds: BTreeMap<(Entity, Entity), Vec<(Point3, Point3)>> = BTreeMap::new();
    for (_, pair, p, q) in near_pairs {
        let kept = seeds.entry(pair).or_default();
        let near = kept
            .iter()
            .any(|&(p0, q0)| p0.dist(p) <= spread && q0.dist(q) <= spread);
        if !near && kept.len() < SEEDS_PER_PAIR {
            kept.push((p, q));
        }
    }

    let mut domains: BTreeMap<(bool, FaceId), Domain> = BTreeMap::new();
    // Whether parameters `x` of entity `e` of a side lie on it: a curve's are kept in its range, a
    // surface's must fall inside its face, by the face's exact domain. A polygon of the face's
    // outline cuts inside a curved edge, and takes a point of a hole's opening for the face.
    let mut lies_on = |side: &Side, which: bool, e: Entity, x: [f64; 2]| match e {
        Entity::Face(f) => {
            let kept = if which { kept_b } else { kept_a };
            match (side.on.domain(kept, f), rays.filter(|_| which)) {
                (Some(dom), _) => holds(dom, x),
                (None, Some(rays)) => holds(rays.domain(f), x),
                (None, None) => holds(
                    domains
                        .entry((which, f))
                        .or_insert_with(|| face_domain(side.on.b, f)),
                    x,
                ),
            }
        }
        _ => true,
    };
    let mut answer: Option<Closest> = None;
    'seeds: for ((ea, eb), list) in &seeds {
        let (ga, gb) = (side_a.geo(*ea), side_b.geo(*eb));
        for &(p, q) in list {
            if answer.is_some_and(|a| a.distance == 0.0) {
                break 'seeds;
            }
            let (x, y, z) = descend(ga, gb, ga.seed(p), gb.seed(q));
            if lies_on(side_a, false, *ea, [z[0], z[1]]) && lies_on(side_b, true, *eb, [z[2], z[3]])
            {
                offer(
                    &mut answer,
                    Closest {
                        distance: x.dist(y),
                        on_a: x,
                        on_b: y,
                    },
                );
            }
        }
    }
    // Every vertex pair is a real pair of points, so there is always an answer.
    if answer.is_none() {
        for &va in &side_a.on.vertices {
            for &vb in &side_b.on.vertices {
                let (x, y) = (a.vertex(va).point, b.vertex(vb).point);
                offer(
                    &mut answer,
                    Closest {
                        distance: x.dist(y),
                        on_a: x,
                        on_b: y,
                    },
                );
            }
        }
    }
    let mut answer = match answer {
        Some(c) => c,
        None => {
            let (_, x, y) = piece_distance(&pa[0], &pb[0]);
            Closest {
                distance: x.dist(y),
                on_a: x,
                on_b: y,
            }
        }
    };
    // Boundaries apart, however little, one solid may still hold the other.
    if !apart
        && answer.distance > tol::LINEAR
        && let Some(p) = side_b
            .holds(side_a, kept_b, rays)
            .or_else(|| side_a.holds(side_b, kept_a, None))
    {
        answer = Closest {
            distance: 0.0,
            on_a: p,
            on_b: p,
        };
    }
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{boolean, math::Frame, primitive};

    fn block(lo: [f64; 3], size: [f64; 3]) -> Brep {
        let frame = Frame::new(Vec3::from_array(lo), Vec3::Z, Vec3::X).unwrap();
        primitive::block(&frame, Vec3::from_array(size), "b").unwrap()
    }

    fn bodies(a: &Brep, b: &Brep) -> Closest {
        closest(a, &Selection::body(a), b, &Selection::body(b)).unwrap()
    }

    /// The distance by the search alone, with no point asked about before the sides are meshed.
    fn searched(a: &Brep, sa: &Selection, b: &Brep, sb: &Selection) -> Closest {
        let (side_a, side_b) = (Side::new(a, sa).unwrap(), Side::new(b, sb).unwrap());
        between(&side_a, &side_b, [&Domains::new(), &Domains::new()], None).unwrap()
    }

    fn is_meshed(b: &Brep) -> bool {
        b.arena().seed.get().is_some()
    }

    #[test]
    fn a_corner_deep_in_the_other_solid_answers_before_either_is_meshed() {
        // Each block holds one corner of the other, 2 from its nearest faces.
        let a = block([0.0; 3], [4.0; 3]);
        let b = block([2.0; 3], [4.0; 3]);
        for (x, y) in [(&a, &b), (&b, &a)] {
            let c = bodies(x, y);
            assert_eq!(c.distance, 0.0);
            assert_eq!(c.on_a, c.on_b);
            let p = c.on_a;
            assert!((0..3).all(|k| p[k] >= 2.0 && p[k] <= 4.0), "{p:?}");
        }
        assert!(!is_meshed(&a) && !is_meshed(&b));
        let (sa, sb) = (Selection::body(&a), Selection::body(&b));
        assert_eq!(searched(&a, &sa, &b, &sb).distance, 0.0);
    }

    #[test]
    fn a_corner_within_the_tolerance_of_a_face_is_left_to_the_search() {
        // The upper block's bottom corners stand over the middle of the lower's top face: on it,
        // above it, or below it and no farther inside than the tolerance.
        let a = block([0.0; 3], [4.0; 3]);
        let hair = 10.0 * tol::LINEAR;
        for lift in [
            0.0,
            0.5 * tol::LINEAR,
            -0.5 * tol::LINEAR,
            -tol::LINEAR,
            hair,
        ] {
            let b = block([1.0, 1.0, 4.0 + lift], [2.0; 3]);
            let (sa, sb) = (Selection::body(&a), Selection::body(&b));
            // A plane parts the blocks lifted a hair, and the blocks on or sunk into each other
            // share a corner, which their closed form answers; in between, no plane parts them
            // by the tolerance and they do not meet, and the search does.
            let (parted, met) = (lift > tol::LINEAR, lift <= 0.0);
            let fast = closed_form(&a, &sa, &b, &sb);
            assert_eq!(fast.is_some(), parted || met, "lift {lift}");
            // Asked of their boundaries alone, which have no closed form, the search answers,
            // and no corner within the tolerance of a face counts as held before it.
            let (fa, fb) = (
                Selection::faces(a.face_ids()),
                Selection::faces(b.face_ids()),
            );
            for (x, sx, y, sy) in [(&a, &fa, &b, &fb), (&b, &fb, &a, &fa)] {
                let (got, want) = (closest(x, sx, y, sy).unwrap(), searched(x, sx, y, sy));
                assert_eq!(got, want, "lift {lift}");
                if let Some(c) = fast {
                    assert!((c.distance - want.distance).abs() <= 1e-12, "lift {lift}");
                }
            }
            if met {
                let c = fast.unwrap();
                assert_eq!(c.distance, 0.0);
                assert_eq!(c.on_a, c.on_b);
                assert!(c.on_a.z >= 4.0 + lift && c.on_a.z <= 4.0, "lift {lift}");
            }
            assert!(is_meshed(&b), "lift {lift}");
        }
        let b = block([1.0, 1.0, 4.0 + hair], [2.0; 3]);
        let d = bodies(&a, &b).distance;
        assert!((d - hair).abs() <= 1e-12, "{d}");
    }

    #[test]
    fn a_block_in_a_void_is_as_far_as_the_voids_wall() {
        // A cube with a closed cavity 4 across, and a cube 2 across in the cavity's middle: the
        // inner cube's corners lie in the outer's box and in none of its material.
        let outer = boolean::difference(&block([0.0; 3], [10.0; 3]), &block([3.0; 3], [4.0; 3]));
        let (outer, inner) = (outer.unwrap(), block([4.0; 3], [2.0; 3]));
        for (x, y) in [(&outer, &inner), (&inner, &outer)] {
            let d = bodies(x, y).distance;
            assert!((d - 1.0).abs() <= 1e-9, "{d}");
        }
    }

    #[test]
    fn a_face_or_an_edge_reaching_into_a_solid_is_no_distance_from_it() {
        let a = block([0.0; 3], [4.0; 3]);
        let b = block([2.0; 3], [4.0; 3]);
        let whole = Selection::body(&b);
        let holds = |sel: &Selection| {
            let x = Extent::new(&a, sel);
            x.vertices
                .iter()
                .any(|&v| (0..3).all(|k| a.vertex(v).point[k] > 2.0))
        };
        let mut reached = 0;
        for f in a.face_ids() {
            let sel = Selection::face(f);
            let c = closest(&a, &sel, &b, &whole).unwrap();
            assert_eq!(c.distance, searched(&a, &sel, &b, &whole).distance, "{f:?}");
            assert_eq!(c.distance == 0.0, holds(&sel), "{f:?}");
            reached += usize::from(c.distance == 0.0);
        }
        // The three faces at the corner (4, 4, 4), which the other block holds.
        assert_eq!(reached, 3);
        for e in a.edge_ids() {
            let sel = Selection::edge(e);
            let c = closest(&a, &sel, &b, &whole).unwrap();
            assert_eq!(c.distance, searched(&a, &sel, &b, &whole).distance, "{e:?}");
            assert_eq!(c.distance == 0.0, holds(&sel), "{e:?}");
        }
    }

    #[test]
    fn near_pieces_come_out_the_same_from_kept_distances_as_worked_out_again() {
        // Rods along x over a block, level or tilted, apart or sunk in: curved meshes whose
        // triangles and segments are weighed against the block's and each other's.
        let rod = |z: f64, tilt: f64| {
            let axis = Vec3::new(1.0, 0.0, tilt).unit().unwrap();
            let frame = Frame::new(Vec3::new(-1.0, 1.5, z), axis, Vec3::Y).unwrap();
            primitive::cylinder(&frame, 0.5, 6.0, "r").unwrap()
        };
        let a = block([0.0; 3], [4.0, 3.0, 2.0]);
        let others = [rod(3.0, 0.0), rod(3.0, 0.1), rod(2.2, -0.05), rod(8.0, 0.3)];
        let mut kept_in_all = 0;
        for (k, b) in others.iter().enumerate() {
            for (x, y) in [(&a, b), (b, &a), (b, &others[(k + 1) % 4])] {
                let sx = Side::new(x, &Selection::body(x)).unwrap();
                let sy = Side::new(y, &Selection::body(y)).unwrap();
                let (best, none) = closest_pieces(&sx.mesh, &sy.mesh, 0);
                assert!(none.is_empty());
                let reach = best + 0.05;
                let plain = near_pairs(&sx.mesh, &sy.mesh, reach, &none);
                for most in [7, KNOWN_PAIRS] {
                    let (same, known) = closest_pieces(&sx.mesh, &sy.mesh, most);
                    assert_eq!(same, best);
                    assert!(known.len() <= most, "rod {k}");
                    for (&(i, j), &found) in &known {
                        let (x, y) = (&sx.mesh.pieces[i], &sy.mesh.pieces[j]);
                        assert!(is_costly(x, y));
                        assert_eq!(found, piece_distance(x, y));
                    }
                    kept_in_all += known.values().filter(|found| found.0 <= reach).count();
                    let kept = near_pairs(&sx.mesh, &sy.mesh, reach, &known);
                    assert_eq!(kept, plain, "rod {k}, {most} pairs kept");
                }
            }
        }
        assert!(kept_in_all > 100);
    }

    #[test]
    fn the_pieces_of_every_solid_or_every_face_are_meshed_once() {
        let a = block([0.0; 3], [4.0; 3]);
        let mesh = |sel: &Selection| Side::new(&a, sel).unwrap().mesh;
        let body = Selection::body(&a);
        assert!(Arc::ptr_eq(&mesh(&body), &mesh(&body)));
        let faces = Selection::faces(a.face_ids());
        assert!(Arc::ptr_eq(&mesh(&faces), &mesh(&faces)));
        assert!(!Arc::ptr_eq(&mesh(&body), &mesh(&faces)));
        // A copy is the same solid, and a moved copy is not.
        let mut copy = a.clone();
        let of = |b: &Brep| Side::new(b, &Selection::body(b)).unwrap().mesh;
        assert!(Arc::ptr_eq(&of(&copy), &mesh(&body)));
        copy.transform(&crate::math::Transform::translation(Vec3::new(
            10.0, 0.0, 0.0,
        )));
        assert!(!Arc::ptr_eq(&of(&copy), &mesh(&body)));
        assert_eq!(of(&copy).bbox.min.x, 10.0);
        assert_eq!(mesh(&body).bbox.min.x, 0.0);
        // One face of six is its own selection, with its own pieces.
        let one = Selection::face(a.face_ids().next().unwrap());
        assert!(mesh(&one).pieces.len() < mesh(&faces).pieces.len());
        assert!(!Arc::ptr_eq(&mesh(&one), &mesh(&one)));
    }

    #[test]
    fn the_nearest_point_asks_rays_what_the_booleans_classifier_would_say() {
        // Points through and about a convex block and a bored one, each asked of the prepared
        // query, which asks the arena's rays whether the solid holds the point, and of a distance
        // between the point and the solid, which asks the booleans' classifier.
        let turned = Frame::new(
            Vec3::new(0.5, -1.0, 0.25),
            Vec3::new(0.2, 0.3, 0.9),
            Vec3::X,
        )
        .unwrap();
        let plain = primitive::block(&turned, Vec3::new(3.0, 2.0, 1.5), "b").unwrap();
        let bore = primitive::cylinder(
            &Frame::new(Vec3::new(2.0, 2.0, -1.0), Vec3::Z, Vec3::X).unwrap(),
            0.75,
            5.0,
            "c",
        )
        .unwrap();
        let bored = boolean::difference(&block([0.0; 3], [4.0, 4.0, 3.0]), &bore).unwrap();
        for b in [&plain, &bored] {
            // Meshed and asked of rays, as `Nearest::solid` prepares a solid of no closed form:
            // the plain block has one, which it would answer from instead.
            let nearest = Nearest::new(Side::new(b, &Selection::body(b)).unwrap()).unwrap();
            assert!(nearest.by_rays);
            let bb = crate::measure::bbox(b);
            let n = 120;
            for i in 0..n {
                // A lattice through the box grown by a quarter, coprime steps on each axis.
                let f = |k: usize, m: usize| ((i * k) % m) as f64 / m as f64 * 1.5 - 0.25;
                let u = [f(7, 11), f(5, 13), f(3, 17)];
                let p = Vec3::new(
                    bb.min.x + (bb.max.x - bb.min.x) * u[0],
                    bb.min.y + (bb.max.y - bb.min.y) * u[1],
                    bb.min.z + (bb.max.z - bb.min.z) * u[2],
                );
                let got = nearest.to(p).unwrap();
                let mut point = Brep::new();
                let v = point.add_vertex(p);
                let want = closest(&point, &Selection::vertex(v), b, &Selection::body(b)).unwrap();
                assert!(
                    (got.distance - want.distance).abs() <= 1e-9,
                    "{p:?}: {} for {}",
                    got.distance,
                    want.distance
                );
            }
        }
    }

    /// A fixed sequence of numbers in `[0, 1)`, a linear congruential generator's (Knuth's MMIX
    /// constants), so a randomized test draws the same cases on every platform.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn within(&mut self, bb: &Aabb, grow: f64) -> Point3 {
            let d = bb.max - bb.min;
            let mut at =
                |k: usize| bb.min[k] - grow * d[k] + (1.0 + 2.0 * grow) * d[k] * self.next();
            Vec3::new(at(0), at(1), at(2))
        }
    }

    /// Solids each of a closed form, turned every way: a block, a cylinder, a frustum, a cone to
    /// its apex, a ball and a torus.
    fn forms() -> Vec<Brep> {
        let turned = |o: [f64; 3], z: [f64; 3]| {
            Frame::new(
                Vec3::from_array(o),
                Vec3::from_array(z),
                Vec3::new(0.3, -0.8, 0.5),
            )
            .unwrap()
        };
        vec![
            primitive::block(
                &turned([0.5, -1.0, 0.25], [0.2, 0.3, 0.9]),
                Vec3::new(3.0, 2.0, 1.5),
                "b",
            )
            .unwrap(),
            primitive::cylinder(&turned([1.0, 2.0, -0.5], [-0.4, 0.1, 0.8]), 1.25, 3.0, "c")
                .unwrap(),
            primitive::cone(
                &turned([-1.0, 0.5, 2.0], [0.7, 0.7, 0.1]),
                1.5,
                0.5,
                2.5,
                "f",
            )
            .unwrap(),
            primitive::cone(
                &turned([2.0, -2.0, 1.0], [0.1, -0.2, -1.0]),
                1.0,
                0.0,
                2.0,
                "k",
            )
            .unwrap(),
            primitive::sphere(&turned([0.25, 0.75, -1.5], [0.6, -0.3, 0.5]), 1.75, "s").unwrap(),
            primitive::torus(
                &turned([-0.5, -0.25, 0.75], [0.3, 0.9, -0.2]),
                2.0,
                0.6,
                "t",
            )
            .unwrap(),
        ]
    }

    /// The distance from `p` to `b`'s solid by the search, which a vertex's selection asks.
    fn searched_from(p: Point3, b: &Brep) -> Closest {
        let mut point = Brep::new();
        let v = point.add_vertex(p);
        let c = closest(&point, &Selection::vertex(v), b, &Selection::body(b)).unwrap();
        assert!(Form::of(&point, &Selection::vertex(v)).is_none());
        c
    }

    #[test]
    fn the_nearest_point_of_a_solid_in_closed_form_is_the_searchs() {
        let mut lcg = Lcg(0x5eed_0001);
        for b in &forms() {
            let nearest = Nearest::solid(b).unwrap();
            assert!(nearest.form.is_some() && nearest.side.is_none());
            let bb = crate::measure::bbox(b);
            // Points on the axis of a solid of revolution, where the nearest points may run
            // round a circle, or along a line through its middle.
            let axis = b.face_ids().find_map(|f| match &b.face(f).surface {
                Surface::Torus(t) => Some(t.frame),
                Surface::Cylinder(c) => Some(c.frame),
                Surface::Cone(c) => Some(c.frame),
                Surface::Sphere(s) => Some(s.frame),
                _ => None,
            });
            let on_axis: Vec<Point3> = match axis {
                Some(f) => [-3.0, -1.0, -0.25, 0.0, 0.5, 2.0, 4.0]
                    .iter()
                    .map(|&t| f.origin + f.z * t)
                    .collect(),
                None => Vec::new(),
            };
            let drawn: Vec<Point3> = (0..40).map(|_| lcg.within(&bb, 0.5)).collect();
            for p in on_axis.into_iter().chain(drawn) {
                let got = nearest.to(p).unwrap();
                let want = searched_from(p, b);
                assert!(
                    (got.distance - want.distance).abs() <= 1e-9,
                    "{p:?}: {} for {}",
                    got.distance,
                    want.distance
                );
                assert_eq!(got.on_a, p);
                assert!((p.dist(got.on_b) - got.distance).abs() <= 1e-12);
                // The point given lies in the solid.
                assert!(searched_from(got.on_b, b).distance <= 1e-9, "{p:?}");
            }
        }
    }

    #[test]
    fn a_ball_is_as_far_from_a_solid_in_closed_form_as_the_search_finds() {
        let mut lcg = Lcg(0x5eed_0002);
        let all = forms();
        let ball = |c: Point3, r: f64| {
            let frame = Frame::new(c, Vec3::new(0.2, 0.5, 0.8), Vec3::X).unwrap();
            primitive::sphere(&frame, r, "ball").unwrap()
        };
        for b in &all {
            let bb = crate::measure::bbox(b);
            for k in 0..8 {
                let r = 0.25 + lcg.next();
                let c = lcg.within(&bb, 0.75);
                // Every other ball is moved to touch the solid, or to stand a hair off it.
                let c = match k % 4 {
                    1 | 2 => {
                        let (d, q) = Form::of(b, &Selection::body(b)).unwrap().nearest(c);
                        if d <= 0.0 {
                            continue;
                        }
                        let gap = if k % 4 == 1 { 0.0 } else { 1e-4 };
                        q + (c - q) * ((r + gap) / d)
                    }
                    _ => c,
                };
                let a = ball(c, r);
                let (sa, sb) = (Selection::body(&a), Selection::body(b));
                for (x, sx, y, sy) in [(&a, &sa, b, &sb), (b, &sb, &a, &sa)] {
                    let got = closest(x, sx, y, sy).unwrap();
                    let want = searched(x, sx, y, sy);
                    assert!(
                        (got.distance - want.distance).abs() <= 1e-9,
                        "ball {c:?} {r}: {} for {}",
                        got.distance,
                        want.distance
                    );
                    assert!((got.on_a.dist(got.on_b) - got.distance).abs() <= 1e-12);
                }
            }
        }
    }

    #[test]
    fn convex_polyhedra_a_plane_parts_are_as_far_apart_as_the_search_finds() {
        // Pairs of blocks turned every way, the second moved off along a random direction until
        // a plane parts them by a gap from a hair to a block's size, or left where it lands; and
        // pairs of blocks of one frame, the second put against the first face to face.
        let mut lcg = Lcg(0x5eed_0003);
        let turned = |lcg: &mut Lcg| {
            let mut v = || Vec3::new(lcg.next() - 0.5, lcg.next() - 0.5, lcg.next() - 0.5);
            let (o, z, x) = (v() * 4.0, v(), v());
            Frame::new(o, z, x).unwrap()
        };
        let (mut parted, mut met, mut left) = (0, 0, 0);
        for k in 0..36 {
            let fa = turned(&mut lcg);
            let a = primitive::block(&fa, Vec3::new(2.0, 1.5, 1.0), "a").unwrap();
            let size = Vec3::new(0.5 + lcg.next(), 0.5 + lcg.next(), 0.5 + 2.0 * lcg.next());
            let fb = if k % 3 == 2 {
                let slide = Vec3::new(2.0, 3.0 * lcg.next() - 1.0, 2.0 * lcg.next() - 1.0);
                fa.translated(fa.dir_to_world(slide))
            } else {
                turned(&mut lcg)
            };
            let b = primitive::block(&fb, size, "b").unwrap();
            let (sa, sb) = (Selection::body(&a), Selection::body(&b));
            let fast = closed_form(&a, &sa, &b, &sb);
            let want = searched(&a, &sa, &b, &sb);
            match fast {
                Some(got) => {
                    if got.distance > 0.0 {
                        parted += 1;
                    } else {
                        met += 1;
                        assert_eq!(got.on_a, got.on_b);
                    }
                    assert!(
                        (got.distance - want.distance).abs() <= 1e-9,
                        "pair {k}: {} for {}",
                        got.distance,
                        want.distance
                    );
                    assert!((got.on_a.dist(got.on_b) - got.distance).abs() <= 1e-12);
                    assert_eq!(closest(&a, &sa, &b, &sb).unwrap(), got);
                    // Each point lies in its own solid.
                    for (p, s) in [(got.on_a, &a), (got.on_b, &b)] {
                        let (d, _) = Form::of(s, &Selection::body(s)).unwrap().nearest(p);
                        assert!(d <= 1e-12, "pair {k}: {d}");
                    }
                }
                None => {
                    left += 1;
                    // No plane parts them by the tolerance, and no point of both is found: they
                    // nearly meet.
                    assert!(want.distance <= 1e-6, "pair {k}: {}", want.distance);
                }
            }
        }
        assert!(
            parted >= 8 && met >= 8,
            "{parted} parted, {met} met, {left} left"
        );
        // Blocks a hair apart face to face; touching on a face, an edge and a corner; and one
        // passing through another's face with none of its vertices in the other.
        let a = block([0.0; 3], [3.0; 3]);
        for (lo, size, gap) in [
            ([3.0 + 1e-6, 0.5, 0.5], [1.0; 3], Some(1e-6)),
            ([3.0 + 1e-3, 0.5, 0.5], [1.0; 3], Some(1e-3)),
            ([3.0, 0.5, 0.5], [1.0; 3], None),
            ([3.0, 3.0, 0.5], [1.0; 3], None),
            ([3.0, 3.0, 3.0], [1.0; 3], None),
            ([1.0, 1.0, -1.0], [1.0, 1.0, 5.0], None),
            ([-1.0, 1.0, 1.0], [5.0, 1.0, 1.0], None),
            ([3.0, -1.0, 1.0], [1.0, 5.0, 1.0], None),
        ] {
            let b = block(lo, size);
            let (sa, sb) = (Selection::body(&a), Selection::body(&b));
            let got = closed_form(&a, &sa, &b, &sb).expect("a closed form");
            match gap {
                Some(gap) => assert!((got.distance - gap).abs() <= 1e-12, "{}", got.distance),
                None => {
                    let p = got.on_a;
                    assert_eq!(got.distance, 0.0, "{lo:?}");
                    assert_eq!(p, got.on_b);
                    assert!((0..3).all(|k| p[k] >= 0.0 && p[k] <= 3.0), "{p:?}");
                    assert!(
                        (0..3).all(|k| p[k] >= lo[k] && p[k] <= lo[k] + size[k]),
                        "{p:?}"
                    );
                }
            }
        }
    }

    /// A frame turned a random way about a random point near the origin.
    fn turned_frame(lcg: &mut Lcg) -> Frame {
        let mut v = || Vec3::new(lcg.next() - 0.5, lcg.next() - 0.5, lcg.next() - 0.5);
        let (o, z, x) = (v() * 8.0, v(), v());
        Frame::new(o, z, x).unwrap()
    }

    /// A cylinder, a frustum widening or narrowing, or a cone to its apex either end, about
    /// `frame`'s z axis from its origin up `height`.
    fn turned_solid(lcg: &mut Lcg, frame: &Frame, kind: usize, height: f64) -> Brep {
        let (r, s) = (0.5 + 2.0 * lcg.next(), 0.5 + 2.0 * lcg.next());
        let (bottom, top) = match kind % 4 {
            0 => (r, r),
            1 => (r, s),
            2 => (0.0, s),
            _ => (r, 0.0),
        };
        primitive::cone(frame, bottom, top, height, "t").unwrap()
    }

    #[test]
    fn solids_turned_about_one_axis_and_rods_side_by_side_are_as_far_apart_as_the_search_finds() {
        let mut lcg = Lcg(0x5eed_0004);
        let (mut apart, mut met) = (0, 0);
        for k in 0..36 {
            let f = turned_frame(&mut lcg);
            let ha = 1.0 + 3.0 * lcg.next();
            let a = turned_solid(&mut lcg, &f, k, ha);
            let hb = 1.0 + 3.0 * lcg.next();
            // Along the axis: past `a`'s top by a gap from none to 2, sunk into it, or behind its
            // foot; every third one turned to face back down the axis.
            let shift = match k % 3 {
                0 => ha + [0.0, 1e-6, 0.3, 2.0][k % 4],
                1 => ha * lcg.next(),
                _ => -hb - 0.5 * lcg.next(),
            };
            let (start, z) = if k % 5 == 2 {
                (shift + hb, -f.z)
            } else {
                (shift, f.z)
            };
            let g = Frame::new(f.origin + f.z * start, z, f.x).unwrap();
            let b = turned_solid(&mut lcg, &g, k / 4 + 1, hb);
            // Two cylinders also side by side: their axes `c` apart, from crossing to a gap.
            let side = if k % 4 == 0 {
                let rods = (
                    primitive::cylinder(&f, 1.0 + lcg.next(), ha, "a").unwrap(),
                    primitive::cylinder(&f, 0.5 + lcg.next(), hb, "b").unwrap(),
                );
                let reach = 3.0 * lcg.next() + [0.0, 1e-6, 1.0, -1.0][k % 3];
                let rb = rods.1.clone();
                let mut moved = rb;
                let across = f.x * (2.5 + reach) + f.z * (ha * (lcg.next() - 0.5));
                moved.transform(&crate::math::Transform::translation(across));
                Some((rods.0, moved))
            } else {
                None
            };
            for (x, y) in std::iter::once((a, b)).chain(side) {
                let (sx, sy) = (Selection::body(&x), Selection::body(&y));
                let got = closed_form(&x, &sx, &y, &sy).expect("a closed form");
                let want = searched(&x, &sx, &y, &sy);
                assert!(
                    (got.distance - want.distance).abs() <= 1e-9,
                    "pair {k}: {} for {}",
                    got.distance,
                    want.distance
                );
                assert!((got.on_a.dist(got.on_b) - got.distance).abs() <= 1e-12);
                // Each point lies in its own solid.
                for (p, s) in [(got.on_a, &x), (got.on_b, &y)] {
                    let (d, _) = Form::of(s, &Selection::body(s)).unwrap().nearest(p);
                    assert!(d <= 1e-12, "pair {k}: {d}");
                }
                assert_eq!(closest(&x, &sx, &y, &sy).unwrap(), got);
                let back = closest(&y, &sy, &x, &sx).unwrap().distance;
                assert!((back - got.distance).abs() <= 1e-12, "pair {k}");
                if got.distance > 0.0 {
                    apart += 1;
                } else {
                    met += 1;
                }
            }
        }
        assert!(apart >= 12 && met >= 12, "{apart} apart, {met} met");
    }

    #[test]
    fn solids_off_one_axis_or_cones_side_by_side_are_left_to_the_search() {
        let f = Frame::new(Vec3::new(0.5, -1.0, 2.0), Vec3::new(0.2, 0.3, 0.9), Vec3::X).unwrap();
        let rod = primitive::cylinder(&f, 1.0, 2.0, "a").unwrap();
        let cone = |g: &Frame| primitive::cone(g, 1.0, 0.5, 2.0, "c").unwrap();
        let tilted = Frame::new(f.origin + f.z * 3.0, f.z + f.x * 1e-3, f.x).unwrap();
        let beside = f.translated(f.x * 3.0);
        let block = primitive::block(&f, Vec3::new(1.0, 1.0, 1.0), "b").unwrap();
        for (x, y) in [
            (&rod, &cone(&tilted)),
            (&rod, &cone(&beside)),
            (&cone(&f), &cone(&beside)),
            (&rod, &block),
        ] {
            let (sx, sy) = (Selection::body(x), Selection::body(y));
            assert!(closed_form(x, &sx, y, &sy).is_none());
            assert!(closed_form(y, &sy, x, &sx).is_none());
        }
        // A rod side by side with a rod tilted off its axis's direction.
        let leaning = primitive::cylinder(&tilted.translated(f.x * 3.0), 1.0, 2.0, "l").unwrap();
        let (sx, sy) = (Selection::body(&rod), Selection::body(&leaning));
        assert!(closed_form(&rod, &sx, &leaning, &sy).is_none());
    }

    #[test]
    fn only_a_whole_solid_of_a_closed_form_has_one() {
        let all = forms();
        for b in &all {
            assert!(Form::of(b, &Selection::body(b)).is_some());
            let one = Selection::face(b.face_ids().next().unwrap());
            assert!(Form::of(b, &one).is_none());
        }
        let ball =
            matches!(Form::of(&all[4], &Selection::body(&all[4])), Some(f) if f.ball().is_some());
        assert!(ball);
        assert!(matches!(
            Form::of(&all[5], &Selection::body(&all[5])),
            Some(Form::Ring(_))
        ));
        // Not convex, or not one surface: a drilled block, a torus whose tube reaches its axis,
        // and a ball with a block cut from it.
        let rod = primitive::cylinder(
            &Frame::new(Vec3::new(1.0, 1.0, -1.0), Vec3::Z, Vec3::X).unwrap(),
            0.5,
            5.0,
            "r",
        )
        .unwrap();
        let drilled = boolean::difference(&block([0.0; 3], [2.0; 3]), &rod).unwrap();
        let horn = primitive::horn_torus(&Frame::WORLD, 1.0, "h").unwrap();
        let ball = primitive::sphere(&Frame::WORLD, 1.0, "s").unwrap();
        let bitten = boolean::difference(&ball, &block([0.0; 3], [2.0; 3])).unwrap();
        for b in [&drilled, &horn, &bitten] {
            assert!(Form::of(b, &Selection::body(b)).is_none());
        }
    }

    #[test]
    fn a_nearest_query_stays_send_sync_and_unwind_safe() {
        fn traits<T: Send + Sync + std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
        traits::<Nearest<'static>>();
    }

    #[test]
    fn an_analytic_surfaces_second_derivatives_are_its_first_ones_rates() {
        use crate::geom::{Cone, Cylinder, Plane, Sphere, Torus};
        let frame =
            Frame::new(Vec3::new(0.5, -1.0, 2.0), Vec3::new(0.2, 0.3, 0.9), Vec3::X).unwrap();
        let surfaces = [
            Surface::Plane(Plane { frame }),
            Surface::Cylinder(Cylinder { frame, radius: 1.5 }),
            Surface::Cone(Cone {
                frame,
                radius: 1.5,
                half_angle: 0.4,
            }),
            Surface::Sphere(Sphere { frame, radius: 2.0 }),
            Surface::Torus(Torus {
                frame,
                major: 3.0,
                minor: 0.75,
            }),
        ];
        // The central difference of each first derivative, which errs by the step squared.
        let h = 1e-5;
        for s in &surfaces {
            for (u, v) in [(0.3, 0.2), (2.1, -0.9), (4.4, 1.3)] {
                let [[suu, suv], [svu, svv]] = analytic_second(s, u, v).unwrap();
                let (_, su1, sv1) = s.d1(u + h, v);
                let (_, su0, sv0) = s.d1(u - h, v);
                let (_, su3, sv3) = s.d1(u, v + h);
                let (_, su2, sv2) = s.d1(u, v - h);
                let rate = |a: Vec3, b: Vec3| (a - b) * (0.5 / h);
                for (got, want) in [
                    (suu, rate(su1, su0)),
                    (suv, rate(sv1, sv0)),
                    (svu, rate(su3, su2)),
                    (svv, rate(sv3, sv2)),
                ] {
                    assert!(got.dist(want) < 1e-8, "{} at ({u}, {v})", s.kind());
                }
            }
        }
    }

    fn ball(c: [f64; 3], r: f64) -> Brep {
        let frame = Frame::new(Vec3::from_array(c), Vec3::Z, Vec3::X).unwrap();
        primitive::sphere(&frame, r, "s").unwrap()
    }

    /// A cube `w` across with a spherical cavity of radius `cavity` about its middle, and a ball
    /// of radius `rad` whose centre lies `e` from the cavity's in direction `turn` round z: the
    /// ball is `cavity − rad − e` from the cavity's wall, the nearest of the cube's points.
    fn island(w: f64, cavity: f64, rad: f64, e: f64, turn: f64) -> (Brep, Brep, f64) {
        let c = 0.5 * w;
        let shell = boolean::difference(&block([0.0; 3], [w; 3]), &ball([c; 3], cavity)).unwrap();
        let at = [c + e * turn.cos(), c + e * turn.sin(), c];
        (shell, ball(at, rad), cavity - rad - e)
    }

    #[test]
    fn a_ball_in_a_spherical_void_is_its_gap_from_the_wall_unmeshed() {
        let mut lcg = Lcg(7);
        let (mut err_fast, mut err_search, mut closer) = (0.0, 0.0, [0; 3]);
        let n = 24;
        for _ in 0..n {
            let w = 8.0 + 6.0 * lcg.next();
            let cavity = 0.5 * w * (0.4 + 0.4 * lcg.next());
            let rad = cavity * (0.2 + 0.5 * lcg.next());
            let e = (cavity - rad) * 0.8 * lcg.next();
            let turn = std::f64::consts::TAU * lcg.next();
            let (shell, inner, want) = island(w, cavity, rad, e, turn);
            for (x, y) in [(&shell, &inner), (&inner, &shell)] {
                let got = bodies(x, y);
                assert!(
                    (got.distance - want).abs() <= 1e-9,
                    "{} {want}",
                    got.distance
                );
                assert!((got.on_a.dist(got.on_b) - got.distance).abs() <= 1e-9);
                err_fast += (got.distance - want).abs();
            }
            assert!(!is_meshed(&shell) && !is_meshed(&inner));
            let (sa, sb) = (Selection::body(&shell), Selection::body(&inner));
            let search = searched(&shell, &sa, &inner, &sb).distance;
            assert!((search - want).abs() <= 1e-9, "{search} {want}");
            err_search += 2.0 * (search - want).abs();
            let fast = (bodies(&shell, &inner).distance - want).abs();
            let slow = (search - want).abs();
            closer[usize::from(fast > slow) + usize::from(fast >= slow)] += 1;
        }
        // For the record: how near each comes to the closed form, and how often the unmeshed
        // answer is nearer, as near, or farther than the search's.
        println!(
            "mean error: unmeshed {:.3e}, search {:.3e}; nearer, level, farther: {closer:?}",
            err_fast / (2 * n) as f64,
            err_search / (2 * n) as f64
        );
    }

    #[test]
    fn a_ball_at_a_voids_centre_is_left_to_the_search() {
        // Every point of the cavity's wall is as near the ball's centre: the search answers.
        let (shell, inner, want) = island(10.0, 3.0, 1.0, 0.0, 0.0);
        let d = bodies(&shell, &inner).distance;
        assert!((d - want).abs() <= 1e-9, "{d}");
        assert!(is_meshed(&shell));
    }

    #[test]
    fn a_ball_against_a_bored_block_or_its_faces_agrees_with_the_search() {
        // A block bored through by a cylinder, not convex, and balls drawn in and round it: deep
        // in the material, across a wall, in the bore, and outside, near faces, edges and corners.
        let frame = Frame::new(Vec3::new(2.0, 1.5, -1.0), Vec3::Z, Vec3::X).unwrap();
        let bore = primitive::cylinder(&frame, 0.8, 5.0, "c").unwrap();
        let bored = boolean::difference(&block([0.0; 3], [4.0, 3.0, 2.0]), &bore).unwrap();
        let bb = Aabb {
            min: Point3::new(0.0, 0.0, 0.0),
            max: Point3::new(4.0, 3.0, 2.0),
        };
        let (mut lcg, mut zero, mut apart) = (Lcg(11), 0, 0);
        let faces = Selection::faces(bored.face_ids());
        for k in 0..40 {
            let c = lcg.within(&bb, 0.3);
            let r = 0.05 + 0.6 * lcg.next();
            let b = ball([c.x, c.y, c.z], r);
            let sb = Selection::body(&b);
            // Asked of the whole solid, insides counted, and of its faces alone.
            let sel = if k % 4 == 3 {
                faces.clone()
            } else {
                Selection::body(&bored)
            };
            let on = Extent::new(&bored, &sel);
            assert!(extent_nearest(&on, &Domains::new(), c).is_some(), "{c:?}");
            let got = closest(&bored, &sel, &b, &sb).unwrap();
            let want = searched(&bored, &sel, &b, &sb);
            assert!(
                (got.distance - want.distance).abs() <= 1e-9,
                "{c:?} {r}: {} {}",
                got.distance,
                want.distance
            );
            let back = closest(&b, &sb, &bored, &sel).unwrap();
            assert_eq!(back.distance, got.distance);
            assert_eq!((back.on_a, back.on_b), (got.on_b, got.on_a));
            if got.distance == 0.0 {
                zero += 1;
                assert_eq!(got.on_a, got.on_b);
            } else {
                apart += 1;
                assert!((got.on_a.dist(got.on_b) - got.distance).abs() <= 1e-9);
                assert!((got.on_b.dist(c) - r).abs() <= 1e-9, "{c:?} {r}");
            }
        }
        assert!(zero >= 5 && apart >= 5, "{zero} {apart}");
    }
}
