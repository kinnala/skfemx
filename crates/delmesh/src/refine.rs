//! Delaunay refinement of a domain into tetrahedra (smooth boundaries; the
//! protection of sharp features comes later).
//!
//! The method of Oudot, Rineau and Yvinec (2005, *Meshing volumes bounded by
//! smooth surfaces*), on the restricted Delaunay triangulation of Boissonnat
//! and Oudot (2005), as framed by Jamin, Alliez, Yvinec and Boissonnat
//! (2015). From the papers only:
//!
//! * A cell is in subdomain `label(o)`, `o` its orthocentre. A facet whose
//!   two cells have different labels is a boundary facet; the segment
//!   between their orthocentres (its dual Voronoi edge) crosses the boundary,
//!   first at its *surface centre* `s`, on some patch. The sphere about `s`
//!   through the facet's vertices is its surface Delaunay ball.
//! * A boundary facet is bad when a vertex of it is not on the boundary
//!   (topology), when its surface ball is larger than the size asked at `s`,
//!   when its smallest angle is below `facet_angle`, or when its
//!   circumcentre is farther than `facet_distance` from `s` (approximation).
//!   A bad facet is refined by inserting `s`.
//! * A cell inside the domain is bad when its radius-edge ratio exceeds
//!   `radius_edge` or its circumradius the size asked at `o`. It is refined by
//!   inserting `o`, unless `o` encroaches a boundary facet (lies in its surface
//!   ball and would destroy it): that facet is refined instead.
//! * Facets go first. Each queue takes the largest first; entries carry the
//!   cell's generation, and are checked again when they come out.
//! * When the queues are empty, the boundary of the meshed cells must be a
//!   closed manifold; facets around an edge or vertex where it is not are
//!   refined, and the queues run again.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use crate::domain::{bisect_crossing, Domain};
use crate::predicates::{orthocenter, P3};
use crate::size::SizeField;
use crate::triangulation::{Error, Inserted, Triangulation, NONE};

#[derive(Clone, Debug)]
pub struct Criteria {
    /// Boundary facets with a smaller angle (degrees) are refined.
    pub facet_angle: f64,
    /// The largest distance between a boundary facet's circumcentre and its
    /// surface centre.
    pub facet_distance: f64,
    /// The largest circumradius-to-shortest-edge ratio of a cell.
    pub radius_edge: f64,
    /// An error, not a hang, past this many vertices.
    pub max_vertices: usize,
}

impl Default for Criteria {
    fn default() -> Criteria {
        Criteria { facet_angle: 25.0, facet_distance: f64::INFINITY, radius_edge: 2.0, max_vertices: 2_000_000 }
    }
}

/// Where a vertex lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A corner of the enclosing tetrahedron.
    Bound,
    /// On the boundary, on this patch.
    Surface(u32),
    /// Inside or outside, away from the boundary.
    Volume,
}

#[derive(Debug)]
pub enum MeshError {
    TooManyVertices(usize, Box<Stats>),
    Triangulation(Error),
    NoSeeds,
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MeshError::TooManyVertices(n, s) => {
                write!(f, "the mesh passed {n} vertices; ask for larger elements or raise max_vertices ({s:?})")
            }
            MeshError::Triangulation(e) => write!(f, "triangulation: {e}"),
            MeshError::NoSeeds => write!(f, "found no point on the boundary to start from"),
        }
    }
}

impl std::error::Error for MeshError {}

/// The tetrahedral mesh of a domain.
#[derive(Clone, Debug, Default)]
pub struct TetMesh {
    pub points: Vec<P3>,
    /// Positively oriented.
    pub tets: Vec<[u32; 4]>,
    pub tet_labels: Vec<u32>,
    /// Boundary triangles, oriented outward from their first label's side.
    pub faces: Vec<[u32; 3]>,
    pub face_patch: Vec<u32>,
    /// (label inside, label across).
    pub face_labels: Vec<[u32; 2]>,
    /// For each point, its patch when it lies on the boundary.
    pub point_patch: Vec<Option<u32>>,
    pub stats: Stats,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub surface_points: usize,
    pub volume_points: usize,
    pub encroachments: usize,
    pub manifold_rounds: usize,
    /// Boundary edges or vertices that were still not manifold at the end.
    pub non_manifold: usize,
    /// Facets refined for each reason: topology, size, angle, distance.
    pub facet_reasons: [usize; 4],
    /// Cells refined for their shape, and for their size.
    pub cell_reasons: [usize; 2],
}

#[derive(Clone, Copy, Debug)]
struct FacetInfo {
    cgen: u32,
    /// The neighbour across the facet, and its generation, when computed.
    n: u32,
    ngen: u32,
    boundary: bool,
    s: P3,
    patch: u32,
    r2: f64,
}

#[derive(PartialEq)]
struct Entry(f64, u32, u8, u32);

impl Eq for Entry {}

impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Entry {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(o.1.cmp(&self.1)).then(o.2.cmp(&self.2))
    }
}

const OUTWARD: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];

fn dist2(a: &P3, b: &P3) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum()
}

fn sub(a: &P3, b: &P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: &P3, b: &P3) -> P3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: &P3, b: &P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The circumcentre of a triangle in space.
fn tri_circumcenter(a: &P3, b: &P3, c: &P3) -> P3 {
    let (u, v) = (sub(b, a), sub(c, a));
    let w = cross(&u, &v);
    let w2 = dot(&w, &w);
    if w2 == 0.0 {
        return [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
    }
    let t1 = cross(&w, &u);
    let t2 = cross(&v, &w);
    let (u2, v2) = (dot(&u, &u), dot(&v, &v));
    [0, 1, 2].map(|k| a[k] + (v2 * t1[k] + u2 * t2[k]) / (2.0 * w2))
}

/// The smallest angle of a triangle, in degrees.
fn min_angle(a: &P3, b: &P3, c: &P3) -> f64 {
    let ang = |p: &P3, q: &P3, r: &P3| {
        let (u, v) = (sub(q, p), sub(r, p));
        let cr = cross(&u, &v);
        dot(&cr, &cr).sqrt().atan2(dot(&u, &v)).to_degrees()
    };
    ang(a, b, c).min(ang(b, c, a)).min(ang(c, a, b))
}

pub struct Mesher<'a, D: Domain> {
    dom: &'a D,
    size: &'a SizeField,
    crit: &'a Criteria,
    pub tri: Triangulation,
    pub kind: Vec<Kind>,
    /// Per cell slot: (generation + 1, label, orthocentre); 0 when unknown.
    cinfo: Vec<(u32, u32, P3)>,
    finfo: Vec<[Option<FacetInfo>; 4]>,
    fq: BinaryHeap<Entry>,
    cq: BinaryHeap<Entry>,
    forced: BTreeSet<[u32; 3]>,
    min_size: f64,
    stats: Stats,
}

impl<'a, D: Domain> Mesher<'a, D> {
    pub fn new(dom: &'a D, size: &'a SizeField, crit: &'a Criteria) -> Mesher<'a, D> {
        let (lo, hi) = dom.bbox();
        let diag = dist2(&lo, &hi).sqrt();
        let pad = 0.02 * diag;
        let tri = Triangulation::new(lo.map(|x| x - pad), hi.map(|x| x + pad));
        Mesher {
            dom,
            size,
            crit,
            tri,
            kind: vec![Kind::Bound; 4],
            cinfo: Vec::new(),
            finfo: Vec::new(),
            fq: BinaryHeap::new(),
            cq: BinaryHeap::new(),
            forced: BTreeSet::new(),
            min_size: size.floor.max(1e-6 * diag),
            stats: Stats::default(),
        }
    }

    fn grow(&mut self) {
        let n = self.tri.cells.len();
        if self.cinfo.len() < n {
            self.cinfo.resize(n, (0, 0, [0.0; 3]));
            self.finfo.resize(n, [None; 4]);
        }
        while self.kind.len() < self.tri.nvertices() {
            self.kind.push(Kind::Volume);
        }
    }

    fn cell(&mut self, c: u32) -> (u32, P3) {
        let g = self.tri.gen[c as usize].wrapping_add(1);
        let e = self.cinfo[c as usize];
        if e.0 == g {
            return (e.1, e.2);
        }
        let v = self.tri.cells[c as usize];
        let o = orthocenter(v.map(|i| &self.tri.points[i as usize]), v.map(|i| self.tri.weights[i as usize]));
        // a flat cell has no orthocentre: it is outside, and none of its facets is a boundary facet
        let l = if o.iter().all(|x| x.is_finite()) { self.dom.label(&o) } else { 0 };
        self.cinfo[c as usize] = (g, l, o);
        (l, o)
    }

    fn facet(&mut self, c: u32, i: usize) -> FacetInfo {
        let n = self.tri.nbr[c as usize][i];
        let cgen = self.tri.gen[c as usize];
        let none = FacetInfo { cgen, n: NONE, ngen: 0, boundary: false, s: [0.0; 3], patch: 0, r2: 0.0 };
        if n == NONE {
            return none;
        }
        let ngen = self.tri.gen[n as usize];
        if let Some(f) = self.finfo[c as usize][i] {
            if f.cgen == cgen && f.n == n && f.ngen == ngen {
                return f;
            }
        }
        let (lc, oc) = self.cell(c);
        let (ln, on) = self.cell(n);
        let mut f = FacetInfo { n, ngen, ..none };
        let finite = oc.iter().chain(on.iter()).all(|x| x.is_finite());
        if lc != ln && finite {
            let (a, b) = if lc != 0 { (oc, on) } else { (on, oc) };
            let hit = self.dom.first_crossing(&a, &b).or_else(|| {
                let la = self.dom.label(&a);
                bisect_crossing(&a, &b, 64, |p| self.dom.label(p) == la).map(|p| (p, self.dom.patch_near(&p)))
            });
            if let Some((s, patch)) = hit {
                let v0 = self.tri.cells[c as usize][(i + 1) % 4];
                f.boundary = true;
                f.s = s;
                f.patch = patch;
                f.r2 = dist2(&s, &self.tri.points[v0 as usize]);
            }
        }
        self.finfo[c as usize][i] = Some(f);
        f
    }

    fn facet_vertices(&self, c: u32, i: usize) -> [u32; 3] {
        let v = self.tri.cells[c as usize];
        OUTWARD[i].map(|k| v[k])
    }

    /// The facet's priority when it must be refined.
    fn bad_facet(&mut self, c: u32, i: usize) -> Option<f64> {
        self.bad_facet_why(c, i).map(|x| x.0)
    }

    /// The priority and the reason (0 topology, 1 size, 2 angle, 3 distance).
    fn bad_facet_why(&mut self, c: u32, i: usize) -> Option<(f64, usize)> {
        let f = self.facet(c, i);
        if !f.boundary {
            return None;
        }
        let r = f.r2.sqrt();
        if r < self.min_size {
            return None;
        }
        let vs = self.facet_vertices(c, i);
        let mut key = vs;
        key.sort();
        if self.forced.contains(&key) {
            return Some((r, 0));
        }
        if vs.iter().any(|&v| !matches!(self.kind[v as usize], Kind::Surface(_))) {
            return Some((r, 0));
        }
        if r > self.size.at(&f.s) {
            return Some((r, 1));
        }
        let p = vs.map(|v| self.tri.points[v as usize]);
        if self.crit.facet_angle > 0.0 && min_angle(&p[0], &p[1], &p[2]) < self.crit.facet_angle {
            return Some((r, 2));
        }
        if self.crit.facet_distance.is_finite()
            && dist2(&tri_circumcenter(&p[0], &p[1], &p[2]), &f.s) > self.crit.facet_distance.powi(2)
        {
            return Some((r, 3));
        }
        None
    }

    fn bad_cell(&mut self, c: u32) -> Option<f64> {
        self.bad_cell_why(c).map(|x| x.0)
    }

    /// The priority and the reason (0 shape, 1 size).
    fn bad_cell_why(&mut self, c: u32) -> Option<(f64, usize)> {
        let (l, o) = self.cell(c);
        if l == 0 {
            return None;
        }
        let v = self.tri.cells[c as usize];
        let p = v.map(|i| self.tri.points[i as usize]);
        let rr = (dist2(&o, &p[0]) - self.tri.weights[v[0] as usize]).max(0.0).sqrt();
        if rr < self.min_size {
            return None;
        }
        let mut e2 = f64::INFINITY;
        for a in 0..4 {
            for b in a + 1..4 {
                e2 = e2.min(dist2(&p[a], &p[b]));
            }
        }
        if rr * rr > self.crit.radius_edge.powi(2) * e2 {
            Some((rr, 0))
        } else if rr > self.size.at(&o) {
            Some((rr, 1))
        } else {
            None
        }
    }

    fn enqueue_cell(&mut self, c: u32) {
        if let Some(pr) = self.bad_cell(c) {
            self.cq.push(Entry(pr, c, 0, self.tri.gen[c as usize]));
        }
        for i in 0..4 {
            if let Some(pr) = self.bad_facet(c, i) {
                self.fq.push(Entry(pr, c, i as u8, self.tri.gen[c as usize]));
            }
        }
    }

    fn insert(&mut self, p: P3, kind: Kind, hint: u32) -> Result<bool, MeshError> {
        if !p.iter().all(|x| x.is_finite()) {
            return Ok(false);
        }
        if self.tri.nvertices() >= self.crit.max_vertices {
            return Err(MeshError::TooManyVertices(self.crit.max_vertices, Box::new(self.stats.clone())));
        }
        match self.tri.insert(p, 0.0, Some(hint)).map_err(MeshError::Triangulation)? {
            Inserted::Vertex(_) => {
                self.grow();
                let v = self.tri.nvertices() - 1;
                self.kind[v] = kind;
                match kind {
                    Kind::Surface(_) => self.stats.surface_points += 1,
                    _ => self.stats.volume_points += 1,
                }
                let created: Vec<u32> = self.tri.created().to_vec();
                for c in created {
                    self.enqueue_cell(c);
                }
                Ok(true)
            }
            Inserted::Hidden(_) | Inserted::Duplicate(_) => {
                self.grow();
                Ok(false)
            }
        }
    }

    fn stale(&self, e: &Entry) -> bool {
        !self.tri.is_alive(e.1) || self.tri.gen[e.1 as usize] != e.3
    }

    /// Runs the queues until they are empty.
    fn refine(&mut self) -> Result<(), MeshError> {
        loop {
            if let Some(e) = self.fq.pop() {
                if self.stale(&e) {
                    continue;
                }
                let Some((_, why)) = self.bad_facet_why(e.1, e.2 as usize) else { continue };
                self.stats.facet_reasons[why] += 1;
                let f = self.facet(e.1, e.2 as usize);
                self.insert(f.s, Kind::Surface(f.patch), e.1)?;
                continue;
            }
            if let Some(e) = self.cq.pop() {
                if self.stale(&e) {
                    continue;
                }
                let Some((_, why)) = self.bad_cell_why(e.1) else { continue };
                self.stats.cell_reasons[why] += 1;
                let (_, o) = self.cell(e.1);
                // encroachment: a boundary facet whose surface ball holds o. The
                // ball lies in the union of the facet's two cells' circumballs,
                // so the facet is one of the cells o is in conflict with.
                let region = self.tri.conflict_region(&o, 0.0, Some(e.1)).map_err(MeshError::Triangulation)?;
                let mut hit = None;
                'scan: for &r in &region {
                    for i in 0..4 {
                        let f = self.facet(r, i);
                        if f.boundary && dist2(&o, &f.s) < f.r2 {
                            hit = Some((f, r));
                            break 'scan;
                        }
                    }
                }
                if let Some((f, r)) = hit {
                    self.stats.encroachments += 1;
                    let done = self.insert(f.s, Kind::Surface(f.patch), r)?;
                    if done && self.tri.is_alive(e.1) && self.tri.gen[e.1 as usize] == e.3 {
                        self.cq.push(e);
                    }
                    continue;
                }
                self.insert(o, Kind::Volume, e.1)?;
                continue;
            }
            return Ok(());
        }
    }

    /// Meshes the domain.
    pub fn run(mut self) -> Result<TetMesh, MeshError> {
        let (lo, hi) = self.dom.bbox();
        let diag = dist2(&lo, &hi).sqrt();
        let spacing = self.size.uniform.min(diag / 8.0).max(self.min_size);
        let seeds = self.dom.seeds(spacing);
        if seeds.is_empty() {
            return Err(MeshError::NoSeeds);
        }
        let pts: Vec<P3> = seeds.iter().map(|s| s.0).collect();
        let res = self.tri.insert_all(&pts, None).map_err(MeshError::Triangulation)?;
        self.grow();
        for (r, (_, patch)) in res.iter().zip(&seeds) {
            if let Inserted::Vertex(v) = r {
                self.kind[*v as usize] = Kind::Surface(*patch);
            }
        }
        let all: Vec<u32> = self.tri.cell_ids().collect();
        for c in all {
            self.enqueue_cell(c);
        }
        self.refine()?;
        // the boundary must be a closed manifold
        for round in 0..20 {
            let mesh = self.extract();
            let bad = non_manifold_faces(&mesh);
            if bad.is_empty() {
                self.stats.manifold_rounds = round;
                let mut m = mesh;
                m.stats = self.stats.clone();
                return Ok(m);
            }
            for f in bad {
                let mut k = [0u32; 3];
                for (j, &v) in f.iter().enumerate() {
                    k[j] = v;
                }
                k.sort();
                self.forced.insert(k);
            }
            let all: Vec<u32> = self.tri.cell_ids().collect();
            for c in all {
                for i in 0..4 {
                    if let Some(pr) = self.bad_facet(c, i) {
                        self.fq.push(Entry(pr, c, i as u8, self.tri.gen[c as usize]));
                    }
                }
            }
            self.refine()?;
        }
        let mut m = self.extract();
        self.stats.manifold_rounds = 20;
        self.stats.non_manifold = non_manifold_faces(&m).len();
        m.stats = self.stats.clone();
        Ok(m)
    }

    /// The cells inside the domain and their boundary, in vertex indices of
    /// the triangulation (`points` holds them all).
    fn extract(&mut self) -> TetMesh {
        let ids: Vec<u32> = self.tri.cell_ids().collect();
        let mut tets = Vec::new();
        let mut labels = Vec::new();
        let mut faces = Vec::new();
        let mut face_patch = Vec::new();
        let mut face_labels = Vec::new();
        for c in ids {
            let (l, _) = self.cell(c);
            if l == 0 {
                continue;
            }
            let v = self.tri.cells[c as usize];
            tets.push(v);
            labels.push(l);
            for i in 0..4 {
                let n = self.tri.nbr[c as usize][i];
                let ln = if n == NONE { 0 } else { self.cell(n).0 };
                if ln == l || (ln != 0 && n < c) {
                    continue;
                }
                let f = self.facet(c, i);
                let patch = if f.boundary {
                    f.patch
                } else {
                    let p = self.facet_vertices(c, i).map(|v| self.tri.points[v as usize]);
                    self.dom.patch_near(&[0, 1, 2].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0))
                };
                faces.push(self.facet_vertices(c, i));
                face_patch.push(patch);
                face_labels.push([l, ln]);
            }
        }
        let point_patch = self.kind.iter().map(|k| if let Kind::Surface(p) = k { Some(*p) } else { None }).collect();
        TetMesh {
            points: self.tri.points.clone(),
            tets,
            tet_labels: labels,
            faces,
            face_patch,
            face_labels,
            point_patch,
            stats: Stats::default(),
        }
    }
}

/// The boundary faces around edges in other than two faces, and around
/// vertices whose faces do not form one disc.
fn non_manifold_faces(m: &TetMesh) -> Vec<[u32; 3]> {
    let mut edge_faces: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    let mut vertex_faces: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (k, f) in m.faces.iter().enumerate() {
        for j in 0..3 {
            let (a, b) = (f[j], f[(j + 1) % 3]);
            edge_faces.entry((a.min(b), a.max(b))).or_default().push(k);
            vertex_faces.entry(f[j]).or_default().push(k);
        }
    }
    let mut bad: BTreeSet<usize> = BTreeSet::new();
    for fs in edge_faces.values() {
        if fs.len() != 2 {
            bad.extend(fs);
        }
    }
    for (&v, fs) in &vertex_faces {
        // the link: one edge per face, opposite v; one cycle when manifold
        let mut parent: BTreeMap<u32, u32> = BTreeMap::new();
        fn find(p: &mut BTreeMap<u32, u32>, x: u32) -> u32 {
            let mut r = x;
            while let Some(&q) = p.get(&r) {
                if q == r {
                    break;
                }
                r = q;
            }
            p.insert(x, r);
            r
        }
        for &k in fs {
            let f = m.faces[k];
            let o: Vec<u32> = f.iter().copied().filter(|&x| x != v).collect();
            parent.entry(o[0]).or_insert(o[0]);
            parent.entry(o[1]).or_insert(o[1]);
            let (a, b) = (find(&mut parent, o[0]), find(&mut parent, o[1]));
            if a != b {
                parent.insert(a, b);
            }
        }
        let keys: Vec<u32> = parent.keys().copied().collect();
        let roots: BTreeSet<u32> = keys.iter().map(|&x| find(&mut parent, x)).collect();
        if roots.len() != 1 || keys.len() != fs.len() {
            bad.extend(fs);
        }
    }
    bad.into_iter().map(|k| m.faces[k]).collect()
}

/// Meshes `dom` with sizes `size` and the quality `crit`; the result's
/// points are compacted to those the tetrahedra use.
pub fn mesh<D: Domain>(dom: &D, size: &SizeField, crit: &Criteria) -> Result<TetMesh, MeshError> {
    let m = Mesher::new(dom, size, crit).run()?;
    Ok(compact(m))
}

fn compact(m: TetMesh) -> TetMesh {
    let mut map = vec![u32::MAX; m.points.len()];
    let mut points = Vec::new();
    let mut point_patch = Vec::new();
    let mut take = |v: u32, points: &mut Vec<P3>, pp: &mut Vec<Option<u32>>| {
        if map[v as usize] == u32::MAX {
            map[v as usize] = points.len() as u32;
            points.push(m.points[v as usize]);
            pp.push(m.point_patch[v as usize]);
        }
        map[v as usize]
    };
    let tets: Vec<[u32; 4]> = m.tets.iter().map(|t| t.map(|v| take(v, &mut points, &mut point_patch))).collect();
    let faces: Vec<[u32; 3]> = m.faces.iter().map(|f| f.map(|v| take(v, &mut points, &mut point_patch))).collect();
    TetMesh { points, tets, faces, point_patch, ..m }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{ball, torus};

    fn volume(m: &TetMesh) -> f64 {
        m.tets
            .iter()
            .map(|t| {
                let p = t.map(|v| m.points[v as usize]);
                dot(&sub(&p[1], &p[0]), &cross(&sub(&p[2], &p[0]), &sub(&p[3], &p[0]))) / 6.0
            })
            .sum()
    }

    fn check_closed(m: &TetMesh) {
        assert!(non_manifold_faces(m).is_empty(), "the boundary is a closed manifold");
        // every tet positively oriented
        for t in &m.tets {
            let p = t.map(|v| m.points[v as usize]);
            assert!(dot(&sub(&p[1], &p[0]), &cross(&sub(&p[2], &p[0]), &sub(&p[3], &p[0]))) > 0.0);
        }
        // boundary vertices lie on the boundary
        for f in &m.faces {
            for &v in f {
                assert!(m.point_patch[v as usize].is_some());
            }
        }
    }

    #[test]
    fn ball_volume_converges() {
        let dom = ball([0.0; 3], 1.0);
        let exact = 4.0 / 3.0 * std::f64::consts::PI;
        let mut errs = Vec::new();
        for h in [0.4, 0.2, 0.1] {
            let m = mesh(&dom, &SizeField::uniform(h), &Criteria::default()).unwrap();
            check_closed(&m);
            let err = (exact - volume(&m)).abs() / exact;
            errs.push(err);
            // Euler characteristic of a sphere
            let edges: BTreeSet<(u32, u32)> =
                m.faces.iter().flat_map(|f| (0..3).map(move |j| (f[j].min(f[(j + 1) % 3]), f[j].max(f[(j + 1) % 3])))).collect();
            let verts: BTreeSet<u32> = m.faces.iter().flatten().copied().collect();
            assert_eq!(verts.len() as i64 - edges.len() as i64 + m.faces.len() as i64, 2);
        }
        // O(h^2): halving h divides the error by about four
        assert!(errs[1] < errs[0] / 2.5 && errs[2] < errs[1] / 2.5, "{errs:?}");
    }

    #[test]
    fn torus_is_one_closed_surface_of_genus_one() {
        let dom = torus(1.0, 0.4);
        let m = mesh(&dom, &SizeField::uniform(0.15), &Criteria::default()).unwrap();
        check_closed(&m);
        let edges: BTreeSet<(u32, u32)> =
            m.faces.iter().flat_map(|f| (0..3).map(move |j| (f[j].min(f[(j + 1) % 3]), f[j].max(f[(j + 1) % 3])))).collect();
        let verts: BTreeSet<u32> = m.faces.iter().flatten().copied().collect();
        assert_eq!(verts.len() as i64 - edges.len() as i64 + m.faces.len() as i64, 0, "genus one");
        let exact = 2.0 * std::f64::consts::PI.powi(2) * 1.0 * 0.4 * 0.4;
        assert!((volume(&m) - exact).abs() / exact < 0.03);
    }

    #[test]
    fn sizes_follow_the_field() {
        // finer near x > 0: a grid size field
        use crate::size::Grid;
        let dom = ball([0.0; 3], 1.0);
        let values: Vec<f64> = (0..8).map(|k| if k & 1 == 1 { 0.1 } else { 0.4 }).collect();
        let grid = Grid { lo: [-1.0; 3], step: [2.0; 3], dims: [2, 2, 2], values };
        let size = SizeField { uniform: 0.4, grid: Some(grid), background: None, floor: 0.0 };
        let m = mesh(&dom, &size, &Criteria::default()).unwrap();
        check_closed(&m);
        let (mut left, mut right) = (0, 0);
        for t in &m.tets {
            let x = t.iter().map(|&v| m.points[v as usize][0]).sum::<f64>() / 4.0;
            if x < -0.5 {
                left += 1;
            } else if x > 0.5 {
                right += 1;
            }
        }
        assert!(right > 4 * left, "{left} {right}");
    }

    #[test]
    fn deterministic() {
        let dom = ball([0.0; 3], 1.0);
        let a = mesh(&dom, &SizeField::uniform(0.3), &Criteria::default()).unwrap();
        let b = mesh(&dom, &SizeField::uniform(0.3), &Criteria::default()).unwrap();
        assert_eq!(a.tets, b.tets);
        assert_eq!(a.points, b.points);
    }
}
