//! Meshes, topology (edges/facets) and global dof numbering.

use crate::element::{DofPerm, Element, ScalarElement};
use crate::refcell::CellType;
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, OnceLock};

/// Fast hasher for small integer keys (vertex tuples): SipHash is several
/// times slower here, notably in WebAssembly.
#[derive(Default)]
pub struct FastHasher(u64);
impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.0 = (self.0.rotate_left(5) ^ v as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}
pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

pub const NONE: usize = usize::MAX;

/// scikit-fem's error for paths on meshes of lines, triangles and
/// quadrilaterals (`Mesh._check_paths_supported`).
pub const PATHS_3D_ONLY: &str = "Paths are supported only for meshes with three-dimensional elements; \
                                 use boundaries for the edges of a two-dimensional mesh.";

/// Sort and deduplicate tag indices with an optional 0/1 orientation each
/// (the first one of a duplicate index is kept).
fn sorted_with_orientation(name: &str, v: Vec<usize>, ori: Option<&Vec<u8>>) -> Result<(Vec<usize>, Option<Vec<u8>>), String> {
    match ori {
        Some(o) => {
            if o.len() != v.len() {
                return Err(format!("orientation of '{name}' has the wrong length"));
            }
            let mut pairs: Vec<(usize, u8)> = v.into_iter().zip(o.iter().copied()).collect();
            pairs.sort_by_key(|x| x.0);
            pairs.dedup_by_key(|x| x.0);
            Ok((pairs.iter().map(|x| x.0).collect(), Some(pairs.iter().map(|x| x.1.min(1)).collect())))
        }
        None => {
            let mut v = v;
            v.sort_unstable();
            v.dedup();
            Ok((v, None))
        }
    }
}

#[derive(Debug)]
pub struct Topology {
    /// facets as sorted vertex lists (nvf per facet)
    pub nvf: usize,
    pub facets: Vec<usize>,
    pub t2f: Vec<usize>,
    pub f2t: Vec<[usize; 2]>,
    pub f2t_local: Vec<[usize; 2]>,
    /// edges (3D only)
    pub edges: Vec<[usize; 2]>,
    pub t2e: Vec<usize>,
}

impl Topology {
    pub fn nfacets(&self) -> usize {
        self.f2t.len()
    }
}

/// Named sets of facets, elements and (3D) edges.
#[derive(Debug, Clone, Default)]
pub struct Tags {
    /// facet indices, sorted and unique
    pub boundaries: BTreeMap<String, Vec<usize>>,
    /// element indices, sorted and unique
    pub subdomains: BTreeMap<String, Vec<usize>>,
    /// optional side of each facet of a boundary (0/1: the element
    /// `f2t[f][ori]` is on the inside), aligned with `boundaries[name]`
    pub orientations: BTreeMap<String, Vec<u8>>,
    /// paths: edge indices of 3D meshes, sorted and unique
    pub paths: BTreeMap<String, Vec<usize>>,
    /// optional direction of each edge of a path, aligned with
    /// `paths[name]`: 0 if the path runs from `edges[e][0]` to `edges[e][1]`
    /// (lower to higher vertex index), 1 if reversed (scikit-fem's
    /// `OrientedBoundary` of `edges_satisfying(..., tangent=...)`)
    pub path_orientations: BTreeMap<String, Vec<u8>>,
}

impl Tags {
    pub fn is_empty(&self) -> bool {
        self.boundaries.is_empty() && self.subdomains.is_empty() && self.paths.is_empty()
    }
}

/// How the cells of a refined mesh descend from the cells of the mesh they
/// were refined from: the parent cell of each child cell and, for each
/// vertex of a child, its *support*, the smallest entity of the parent cell
/// containing it, as a bitmask of the parent's local vertices (one bit: a
/// vertex of the parent; two: a point on one of its edges; ...). This
/// describes uniform refinement as well as adaptive refinement, recursive
/// bisection included (the support of a midpoint is the union of the
/// supports of the ends of its edge).
#[derive(Debug, Clone, Default)]
pub struct Lineage {
    /// parent cell of each child cell
    pub cell: Vec<usize>,
    /// `support[c * nvc + i]`: the support of vertex `i` of child cell `c`
    pub support: Vec<u8>,
    /// if recorded (curved refinement): the reference coordinates in the
    /// parent cell of vertex `i` of child cell `c`, `xi[c * nvc + i]`
    pub xi: Vec<[f64; 3]>,
}

/// The bitmask of a set of local vertices.
#[inline]
pub fn vertex_mask(verts: &[usize]) -> u8 {
    verts.iter().fold(0u8, |m, &v| m | (1 << v))
}

/// Child to parent maps of a refinement (see [`Lineage::maps`]); `NONE` for
/// entities that lie inside a parent entity of higher dimension (e.g. a
/// facet inside a parent cell). Empty when not requested.
#[derive(Debug, Clone, Default)]
pub struct ParentMaps {
    /// parent vertex of each child vertex (`NONE` for new vertices)
    pub vertex: Vec<usize>,
    /// parent edge of each child edge (3D)
    pub edge: Vec<usize>,
    /// parent facet of each child facet
    pub facet: Vec<usize>,
    /// parent cell of each child cell
    pub cell: Vec<usize>,
}

impl Lineage {
    /// The child to parent maps of `child`, refined from `parent`; vertices,
    /// edges and facets only as requested by `want = [vertex, edge, facet]`.
    pub fn maps(&self, parent: &Mesh, child: &Mesh, want: [bool; 3]) -> ParentMaps {
        let cell = parent.cell;
        let nvc = cell.nverts();
        let nc = child.nelems();
        let mut out = ParentMaps { cell: self.cell.clone(), ..Default::default() };
        let sup = |c: usize| &self.support[c * nvc..(c + 1) * nvc];
        // a set of child vertices lies on (the closure of) the parent entity
        // with local vertex mask `m` if the union of their supports is in it
        let within = |s: u8, m: u8| s & !m == 0;
        if want[0] {
            out.vertex = vec![NONE; child.nverts()];
            for c in 0..nc {
                let pv = parent.cell_vertices(self.cell[c]);
                for (i, &s) in sup(c).iter().enumerate() {
                    if s.count_ones() == 1 {
                        out.vertex[child.t[c * nvc + i]] = pv[s.trailing_zeros() as usize];
                    }
                }
            }
        }
        if want[1] && cell.nedges() > 0 {
            let (ct, pt) = (child.topo(), parent.topo());
            let nec = cell.nedges();
            let emask: Vec<u8> = cell.edges().iter().map(|e| vertex_mask(e)).collect();
            out.edge = vec![NONE; ct.edges.len()];
            for c in 0..nc {
                let (pe, sp) = (self.cell[c], sup(c));
                for (k, ev) in cell.edges().iter().enumerate() {
                    let s = sp[ev[0]] | sp[ev[1]];
                    if let Some(le) = emask.iter().position(|&m| within(s, m)) {
                        out.edge[ct.t2e[c * nec + k]] = pt.t2e[pe * nec + le];
                    }
                }
            }
        }
        if want[2] {
            let (ct, pt) = (child.topo(), parent.topo());
            let nfc = cell.nfacets();
            let fmask: Vec<u8> = cell.facets().iter().map(|f| vertex_mask(f)).collect();
            out.facet = vec![NONE; ct.nfacets()];
            for c in 0..nc {
                let (pe, sp) = (self.cell[c], sup(c));
                for (k, fv) in cell.facets().iter().enumerate() {
                    let s = fv.iter().fold(0u8, |m, &i| m | sp[i]);
                    if let Some(lf) = fmask.iter().position(|&m| within(s, m)) {
                        out.facet[ct.t2f[c * nfc + k]] = pt.t2f[pe * nfc + lf];
                    }
                }
            }
        }
        out
    }
}

/// The tags of `parent` on `child` through the child to parent maps of a
/// refinement (`maps.cell`; `maps.facet` if `parent` has boundaries,
/// `maps.edge` if it has paths): subdomains through the cells, boundaries
/// through the facets keeping the inside of oriented boundaries, paths
/// through the edges keeping their direction (a split edge gives both
/// halves).
pub fn transfer_tags(parent: &Mesh, child: &Mesh, maps: &ParentMaps) -> Tags {
    let mut out = Tags::default();
    for (k, v) in &parent.tags.subdomains {
        let mut mark = vec![false; parent.nelems()];
        for &e in v {
            mark[e] = true;
        }
        out.subdomains.insert(k.clone(), (0..child.nelems()).filter(|&c| mark[maps.cell[c]]).collect());
    }
    if !parent.tags.boundaries.is_empty() {
        let (pt, ct) = (parent.topo(), child.topo());
        for (k, v) in &parent.tags.boundaries {
            let ori = parent.tags.orientations.get(k);
            // position in the boundary of each parent facet
            let mut pos = vec![NONE; pt.nfacets()];
            for (i, &f) in v.iter().enumerate() {
                pos[f] = i;
            }
            let (mut facets, mut oris) = (vec![], vec![]);
            for (cf, &pf) in maps.facet.iter().enumerate() {
                if pf == NONE || pos[pf] == NONE {
                    continue;
                }
                facets.push(cf);
                if let Some(o) = ori {
                    // the element of the inside, as a parent element
                    let inside = pt.f2t[pf][o[pos[pf]] as usize];
                    oris.push((maps.cell[ct.f2t[cf][0]] != inside) as u8);
                }
            }
            out.boundaries.insert(k.clone(), facets);
            if ori.is_some() {
                out.orientations.insert(k.clone(), oris);
            }
        }
    }
    if !parent.tags.paths.is_empty() {
        let (pt, ct) = (parent.topo(), child.topo());
        for (k, v) in &parent.tags.paths {
            let ori = parent.tags.path_orientations.get(k);
            let mut pos = vec![NONE; pt.edges.len()];
            for (i, &e) in v.iter().enumerate() {
                pos[e] = i;
            }
            let (mut edges, mut oris) = (vec![], vec![]);
            for (ce, &pe) in maps.edge.iter().enumerate() {
                if pe == NONE || pos[pe] == NONE {
                    continue;
                }
                edges.push(ce);
                if let Some(o) = ori {
                    // the direction of the parent edge, from s to e
                    let [a, b] = pt.edges[pe];
                    let (s, e) = if o[pos[pe]] == 0 { (a, b) } else { (b, a) };
                    let [c0, c1] = ct.edges[ce];
                    let reversed = if c0 == s || c1 == e {
                        false
                    } else if c1 == s || c0 == e {
                        true
                    } else {
                        // an inner piece of the parent edge: by geometry
                        let (xs, xe, x0, x1) = (parent.vertex(s), parent.vertex(e), child.vertex(c0), child.vertex(c1));
                        (0..3).map(|d| (x1[d] - x0[d]) * (xe[d] - xs[d])).sum::<f64>() < 0.0
                    };
                    oris.push(reversed as u8);
                }
            }
            out.paths.insert(k.clone(), edges);
            if ori.is_some() {
                out.path_orientations.insert(k.clone(), oris);
            }
        }
    }
    out
}

/// Orientation of the edges and facets of every element relative to their
/// global orientation (scikit-fem's convention, see
/// `skfem.element.element_transforms`): the global order of the vertices of
/// an entity is by increasing global index.
///
/// * `t2e[e * nedges + le]` (3D): 0 if the global tangent (lower to higher
///   global vertex) agrees with the local one (first to second local vertex
///   of the reference edge), 1 if it is reversed;
/// * `t2f[e * nfacets + lf]`: the index of the permutation taking the local
///   vertex order of the reference facet to the global one, among scikit-fem's
///   `_states`: `argsort` of the global indices in `itertools.permutations`
///   order for lines (2 states: 0 agrees, 1 reversed) and triangles (6), the
///   symmetries `2 * k0 + (d == -1)` of the square for quadrilaterals (8),
///   always 0 for points.
#[derive(Debug)]
pub struct Orientations {
    pub t2e: Vec<u8>,
    pub t2f: Vec<u8>,
}

/// Quadratic (P2/Q2) geometry of a curved mesh.
#[derive(Debug)]
pub struct QuadraticGeometry {
    /// node coordinates `doflocs[n * gdim + d]`, numbered like the DOFs of
    /// the P2/Q2 element on the linear mesh: vertices, then edges, facets and
    /// interiors
    pub doflocs: Vec<f64>,
    /// geometry nodes of each element, `nodes[e * nn + i]` (the element DOFs)
    pub nodes: Vec<usize>,
    pub nn: usize,
}

/// The geometry element of a mesh: shape functions (P1/Q1 for linear meshes,
/// P2/Q2 for quadratic ones), node coordinates and the nodes of each element.
/// For linear meshes this borrows `p` and `t`.
#[derive(Clone, Copy)]
pub struct Geometry<'a> {
    pub degree: usize,
    pub gdim: usize,
    /// node coordinates, `coords[n * gdim + d]`
    pub coords: &'a [f64],
    /// nodes per element
    pub nn: usize,
    conn: &'a [usize],
}

impl<'a> Geometry<'a> {
    #[inline]
    pub fn element_nodes(&self, e: usize) -> &'a [usize] {
        &self.conn[e * self.nn..(e + 1) * self.nn]
    }
    #[inline]
    pub fn node(&self, n: usize) -> [f64; 3] {
        let mut x = [0.0; 3];
        x[..self.gdim].copy_from_slice(&self.coords[n * self.gdim..(n + 1) * self.gdim]);
        x
    }
}

#[derive(Debug, Clone)]
pub struct Mesh {
    pub cell: CellType,
    /// geometric dimension: coordinates per point, at least `tdim()`
    /// (curves in 2D/3D and surfaces in 3D have `gdim > tdim`)
    pub gdim: usize,
    /// vertex coordinates, `p[v * gdim + d]`
    pub p: Vec<f64>,
    /// connectivity, `t[e * nvc + i]`
    pub t: Vec<usize>,
    pub tags: Tags,
    /// curved geometry of quadratic meshes (`MeshTri2`, ...)
    pub quadratic: Option<Arc<QuadraticGeometry>>,
    // shared between copies that differ only in their tags
    topo: Arc<OnceLock<Topology>>,
    fmap: Arc<OnceLock<FastMap<[usize; 4], usize>>>,
    orient: Arc<OnceLock<Orientations>>,
    // point location (depends on the coordinates: a copy with other
    // coordinates or another geometry gets a fresh one, see `regeometry`)
    locator: Arc<OnceLock<crate::probe::Locator>>,
}

impl Mesh {
    /// The original hash-map sweep, kept as the reference for the numbering.
    #[cfg(test)]
    pub(crate) fn build_topology_reference(&self) -> Topology {
        let cell = self.cell;
        let ne = self.nelems();
        let nfc = cell.nfacets();
        let nvf = cell.facets()[0].len();
        let mut fmap: FastMap<[usize; 4], usize> = FastMap::with_capacity_and_hasher(ne * nfc / 2 + 16, Default::default());
        let mut facets = vec![];
        let mut t2f = vec![0; ne * nfc];
        let mut f2t: Vec<[usize; 2]> = vec![];
        let mut f2t_local: Vec<[usize; 2]> = vec![];
        for e in 0..ne {
            let tv = self.cell_vertices(e);
            for (lf, fv) in cell.facets().iter().enumerate() {
                let mut key = [NONE; 4];
                for (i, &v) in fv.iter().enumerate() {
                    key[i] = tv[v];
                }
                key[..nvf].sort_unstable();
                let id = *fmap.entry(key).or_insert_with(|| {
                    facets.extend_from_slice(&key[..nvf]);
                    f2t.push([NONE, NONE]);
                    f2t_local.push([NONE, NONE]);
                    f2t.len() - 1
                });
                t2f[e * nfc + lf] = id;
                let side = if f2t[id][0] == NONE { 0 } else { 1 };
                f2t[id][side] = e;
                f2t_local[id][side] = lf;
            }
        }
        let mut edges = vec![];
        let nec = cell.nedges();
        let mut t2e = vec![0; ne * nec];
        if nec > 0 {
            let mut emap: FastMap<[usize; 2], usize> = FastMap::with_capacity_and_hasher(ne * nec / 3 + 16, Default::default());
            for e in 0..ne {
                let tv = self.cell_vertices(e);
                for (le, ev) in cell.edges().iter().enumerate() {
                    let mut key = [tv[ev[0]], tv[ev[1]]];
                    key.sort_unstable();
                    let id = *emap.entry(key).or_insert_with(|| {
                        edges.push(key);
                        edges.len() - 1
                    });
                    t2e[e * nec + le] = id;
                }
            }
        }
        Topology { nvf, facets, t2f, f2t, f2t_local, edges, t2e }
    }


    /// A linear mesh with `gdim` coordinates per vertex.
    pub fn new(cell: CellType, gdim: usize, p: Vec<f64>, t: Vec<usize>) -> Result<Mesh, String> {
        if gdim < cell.dim() || gdim > 3 {
            return Err(format!("{} meshes need points with {} to 3 coordinates, got {gdim}", cell.name(), cell.dim()));
        }
        if p.len() % gdim != 0 || t.len() % cell.nverts() != 0 {
            return Err("inconsistent mesh arrays".into());
        }
        let nv = p.len() / gdim;
        if t.iter().any(|&v| v >= nv) {
            return Err("connectivity refers to a nonexistent vertex".into());
        }
        Ok(Mesh {
            cell,
            gdim,
            p,
            t,
            tags: Tags::default(),
            quadratic: None,
            topo: Arc::new(OnceLock::new()),
            fmap: Arc::new(OnceLock::new()),
            orient: Arc::new(OnceLock::new()),
            locator: Arc::new(OnceLock::new()),
        })
    }

    /// Topological dimension (of the cells).
    #[inline]
    pub fn tdim(&self) -> usize {
        self.cell.dim()
    }
    /// Straight-sided simplices: the Jacobian is constant in each element.
    #[inline]
    pub fn affine(&self) -> bool {
        self.cell.is_simplex() && self.quadratic.is_none()
    }
    /// The geometry element and its nodes.
    #[inline]
    pub fn geometry(&self) -> Geometry<'_> {
        match &self.quadratic {
            None => Geometry { degree: 1, gdim: self.gdim, coords: &self.p, nn: self.nvc(), conn: &self.t },
            Some(q) => Geometry { degree: 2, gdim: self.gdim, coords: &q.doflocs, nn: q.nn, conn: &q.nodes },
        }
    }
    /// The P2/Q2 element of the geometry of quadratic meshes.
    pub fn quadratic_spec(cell: CellType) -> &'static str {
        match cell {
            CellType::Line => "LineP2",
            CellType::Tri => "TriP2",
            CellType::Quad => "QuadQ2",
            CellType::Tet => "TetP2",
            CellType::Hex => "HexQ2",
        }
    }
    /// Quadratic mesh from this (linear) mesh and the coordinates of all
    /// P2/Q2 nodes, numbered like the DOFs of the P2/Q2 element; the vertex
    /// coordinates are taken from the first columns. Tags and topology are
    /// shared with `self`.
    pub fn with_quadratic(&self, doflocs: Vec<f64>) -> Result<Mesh, String> {
        let elem = Element::parse(Mesh::quadratic_spec(self.cell))?;
        let lin = self.linear();
        let dofs = Dofs::new(&lin, &elem);
        if doflocs.len() != dofs.n * self.gdim {
            return Err(format!(
                "a quadratic {} mesh with these elements has {} nodes, got {} coordinates for {}",
                self.cell.name(),
                dofs.n,
                doflocs.len(),
                doflocs.len() / self.gdim
            ));
        }
        let mut m = lin;
        let nv = m.nverts();
        m.p.copy_from_slice(&doflocs[..nv * self.gdim]);
        m.quadratic = Some(Arc::new(QuadraticGeometry { doflocs, nodes: dofs.element_dofs, nn: dofs.nbfun }));
        Ok(m)
    }
    /// Quadratic mesh with straight sides: the extra nodes are mapped from the
    /// reference element with the current geometry (scikit-fem's `from_mesh`).
    pub fn to_quadratic(&self) -> Mesh {
        let elem = Element::parse(Mesh::quadratic_spec(self.cell)).unwrap();
        let dofs = Dofs::new(self, &elem);
        let doflocs = dofs.doflocs(self, &elem);
        let mut m = self.linear();
        m.quadratic = Some(Arc::new(QuadraticGeometry { doflocs, nodes: dofs.element_dofs, nn: dofs.nbfun }));
        m
    }
    /// The mesh without its curved geometry (same vertices, topology and tags).
    pub fn linear(&self) -> Mesh {
        let mut m = self.regeometry();
        m.quadratic = None;
        m
    }

    /// A copy (sharing topology, orientations and tags) whose coordinates
    /// or geometry are about to change: the caches that depend on them are
    /// not shared.
    fn regeometry(&self) -> Mesh {
        let mut m = self.clone();
        m.locator = Arc::new(OnceLock::new());
        m
    }

    /// The point locator of the mesh (built on first use).
    pub fn locator(&self) -> &crate::probe::Locator {
        self.locator.get_or_init(|| crate::probe::Locator::new(self))
    }
    /// Quadratic mesh from nodes and connectivity listing all P2/Q2 nodes of
    /// each element in the local DOF order (vertices, edges, facets,
    /// interior), as external formats and scikit-fem's `Mesh.__post_init__`
    /// take them: `pts[n * gdim + d]`, `t[e * nloc + i]`. Vertices are
    /// renumbered in increasing order of their index in `pts`.
    pub fn from_nodes(cell: CellType, gdim: usize, pts: &[f64], t: &[usize]) -> Result<Mesh, String> {
        let elem = Element::parse(Mesh::quadratic_spec(cell))?;
        let nloc = elem.nbfun();
        let nvc = cell.nverts();
        let np = pts.len() / gdim;
        if t.len() % nloc != 0 || t.iter().any(|&v| v >= np) {
            return Err("inconsistent quadratic mesh arrays".into());
        }
        let ne = t.len() / nloc;
        let mut newid = vec![NONE; np];
        for e in 0..ne {
            for &v in &t[e * nloc..e * nloc + nvc] {
                newid[v] = 0;
            }
        }
        let mut nv = 0;
        let mut p = vec![];
        for (v, id) in newid.iter_mut().enumerate() {
            if *id == 0 {
                *id = nv;
                nv += 1;
                p.extend_from_slice(&pts[v * gdim..(v + 1) * gdim]);
            }
        }
        let tv: Vec<usize> = (0..ne).flat_map(|e| t[e * nloc..e * nloc + nvc].iter().map(|&v| newid[v])).collect();
        let lin = Mesh::new(cell, gdim, p, tv)?;
        let dofs = Dofs::new(&lin, &elem);
        let mut doflocs = vec![0.0; dofs.n * gdim];
        for e in 0..ne {
            for j in 0..nloc {
                let g = dofs.element_dofs[e * nloc + j];
                let src = t[e * nloc + j];
                doflocs[g * gdim..(g + 1) * gdim].copy_from_slice(&pts[src * gdim..(src + 1) * gdim]);
            }
        }
        lin.with_quadratic(doflocs)
    }
    /// All nodes of each element in the local DOF order (the inverse of
    /// `from_nodes`): `(node coordinates, t[e * nloc + i])`.
    pub fn nodes_and_connectivity(&self) -> (&[f64], &[usize], usize) {
        let g = self.geometry();
        (g.coords, g.conn, g.nn)
    }

    pub fn nverts(&self) -> usize {
        self.p.len() / self.gdim
    }
    pub fn nvc(&self) -> usize {
        self.cell.nverts()
    }
    pub fn nelems(&self) -> usize {
        self.t.len() / self.nvc()
    }
    pub fn cell_vertices(&self, e: usize) -> &[usize] {
        let n = self.nvc();
        &self.t[e * n..(e + 1) * n]
    }
    pub fn vertex(&self, v: usize) -> [f64; 3] {
        let mut x = [0.0; 3];
        for d in 0..self.gdim {
            x[d] = self.p[v * self.gdim + d];
        }
        x
    }

    /// Orientation codes of the element edges and facets (computed on first
    /// use; they depend on `t` only).
    pub fn orientations(&self) -> &Orientations {
        self.orient.get_or_init(|| {
            let cell = self.cell;
            let ne = self.nelems();
            let code = |e: usize, lv: &[usize]| {
                let tv = self.cell_vertices(e);
                let mut g = [0usize; 4];
                for (i, &v) in lv.iter().enumerate() {
                    g[i] = tv[v];
                }
                crate::numbering::orientation_code(&g[..lv.len()])
            };
            let mut t2e = Vec::with_capacity(ne * cell.nedges());
            let mut t2f = Vec::with_capacity(ne * cell.nfacets());
            for e in 0..ne {
                for ev in cell.edges() {
                    t2e.push(code(e, ev));
                }
                for fv in cell.facets() {
                    t2f.push(code(e, fv));
                }
            }
            Orientations { t2e, t2f }
        })
    }

    pub fn topo(&self) -> &Topology {
        self.topo.get_or_init(|| self.build_topology())
    }

    fn build_topology(&self) -> Topology {
        let cell = self.cell;
        let ne = self.nelems();
        let nv = self.nverts();
        let nfc = cell.nfacets();
        let lf = cell.facets();
        let nvf = lf[0].len();
        let fkey = |s: usize| {
            let tv = self.cell_vertices(s / nfc);
            let mut key = [NONE; 4];
            for (i, &v) in lf[s % nfc].iter().enumerate() {
                key[i] = tv[v];
            }
            crate::numbering::sort_key(&mut key, nvf);
            key
        };
        let num = crate::numbering::number(ne * nfc, nv, nvf, fkey);
        let nf = num.first.len();
        let mut facets = vec![0; nf * nvf];
        let mut f2t = vec![[NONE; 2]; nf];
        let mut f2t_local = vec![[NONE; 2]; nf];
        {
            use crate::numbering::Ptr;
            let fp = Ptr(facets.as_mut_ptr());
            let (tp, lp) = (Ptr(f2t.as_mut_ptr() as *mut usize), Ptr(f2t_local.as_mut_ptr() as *mut usize));
            let num = &num;
            let par = nf >= 1 << 16;
            // each facet f writes only its own entries
            crate::numbering::for_chunks(nf, par, move |lo, hi| {
                for f in lo..hi {
                    let (s0, s1) = (num.first[f], num.last[f]);
                    let k = fkey(s0);
                    unsafe {
                        for i in 0..nvf {
                            fp.write(f * nvf + i, k[i]);
                        }
                        tp.write(2 * f, s0 / nfc);
                        lp.write(2 * f, s0 % nfc);
                        if s1 != NONE {
                            tp.write(2 * f + 1, s1 / nfc);
                            lp.write(2 * f + 1, s1 % nfc);
                        }
                    }
                }
            });
        }
        let t2f = num.ids;
        let nec = cell.nedges();
        let (edges, t2e) = if nec > 0 {
            let le = cell.edges();
            let ekey = |s: usize| {
                let tv = self.cell_vertices(s / nec);
                let ev = le[s % nec];
                let (a, b) = (tv[ev[0]], tv[ev[1]]);
                [a.min(b), a.max(b), NONE, NONE]
            };
            let num = crate::numbering::number(ne * nec, nv, 2, ekey);
            let edges = num.first.iter().map(|&s| {
                let k = ekey(s);
                [k[0], k[1]]
            });
            (edges.collect(), num.ids)
        } else {
            (vec![], vec![])
        };
        Topology { nvf, facets, t2f, f2t, f2t_local, edges, t2e }
    }

    /// Map from a sorted vertex tuple (padded with `NONE`) to the facet index.
    pub fn facet_map(&self) -> &FastMap<[usize; 4], usize> {
        self.fmap.get_or_init(|| {
            let topo = self.topo();
            let nvf = topo.nvf;
            let mut m = FastMap::with_capacity_and_hasher(topo.nfacets(), Default::default());
            for f in 0..topo.nfacets() {
                let mut key = [NONE; 4];
                key[..nvf].copy_from_slice(&topo.facets[f * nvf..(f + 1) * nvf]);
                m.insert(key, f);
            }
            m
        })
    }

    /// Facet with the given vertices (any order), if it exists.
    pub fn find_facet(&self, verts: &[usize]) -> Option<usize> {
        if verts.len() != self.cell.facets()[0].len() {
            return None;
        }
        let mut key = [NONE; 4];
        key[..verts.len()].copy_from_slice(verts);
        key[..verts.len()].sort_unstable();
        self.facet_map().get(&key).copied()
    }

    /// Copy of the mesh (sharing its topology) with tags replaced or added.
    pub fn with_tags(&self, tags: Tags) -> Result<Mesh, String> {
        let mut m = self.clone();
        let nf = if tags.boundaries.is_empty() { 0 } else { self.topo().nfacets() };
        for (k, mut v) in tags.boundaries {
            let ori = tags.orientations.get(&k);
            if let Some(o) = ori {
                if o.len() != v.len() {
                    return Err(format!("orientation of boundary '{k}' has the wrong length"));
                }
            }
            if v.iter().any(|&f| f >= nf) {
                return Err(format!("boundary '{k}': facet index out of range"));
            }
            match ori {
                Some(o) => {
                    let mut pairs: Vec<(usize, u8)> = v.iter().copied().zip(o.iter().copied()).collect();
                    pairs.sort_unstable();
                    pairs.dedup_by_key(|x| x.0);
                    v = pairs.iter().map(|x| x.0).collect();
                    m.tags.orientations.insert(k.clone(), pairs.iter().map(|x| x.1.min(1)).collect());
                }
                None => {
                    v.sort_unstable();
                    v.dedup();
                    m.tags.orientations.remove(&k);
                }
            }
            m.tags.boundaries.insert(k, v);
        }
        let ne = self.nelems();
        for (k, mut v) in tags.subdomains {
            if v.iter().any(|&e| e >= ne) {
                return Err(format!("subdomain '{k}': element index out of range"));
            }
            v.sort_unstable();
            v.dedup();
            m.tags.subdomains.insert(k, v);
        }
        if !tags.paths.is_empty() {
            if self.tdim() != 3 {
                return Err(PATHS_3D_ONLY.into());
            }
            let ned = self.topo().edges.len();
            for (k, v) in tags.paths {
                if v.iter().any(|&e| e >= ned) {
                    return Err(format!("path '{k}': edge index out of range"));
                }
                let (v, o) = sorted_with_orientation(&k, v, tags.path_orientations.get(&k))?;
                m.tags.paths.insert(k.clone(), v);
                match o {
                    Some(o) => m.tags.path_orientations.insert(k, o),
                    None => m.tags.path_orientations.remove(&k),
                };
            }
        }
        Ok(m)
    }

    /// Copy of the mesh with other coordinates: the vertices of linear
    /// meshes, all P2/Q2 nodes of quadratic ones (`coords[n * gdim + d]`,
    /// numbered as `geometry().coords`). Topology, orientations and tags are
    /// shared with `self`.
    pub fn with_coordinates(&self, coords: Vec<f64>) -> Result<Mesh, String> {
        let g = self.geometry();
        if coords.len() != g.coords.len() {
            return Err(format!(
                "expected {} coordinates for {} nodes, got {}",
                g.coords.len(),
                g.coords.len() / self.gdim,
                coords.len()
            ));
        }
        let mut m = self.regeometry();
        match &self.quadratic {
            None => m.p = coords,
            Some(q) => {
                let nv = self.p.len();
                m.p.copy_from_slice(&coords[..nv]);
                m.quadratic = Some(Arc::new(QuadraticGeometry { doflocs: coords, nodes: q.nodes.clone(), nn: q.nn }));
            }
        }
        Ok(m)
    }

    /// Midpoints of the edges (3D), `out[e * gdim + d]`.
    pub fn edge_midpoints(&self) -> Vec<f64> {
        let g = self.gdim;
        let edges = &self.topo().edges;
        let mut out = vec![0.0; edges.len() * g];
        for (e, &[a, b]) in edges.iter().enumerate() {
            for d in 0..g {
                out[e * g + d] = 0.5 * (self.p[a * g + d] + self.p[b * g + d]);
            }
        }
        out
    }

    /// Edges (3D) of the boundary facets, sorted.
    pub fn boundary_edges(&self) -> Vec<usize> {
        let topo = self.topo();
        let nec = self.cell.nedges();
        let mut mark = vec![false; topo.edges.len()];
        for f in 0..topo.nfacets() {
            if topo.f2t[f][1] != NONE {
                continue;
            }
            let (e, lf) = (topo.f2t[f][0], topo.f2t_local[f][0]);
            let fv = self.cell.facets()[lf];
            for (le, ev) in self.cell.edges().iter().enumerate() {
                if fv.contains(&ev[0]) && fv.contains(&ev[1]) {
                    mark[topo.t2e[e * nec + le]] = true;
                }
            }
        }
        (0..mark.len()).filter(|&e| mark[e]).collect()
    }

    /// Map from the (sorted) vertex pair of each edge (3D) to its index.
    pub fn edge_map(&self) -> FastMap<[usize; 2], usize> {
        let edges = &self.topo().edges;
        let mut m = FastMap::with_capacity_and_hasher(edges.len(), Default::default());
        for (i, &e) in edges.iter().enumerate() {
            m.insert(e, i);
        }
        m
    }

    pub fn element_midpoints(&self) -> Vec<f64> {
        let n = self.nvc();
        let g = self.gdim;
        let mut out = vec![0.0; self.nelems() * g];
        for e in 0..self.nelems() {
            for &v in self.cell_vertices(e) {
                for d in 0..g {
                    out[e * g + d] += self.p[v * g + d] / n as f64;
                }
            }
        }
        out
    }

    pub fn boundary_facets(&self) -> Vec<usize> {
        let topo = self.topo();
        (0..topo.nfacets()).filter(|&f| topo.f2t[f][1] == NONE).collect()
    }

    pub fn facet_midpoints(&self) -> Vec<f64> {
        let topo = self.topo();
        let g = self.gdim;
        let mut out = vec![0.0; topo.nfacets() * g];
        for f in 0..topo.nfacets() {
            for i in 0..topo.nvf {
                let v = topo.facets[f * topo.nvf + i];
                for d in 0..g {
                    out[f * g + d] += self.p[v * g + d] / topo.nvf as f64;
                }
            }
        }
        out
    }

    /// Number of global entities of kind 0..4.
    pub fn nentities(&self, kind: usize) -> usize {
        match kind {
            0 => self.nverts(),
            1 => self.topo().edges.len(),
            2 => self.topo().nfacets(),
            _ => self.nelems(),
        }
    }

    /// Global index of local entity `ent` of kind `kind` in cell `e`.
    pub fn entity(&self, e: usize, kind: usize, ent: usize) -> usize {
        match kind {
            0 => self.t[e * self.nvc() + ent],
            1 => self.topo().t2e[e * self.cell.nedges() + ent],
            2 => self.topo().t2f[e * self.cell.nfacets() + ent],
            _ => e,
        }
    }

    /// Map a reference point into cell `e` (through the geometry element).
    pub fn map_point(&self, e: usize, xi: &[f64; 3]) -> [f64; 3] {
        let g = self.geometry();
        let mut vals = vec![0.0; g.nn];
        let mut grads = vec![[0.0; 3]; g.nn];
        crate::geometry::shape(self, xi, &mut vals, &mut grads);
        let mut x = [0.0; 3];
        for (i, &v) in g.element_nodes(e).iter().enumerate() {
            for d in 0..self.gdim {
                x[d] += vals[i] * g.coords[v * self.gdim + d];
            }
        }
        x
    }

    /// Uniform refinement (line: split in two; tri/tet: red refinement;
    /// quad/hex: split into 2^dim). Quadratic meshes are refined through
    /// their linear mesh as in scikit-fem (`_refined_via`): the new nodes lie
    /// on straight edges and the curvature is not carried over.
    pub fn refined(&self) -> Mesh {
        self.refined_with(false)
    }

    /// Uniform refinement; with `curved`, the nodes of a refined quadratic
    /// mesh are placed by evaluating its quadratic map, so that curved
    /// boundaries stay curved. Tags are carried over with [`transfer_tags`].
    pub fn refined_with(&self, curved: bool) -> Mesh {
        if self.quadratic.is_none() {
            let (mut out, lineage) = self.refine_linear(!self.tags.is_empty());
            self.transfer_tags_to(&mut out, &lineage);
            return out;
        }
        let lin = self.linear();
        let (mut out, lineage) = lin.refine_linear(curved || !self.tags.is_empty());
        lin.transfer_tags_to(&mut out, &lineage);
        if !curved {
            return out.to_quadratic();
        }
        self.curved_children(&out, &lineage)
    }

    /// Adaptive refinement of the marked elements of line, triangle and
    /// tetrahedral meshes, as scikit-fem's (see `crate::adaptive`), with the
    /// tags carried over. Quadratic meshes are refined through their linear
    /// mesh: the new nodes lie on straight edges, or, with `curved`, are
    /// placed by the quadratic map.
    pub fn refined_adaptive(&self, marked: &[usize], curved: bool) -> Result<Mesh, String> {
        if self.quadratic.is_none() {
            let (mut out, lineage) = crate::adaptive::refine(self, marked, false)?;
            self.transfer_tags_to(&mut out, &lineage);
            return Ok(out);
        }
        let lin = self.linear();
        let (mut out, lineage) = crate::adaptive::refine(&lin, marked, curved)?;
        lin.transfer_tags_to(&mut out, &lineage);
        if !curved {
            return Ok(out.to_quadratic());
        }
        Ok(self.curved_children(&out, &lineage))
    }

    /// The quadratic mesh of the refined linear mesh `out` (from `self`, a
    /// quadratic mesh), its P2/Q2 nodes placed by the quadratic map of
    /// `self` (`lineage.xi`: the reference coordinates of the children).
    fn curved_children(&self, out: &Mesh, lineage: &Lineage) -> Mesh {
        // P2/Q2 nodes of every child, mapped through the parent's quadratic map
        let el = ScalarElement::new(self.cell, 2).unwrap();
        let q = out.to_quadratic();
        let geo = q.quadratic.as_ref().unwrap();
        let g = self.gdim;
        let nvc = self.nvc();
        let mut doflocs = geo.doflocs.clone();
        let (mut vals, mut grads) = (vec![0.0; nvc], vec![[0.0; 3]; nvc]);
        for ce in 0..out.nelems() {
            let verts = &lineage.xi[ce * nvc..(ce + 1) * nvc];
            for (j, xi) in el.nodes.iter().enumerate() {
                self.cell.geom_basis(xi, &mut vals, &mut grads);
                let mut y = [0.0; 3];
                for (i, v) in verts.iter().enumerate() {
                    for d in 0..3 {
                        y[d] += vals[i] * v[d];
                    }
                }
                let x = self.map_point(lineage.cell[ce], &y);
                let n = geo.nodes[ce * geo.nn + j];
                doflocs[n * g..(n + 1) * g].copy_from_slice(&x[..g]);
            }
        }
        out.with_quadratic(doflocs).unwrap()
    }

    /// Set the tags of `child`, refined from `self` as described by
    /// `lineage`, from the tags of `self`.
    pub fn transfer_tags_to(&self, child: &mut Mesh, lineage: &Lineage) {
        if self.tags.is_empty() {
            return;
        }
        let want = [false, !self.tags.paths.is_empty(), !self.tags.boundaries.is_empty()];
        let maps = lineage.maps(self, child, want);
        child.tags = transfer_tags(self, child, &maps);
    }

    /// Refinement of the vertices and elements (linear meshes, without tags):
    /// the refined mesh and, if `record`, how its cells descend from those of
    /// `self` (empty otherwise). The children of element `e` are
    /// `e * nchild .. (e + 1) * nchild`.
    pub fn refine_linear(&self, record: bool) -> (Mesh, Lineage) {
        let cell = self.cell;
        let el = ScalarElement::new(cell, 2).unwrap();
        let elem = Element::parse(Mesh::quadratic_spec(cell)).unwrap();
        let dofs = Dofs::new(self, &elem);
        let p = dofs.doflocs(self, &elem);
        // children in reference coordinates
        let v = cell.vertices();
        let mid = |a: usize, b: usize| {
            [(v[a][0] + v[b][0]) / 2.0, (v[a][1] + v[b][1]) / 2.0, (v[a][2] + v[b][2]) / 2.0]
        };
        let children: Vec<Vec<[f64; 3]>> = match cell {
            CellType::Tri => vec![
                vec![v[0], mid(0, 1), mid(0, 2)],
                vec![mid(0, 1), v[1], mid(1, 2)],
                vec![mid(0, 2), mid(1, 2), v[2]],
                vec![mid(0, 1), mid(1, 2), mid(0, 2)],
            ],
            CellType::Tet => {
                // corner tetrahedra; the inner octahedron is split per element
                // along its shortest diagonal (see `octa` below)
                let (m01, m12, m02, m03, m13, m23) =
                    (mid(0, 1), mid(1, 2), mid(0, 2), mid(0, 3), mid(1, 3), mid(2, 3));
                vec![
                    vec![v[0], m01, m02, m03],
                    vec![m01, v[1], m12, m13],
                    vec![m02, m12, v[2], m23],
                    vec![m03, m13, m23, v[3]],
                ]
            }
            CellType::Line | CellType::Quad | CellType::Hex => {
                let dim = cell.dim();
                let mut out = vec![];
                for o in 0..(1 << dim) {
                    let off = [(o & 1) as f64 * 0.5, ((o >> 1) & 1) as f64 * 0.5, ((o >> 2) & 1) as f64 * 0.5];
                    out.push(
                        v.iter()
                            .map(|c| {
                                let mut x = [0.0; 3];
                                for d in 0..dim {
                                    x[d] = off[d] + c[d] / 2.0;
                                }
                                x
                            })
                            .collect(),
                    );
                }
                out
            }
        };
        let find = |x: &[f64; 3]| {
            el.nodes
                .iter()
                .position(|n| (0..3).all(|d| (n[d] - x[d]).abs() < 1e-12))
                .expect("refinement template")
        };
        let templates: Vec<Vec<usize>> =
            children.iter().map(|c| c.iter().map(|x| find(x)).collect()).collect();
        // tets: three ways to split the octahedron, one per diagonal
        let octa: Vec<(usize, usize, Vec<Vec<usize>>)> = if cell == CellType::Tet {
            let pairs = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))];
            (0..3)
                .map(|d| {
                    let m = |ab: (usize, usize)| find(&mid(ab.0, ab.1));
                    let (a, b) = (m(pairs[d].0), m(pairs[d].1));
                    let (p, q) = (pairs[(d + 1) % 3], pairs[(d + 2) % 3]);
                    let ring = [m(p.0), m(q.0), m(p.1), m(q.1)];
                    let tets = (0..4).map(|i| vec![a, b, ring[i], ring[(i + 1) % 4]]).collect();
                    (a, b, tets)
                })
                .collect()
        } else {
            vec![]
        };
        let nb = elem.nbfun();
        let nchild = templates.len() + octa.first().map_or(0, |o| o.2.len());
        let nvc = self.nvc();
        let mut t = Vec::with_capacity(self.nelems() * nchild * nvc);
        let nrec = if record { self.nelems() * nchild } else { 0 };
        let mut lineage = Lineage { cell: Vec::with_capacity(nrec), support: Vec::with_capacity(nrec * nvc), xi: Vec::with_capacity(nrec * nvc) };
        // the support of every P2/Q2 node: the vertices of its entity
        let node_mask: Vec<u8> = el.dofs.iter().map(|&(kind, ent)| vertex_mask(&cell.entity_vertices(kind, ent))).collect();
        let dim = self.gdim;
        // the orientation of elements is kept positive only in flat meshes
        let orient = cell.is_simplex() && dim == cell.dim() && dim >= 2;
        for e in 0..self.nelems() {
            let ed = &dofs.element_dofs[e * nb..(e + 1) * nb];
            let mut tmpls: Vec<&Vec<usize>> = templates.iter().collect();
            if !octa.is_empty() {
                let len = |i: usize, j: usize| -> f64 {
                    (0..dim).map(|d| (p[ed[i] * dim + d] - p[ed[j] * dim + d]).powi(2)).sum()
                };
                let best = (0..3)
                    .min_by(|&x, &y| len(octa[x].0, octa[x].1).partial_cmp(&len(octa[y].0, octa[y].1)).unwrap())
                    .unwrap();
                tmpls.extend(octa[best].2.iter());
            }
            for tmpl in tmpls {
                let mut loc = tmpl.clone();
                if orient {
                    // keep positive orientation
                    let c: Vec<usize> = loc.iter().map(|&i| ed[i]).collect();
                    let x0: Vec<f64> = (0..dim).map(|d| p[c[0] * dim + d]).collect();
                    let mut m = [[0.0; 3]; 3];
                    for i in 0..dim {
                        for d in 0..dim {
                            m[d][i] = p[c[i + 1] * dim + d] - x0[d];
                        }
                    }
                    let det = if dim == 2 {
                        m[0][0] * m[1][1] - m[0][1] * m[1][0]
                    } else {
                        det3(&m)
                    };
                    if det < 0.0 {
                        loc.swap(1, 2);
                    }
                }
                if record {
                    lineage.cell.push(e);
                    lineage.support.extend(loc.iter().map(|&i| node_mask[i]));
                    lineage.xi.extend(loc.iter().map(|&i| el.nodes[i]));
                }
                t.extend(loc.iter().map(|&i| ed[i]));
            }
        }
        (Mesh::new(cell, self.gdim, p, t).unwrap(), lineage)
    }
}

pub fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Global dof numbering: nodal, edge, facet and interior blocks (skfem order).
#[derive(Debug)]
pub struct Dofs {
    pub n: usize,
    pub nbfun: usize,
    pub offsets: [usize; 4],
    pub element_dofs: Vec<usize>,
}

impl Dofs {
    pub fn new(mesh: &Mesh, elem: &Element) -> Dofs {
        let mut offsets = [0; 4];
        let mut n = 0;
        for kind in 0..4 {
            offsets[kind] = n;
            if elem.counts[kind] > 0 {
                n += mesh.nentities(kind) * elem.counts[kind];
            }
        }
        let nb = elem.nbfun();
        let ne = mesh.nelems();
        let mut element_dofs = vec![0; ne * nb];
        if elem.perm == DofPerm::Identity {
            for e in 0..ne {
                for (j, ld) in elem.local.iter().enumerate() {
                    let g = mesh.entity(e, ld.kind, ld.ent);
                    element_dofs[e * nb + j] = offsets[ld.kind] + g * elem.counts[ld.kind] + ld.slot;
                }
            }
            return Dofs { n, nbfun: nb, offsets, element_dofs };
        }
        // the permutation hook: the slot of every local DOF on an entity in
        // each orientation of the entity
        let perm = Dofs::entity_permutation(mesh.cell, elem);
        let ori = mesh.orientations();
        let (nec, nfc) = (mesh.cell.nedges(), mesh.cell.nfacets());
        for e in 0..ne {
            for (j, ld) in elem.local.iter().enumerate() {
                let g = mesh.entity(e, ld.kind, ld.ent);
                let code = match ld.kind {
                    1 => ori.t2e[e * nec + ld.ent],
                    2 => ori.t2f[e * nfc + ld.ent],
                    _ => 0,
                };
                element_dofs[e * nb + j] = offsets[ld.kind] + g * elem.counts[ld.kind] + perm[j][code as usize];
            }
        }
        Dofs { n, nbfun: nb, offsets, element_dofs }
    }

    /// `perm[j][code]`: the slot on its entity of local DOF `j` when the
    /// entity has orientation `code` (see [`Orientations`]), for elements
    /// whose `perm` is not the identity.
    pub fn entity_permutation(cell: CellType, elem: &Element) -> Vec<Vec<usize>> {
        let two_vertex = |kind: usize| kind == 1 || (kind == 2 && cell.dim() == 2);
        elem.local
            .iter()
            .map(|ld| {
                let mut out = vec![ld.slot; 8];
                if elem.perm == DofPerm::ReverseOnReversedEdges && two_vertex(ld.kind) {
                    // the DOFs of the same component on this entity, in order
                    let same: Vec<&crate::element::LocalDof> = elem
                        .local
                        .iter()
                        .filter(|o| o.kind == ld.kind && o.ent == ld.ent && o.comp == ld.comp && o.k == ld.k)
                        .collect();
                    let i = same.iter().position(|o| o.slot == ld.slot).unwrap();
                    out[1] = same[same.len() - 1 - i].slot;
                }
                out
            })
            .collect()
    }

    /// Physical location of each global dof.
    pub fn doflocs(&self, mesh: &Mesh, elem: &Element) -> Vec<f64> {
        let dim = mesh.gdim;
        let mut out = vec![0.0; self.n * dim];
        for e in 0..mesh.nelems() {
            for (j, ld) in elem.local.iter().enumerate() {
                let xi = elem.comps[ld.comp].scalar.nodes[ld.s];
                let x = mesh.map_point(e, &xi);
                let g = self.element_dofs[e * self.nbfun + j];
                for d in 0..dim {
                    out[g * dim + d] = x[d];
                }
            }
        }
        out
    }

    /// Global dofs (with local dof index for naming) lying on the given facets.
    pub fn facet_dofs(&self, mesh: &Mesh, elem: &Element, facets: &[usize]) -> Vec<(usize, usize)> {
        let topo = mesh.topo();
        let cell = mesh.cell;
        let mut seen = std::collections::HashSet::new();
        let mut out = vec![];
        for &f in facets {
            let e = topo.f2t[f][0];
            let lf = topo.f2t_local[f][0];
            let fv = cell.facets()[lf];
            for (j, ld) in elem.local.iter().enumerate() {
                let on = match ld.kind {
                    0 => fv.contains(&ld.ent),
                    1 => {
                        let ev = cell.edges()[ld.ent];
                        fv.contains(&ev[0]) && fv.contains(&ev[1])
                    }
                    2 => ld.ent == lf,
                    _ => false,
                };
                if on {
                    let g = self.element_dofs[e * self.nbfun + j];
                    if seen.insert(g) {
                        out.push((g, j));
                    }
                }
            }
        }
        out
    }

    /// Global dofs (with the local dof index of each, for naming) of the
    /// marked entities: `marked[kind][global entity]` for kinds vertex, edge
    /// (3D), facet and cell; an empty vector marks nothing of that kind.
    /// Each dof is listed once, in the order first met.
    pub fn entity_dofs(&self, mesh: &Mesh, elem: &Element, marked: &[Vec<bool>; 4]) -> Vec<(usize, usize)> {
        let mut seen = vec![false; self.n];
        let mut out = vec![];
        for e in 0..mesh.nelems() {
            for (j, ld) in elem.local.iter().enumerate() {
                let m = &marked[ld.kind];
                if m.is_empty() || !m[mesh.entity(e, ld.kind, ld.ent)] {
                    continue;
                }
                let g = self.element_dofs[e * self.nbfun + j];
                if !seen[g] {
                    seen[g] = true;
                    out.push((g, j));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod topology_tests {
    use super::*;

    fn base(cell: CellType) -> Mesh {
        let (p, t): (Vec<f64>, Vec<usize>) = match cell {
            CellType::Line => (vec![0., 0.3, 1.], vec![0, 1, 2, 1]),
            CellType::Tri => (vec![0., 0., 1., 0., 0., 1., 1., 1.], vec![0, 1, 2, 1, 3, 2]),
            CellType::Quad => (vec![0., 0., 1., 0., 1., 1., 0., 1.], vec![0, 1, 2, 3]),
            CellType::Tet => (vec![0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.], vec![0, 1, 2, 3, 1, 2, 3, 4]),
            CellType::Hex => {
                let mut p = vec![];
                for i in 0..8 {
                    p.extend([(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64]);
                }
                (p, vec![0, 1, 3, 2, 4, 5, 7, 6])
            }
        };
        Mesh::new(cell, cell.dim(), p, t).unwrap()
    }

    /// The sort-based numbering reproduces the hash-map sweep exactly, both
    /// below and above the parallel cutoff.
    #[test]
    fn topology_matches_reference_numbering() {
        for (cell, nref) in [(CellType::Line, 4), (CellType::Line, 17), (CellType::Tri, 3), (CellType::Tri, 8), (CellType::Quad, 7), (CellType::Tet, 2), (CellType::Tet, 5), (CellType::Hex, 5)] {
            let mut m = base(cell);
            for _ in 0..nref {
                m = m.refined();
            }
            let (a, b) = (m.build_topology(), m.build_topology_reference());
            assert_eq!(a.facets, b.facets, "{cell:?} {nref}");
            assert_eq!(a.t2f, b.t2f);
            assert_eq!(a.f2t, b.f2t);
            assert_eq!(a.f2t_local, b.f2t_local);
            assert_eq!(a.edges, b.edges);
            assert_eq!(a.t2e, b.t2e);
        }
    }

    /// The child to parent maps of uniform refinement: every child entity on
    /// a parent entity of the same dimension maps to it, the others to NONE,
    /// and a split entity has 2^dim children.
    #[test]
    fn refinement_parent_maps() {
        for cell in [CellType::Line, CellType::Tri, CellType::Quad, CellType::Tet, CellType::Hex] {
            let m = base(cell).refined();
            let (r, lineage) = m.refine_linear(true);
            let maps = lineage.maps(&m, &r, [true, true, true]);
            assert_eq!(maps.cell.len(), r.nelems());
            // vertices keep their numbers
            for v in 0..r.nverts() {
                assert_eq!(maps.vertex[v], if v < m.nverts() { v } else { NONE }, "{cell:?}");
            }
            let (pt, ct) = (m.topo(), r.topo());
            let fd = cell.dim() - 1;
            let mut nchild = vec![0; pt.nfacets()];
            for (cf, &pf) in maps.facet.iter().enumerate() {
                if pf == NONE {
                    assert!(ct.f2t[cf][1] != NONE, "{cell:?}: a boundary facet inside a cell");
                    continue;
                }
                nchild[pf] += 1;
                assert_eq!(ct.f2t[cf][1] == NONE, pt.f2t[pf][1] == NONE);
                // the elements of the child facet are children of the parent facet's
                assert!(pt.f2t[pf].contains(&maps.cell[ct.f2t[cf][0]]));
            }
            assert!(nchild.iter().all(|&n| n == 1 << fd), "{cell:?}");
            if cell.nedges() > 0 {
                let mut nchild = vec![0; pt.edges.len()];
                for (ce, &pe) in maps.edge.iter().enumerate() {
                    if pe != NONE {
                        nchild[pe] += 1;
                        // one end is an end of the parent edge
                        let [a, b] = pt.edges[pe];
                        assert!(ct.edges[ce].contains(&a) || ct.edges[ce].contains(&b));
                    }
                }
                assert!(nchild.iter().all(|&n| n == 2), "{cell:?}");
            }
        }
    }

    /// Line meshes: facets are the vertices, boundary facets the end points.
    #[test]
    fn line_topology() {
        let m = base(CellType::Line).refined().refined();
        assert_eq!(m.nelems(), 8);
        assert_eq!(m.topo().nfacets(), 9);
        let b: Vec<usize> = m.boundary_facets().iter().map(|&f| m.topo().facets[f]).collect();
        let x: Vec<f64> = b.iter().map(|&v| m.p[v]).collect();
        assert_eq!(x.len(), 2);
        assert!(x.contains(&0.0) && x.contains(&1.0));
        assert!(m.topo().edges.is_empty());
    }

    #[test]
    fn orientation_codes() {
        use crate::numbering::{orientation_code, orientation_is_odd};
        assert_eq!(orientation_code(&[3, 7]), 0);
        assert_eq!(orientation_code(&[7, 3]), 1);
        // argsort of the global indices, in itertools.permutations order
        let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        for (i, s) in perms.iter().enumerate() {
            let mut g = [0usize; 3];
            for (rank, &pos) in s.iter().enumerate() {
                g[pos] = 10 * (rank + 1);
            }
            assert_eq!(orientation_code(&g) as usize, i);
        }
        assert!(!orientation_is_odd(3, 0) && orientation_is_odd(3, 1) && !orientation_is_odd(3, 3));
        // quads: start at the smallest vertex towards its smaller neighbour
        assert_eq!(orientation_code(&[1, 2, 3, 4]), 0);
        assert_eq!(orientation_code(&[1, 4, 3, 2]), 1);
        assert_eq!(orientation_code(&[4, 1, 2, 3]), 2);
        assert_eq!(orientation_code(&[2, 1, 4, 3]), 3);
    }

    /// The DOF permutation hook: a synthetic element with two DOFs per edge
    /// at 1/3 and 2/3 of the local edge direction gets the same physical
    /// location for every global DOF from both neighbours.
    #[test]
    fn dof_permutation_hook() {
        use crate::element::LocalDof;
        let mut m = base(CellType::Tri);
        for _ in 0..3 {
            m = m.refined();
        }
        let tet = base(CellType::Tet).refined();
        for mesh in [m, tet] {
            let cell = mesh.cell;
            let (kind, ents): (usize, Vec<[usize; 2]>) = if cell.dim() == 2 {
                (2, cell.facets().iter().map(|f| [f[0], f[1]]).collect())
            } else {
                (1, cell.edges().to_vec())
            };
            let mut local = vec![];
            for (ent, _) in ents.iter().enumerate() {
                for slot in 0..2 {
                    local.push(LocalDof { comp: 0, k: 0, s: local.len(), kind, ent, slot, name: "u".into() });
                }
            }
            let mut counts = [0; 4];
            counts[kind] = 2;
            let base_el = Element::parse(if cell.dim() == 2 { "TriP1" } else { "TetP1" }).unwrap();
            let mut elem = Element { local, counts, ..base_el };
            let mismatches = |elem: &Element| {
                let dofs = Dofs::new(&mesh, elem);
                let mut loc = vec![[f64::NAN; 3]; dofs.n];
                let mut bad = 0;
                for e in 0..mesh.nelems() {
                    let tv = mesh.cell_vertices(e);
                    for (j, ld) in elem.local.iter().enumerate() {
                        let [a, b] = ents[ld.ent];
                        let (xa, xb) = (mesh.vertex(tv[a]), mesh.vertex(tv[b]));
                        let s = (ld.slot + 1) as f64 / 3.0;
                        let x = [0, 1, 2].map(|d| xa[d] + s * (xb[d] - xa[d]));
                        let g = dofs.element_dofs[e * elem.nbfun() + j];
                        if loc[g][0].is_nan() {
                            loc[g] = x;
                        } else if (0..3).any(|d| (loc[g][d] - x[d]).abs() > 1e-12) {
                            bad += 1;
                        }
                    }
                }
                bad
            };
            assert!(mismatches(&elem) > 0, "{cell:?}: without the hook the neighbours disagree");
            elem.perm = DofPerm::ReverseOnReversedEdges;
            assert_eq!(mismatches(&elem), 0, "{cell:?}");
        }
    }
}
