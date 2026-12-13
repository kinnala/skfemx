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

/// Named sets of facets and elements.
#[derive(Debug, Clone, Default)]
pub struct Tags {
    /// facet indices, sorted and unique
    pub boundaries: BTreeMap<String, Vec<usize>>,
    /// element indices, sorted and unique
    pub subdomains: BTreeMap<String, Vec<usize>>,
    /// optional side of each facet of a boundary (0/1: the element
    /// `f2t[f][ori]` is on the inside), aligned with `boundaries[name]`
    pub orientations: BTreeMap<String, Vec<u8>>,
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
        let mut m = self.clone();
        m.quadratic = None;
        m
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
        Ok(m)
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
    /// boundaries stay curved.
    pub fn refined_with(&self, curved: bool) -> Mesh {
        if self.quadratic.is_none() {
            return self.refine_linear(None);
        }
        let mut children = vec![];
        let out = self.linear().refine_linear(if curved { Some(&mut children) } else { None });
        if !curved {
            return out.to_quadratic();
        }
        // P2/Q2 nodes of every child, mapped through the parent's quadratic map
        let el = ScalarElement::new(self.cell, 2).unwrap();
        let q = out.to_quadratic();
        let geo = q.quadratic.as_ref().unwrap();
        let nchild = out.nelems() / self.nelems();
        let g = self.gdim;
        let nvc = self.nvc();
        let mut doflocs = geo.doflocs.clone();
        let (mut vals, mut grads) = (vec![0.0; nvc], vec![[0.0; 3]; nvc]);
        for ce in 0..out.nelems() {
            let verts: &[[f64; 3]] = &children[ce % nchild][ce / nchild];
            for (j, xi) in el.nodes.iter().enumerate() {
                self.cell.geom_basis(xi, &mut vals, &mut grads);
                let mut y = [0.0; 3];
                for (i, v) in verts.iter().enumerate() {
                    for d in 0..3 {
                        y[d] += vals[i] * v[d];
                    }
                }
                let x = self.map_point(ce / nchild, &y);
                let n = geo.nodes[ce * geo.nn + j];
                doflocs[n * g..(n + 1) * g].copy_from_slice(&x[..g]);
            }
        }
        out.with_quadratic(doflocs).unwrap()
    }

    /// Refinement of the vertices and elements; `children[k][e]`, if given,
    /// receives the reference coordinates (in element `e`) of the vertices of
    /// its `k`-th child.
    fn refine_linear(&self, mut children_out: Option<&mut Vec<Vec<Vec<[f64; 3]>>>>) -> Mesh {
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
                // along its shortest diagonal (see `tet_octahedra` below)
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
        if let Some(c) = children_out.as_deref_mut() {
            *c = vec![vec![vec![]; self.nelems()]; nchild];
        }
        let mut t = Vec::with_capacity(self.nelems() * nchild * self.nvc());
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
            for (k, tmpl) in tmpls.into_iter().enumerate() {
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
                if let Some(c) = children_out.as_deref_mut() {
                    c[k][e] = loc.iter().map(|&i| el.nodes[i]).collect();
                }
                t.extend(loc.iter().map(|&i| ed[i]));
            }
        }
        let mut out = Mesh::new(cell, self.gdim, p, t).unwrap();
        // subdomains: the children of element e are e * nchild .. (e + 1) * nchild
        for (k, v) in &self.tags.subdomains {
            let c: Vec<usize> = v.iter().flat_map(|&e| e * nchild..(e + 1) * nchild).collect();
            out.tags.subdomains.insert(k.clone(), c);
        }
        if !self.tags.boundaries.is_empty() {
            // child facets of each local facet, as local P2/Q2 node indices,
            // collected from the faces of the child templates
            let on_facet = |n: usize, lf: usize| {
                let fv = cell.facets()[lf];
                let (kind, ent) = el.dofs[n];
                match kind {
                    0 => fv.contains(&ent),
                    1 => cell.edges()[ent].iter().all(|v| fv.contains(v)),
                    2 => ent == lf,
                    _ => false,
                }
            };
            let mut all: Vec<&Vec<usize>> = templates.iter().collect();
            if let Some(o) = octa.first() {
                all.extend(o.2.iter());
            }
            let mut fchildren: Vec<Vec<Vec<usize>>> = vec![vec![]; cell.nfacets()];
            for (lf, fc) in fchildren.iter_mut().enumerate() {
                for tmpl in &all {
                    for cf in cell.facets() {
                        let mut nodes: Vec<usize> = cf.iter().map(|&i| tmpl[i]).collect();
                        if nodes.iter().all(|&n| on_facet(n, lf)) {
                            nodes.sort_unstable();
                            if !fc.contains(&nodes) {
                                fc.push(nodes);
                            }
                        }
                    }
                }
                debug_assert_eq!(fc.len(), 1 << (cell.dim() - 1));
            }
            let topo = self.topo();
            for (k, v) in &self.tags.boundaries {
                let ori = self.tags.orientations.get(k);
                let mut pairs: Vec<(usize, u8)> = vec![];
                for (i, &f) in v.iter().enumerate() {
                    let (e, lf) = (topo.f2t[f][0], topo.f2t_local[f][0]);
                    let ed = &dofs.element_dofs[e * nb..(e + 1) * nb];
                    let inside = ori.map(|o| topo.f2t[f][o[i] as usize]);
                    for nodes in &fchildren[lf] {
                        let verts: Vec<usize> = nodes.iter().map(|&n| ed[n]).collect();
                        let cf = out.find_facet(&verts).expect("child facet");
                        let o = match inside {
                            Some(ie) => (out.topo().f2t[cf][0] / nchild != ie) as u8,
                            None => 0,
                        };
                        pairs.push((cf, o));
                    }
                }
                pairs.sort_unstable();
                pairs.dedup_by_key(|x| x.0);
                out.tags.boundaries.insert(k.clone(), pairs.iter().map(|x| x.0).collect());
                if ori.is_some() {
                    out.tags.orientations.insert(k.clone(), pairs.iter().map(|x| x.1).collect());
                }
            }
        }
        out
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
