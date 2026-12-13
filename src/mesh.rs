//! Meshes, topology (edges/facets) and global dof numbering.

use crate::element::{Element, ScalarElement};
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

#[derive(Debug, Clone)]
pub struct Mesh {
    pub cell: CellType,
    pub dim: usize,
    /// vertex coordinates, `p[v * dim + d]`
    pub p: Vec<f64>,
    /// connectivity, `t[e * nvc + i]`
    pub t: Vec<usize>,
    pub tags: Tags,
    // shared between copies that differ only in their tags
    topo: Arc<OnceLock<Topology>>,
    fmap: Arc<OnceLock<FastMap<[usize; 4], usize>>>,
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


    pub fn new(cell: CellType, p: Vec<f64>, t: Vec<usize>) -> Result<Mesh, String> {
        let dim = cell.dim();
        if p.len() % dim != 0 || t.len() % cell.nverts() != 0 {
            return Err("inconsistent mesh arrays".into());
        }
        let nv = p.len() / dim;
        if t.iter().any(|&v| v >= nv) {
            return Err("connectivity refers to a nonexistent vertex".into());
        }
        Ok(Mesh { cell, dim, p, t, tags: Tags::default(), topo: Arc::new(OnceLock::new()), fmap: Arc::new(OnceLock::new()) })
    }
    pub fn nverts(&self) -> usize {
        self.p.len() / self.dim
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
        for d in 0..self.dim {
            x[d] = self.p[v * self.dim + d];
        }
        x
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
        let mut out = vec![0.0; self.nelems() * self.dim];
        for e in 0..self.nelems() {
            for &v in self.cell_vertices(e) {
                for d in 0..self.dim {
                    out[e * self.dim + d] += self.p[v * self.dim + d] / n as f64;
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
        let mut out = vec![0.0; topo.nfacets() * self.dim];
        for f in 0..topo.nfacets() {
            for i in 0..topo.nvf {
                let v = topo.facets[f * topo.nvf + i];
                for d in 0..self.dim {
                    out[f * self.dim + d] += self.p[v * self.dim + d] / topo.nvf as f64;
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

    /// Map a reference point into cell `e`.
    pub fn map_point(&self, e: usize, xi: &[f64; 3]) -> [f64; 3] {
        let n = self.nvc();
        let mut vals = vec![0.0; n];
        let mut grads = vec![[0.0; 3]; n];
        self.cell.geom_basis(xi, &mut vals, &mut grads);
        let mut x = [0.0; 3];
        for (i, &v) in self.cell_vertices(e).iter().enumerate() {
            for d in 0..self.dim {
                x[d] += vals[i] * self.p[v * self.dim + d];
            }
        }
        x
    }

    /// Uniform refinement (tri/tet: red refinement; quad/hex: split into 2^dim).
    pub fn refined(&self) -> Mesh {
        let cell = self.cell;
        let el = ScalarElement::new(cell, 2).unwrap();
        let elem = Element::parse(match cell {
            CellType::Tri => "TriP2",
            CellType::Quad => "QuadQ2",
            CellType::Tet => "TetP2",
            CellType::Hex => "HexQ2",
        })
        .unwrap();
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
            CellType::Quad | CellType::Hex => {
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
        let mut t = Vec::with_capacity(self.nelems() * templates.len() * self.nvc());
        let dim = self.dim;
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
                let mut c: Vec<usize> = tmpl.iter().map(|&i| ed[i]).collect();
                if cell.is_simplex() {
                    // keep positive orientation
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
                        c.swap(1, 2);
                    }
                }
                t.extend(c);
            }
        }
        let mut out = Mesh::new(cell, p, t).unwrap();
        let nchild = templates.len() + octa.first().map_or(0, |o| o.2.len());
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
                debug_assert_eq!(fc.len(), 1 << (self.dim - 1));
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
        for e in 0..ne {
            for (j, ld) in elem.local.iter().enumerate() {
                let g = mesh.entity(e, ld.kind, ld.ent);
                element_dofs[e * nb + j] = offsets[ld.kind] + g * elem.counts[ld.kind] + ld.slot;
            }
        }
        Dofs { n, nbfun: nb, offsets, element_dofs }
    }

    /// Physical location of each global dof.
    pub fn doflocs(&self, mesh: &Mesh, elem: &Element) -> Vec<f64> {
        let dim = mesh.dim;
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
        Mesh::new(cell, p, t).unwrap()
    }

    /// The sort-based numbering reproduces the hash-map sweep exactly, both
    /// below and above the parallel cutoff.
    #[test]
    fn topology_matches_reference_numbering() {
        for (cell, nref) in [(CellType::Tri, 3), (CellType::Tri, 8), (CellType::Quad, 7), (CellType::Tet, 2), (CellType::Tet, 5), (CellType::Hex, 5)] {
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
}
