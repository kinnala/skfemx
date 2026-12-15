//! Adaptive refinement of line, triangle and tetrahedral meshes, following
//! scikit-fem's algorithms so that the refined meshes (points, elements and
//! their numbering) are the same for the same input:
//!
//! * lines (`MeshLine1._adaptive`): the marked elements are split in two;
//! * triangles (`MeshTri1._adaptive`): red-green-blue refinement with the
//!   longest edge as the edge (0, 2) of every element; the connectivity of
//!   the result is sorted columnwise, as scikit-fem's `MeshTri1` sorts it;
//! * tetrahedra (`MeshTet1._adaptive`): recursive longest-edge bisection
//!   until the mesh is conforming, the edge lengths perturbed by scikit-fem's
//!   seeded noise (`np.random.seed(1337)`, reproduced here) to break ties.
//!
//! Every new vertex is the midpoint of an edge. Its *support*, the
//! vertices of the original mesh spanning the smallest original entity
//! containing it, gives the [`Lineage`] through which the tags are carried
//! over (`mesh::transfer_tags`).

use crate::mesh::{vertex_mask, Lineage, Mesh, NONE};
use crate::refcell::CellType;
use std::collections::HashMap;

/// Original vertices spanning the smallest original entity containing a
/// vertex, sorted, padded with `NONE` (at most four: a tetrahedron).
type Support = [usize; 4];

fn single(v: usize) -> Support {
    [v, NONE, NONE, NONE]
}

/// The union of two supports (scikit-fem's `_adaptive_union`).
fn union(a: &Support, b: &Support) -> Support {
    let mut out = [NONE; 4];
    let mut n = 0;
    for &v in a.iter().chain(b.iter()) {
        if v != NONE && !out[..n].contains(&v) {
            assert!(n < 4, "the support of a vertex has more than four vertices");
            out[n] = v;
            n += 1;
        }
    }
    out[..n].sort_unstable();
    out
}

/// Refine the marked elements of a linear line, triangle or tetrahedral
/// mesh: the refined mesh (without tags) and its lineage (with reference
/// coordinates if `xi`).
pub fn refine(mesh: &Mesh, marked: &[usize], xi: bool) -> Result<(Mesh, Lineage), String> {
    if mesh.quadratic.is_some() {
        return Err("adaptive refinement needs the linear mesh".into());
    }
    let ne = mesh.nelems();
    if let Some(&e) = marked.iter().find(|&&e| e >= ne) {
        return Err(format!("element index {e} out of range"));
    }
    let mut marked = marked.to_vec();
    marked.sort_unstable();
    marked.dedup();
    let (p, t, parent, supp) = match mesh.cell {
        CellType::Line => line(mesh, &marked),
        CellType::Tri => tri(mesh, &marked),
        CellType::Tet => tet(mesh, &marked),
        c => return Err(format!("adaptive refinement is not supported for {} meshes", c.name())),
    };
    let out = Mesh::new(mesh.cell, mesh.gdim, p, t)?;
    let lineage = lineage(mesh, &out, &parent, &supp, xi);
    Ok((out, lineage))
}

/// The lineage of `child` from its parent elements and the supports of its
/// vertices.
fn lineage(parent: &Mesh, child: &Mesh, pcell: &[usize], supp: &[Support], with_xi: bool) -> Lineage {
    let nvc = parent.nvc();
    let mut lin = Lineage { cell: pcell.to_vec(), support: Vec::with_capacity(child.t.len()), xi: vec![] };
    for (c, &pe) in pcell.iter().enumerate() {
        let pv = parent.cell_vertices(pe);
        for &v in child.cell_vertices(c) {
            let local: Vec<usize> = supp[v]
                .iter()
                .filter(|&&g| g != NONE)
                .map(|&g| pv.iter().position(|&x| x == g).expect("a child vertex outside of its parent"))
                .collect();
            lin.support.push(vertex_mask(&local));
        }
    }
    if with_xi {
        // reference coordinates in the (linear, affine) parent
        lin.xi.reserve(child.t.len());
        for (c, &pe) in pcell.iter().enumerate() {
            let pv = parent.cell_vertices(pe);
            for &v in child.cell_vertices(c) {
                lin.xi.push(reference_point(parent, pv, &child.vertex(v), nvc));
            }
        }
    }
    lin
}

/// Reference coordinates of `x` in the simplex with vertices `pv`.
fn reference_point(mesh: &Mesh, pv: &[usize], x: &[f64; 3], nvc: usize) -> [f64; 3] {
    let tdim = nvc - 1;
    let gdim = mesh.gdim;
    let x0 = mesh.vertex(pv[0]);
    // J[a][b] = x_{b+1}[a] - x_0[a]
    let mut j = [[0.0; 3]; 3];
    for b in 0..tdim {
        let xb = mesh.vertex(pv[b + 1]);
        for a in 0..gdim {
            j[a][b] = xb[a] - x0[a];
        }
    }
    let r: Vec<f64> = (0..gdim).map(|a| x[a] - x0[a]).collect();
    let (_, inv) = crate::geometry::inverse(&j, gdim, tdim);
    let mut xi = [0.0; 3];
    for b in 0..tdim {
        xi[b] = (0..gdim).map(|a| inv[b][a] * r[a]).sum();
    }
    xi
}

type Refined = (Vec<f64>, Vec<usize>, Vec<usize>, Vec<Support>);

/// `MeshLine1._adaptive`: the unmarked elements, then the first and the
/// second halves of the marked ones.
fn line(mesh: &Mesh, marked: &[usize]) -> Refined {
    let g = mesh.gdim;
    let nv = mesh.nverts();
    let mut p = mesh.p.clone();
    let mut supp: Vec<Support> = (0..nv).map(single).collect();
    let mut is_marked = vec![false; mesh.nelems()];
    for &e in marked {
        is_marked[e] = true;
    }
    let (mut t, mut parent) = (vec![], vec![]);
    for e in (0..mesh.nelems()).filter(|&e| !is_marked[e]) {
        t.extend_from_slice(mesh.cell_vertices(e));
        parent.push(e);
    }
    for (k, &e) in marked.iter().enumerate() {
        let [a, b] = [mesh.t[2 * e], mesh.t[2 * e + 1]];
        for d in 0..g {
            p.push((mesh.p[a * g + d] + mesh.p[b * g + d]) / 2.0);
        }
        supp.push(union(&single(a), &single(b)));
        t.extend([a, nv + k]);
        parent.push(e);
    }
    for (k, &e) in marked.iter().enumerate() {
        t.extend([nv + k, mesh.t[2 * e + 1]]);
        parent.push(e);
    }
    (p, t, parent, supp)
}

/// `MeshTri1._adaptive`: red-green-blue refinement.
fn tri(mesh: &Mesh, marked: &[usize]) -> Refined {
    let g = mesh.gdim;
    let nv = mesh.nverts();
    let ne = mesh.nelems();
    let x = |v: usize, d: usize| mesh.p[v * g + d];
    let len = |a: usize, b: usize| (0..g).map(|d| (x(a, d) - x(b, d)).powi(2)).sum::<f64>().sqrt();
    // the elements sorted as scikit-fem's MeshTri1 keeps them (sort_t),
    // then rotated so that (0, 2) is the longest edge
    let t: Vec<[usize; 3]> = (0..ne)
        .map(|e| {
            let mut c = [mesh.t[3 * e], mesh.t[3 * e + 1], mesh.t[3 * e + 2]];
            c.sort_unstable();
            let (l01, l12, l02) = (len(c[0], c[1]), len(c[1], c[2]), len(c[0], c[2]));
            if l01 > l02 && l01 > l12 {
                c.swap(1, 2);
            } else if l12 > l01 && l12 > l02 {
                c.swap(0, 1);
            }
            c
        })
        .collect();
    let sorted = |a: usize, b: usize| [a.min(b), a.max(b)];
    let local = |c: &[usize; 3]| [sorted(c[0], c[1]), sorted(c[1], c[2]), sorted(c[0], c[2])];
    // facets to split: those of the marked elements, closed under "a split
    // facet 0 or 1 splits the longest facet 2"
    let mut split: HashMap<[usize; 2], usize> = HashMap::new();
    for &e in marked {
        for f in local(&t[e]) {
            split.insert(f, NONE);
        }
    }
    loop {
        let before = split.len();
        for c in &t {
            let f = local(c);
            if split.contains_key(&f[0]) || split.contains_key(&f[1]) {
                split.insert(f[2], NONE);
            }
        }
        if split.len() == before {
            break;
        }
    }
    // new vertices in scikit-fem's facet order (lexicographic)
    let mut keys: Vec<[usize; 2]> = split.keys().copied().collect();
    keys.sort_unstable();
    let mut p = mesh.p.clone();
    let mut supp: Vec<Support> = (0..nv).map(single).collect();
    for (k, f) in keys.iter().enumerate() {
        split.insert(*f, nv + k);
        for d in 0..g {
            p.push(0.5 * (x(f[0], d) + x(f[1], d)));
        }
        supp.push(union(&single(f[0]), &single(f[1])));
    }
    let ix = |c: &[usize; 3]| local(c).map(|f| split.get(&f).copied().unwrap_or(NONE));
    // classes, in element order
    let (mut rest, mut red, mut blue1, mut blue2, mut green) = (vec![], vec![], vec![], vec![], vec![]);
    for (e, c) in t.iter().enumerate() {
        match ix(c).map(|i| i != NONE) {
            [true, true, true] => red.push(e),
            [false, true, true] => blue1.push(e),
            [true, false, true] => blue2.push(e),
            [false, false, true] => green.push(e),
            _ => rest.push(e),
        }
    }
    let mut out: Vec<[usize; 3]> = vec![];
    let mut parent = vec![];
    // child of an element from its vertices and its split facets' midpoints
    type Child = dyn Fn(&[usize; 3], [usize; 3]) -> [usize; 3];
    let mut block = |elems: &[usize], f: &Child| {
        for &e in elems {
            out.push(f(&t[e], ix(&t[e])));
            parent.push(e);
        }
    };
    block(&rest, &|c, _| *c);
    block(&red, &|c, i| [c[0], i[0], i[2]]);
    block(&red, &|c, i| [c[1], i[0], i[1]]);
    block(&red, &|c, i| [c[2], i[1], i[2]]);
    block(&red, &|_, i| [i[1], i[2], i[0]]);
    block(&blue1, &|c, i| [c[1], c[0], i[2]]);
    block(&blue1, &|c, i| [c[1], i[1], i[2]]);
    block(&blue1, &|c, i| [c[2], i[2], i[1]]);
    block(&blue2, &|c, i| [c[0], i[0], i[2]]);
    block(&blue2, &|c, i| [i[2], i[0], c[1]]);
    block(&blue2, &|c, i| [c[2], i[2], c[1]]);
    block(&green, &|c, i| [c[1], i[2], c[0]]);
    block(&green, &|c, i| [c[2], i[2], c[1]]);
    // scikit-fem's MeshTri1 sorts the vertices of every element
    let t: Vec<usize> = out
        .into_iter()
        .flat_map(|mut c| {
            c.sort_unstable();
            c
        })
        .collect();
    (p, t, parent, supp)
}

/// NumPy's legacy `RandomState` (MT19937) for `np.random.seed(s);
/// np.random.random(n)`.
struct Mt19937 {
    mt: [u32; 624],
    i: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Mt19937 {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { mt, i: 624 }
    }
    fn next_u32(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.mt[k] = v;
            }
            self.i = 0;
        }
        let mut y = self.mt[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
    /// `random_sample`: 53-bit doubles in [0, 1)
    fn next_f64(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) / 9007199254740992.0
    }
}

/// `MeshTet1._adaptive`: longest-edge bisection of the marked elements and
/// then of the elements with a split edge, until the mesh is conforming.
fn tet(mesh: &Mesh, marked: &[usize]) -> Refined {
    let nv0 = mesh.nverts();
    let mut p = mesh.p.clone();
    let mut t: Vec<[usize; 4]> = (0..mesh.nelems()).map(|e| [0, 1, 2, 3].map(|i| mesh.t[4 * e + i])).collect();
    let mut parent: Vec<usize> = (0..t.len()).collect();
    let mut supp: Vec<Support> = (0..nv0).map(single).collect();
    // scikit-fem's noise: np.random.seed(1337); 1e-10 * np.random.random(p.shape)
    // with p of shape (3, 9 * nv), added to the coordinates
    let cols = 9 * nv0;
    let mut rng = Mt19937::new(1337);
    let noise: Vec<f64> = (0..3 * cols).map(|_| rng.next_f64()).collect();
    let mut split: HashMap<[usize; 2], usize> = HashMap::new();
    let mut marked = marked.to_vec();
    let lens = |p: &[f64], a: usize, b: usize| -> f64 {
        let q = |v: usize, d: usize| p[v * 3 + d] + 1e-10 * noise[d * cols + v];
        let s = (q(a, 0) - q(b, 0)).powi(2) + (q(a, 1) - q(b, 1)).powi(2) + (q(a, 2) - q(b, 2)).powi(2);
        s.sqrt()
    };
    const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
    while !marked.is_empty() {
        // the longest edge (strictly) becomes the edge (0, 1)
        for &e in &marked {
            let c = t[e];
            let l: Vec<f64> = EDGES.iter().map(|ed| lens(&p, c[ed[0]], c[ed[1]])).collect();
            let longest = (0..6).find(|&i| (0..6).all(|j| j == i || l[i] > l[j]));
            let perm = match longest {
                Some(1) => [1, 2, 0, 3],
                Some(2) => [2, 0, 1, 3],
                Some(3) => [0, 3, 1, 2],
                Some(4) => [1, 3, 2, 0],
                Some(5) => [3, 2, 1, 0],
                _ => [0, 1, 2, 3],
            };
            t[e] = perm.map(|i| c[i]);
        }
        // midpoints: existing split edges, then the new ones in
        // lexicographic order of their vertices
        let key = |c: &[usize; 4]| [c[0].min(c[1]), c[0].max(c[1])];
        let mut new: Vec<[usize; 2]> = marked.iter().map(|&e| key(&t[e])).filter(|k| !split.contains_key(k)).collect();
        new.sort_unstable();
        new.dedup();
        for k in new {
            let m = p.len() / 3;
            split.insert(k, m);
            for d in 0..3 {
                let v = 0.5 * (p[k[0] * 3 + d] + p[k[1] * 3 + d]);
                p.push(v);
            }
            supp.push(union(&supp[k[0]], &supp[k[1]]));
        }
        // bisect
        let mut appended = Vec::with_capacity(marked.len());
        for &e in &marked {
            let [t0, t1, t2, t3] = t[e];
            let m = split[&key(&t[e])];
            t[e] = [t3, t0, t2, m];
            appended.push(([t2, t1, t3, m], parent[e]));
        }
        for (c, pe) in appended {
            t.push(c);
            parent.push(pe);
        }
        // the elements that still have a split edge
        marked = (0..t.len())
            .filter(|&e| {
                let c = &t[e];
                EDGES.iter().any(|ed| split.contains_key(&[c[ed[0]].min(c[ed[1]]), c[ed[0]].max(c[ed[1]])]))
            })
            .collect();
    }
    (p, t.into_iter().flatten().collect(), parent, supp)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NumPy: np.random.seed(1337); np.random.random(4)
    #[test]
    fn mt19937_matches_numpy() {
        let mut r = Mt19937::new(1337);
        let v: Vec<f64> = (0..4).map(|_| r.next_f64()).collect();
        let want = [0.26202468, 0.15868397, 0.27812652, 0.45931689];
        for (a, b) in v.iter().zip(want) {
            assert!((a - b).abs() < 1e-8, "{v:?}");
        }
    }
}
