//! Improvement of a tetrahedral mesh after Delaunay refinement: slivers out.
//!
//! Delaunay refinement bounds the radius-edge ratio but not the dihedral
//! angles, so slivers (four nearly coplanar vertices on a circle) survive. The
//! mesh is improved afterwards, no longer Delaunay, by local operations that
//! each must raise the worst quality among the tetrahedra they touch
//! (Klingner and Shewchuk 2007, *Aggressive tetrahedral mesh improvement*):
//!
//! * **2-3 flips**: two tetrahedra sharing an interior face become three
//!   around the edge joining their apexes;
//! * **edge removal** (Shewchuk 2002, *Two discrete optimization algorithms
//!   for the topological improvement of tetrahedral meshes*): the ring of
//!   tetrahedra around an interior edge is replaced by the best triangulation
//!   of its ring polygon joined to the edge's two ends, found by dynamic
//!   programming over the polygon's triangulations (3-2 flips are the case
//!   of a ring of three);
//! * **smoothing** (Freitag and Ollivier-Gooch 1997): an interior vertex
//!   moves to its neighbours' centroid or up the gradient of its worst
//!   tetrahedron's quality; a boundary vertex the same, projected back onto
//!   its patch. Vertices on feature curves and corners stay.
//!
//! The quality of a tetrahedron is the smallest sine of its six dihedral
//! angles (negative when inverted). Boundary faces and the edges on them are
//! never flipped, so the boundary triangulation and its tags stay as they are.

use std::collections::{HashMap, HashSet};

use crate::domain::Domain;
use crate::predicates::P3;
use crate::refine::{Kind, TetMesh};

const NONE: u32 = u32::MAX;

#[derive(Clone, Debug, Default)]
pub struct OptStats {
    pub passes: usize,
    pub flips23: usize,
    pub edge_removals: usize,
    pub smoothed: usize,
    /// Smallest and largest dihedral angles (degrees), before and after.
    pub before: [f64; 2],
    pub after: [f64; 2],
}

fn sub(a: &P3, b: &P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: &P3, b: &P3) -> P3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: &P3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

const EDGES: [(usize, usize, usize, usize); 6] = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)];

/// The smallest sine of the six dihedral angles; negative when inverted.
pub fn quality(p: [&P3; 4]) -> f64 {
    let v6 = {
        let (u, v, w) = (sub(p[1], p[0]), sub(p[2], p[0]), sub(p[3], p[0]));
        u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0])
    };
    // twice the area of the face opposite each vertex
    let area2 = |k: usize| {
        let o: Vec<usize> = (0..4).filter(|&i| i != k).collect();
        norm(&cross(&sub(p[o[1]], p[o[0]]), &sub(p[o[2]], p[o[0]])))
    };
    let a = [area2(0), area2(1), area2(2), area2(3)];
    let mut q = f64::INFINITY;
    for (i, j, k, l) in EDGES {
        let e = norm(&sub(p[j], p[i]));
        // sin θ = 3 V |e| / (2 A_k A_l), V = v6/6, A = area2/2
        let d = a[k] * a[l];
        if d <= 0.0 {
            return -1.0;
        }
        q = q.min(v6 * e / d);
    }
    q
}

/// The smallest and largest dihedral angles of a mesh, in degrees.
pub fn dihedral_range(points: &[P3], tets: &[[u32; 4]]) -> [f64; 2] {
    let mut lo = 180.0f64;
    let mut hi = 0.0f64;
    for t in tets {
        let p = t.map(|v| &points[v as usize]);
        for (i, j, k, l) in EDGES {
            let e = sub(p[j], p[i]);
            let n1 = cross(&e, &sub(p[k], p[i]));
            let n2 = cross(&e, &sub(p[l], p[i]));
            let c = (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]) / (norm(&n1) * norm(&n2)).max(1e-300);
            let ang = c.clamp(-1.0, 1.0).acos().to_degrees();
            lo = lo.min(ang);
            hi = hi.max(ang);
        }
    }
    [lo, hi]
}

fn key3(a: u32, b: u32, c: u32) -> [u32; 3] {
    let mut k = [a, b, c];
    k.sort_unstable();
    k
}

fn key2(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

struct Work<'a, D: Domain> {
    dom: &'a D,
    pts: Vec<P3>,
    kind: Vec<Kind>,
    tets: Vec<[u32; 4]>,
    labels: Vec<u32>,
    alive: Vec<bool>,
    faces: HashMap<[u32; 3], [u32; 2]>,
    vt: Vec<Vec<u32>>,
    bfaces: HashSet<[u32; 3]>,
    bedges: HashSet<[u32; 2]>,
    stats: OptStats,
}

impl<'a, D: Domain> Work<'a, D> {
    fn q(&self, t: [u32; 4]) -> f64 {
        quality(t.map(|v| &self.pts[v as usize]))
    }

    fn add(&mut self, t: [u32; 4], label: u32) -> u32 {
        let id = self.tets.len() as u32;
        self.tets.push(t);
        self.labels.push(label);
        self.alive.push(true);
        for k in 0..4 {
            let o: Vec<u32> = (0..4).filter(|&i| i != k).map(|i| t[i]).collect();
            let e = self.faces.entry(key3(o[0], o[1], o[2])).or_insert([NONE, NONE]);
            if e[0] == NONE {
                e[0] = id;
            } else {
                e[1] = id;
            }
        }
        for &v in &t {
            self.vt[v as usize].push(id);
        }
        id
    }

    fn remove(&mut self, id: u32) {
        let t = self.tets[id as usize];
        self.alive[id as usize] = false;
        for k in 0..4 {
            let o: Vec<u32> = (0..4).filter(|&i| i != k).map(|i| t[i]).collect();
            let key = key3(o[0], o[1], o[2]);
            if let Some(e) = self.faces.get_mut(&key) {
                if e[0] == id {
                    e[0] = e[1];
                    e[1] = NONE;
                } else if e[1] == id {
                    e[1] = NONE;
                }
                if e[0] == NONE {
                    self.faces.remove(&key);
                }
            }
        }
        for &v in &t {
            self.vt[v as usize].retain(|&x| x != id);
        }
    }

    /// The 2-3 flip of the interior face `f`, if it raises the worst quality.
    fn flip23(&mut self, f: [u32; 3]) -> bool {
        if self.bfaces.contains(&f) {
            return false;
        }
        let Some(&[t1, t2]) = self.faces.get(&f) else { return false };
        if t2 == NONE {
            return false;
        }
        let (a, b) = (self.tets[t1 as usize], self.tets[t2 as usize]);
        let d_at = (0..4).find(|&i| !f.contains(&a[i])).expect("an apex");
        let e = *b.iter().find(|v| !f.contains(v)).expect("an apex");
        let old = self.q(a).min(self.q(b));
        let mut new = Vec::with_capacity(3);
        let mut worst = f64::INFINITY;
        for j in 0..4 {
            if j == d_at {
                continue;
            }
            let mut t = a;
            t[j] = e;
            let q = self.q(t);
            worst = worst.min(q);
            new.push(t);
        }
        if worst <= old + 1e-12 || worst <= 0.0 {
            return false;
        }
        let label = self.labels[t1 as usize];
        self.remove(t1);
        self.remove(t2);
        for t in new {
            self.add(t, label);
        }
        self.stats.flips23 += 1;
        true
    }

    /// Edge removal of the interior edge `a`–`b`, if it raises the worst quality.
    fn remove_edge(&mut self, a: u32, b: u32) -> bool {
        if self.bedges.contains(&key2(a, b)) {
            return false;
        }
        let ring_tets: Vec<u32> = self.vt[a as usize].iter().copied().filter(|&t| self.tets[t as usize].contains(&b)).collect();
        let n = ring_tets.len();
        if !(3..=7).contains(&n) {
            return false;
        }
        // the ring: each tetrahedron's two other vertices are consecutive
        let pairs: Vec<[u32; 2]> = ring_tets
            .iter()
            .map(|&t| {
                let o: Vec<u32> = self.tets[t as usize].iter().copied().filter(|&v| v != a && v != b).collect();
                [o[0], o[1]]
            })
            .collect();
        let mut ring = vec![pairs[0][0], pairs[0][1]];
        let mut used = vec![false; n];
        used[0] = true;
        while ring.len() < n {
            let last = *ring.last().expect("ring");
            let Some(k) = (0..n).find(|&k| !used[k] && pairs[k].contains(&last)) else { return false };
            used[k] = true;
            let next = if pairs[k][0] == last { pairs[k][1] } else { pairs[k][0] };
            ring.push(next);
        }
        // closed, and oriented so that [a, b, r_i, r_i+1] is positive
        let closing = (0..n).find(|&k| !used[k]);
        match closing {
            Some(k) if pairs[k].contains(&ring[0]) && pairs[k].contains(&ring[n - 1]) => {}
            _ => return false,
        }
        if self.q([a, b, ring[0], ring[1]]) < 0.0 {
            ring.reverse();
        }
        let old = ring_tets.iter().map(|&t| self.q(self.tets[t as usize])).fold(f64::INFINITY, f64::min);
        // dynamic programming over the triangulations of the ring polygon
        let tri_q = |i: usize, j: usize, k: usize| {
            let (ri, rj, rk) = (ring[i], ring[j], ring[k]);
            self.q([a, ri, rj, rk]).min(self.q([b, rk, rj, ri]))
        };
        let mut best = vec![vec![f64::INFINITY; n]; n];
        let mut choice = vec![vec![usize::MAX; n]; n];
        for len in 2..n {
            for i in 0..n - len {
                let j = i + len;
                let mut bq = f64::NEG_INFINITY;
                for k in i + 1..j {
                    let q = best[i][k].min(best[k][j]).min(tri_q(i, k, j));
                    if q > bq {
                        bq = q;
                        choice[i][j] = k;
                    }
                }
                best[i][j] = bq;
            }
        }
        let worst = best[0][n - 1];
        if worst <= old + 1e-12 || worst <= 0.0 {
            return false;
        }
        let mut tris = Vec::new();
        let mut stack = vec![(0usize, n - 1)];
        while let Some((i, j)) = stack.pop() {
            if j < i + 2 {
                continue;
            }
            let k = choice[i][j];
            tris.push((i, k, j));
            stack.push((i, k));
            stack.push((k, j));
        }
        let label = self.labels[ring_tets[0] as usize];
        for &t in &ring_tets {
            self.remove(t);
        }
        for (i, k, j) in tris {
            let (ri, rk, rj) = (ring[i], ring[k], ring[j]);
            self.add([a, ri, rk, rj], label);
            self.add([b, rj, rk, ri], label);
        }
        self.stats.edge_removals += 1;
        true
    }

    /// The worst quality around vertex `v` were it at `x`.
    fn worst_at(&self, v: u32, x: &P3) -> f64 {
        let mut q = f64::INFINITY;
        for &t in &self.vt[v as usize] {
            let p = self.tets[t as usize].map(|u| if u == v { x } else { &self.pts[u as usize] });
            q = q.min(quality(p));
        }
        q
    }

    fn smooth(&mut self, v: u32) -> bool {
        let patch = match self.kind[v as usize] {
            Kind::Volume => None,
            Kind::Surface(p) => Some(p),
            _ => return false,
        };
        let here = self.pts[v as usize];
        let old = self.worst_at(v, &here);
        // neighbours: all for an interior vertex, those on the boundary for a boundary one
        let mut nbrs: Vec<u32> = Vec::new();
        for &t in &self.vt[v as usize] {
            for &u in &self.tets[t as usize] {
                if u != v && !nbrs.contains(&u) {
                    nbrs.push(u);
                }
            }
        }
        if patch.is_some() {
            let onb: HashSet<u32> = self
                .bfaces
                .iter()
                .filter(|f| f.contains(&v))
                .flat_map(|f| f.iter().copied())
                .filter(|&u| u != v)
                .collect();
            nbrs.retain(|u| onb.contains(u));
        }
        if nbrs.is_empty() {
            return false;
        }
        let scale = nbrs.iter().map(|&u| norm(&sub(&self.pts[u as usize], &here))).sum::<f64>() / nbrs.len() as f64;
        let place = |x: P3| -> Option<P3> {
            match patch {
                None => Some(x),
                Some(p) => self.dom.project(&x, p),
            }
        };
        let mut cands: Vec<P3> = Vec::new();
        let c = nbrs.iter().fold([0.0; 3], |acc, &u| {
            let p = self.pts[u as usize];
            [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]]
        });
        let c = c.map(|x| x / nbrs.len() as f64);
        for w in [1.0, 0.5, 0.25] {
            if let Some(x) = place([0, 1, 2].map(|k| here[k] + w * (c[k] - here[k]))) {
                cands.push(x);
            }
        }
        // up the gradient of the worst quality
        let h = 1e-4 * scale;
        let g: Vec<f64> = (0..3)
            .map(|k| {
                let (mut xp, mut xm) = (here, here);
                xp[k] += h;
                xm[k] -= h;
                (self.worst_at(v, &xp) - self.worst_at(v, &xm)) / (2.0 * h)
            })
            .collect();
        let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        if gn > 0.0 {
            for s in [0.2, 0.1, 0.05, 0.02] {
                if let Some(x) = place([0, 1, 2].map(|k| here[k] + s * scale * g[k] / gn)) {
                    cands.push(x);
                }
            }
        }
        let mut best = (old, here);
        for x in cands {
            let q = self.worst_at(v, &x);
            if q > best.0 + 1e-12 {
                best = (q, x);
            }
        }
        if best.0 > old + 1e-12 {
            self.pts[v as usize] = best.1;
            self.stats.smoothed += 1;
            true
        } else {
            false
        }
    }
}

/// Improves `m` in place: flips and smoothing until no tetrahedron below
/// `target` degrees improves, at most `passes` times. The boundary
/// triangulation, its tags and the vertices on feature curves and corners are
/// kept.
pub fn optimize<D: Domain>(m: &mut TetMesh, dom: &D, target: f64, passes: usize) -> OptStats {
    optimize_with(m, dom, target, passes, &mut |_| true)
}

/// [`optimize`], calling `poll(pass)` before each pass; when it returns
/// false the passes stop (the mesh stays valid, as after any pass).
pub fn optimize_with<D: Domain>(
    m: &mut TetMesh,
    dom: &D,
    target: f64,
    passes: usize,
    poll: &mut dyn FnMut(usize) -> bool,
) -> OptStats {
    let mut w = Work {
        dom,
        pts: m.points.clone(),
        kind: m.point_kind.clone(),
        tets: Vec::new(),
        labels: Vec::new(),
        alive: Vec::new(),
        faces: HashMap::new(),
        vt: vec![Vec::new(); m.points.len()],
        bfaces: m.faces.iter().map(|f| key3(f[0], f[1], f[2])).collect(),
        bedges: m.faces.iter().flat_map(|f| [key2(f[0], f[1]), key2(f[1], f[2]), key2(f[2], f[0])]).collect(),
        stats: OptStats { before: dihedral_range(&m.points, &m.tets), ..OptStats::default() },
    };
    for (t, &l) in m.tets.iter().zip(&m.tet_labels) {
        w.add(*t, l);
    }
    let qt = target.to_radians().sin();
    for pass in 0..passes {
        if !poll(pass) {
            break;
        }
        w.stats.passes = pass + 1;
        let before = w.stats.flips23 + w.stats.edge_removals + w.stats.smoothed;
        let mut bad: Vec<(f64, u32)> =
            (0..w.tets.len() as u32).filter(|&t| w.alive[t as usize]).map(|t| (w.q(w.tets[t as usize]), t)).filter(|x| x.0 < qt).collect();
        bad.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, t) in &bad {
            if !w.alive[t as usize] {
                continue;
            }
            let tv = w.tets[t as usize];
            let mut done = false;
            for k in 0..4 {
                let o: Vec<u32> = (0..4).filter(|&i| i != k).map(|i| tv[i]).collect();
                if w.flip23(key3(o[0], o[1], o[2])) {
                    done = true;
                    break;
                }
            }
            if done {
                continue;
            }
            for (i, j, _, _) in EDGES {
                if w.remove_edge(tv[i], tv[j]) {
                    break;
                }
            }
        }
        // smoothing around what is still bad
        let mut verts: Vec<u32> = (0..w.tets.len() as u32)
            .filter(|&t| w.alive[t as usize] && w.q(w.tets[t as usize]) < qt)
            .flat_map(|t| w.tets[t as usize])
            .collect();
        verts.sort_unstable();
        verts.dedup();
        for v in verts {
            for _ in 0..3 {
                if !w.smooth(v) {
                    break;
                }
            }
        }
        if w.stats.flips23 + w.stats.edge_removals + w.stats.smoothed == before {
            break;
        }
    }
    let ids: Vec<usize> = (0..w.tets.len()).filter(|&t| w.alive[t]).collect();
    m.tets = ids.iter().map(|&t| w.tets[t]).collect();
    m.tet_labels = ids.iter().map(|&t| w.labels[t]).collect();
    m.points = w.pts;
    w.stats.after = dihedral_range(&m.points, &m.tets);
    w.stats
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work_of<'a>(dom: &'a crate::domain::BoxDomain, pts: Vec<P3>, tets: &[[u32; 4]]) -> Work<'a, crate::domain::BoxDomain> {
        let n = pts.len();
        let mut w = Work {
            dom,
            pts,
            kind: vec![Kind::Volume; n],
            tets: vec![],
            labels: vec![],
            alive: vec![],
            faces: HashMap::new(),
            vt: vec![Vec::new(); n],
            bfaces: HashSet::new(),
            bedges: HashSet::new(),
            stats: OptStats::default(),
        };
        for t in tets {
            assert!(w.q(*t) > 0.0, "positively oriented input");
            w.add(*t, 1);
        }
        w
    }

    #[test]
    fn flips_between_two_and_three() {
        let dom = crate::domain::BoxDomain { lo: [-9.0; 3], hi: [9.0; 3] };
        // a triangle a, b, c and apexes just above and below: the two flat
        // tetrahedra are poor, the three around the edge d-e are better
        let s3 = 3f64.sqrt() / 2.0;
        let pts = vec![[1.0, 0.0, 0.0], [-0.5, s3, 0.0], [-0.5, -s3, 0.0], [0.0, 0.0, 0.3], [0.0, 0.0, -0.3]];
        let mut t1 = [0u32, 1, 2, 3];
        let mut t2 = [0u32, 2, 1, 4];
        let probe = work_of(&dom, pts.clone(), &[]);
        if probe.q(t1) < 0.0 {
            t1.swap(0, 1);
        }
        if probe.q(t2) < 0.0 {
            t2.swap(0, 1);
        }
        let mut w = work_of(&dom, pts.clone(), &[t1, t2]);
        let before = w.q(t1).min(w.q(t2));
        assert!(w.flip23(key3(0, 1, 2)), "the flip raises the worst quality");
        let live: Vec<[u32; 4]> = (0..w.tets.len()).filter(|&t| w.alive[t]).map(|t| w.tets[t]).collect();
        assert_eq!(live.len(), 3);
        assert!(live.iter().all(|&t| w.q(t) > before));
        // and back: the edge d-e has a ring of three; removing it restores two
        // tetrahedra only when that is better, which it is not here
        assert!(!w.remove_edge(3, 4));
        // apexes far apart: the three thin tetrahedra around d-e are poor, two are better
        let pts2 = vec![[1.0, 0.0, 0.0], [-0.5, s3, 0.0], [-0.5, -s3, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, -3.0]];
        let probe = work_of(&dom, pts2.clone(), &[]);
        let ring: Vec<[u32; 4]> = [[3, 4, 0, 1], [3, 4, 1, 2], [3, 4, 2, 0]]
            .iter()
            .map(|t| if probe.q(*t) < 0.0 { [t[1], t[0], t[2], t[3]] } else { *t })
            .collect();
        let mut w = work_of(&dom, pts2, &ring);
        let before = ring.iter().map(|&t| w.q(t)).fold(f64::INFINITY, f64::min);
        assert!(w.remove_edge(3, 4), "a 3-2 flip by edge removal");
        let live: Vec<[u32; 4]> = (0..w.tets.len()).filter(|&t| w.alive[t]).map(|t| w.tets[t]).collect();
        assert_eq!(live.len(), 2);
        assert!(live.iter().all(|&t| w.q(t) > before));
    }

    #[test]
    fn quality_of_known_shapes() {
        let reg = [[1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]];
        let q = quality([&reg[0], &reg[1], &reg[2], &reg[3]]);
        // the regular tetrahedron: dihedral angle acos(1/3), sine 2 sqrt(2)/3
        assert!((q - 2.0 * 2f64.sqrt() / 3.0).abs() < 1e-12, "{q}");
        assert!(quality([&reg[1], &reg[0], &reg[2], &reg[3]]) < 0.0);
        let sliver = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 1e-3], [0.0, -1.0, 1e-3]];
        assert!(quality([&sliver[0], &sliver[1], &sliver[2], &sliver[3]]).abs() < 1e-2);
        let r = dihedral_range(&reg, &[[0, 1, 2, 3]]);
        assert!((r[0] - 70.528779).abs() < 1e-5 && (r[1] - 70.528779).abs() < 1e-5);
    }
}
