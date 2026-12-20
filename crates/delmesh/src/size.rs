//! Target element sizes for the mesher: `h(x)`, the smallest of a uniform
//! size, a sampled grid (trilinear) and a background tetrahedral mesh
//! (linear on each tetrahedron). The background mesh is how adaptive
//! remeshing passes the sizes an error estimator asks for.
//!
//! [`graded`] limits how fast vertex sizes grow along edges,
//! `h_i <= h_j + g |x_i - x_j|` (Borouchaki, Hecht and Frey 1997), so that a
//! small size reaches out to its neighbourhood instead of asking for an
//! abrupt jump the mesher would smooth unevenly.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::predicates::P3;

/// Values on a regular grid, trilinear between its nodes; constant beyond.
#[derive(Clone, Debug)]
pub struct Grid {
    pub lo: P3,
    pub step: P3,
    pub dims: [usize; 3],
    /// `values[i + nx (j + ny k)]`
    pub values: Vec<f64>,
}

impl Grid {
    pub fn at(&self, p: &P3) -> f64 {
        let mut idx = [0usize; 3];
        let mut frac = [0.0; 3];
        for k in 0..3 {
            let n = self.dims[k];
            let t = if self.step[k] > 0.0 { (p[k] - self.lo[k]) / self.step[k] } else { 0.0 };
            let t = t.clamp(0.0, (n - 1) as f64);
            let i = (t.floor() as usize).min(n.saturating_sub(2));
            idx[k] = i;
            frac[k] = if n > 1 { t - i as f64 } else { 0.0 };
        }
        let [nx, ny, _] = self.dims;
        let v = |i: usize, j: usize, k: usize| {
            let (i, j, k) = (i.min(self.dims[0] - 1), j.min(self.dims[1] - 1), k.min(self.dims[2] - 1));
            self.values[i + nx * (j + ny * k)]
        };
        let mut out = 0.0;
        for c in 0..8 {
            let (a, b, d) = (c & 1, (c >> 1) & 1, (c >> 2) & 1);
            let w = [a, b, d]
                .iter()
                .enumerate()
                .map(|(k, &s)| if s == 1 { frac[k] } else { 1.0 - frac[k] })
                .product::<f64>();
            if w != 0.0 {
                out += w * v(idx[0] + a, idx[1] + b, idx[2] + d);
            }
        }
        out
    }
}

/// A background mesh with a size at each vertex, linear on each tetrahedron.
/// Points outside it get no size from it.
#[derive(Clone, Debug)]
pub struct Background {
    pub points: Vec<P3>,
    pub tets: Vec<[u32; 4]>,
    pub values: Vec<f64>,
    lo: P3,
    cell: f64,
    dims: [usize; 3],
    buckets: Vec<Vec<u32>>,
}

impl Background {
    pub fn new(points: Vec<P3>, tets: Vec<[u32; 4]>, values: Vec<f64>) -> Background {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &points {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let n = (tets.len().max(1) as f64).cbrt().ceil().max(1.0);
        let span = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max).max(1e-300);
        let cell = span / n;
        let dims = [0, 1, 2].map(|k| (((hi[k] - lo[k]) / cell).floor() as usize + 1).max(1));
        let mut buckets = vec![Vec::new(); dims[0] * dims[1] * dims[2]];
        let mut b = Background { points, tets, values, lo, cell, dims, buckets: vec![] };
        for (t, tet) in b.tets.iter().enumerate() {
            let mut tl = [f64::INFINITY; 3];
            let mut th = [f64::NEG_INFINITY; 3];
            for &v in tet {
                for k in 0..3 {
                    tl[k] = tl[k].min(b.points[v as usize][k]);
                    th[k] = th[k].max(b.points[v as usize][k]);
                }
            }
            let i0 = b.bucket_of(&tl);
            let i1 = b.bucket_of(&th);
            for i in i0[0]..=i1[0] {
                for j in i0[1]..=i1[1] {
                    for k in i0[2]..=i1[2] {
                        buckets[i + dims[0] * (j + dims[1] * k)].push(t as u32);
                    }
                }
            }
        }
        b.buckets = buckets;
        b
    }

    fn bucket_of(&self, p: &P3) -> [usize; 3] {
        [0, 1, 2].map(|k| (((p[k] - self.lo[k]) / self.cell).floor().max(0.0) as usize).min(self.dims[k] - 1))
    }

    /// The size at `p`, if a tetrahedron holds it.
    pub fn at(&self, p: &P3) -> Option<f64> {
        for k in 0..3 {
            if p[k] < self.lo[k] - 1e-9 * self.cell || p[k] > self.lo[k] + self.dims[k] as f64 * self.cell {
                return None;
            }
        }
        let b = self.bucket_of(p);
        let list = &self.buckets[b[0] + self.dims[0] * (b[1] + self.dims[1] * b[2])];
        for &t in list {
            let v = self.tets[t as usize].map(|i| &self.points[i as usize]);
            if let Some(l) = barycentric(v, p) {
                if l.iter().all(|&x| x >= -1e-9) {
                    let vals = self.tets[t as usize].map(|i| self.values[i as usize]);
                    return Some((0..4).map(|i| l[i] * vals[i]).sum());
                }
            }
        }
        None
    }
}

fn barycentric(v: [&P3; 4], p: &P3) -> Option<[f64; 4]> {
    let d = |a: &P3, b: &P3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let (a, b, c, e) = (d(v[1], v[0]), d(v[2], v[0]), d(v[3], v[0]), d(p, v[0]));
    let det3 = |u: &P3, v: &P3, w: &P3| {
        u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0])
    };
    let det = det3(&a, &b, &c);
    if det == 0.0 {
        return None;
    }
    let l1 = det3(&e, &b, &c) / det;
    let l2 = det3(&a, &e, &c) / det;
    let l3 = det3(&a, &b, &e) / det;
    Some([1.0 - l1 - l2 - l3, l1, l2, l3])
}

/// The target size: the smallest of the parts given.
#[derive(Clone, Debug)]
pub struct SizeField {
    pub uniform: f64,
    pub grid: Option<Grid>,
    pub background: Option<Background>,
    /// A size below which nothing is refined, whatever the parts ask.
    pub floor: f64,
}

impl SizeField {
    pub fn uniform(h: f64) -> SizeField {
        SizeField { uniform: h, grid: None, background: None, floor: 0.0 }
    }

    pub fn at(&self, p: &P3) -> f64 {
        let mut h = self.uniform;
        if let Some(g) = &self.grid {
            h = h.min(g.at(p));
        }
        if let Some(b) = &self.background {
            if let Some(v) = b.at(p) {
                h = h.min(v);
            }
        }
        h.max(self.floor)
    }
}

#[derive(PartialEq)]
struct Entry(f64, usize);

impl Eq for Entry {}

impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Entry {
    // a min-heap on the size, then the index
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

/// Vertex sizes limited so that `h_i <= h_j + g |x_i - x_j|` along every
/// edge: the smallest sizes spread out, as in Dijkstra's algorithm.
pub fn graded(points: &[P3], edges: &[[u32; 2]], values: &[f64], g: f64) -> Vec<f64> {
    let n = points.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for e in edges {
        adj[e[0] as usize].push(e[1]);
        adj[e[1] as usize].push(e[0]);
    }
    let mut h = values.to_vec();
    let mut heap: BinaryHeap<Entry> = (0..n).map(|i| Entry(h[i], i)).collect();
    while let Some(Entry(v, i)) = heap.pop() {
        if v > h[i] {
            continue;
        }
        for &j in &adj[i] {
            let j = j as usize;
            let d = (0..3).map(|k| (points[i][k] - points[j][k]).powi(2)).sum::<f64>().sqrt();
            let cap = h[i] + g * d;
            if cap < h[j] {
                h[j] = cap;
                heap.push(Entry(cap, j));
            }
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_is_trilinear() {
        let mut values = Vec::new();
        for k in 0..3 {
            for j in 0..3 {
                for i in 0..3 {
                    values.push(1.0 + i as f64 + 2.0 * j as f64 + 3.0 * k as f64);
                }
            }
        }
        let g = Grid { lo: [0.0; 3], step: [0.5; 3], dims: [3, 3, 3], values };
        for p in [[0.1, 0.2, 0.3], [0.9, 0.7, 0.05], [1.0, 1.0, 1.0]] {
            let want = 1.0 + 2.0 * p[0] + 4.0 * p[1] + 6.0 * p[2];
            assert!((g.at(&p) - want).abs() < 1e-12);
        }
        // constant beyond
        assert!((g.at(&[5.0, 0.0, 0.0]) - g.at(&[1.0, 0.0, 0.0])).abs() < 1e-12);
    }

    #[test]
    fn background_is_linear() {
        // the unit cube in six tets (Kuhn), values linear: exact
        let pts: Vec<P3> = (0..8).map(|k| [(k & 1) as f64, ((k >> 1) & 1) as f64, ((k >> 2) & 1) as f64]).collect();
        let tets = vec![[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]];
        let f = |p: &P3| 1.0 + p[0] - 0.5 * p[1] + 0.25 * p[2];
        let vals = pts.iter().map(f).collect();
        let b = Background::new(pts, tets, vals);
        for p in [[0.2, 0.3, 0.4], [0.9, 0.1, 0.5], [0.5, 0.5, 0.5]] {
            assert!((b.at(&p).unwrap() - f(&p)).abs() < 1e-12);
        }
        assert!(b.at(&[2.0, 0.5, 0.5]).is_none());
        let s = SizeField { uniform: 1.1, grid: None, background: Some(b), floor: 0.0 };
        assert!((s.at(&[0.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);
        assert_eq!(s.at(&[0.9, 0.0, 0.0]), 1.1);
    }

    #[test]
    fn gradation() {
        let pts: Vec<P3> = (0..11).map(|i| [i as f64 * 0.1, 0.0, 0.0]).collect();
        let edges: Vec<[u32; 2]> = (0..10).map(|i| [i, i + 1]).collect();
        let mut v = vec![1.0; 11];
        v[5] = 0.01;
        let h = graded(&pts, &edges, &v, 0.5);
        for i in 0..11 {
            let want = (0.01 + 0.5 * (i as f64 - 5.0).abs() * 0.1).min(1.0);
            assert!((h[i] - want).abs() < 1e-12, "{i}: {} {want}", h[i]);
        }
    }
}
