//! The regular (weighted Delaunay) triangulation of weighted points in 3D.
//!
//! Points are inserted one at a time (Bowyer 1981, Watson 1981): the cell
//! holding the new point is found by a stochastic visibility walk (Devillers,
//! Pion and Teillaud 2002); the cells in conflict with it (those whose
//! orthosphere it is closer than orthogonal to, in the power distance) form
//! a region star-shaped from it, which is removed and refilled with cells
//! joining the point to the region's boundary. A point in conflict with no
//! cell is *hidden* (redundant): it does not appear in the triangulation. A
//! point whose insertion swallows an existing vertex makes that vertex
//! hidden.
//!
//! There is no vertex at infinity: the triangulation starts from one
//! tetrahedron enclosing a ball of ten times the radius of the box given to
//! [`Triangulation::new`]; its four vertices (indices 0 to 3) have zero
//! weight, and every point inserted must lie inside it. Cells touching them
//! cover the space around the points.
//!
//! Storage is flat: each cell is four vertex indices, positively oriented
//! ([`orient3d`] > 0), and four neighbours, `nbr[c][i]` being the cell across
//! the facet opposite vertex `i` ([`NONE`] on the outer tetrahedron). Freed
//! cells are reused; `gen[c]` counts the times slot `c` was freed, so that
//! work lists keyed by cell can tell a stale entry from a live one.

use crate::hilbert::{brio_order, Rng};
use crate::predicates::{orient3d, orthocenter, power_test, P3};

pub const NONE: u32 = u32::MAX;
const SEED: u64 = 0x5eed_0f_de1a_u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The point lies outside the enclosing tetrahedron.
    Outside,
    /// The point coincides with a vertex and has a larger weight: replacing
    /// a vertex is not supported.
    ReplacesVertex(u32),
    /// The insertion would hide a vertex of the enclosing tetrahedron.
    HidesBound,
    /// A coordinate or weight is not finite.
    NotFinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Outside => write!(f, "point outside the triangulation's bounds"),
            Error::ReplacesVertex(v) => write!(f, "point coincides with vertex {v} and has a larger weight"),
            Error::HidesBound => write!(f, "the point's weight would hide the enclosing tetrahedron"),
            Error::NotFinite => write!(f, "coordinates and weights must be finite"),
        }
    }
}

impl std::error::Error for Error {}

/// What became of an inserted point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inserted {
    /// A new vertex.
    Vertex(u32),
    /// Redundant: the point (stored as this vertex index) is in no cell.
    Hidden(u32),
    /// The same position as this vertex, with no larger weight: not stored.
    Duplicate(u32),
}

/// The state of a vertex index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Vertex,
    Hidden,
}

#[derive(Clone, Debug)]
pub struct Triangulation {
    pub points: Vec<P3>,
    pub weights: Vec<f64>,
    pub state: Vec<State>,
    /// A cell incident to each vertex ([`NONE`] for hidden points).
    vcell: Vec<u32>,
    pub cells: Vec<[u32; 4]>,
    pub nbr: Vec<[u32; 4]>,
    pub gen: Vec<u32>,
    free: Vec<u32>,
    rng: Rng,
    last: u32,
    // scratch, kept between insertions
    stamp: Vec<u32>,
    epoch: u32,
    conflict: Vec<bool>,
    vstamp: Vec<u32>,
    scratch: Scratch,
}

/// Work lists of one insertion, kept to avoid allocating.
#[derive(Clone, Debug, Default)]
struct Scratch {
    region: Vec<u32>,
    boundary: Vec<(u32, u8, u32)>,
    facets: Vec<([u32; 4], u8, u32, usize)>,
    old: Vec<[u32; 4]>,
    reuse: Vec<u32>,
    created: Vec<u32>,
    /// (the facet's two vertices other than the new point, cell, facet index)
    links: Vec<(u64, u32, u8)>,
}

impl Triangulation {
    /// An empty triangulation for points in the box `lo`–`hi`.
    pub fn new(lo: P3, hi: P3) -> Triangulation {
        let c = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
        let r = (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt().max(1e-300) * 0.5;
        // the regular tetrahedron with corners c + s(±1, ±1, ±1) (even number of
        // minus signs) has inradius s/sqrt(3): it holds the ball of radius 10 r
        let s = 10.0 * r * 3f64.sqrt() * 1.01;
        let corners: [P3; 4] = [
            [c[0] + s, c[1] + s, c[2] + s],
            [c[0] + s, c[1] - s, c[2] - s],
            [c[0] - s, c[1] + s, c[2] - s],
            [c[0] - s, c[1] - s, c[2] + s],
        ];
        let mut t = Triangulation {
            points: corners.to_vec(),
            weights: vec![0.0; 4],
            state: vec![State::Vertex; 4],
            vcell: vec![0; 4],
            cells: vec![],
            nbr: vec![],
            gen: vec![],
            free: vec![],
            rng: Rng::new(SEED),
            last: 0,
            stamp: vec![],
            epoch: 0,
            conflict: vec![],
            vstamp: vec![0; 4],
            scratch: Scratch::default(),
        };
        let mut cell = [0u32, 1, 2, 3];
        if orient3d(&t.points[0], &t.points[1], &t.points[2], &t.points[3]) < 0 {
            cell.swap(0, 1);
        }
        t.cells.push(cell);
        t.nbr.push([NONE; 4]);
        t.gen.push(0);
        t.stamp.push(0);
        t.conflict.push(false);
        t
    }

    /// The number of vertex indices (the four bounding ones included).
    pub fn nvertices(&self) -> usize {
        self.points.len()
    }

    pub fn is_bound(&self, v: u32) -> bool {
        v < 4
    }

    pub fn is_alive(&self, c: u32) -> bool {
        self.cells[c as usize][0] != NONE
    }

    /// The live cells.
    pub fn cell_ids(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.cells.len() as u32).filter(|&c| self.is_alive(c))
    }

    pub fn ncells(&self) -> usize {
        self.cells.len() - self.free.len()
    }

    /// A cell incident to vertex `v`, if `v` is a vertex.
    pub fn vertex_cell(&self, v: u32) -> Option<u32> {
        let c = self.vcell[v as usize];
        (c != NONE).then_some(c)
    }

    fn pts(&self, c: u32) -> [&P3; 4] {
        self.cells[c as usize].map(|v| &self.points[v as usize])
    }

    fn ws(&self, c: u32) -> [f64; 4] {
        self.cells[c as usize].map(|v| self.weights[v as usize])
    }

    /// The orthocentre of cell `c` (its circumcentre for zero weights).
    pub fn orthocenter(&self, c: u32) -> P3 {
        orthocenter(self.pts(c), self.ws(c))
    }

    /// Whether the weighted point `(p, w)` is in conflict with cell `c`.
    pub fn in_conflict(&self, c: u32, p: &P3, w: f64) -> bool {
        let q = self.pts(c);
        let ww = self.ws(c);
        power_test([q[0], q[1], q[2], q[3], p], [ww[0], ww[1], ww[2], ww[3], w]) < 0
    }

    /// The cell holding `p` (any of them when `p` is on a facet), by a
    /// stochastic walk from `hint`.
    pub fn locate(&mut self, p: &P3, hint: Option<u32>) -> Result<u32, Error> {
        let mut c = hint.filter(|&h| (h as usize) < self.cells.len() && self.is_alive(h)).unwrap_or(self.last);
        if !self.is_alive(c) {
            c = self.cell_ids().next().expect("a triangulation has a cell");
        }
        let mut prev = NONE;
        let limit = 64 + 4 * self.cells.len();
        for _ in 0..limit {
            let start = (self.rng.next_u64() % 4) as usize;
            let mut moved = false;
            for k in 0..4 {
                let i = (start + k) % 4;
                let n = self.nbr[c as usize][i];
                if n == prev && n != NONE {
                    continue;
                }
                let mut q = self.pts(c);
                q[i] = p;
                if orient3d(q[0], q[1], q[2], q[3]) < 0 {
                    if n == NONE {
                        return Err(Error::Outside);
                    }
                    prev = c;
                    c = n;
                    moved = true;
                    break;
                }
            }
            if !moved {
                return Ok(c);
            }
        }
        // the walk did not settle (it cannot cycle for ever but may take long):
        // look at every cell
        for c in self.cell_ids() {
            let q = self.pts(c);
            if (0..4).all(|i| {
                let mut r = q;
                r[i] = p;
                orient3d(r[0], r[1], r[2], r[3]) >= 0
            }) {
                return Ok(c);
            }
        }
        Err(Error::Outside)
    }

    fn new_cell(&mut self, verts: [u32; 4], reuse: &mut Vec<u32>) -> u32 {
        let c = if let Some(c) = reuse.pop() {
            c
        } else if let Some(c) = self.free.pop() {
            c
        } else {
            self.cells.push([NONE; 4]);
            self.nbr.push([NONE; 4]);
            self.gen.push(0);
            self.stamp.push(0);
            self.conflict.push(false);
            (self.cells.len() - 1) as u32
        };
        self.cells[c as usize] = verts;
        self.nbr[c as usize] = [NONE; 4];
        c
    }

    /// Inserts the weighted point `(p, w)`.
    pub fn insert(&mut self, p: P3, w: f64, hint: Option<u32>) -> Result<Inserted, Error> {
        if !(p.iter().all(|x| x.is_finite()) && w.is_finite()) {
            return Err(Error::NotFinite);
        }
        let c0 = self.locate(&p, hint)?;
        // the same position as a vertex of the cell holding it
        for &v in &self.cells[c0 as usize] {
            if self.points[v as usize] == p {
                return if w <= self.weights[v as usize] {
                    Ok(Inserted::Duplicate(v))
                } else {
                    Err(Error::ReplacesVertex(v))
                };
            }
        }
        let id = self.points.len() as u32;
        if !self.in_conflict(c0, &p, w) {
            self.points.push(p);
            self.weights.push(w);
            self.state.push(State::Hidden);
            self.vcell.push(NONE);
            self.vstamp.push(0);
            return Ok(Inserted::Hidden(id));
        }

        // the conflict region, by a search from c0
        let mut sc = std::mem::take(&mut self.scratch);
        sc.region.clear();
        sc.boundary.clear();
        self.epoch = self.epoch.wrapping_add(1);
        let epoch = self.epoch;
        sc.region.push(c0);
        self.stamp[c0 as usize] = epoch;
        self.conflict[c0 as usize] = true;
        let mut k = 0;
        while k < sc.region.len() {
            let c = sc.region[k];
            k += 1;
            for i in 0..4u8 {
                let n = self.nbr[c as usize][i as usize];
                if n == NONE {
                    sc.boundary.push((c, i, NONE));
                    continue;
                }
                if self.stamp[n as usize] != epoch {
                    self.stamp[n as usize] = epoch;
                    let hit = self.in_conflict(n, &p, w);
                    self.conflict[n as usize] = hit;
                    if hit {
                        sc.region.push(n);
                    }
                }
                if !self.conflict[n as usize] {
                    sc.boundary.push((c, i, n));
                }
            }
        }
        self.points.push(p);
        self.weights.push(w);
        self.state.push(State::Vertex);
        self.vcell.push(NONE);
        self.vstamp.push(0);

        // the boundary facets' vertices, and where the outside cell points back,
        // read before any cell is reused (a reused slot number can reappear)
        sc.facets.clear();
        for &(c, i, n) in &sc.boundary {
            let back = if n == NONE {
                usize::MAX
            } else {
                self.nbr[n as usize].iter().position(|&x| x == c).expect("neighbours are mutual")
            };
            sc.facets.push((self.cells[c as usize], i, n, back));
        }
        sc.old.clear();
        sc.old.extend(sc.region.iter().map(|&c| self.cells[c as usize]));
        for &c in &sc.region {
            self.gen[c as usize] = self.gen[c as usize].wrapping_add(1);
        }
        // new cells: each boundary facet joined to p, in place of the vertex opposite it
        sc.reuse.clear();
        sc.reuse.extend(sc.region.iter().rev().copied());
        sc.created.clear();
        sc.links.clear();
        for &(verts, i, n, back) in &sc.facets {
            let mut v = verts;
            v[i as usize] = id;
            let nc = self.new_cell(v, &mut sc.reuse);
            self.nbr[nc as usize][i as usize] = n;
            if n != NONE {
                self.nbr[n as usize][back] = nc;
            }
            // the three facets through p, keyed by their other two vertices
            for j in 0..4u8 {
                if j == i {
                    continue;
                }
                let mut o = [0u32; 2];
                let mut m = 0;
                for (l, &x) in v.iter().enumerate() {
                    if l != i as usize && l != j as usize {
                        o[m] = x;
                        m += 1;
                    }
                }
                let key = ((o[0].min(o[1]) as u64) << 32) | o[0].max(o[1]) as u64;
                sc.links.push((key, nc, j));
            }
            sc.created.push(nc);
        }
        // each key occurs twice: sorting pairs the new cells across their facets
        sc.links.sort_unstable_by_key(|l| l.0);
        for pair in sc.links.chunks_exact(2) {
            debug_assert_eq!(pair[0].0, pair[1].0, "the new cells close up");
            let ((_, c1, j1), (_, c2, j2)) = (pair[0], pair[1]);
            self.nbr[c1 as usize][j1 as usize] = c2;
            self.nbr[c2 as usize][j2 as usize] = c1;
        }
        // cells of the region not reused are freed
        for &c in &sc.reuse {
            self.cells[c as usize] = [NONE; 4];
            self.free.push(c);
        }
        // vertices: each one of a new cell points to it; those of the region
        // that are in no new cell are hidden now
        for &nc in &sc.created {
            for &v in &self.cells[nc as usize] {
                self.vcell[v as usize] = nc;
                self.vstamp[v as usize] = epoch;
            }
        }
        let mut result = Ok(Inserted::Vertex(id));
        for verts in &sc.old {
            for &v in verts {
                if self.vstamp[v as usize] != epoch && self.state[v as usize] == State::Vertex {
                    if v < 4 {
                        result = Err(Error::HidesBound);
                    }
                    self.state[v as usize] = State::Hidden;
                    self.vcell[v as usize] = NONE;
                }
            }
        }
        self.last = sc.created[0];
        self.scratch = sc;
        result
    }

    /// The cells the last successful insertion created.
    pub fn created(&self) -> &[u32] {
        &self.scratch.created
    }

    /// The cells `(p, w)` is in conflict with, without inserting it (empty
    /// when it would be hidden).
    pub fn conflict_region(&mut self, p: &P3, w: f64, hint: Option<u32>) -> Result<Vec<u32>, Error> {
        let c0 = self.locate(p, hint)?;
        if !self.in_conflict(c0, p, w) {
            return Ok(vec![]);
        }
        self.epoch = self.epoch.wrapping_add(1);
        let epoch = self.epoch;
        let mut region = vec![c0];
        self.stamp[c0 as usize] = epoch;
        let mut k = 0;
        while k < region.len() {
            let c = region[k];
            k += 1;
            for i in 0..4 {
                let n = self.nbr[c as usize][i];
                if n == NONE || self.stamp[n as usize] == epoch {
                    continue;
                }
                self.stamp[n as usize] = epoch;
                if self.in_conflict(n, p, w) {
                    region.push(n);
                }
            }
        }
        Ok(region)
    }

    /// Inserts many points in a spatially coherent random order (BRIO along a
    /// Hilbert curve); returns what became of each, in the input order.
    pub fn insert_all(&mut self, points: &[P3], weights: Option<&[f64]>) -> Result<Vec<Inserted>, Error> {
        Ok(self.insert_all_with(points, weights, &mut |_| true)?.expect("never cancelled"))
    }

    /// [`insert_all`](Self::insert_all), calling `poll(inserted so far)` every
    /// 1024 points; `Ok(None)` when it returned false (the points inserted
    /// until then stay).
    pub fn insert_all_with(
        &mut self,
        points: &[P3],
        weights: Option<&[f64]>,
        poll: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Option<Vec<Inserted>>, Error> {
        let mut rng = Rng::new(SEED ^ points.len() as u64);
        let order = brio_order(points, &mut rng);
        let mut out = vec![Inserted::Duplicate(NONE); points.len()];
        let mut hint = None;
        for (k, i) in order.into_iter().enumerate() {
            if k % 1024 == 1023 && !poll(k) {
                return Ok(None);
            }
            let w = weights.map_or(0.0, |w| w[i]);
            let r = self.insert(points[i], w, hint)?;
            if let Inserted::Vertex(_) = r {
                hint = Some(self.last);
            }
            out[i] = r;
        }
        Ok(Some(out))
    }

    /// The vertex of cell `n` opposite its facet shared with `c`.
    pub fn mirror_vertex(&self, c: u32, i: usize) -> u32 {
        let n = self.nbr[c as usize][i];
        let j = self.nbr[n as usize].iter().position(|&x| x == c).expect("neighbours are mutual");
        self.cells[n as usize][j]
    }

    /// Checks the whole structure: mutual neighbours sharing their facet,
    /// positive orientations, every vertex in a cell, every hidden point
    /// redundant, and the regularity of every facet (the vertex across it is
    /// not in conflict). Slow: for tests.
    pub fn validate(&mut self) -> Result<(), String> {
        let ids: Vec<u32> = self.cell_ids().collect();
        let mut seen = vec![false; self.points.len()];
        for &c in &ids {
            let v = self.cells[c as usize];
            let q = self.pts(c);
            if orient3d(q[0], q[1], q[2], q[3]) <= 0 {
                return Err(format!("cell {c} {v:?} is not positively oriented"));
            }
            for &x in &v {
                seen[x as usize] = true;
                if self.state[x as usize] != State::Vertex {
                    return Err(format!("cell {c} uses hidden vertex {x}"));
                }
            }
            for i in 0..4 {
                let n = self.nbr[c as usize][i];
                if n == NONE {
                    if v.iter().enumerate().any(|(l, &x)| l != i && x >= 4) {
                        return Err(format!("cell {c} has no neighbour across an inner facet"));
                    }
                    continue;
                }
                if !self.is_alive(n) {
                    return Err(format!("cell {c} has the dead neighbour {n}"));
                }
                let Some(j) = self.nbr[n as usize].iter().position(|&x| x == c) else {
                    return Err(format!("cells {c} and {n} are not mutual neighbours"));
                };
                let mut f1: Vec<u32> = (0..4).filter(|&l| l != i).map(|l| v[l]).collect();
                let mut f2: Vec<u32> = (0..4).filter(|&l| l != j).map(|l| self.cells[n as usize][l]).collect();
                f1.sort();
                f2.sort();
                if f1 != f2 {
                    return Err(format!("cells {c} and {n} do not share their facet"));
                }
                let m = self.cells[n as usize][j];
                let (pm, wm) = (self.points[m as usize], self.weights[m as usize]);
                if self.in_conflict(c, &pm, wm) {
                    return Err(format!("facet {i} of cell {c} is not regular: vertex {m} is in conflict"));
                }
            }
        }
        for v in 0..self.points.len() {
            match self.state[v] {
                State::Vertex if !seen[v] => return Err(format!("vertex {v} is in no cell")),
                State::Vertex => {
                    let c = self.vcell[v];
                    if c == NONE || !self.is_alive(c) || !self.cells[c as usize].contains(&(v as u32)) {
                        return Err(format!("vertex {v} has a wrong incident cell"));
                    }
                }
                State::Hidden => {
                    let p = self.points[v];
                    let c = self.locate(&p, None).map_err(|e| e.to_string())?;
                    if self.in_conflict(c, &p, self.weights[v]) {
                        return Err(format!("hidden point {v} is in conflict with cell {c}"));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng_points(n: usize, seed: u64) -> Vec<P3> {
        let mut r = Rng::new(seed);
        (0..n).map(|_| [0, 1, 2].map(|_| (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64)).collect()
    }

    fn volume(t: &Triangulation) -> f64 {
        t.cell_ids()
            .map(|c| {
                let q = t.pts(c);
                let d = |a: &P3, b: &P3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                let (u, v, w) = (d(q[1], q[0]), d(q[2], q[0]), d(q[3], q[0]));
                (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0])) / 6.0
            })
            .sum()
    }

    /// V - E + F - C = 1 for a triangulated ball.
    fn euler(t: &Triangulation) -> i64 {
        let mut edges = std::collections::BTreeSet::new();
        let mut faces = std::collections::BTreeSet::new();
        let mut verts = std::collections::BTreeSet::new();
        let mut ncell = 0i64;
        for c in t.cell_ids() {
            ncell += 1;
            let v = t.cells[c as usize];
            for a in 0..4 {
                verts.insert(v[a]);
                for b in a + 1..4 {
                    edges.insert((v[a].min(v[b]), v[a].max(v[b])));
                    for d in b + 1..4 {
                        let mut f = [v[a], v[b], v[d]];
                        f.sort();
                        faces.insert(f);
                    }
                }
            }
        }
        verts.len() as i64 - edges.len() as i64 + faces.len() as i64 - ncell
    }

    fn bounds_volume(t: &Triangulation) -> f64 {
        let q: Vec<&P3> = (0..4).map(|i| &t.points[i]).collect();
        let d = |a: &P3, b: &P3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let (u, v, w) = (d(q[1], q[0]), d(q[2], q[0]), d(q[3], q[0]));
        ((u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0])) / 6.0).abs()
    }

    fn check(t: &mut Triangulation) {
        t.validate().unwrap();
        assert_eq!(euler(t), 1);
        let (v, b) = (volume(t), bounds_volume(t));
        assert!((v - b).abs() <= 1e-9 * b, "volume {v} != {b}");
    }

    #[test]
    fn random_points() {
        let pts = rng_points(2000, 3);
        let mut t = Triangulation::new([0.0; 3], [1.0; 3]);
        let r = t.insert_all(&pts, None).unwrap();
        assert!(r.iter().all(|x| matches!(x, Inserted::Vertex(_))));
        check(&mut t);
    }

    #[test]
    fn lattice_is_degenerate_everywhere() {
        // 8 x 8 x 8 grid: every cube is co-spherical, many points coplanar
        let mut pts = Vec::new();
        for i in 0..8 {
            for j in 0..8 {
                for k in 0..8 {
                    pts.push([i as f64, j as f64, k as f64]);
                }
            }
        }
        let mut t = Triangulation::new([0.0; 3], [7.0; 3]);
        let r = t.insert_all(&pts, None).unwrap();
        assert!(r.iter().all(|x| matches!(x, Inserted::Vertex(_))));
        check(&mut t);
        // the cells inside the grid fill it: 343 unit cubes
        let inner: f64 = t
            .cell_ids()
            .filter(|&c| t.cells[c as usize].iter().all(|&v| v >= 4))
            .map(|c| {
                let q = t.pts(c);
                let d = |a: &P3, b: &P3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                let (u, v, w) = (d(q[1], q[0]), d(q[2], q[0]), d(q[3], q[0]));
                (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0])) / 6.0
            })
            .sum();
        assert!((inner - 343.0).abs() < 1e-9, "{inner}");
    }

    #[test]
    fn the_lattice_triangulation_does_not_depend_on_the_order() {
        let mut pts = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    pts.push([i as f64, j as f64, k as f64]);
                }
            }
        }
        let cells = |pts: &[P3]| {
            let mut t = Triangulation::new([0.0; 3], [3.0; 3]);
            for p in pts {
                t.insert(*p, 0.0, None).unwrap();
            }
            t.validate().unwrap();
            let mut out: Vec<[[u64; 3]; 4]> = t
                .cell_ids()
                .filter(|&c| t.cells[c as usize].iter().all(|&v| v >= 4))
                .map(|c| {
                    let mut v = t.cells[c as usize].map(|v| t.points[v as usize].map(|x| x as u64));
                    v.sort();
                    v
                })
                .collect();
            out.sort();
            out
        };
        let a = cells(&pts);
        let mut rev = pts.clone();
        rev.reverse();
        assert_eq!(a, cells(&rev), "the perturbation makes the triangulation unique");
    }

    #[test]
    fn points_on_a_sphere() {
        let mut pts = Vec::new();
        let n = 400;
        for i in 0..n {
            // Fibonacci sphere
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let a = i as f64 * 2.399_963_229_728_653;
            pts.push([r * a.cos(), r * a.sin(), z]);
        }
        pts.push([0.0, 0.0, 0.0]);
        let mut t = Triangulation::new([-1.0; 3], [1.0; 3]);
        t.insert_all(&pts, None).unwrap();
        check(&mut t);
    }

    #[test]
    fn duplicates_and_hidden_points() {
        let pts = rng_points(300, 5);
        let mut t = Triangulation::new([0.0; 3], [1.0; 3]);
        t.insert_all(&pts, None).unwrap();
        // the same points again: duplicates
        for p in &pts {
            assert!(matches!(t.insert(*p, 0.0, None).unwrap(), Inserted::Duplicate(_)));
        }
        // a point with negative weight next to a vertex is hidden
        let q = [pts[0][0] + 1e-6, pts[0][1], pts[0][2]];
        assert!(matches!(t.insert(q, -1e-3, None).unwrap(), Inserted::Hidden(_)));
        // a heavy point hides its neighbours
        let before = t.state.iter().filter(|s| **s == State::Hidden).count();
        assert!(matches!(t.insert([0.5, 0.5, 0.5], 0.02, None).unwrap(), Inserted::Vertex(_)));
        let after = t.state.iter().filter(|s| **s == State::Hidden).count();
        assert!(after > before, "the heavy point hides some vertices");
        check(&mut t);
        assert_eq!(t.insert([0.5, 0.5, 0.5], 0.03, None), Err(Error::ReplacesVertex(t.nvertices() as u32 - 1)));
        assert_eq!(t.insert([1e9, 0.0, 0.0], 0.0, None), Err(Error::Outside));
        assert_eq!(t.insert([f64::NAN, 0.0, 0.0], 0.0, None), Err(Error::NotFinite));
    }

    #[test]
    fn weighted_points() {
        // protecting balls along a segment, then points around them
        let mut t = Triangulation::new([-1.0; 3], [1.0; 3]);
        for i in 0..21 {
            let x = -1.0 + 0.1 * i as f64;
            t.insert([x, 0.0, 0.0], 0.06f64.powi(2), None).unwrap();
        }
        let pts: Vec<P3> = rng_points(500, 9).iter().map(|p| [2.0 * p[0] - 1.0, 2.0 * p[1] - 1.0, 2.0 * p[2] - 1.0]).collect();
        let ws: Vec<f64> = (0..pts.len()).map(|i| (i % 5) as f64 * 1e-4).collect();
        t.insert_all(&pts, Some(&ws)).unwrap();
        check(&mut t);
        // consecutive ball centres stay joined by an edge
        let mut has_edge = vec![false; 20];
        for c in t.cell_ids() {
            let v = t.cells[c as usize];
            for a in 0..4 {
                for b in 0..4 {
                    let (x, y) = (v[a] as usize, v[b] as usize);
                    if (4..25).contains(&x) && y == x + 1 {
                        has_edge[x - 4] = true;
                    }
                }
            }
        }
        assert!(has_edge.iter().all(|&e| e), "{has_edge:?}");
    }

    #[test]
    fn deterministic() {
        let pts = rng_points(3000, 11);
        let build = || {
            let mut t = Triangulation::new([0.0; 3], [1.0; 3]);
            t.insert_all(&pts, None).unwrap();
            (t.cells.clone(), t.nbr.clone())
        };
        assert_eq!(build(), build());
    }
}
