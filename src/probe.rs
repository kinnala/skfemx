//! Point location and point evaluation of bases (scikit-fem's
//! `CellBasis.probes`).

use crate::assemble::Basis;
use crate::element::MapKind;
use crate::mesh::Mesh;

/// Tolerance of the reference-cell inclusion test.
const TOL: f64 = 1e-10;

/// Is `xi` in the reference cell (with tolerance `tol`)?
fn inside(simplex: bool, tdim: usize, xi: &[f64; 3], tol: f64) -> bool {
    if simplex {
        xi[..tdim].iter().all(|&c| c >= -tol) && xi[..tdim].iter().sum::<f64>() <= 1.0 + tol
    } else {
        xi[..tdim].iter().all(|&c| c >= -tol && c <= 1.0 + tol)
    }
}

/// The reference point of `x` in element `e` (Newton's method on the
/// geometry map; on straight-sided simplices one step, which is exact), if
/// it converges. No allocation: the geometry element has at most 27 nodes.
fn invert(mesh: &Mesh, e: usize, x: &[f64; 3]) -> Option<[f64; 3]> {
    let cell = mesh.cell;
    let dim = mesh.gdim;
    let geo = mesh.geometry();
    let nn = geo.nn;
    let mut nodes = [[0.0f64; 3]; 27];
    for (i, &v) in geo.element_nodes(e).iter().enumerate() {
        nodes[i] = geo.node(v);
    }
    let nodes = &nodes[..nn];
    let (mut vals, mut grads) = ([0.0f64; 27], [[0.0f64; 3]; 27]);
    let mut xi = cell.entity_centroid(3, 0);
    let affine = mesh.affine();
    let scale = nodes.iter().flat_map(|p| p[..dim].iter().map(|c| c.abs())).fold(0.0f64, f64::max).max(1e-300);
    for _ in 0..40 {
        crate::geometry::shape(mesh, &xi, &mut vals[..nn], &mut grads[..nn]);
        let mut r = [0.0; 3];
        let mut j = [[0.0; 3]; 3];
        for i in 0..nn {
            for a in 0..dim {
                r[a] += vals[i] * nodes[i][a];
                for b in 0..dim {
                    j[a][b] += nodes[i][a] * grads[i][b];
                }
            }
        }
        for a in 0..dim {
            r[a] = x[a] - r[a];
        }
        let (det, inv) = crate::geometry::square_inverse(&j, dim);
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let mut step = 0.0f64;
        for b in 0..dim {
            let d: f64 = (0..dim).map(|a| inv[b][a] * r[a]).sum();
            xi[b] += d;
            step = step.max(d.abs());
        }
        if xi.iter().any(|c| !c.is_finite() || c.abs() > 1e3) {
            return None;
        }
        let res = (0..dim).map(|a| r[a].abs()).fold(0.0f64, f64::max);
        if affine || step < 1e-14 || res <= 1e-15 * scale {
            return Some(xi);
        }
    }
    None
}

/// Bounding boxes of the elements (of all geometry nodes). Linear cells lie
/// in the box of their vertices: the box is widened for rounding only.
/// Curved cells can bulge beyond their nodes: their boxes are widened by a
/// tenth of their size.
fn element_boxes(mesh: &Mesh) -> Vec<([f64; 3], [f64; 3])> {
    let gdim = mesh.gdim;
    let geo = mesh.geometry();
    let curved = mesh.quadratic.is_some();
    (0..mesh.nelems())
        .map(|e| {
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            for d in 0..gdim {
                a[d] = f64::INFINITY;
                b[d] = f64::NEG_INFINITY;
            }
            for &v in geo.element_nodes(e) {
                let p = geo.node(v);
                for d in 0..gdim {
                    a[d] = a[d].min(p[d]);
                    b[d] = b[d].max(p[d]);
                }
            }
            let w = (0..gdim).map(|d| b[d] - a[d]).fold(0.0f64, f64::max);
            let m = if curved { 0.1 * w } else { 1e-9 * w };
            for d in 0..gdim {
                let pad = m + 1e-12 * a[d].abs().max(b[d].abs()) + 1e-300;
                a[d] -= pad;
                b[d] += pad;
            }
            (a, b)
        })
        .collect()
}

#[inline]
fn in_box(x: &[f64; 3], bx: &([f64; 3], [f64; 3]), dim: usize) -> bool {
    (0..dim).all(|d| x[d] >= bx.0[d] && x[d] <= bx.1[d])
}

/// A uniform grid of the element bounding boxes (about one grid cell per
/// element), built on first use and kept on the mesh (`Mesh::locator`).
///
/// A bounding-volume hierarchy was measured against the grid: it was faster
/// only for points clustered in the fine part of strongly graded meshes
/// (by 25-40 %), and slower to build (2x in 2D) and to query on the other
/// meshes and point sets (up to 2x).
#[derive(Debug)]
pub struct Locator {
    boxes: Vec<([f64; 3], [f64; 3])>,
    lo: [f64; 3],
    hi: [f64; 3],
    /// grid cells per axis
    n: usize,
    /// elements of grid cell `c`: `items[start[c]..start[c + 1]]`, increasing
    start: Vec<usize>,
    items: Vec<u32>,
}

impl Locator {
    pub fn new(mesh: &Mesh) -> Locator {
        let gdim = mesh.gdim;
        let ne = mesh.nelems();
        let boxes = element_boxes(mesh);
        let (mut lo, mut hi) = ([0.0; 3], [0.0; 3]);
        for d in 0..gdim {
            lo[d] = f64::INFINITY;
            hi[d] = f64::NEG_INFINITY;
        }
        for (a, b) in &boxes {
            for d in 0..gdim {
                lo[d] = lo[d].min(a[d]);
                hi[d] = hi[d].max(b[d]);
            }
        }
        let n = ((ne as f64).powf(1.0 / gdim as f64).ceil() as usize).max(1);
        let mut loc = Locator { boxes, lo, hi, n, start: vec![], items: vec![] };
        // two passes: count, then fill (elements in increasing index)
        let ncells = n.pow(gdim as u32);
        let mut start = vec![0usize; ncells + 1];
        for b in &loc.boxes {
            loc.cells_of(b, gdim, |c| start[c + 1] += 1);
        }
        for c in 0..ncells {
            start[c + 1] += start[c];
        }
        let mut items = vec![0u32; start[ncells]];
        let mut fill = start.clone();
        for (e, b) in loc.boxes.iter().enumerate() {
            loc.cells_of(b, gdim, |c| {
                items[fill[c]] = e as u32;
                fill[c] += 1;
            });
        }
        loc.start = start;
        loc.items = items;
        loc
    }

    #[inline]
    fn cell_of(&self, x: f64, d: usize) -> usize {
        let t = (x - self.lo[d]) / (self.hi[d] - self.lo[d]).max(1e-300);
        ((t * self.n as f64).floor().max(0.0) as usize).min(self.n - 1)
    }

    /// Call `f` with every grid cell that the box overlaps.
    fn cells_of(&self, b: &([f64; 3], [f64; 3]), gdim: usize, mut f: impl FnMut(usize)) {
        let (mut i0, mut i1) = ([0usize; 3], [0usize; 3]);
        for d in 0..gdim {
            i0[d] = self.cell_of(b.0[d], d);
            i1[d] = self.cell_of(b.1[d], d);
        }
        for i in i0[0]..=i1[0] {
            for j in i0[1]..=i1[1] {
                for k in i0[2]..=i1[2] {
                    f(index(gdim, self.n, [i, j, k]));
                }
            }
        }
    }

    /// The first element (in increasing index) containing `x`, and the
    /// reference coordinates of `x` in it.
    fn find(&self, mesh: &Mesh, x: &[f64; 3]) -> Option<(usize, [f64; 3])> {
        let (gdim, tdim) = (mesh.gdim, mesh.tdim());
        if (0..gdim).any(|d| x[d] < self.lo[d] || x[d] > self.hi[d]) {
            return None;
        }
        let mut ix = [0usize; 3];
        for d in 0..gdim {
            ix[d] = self.cell_of(x[d], d);
        }
        let c = index(gdim, self.n, ix);
        let simplex = mesh.cell.is_simplex();
        self.items[self.start[c]..self.start[c + 1]].iter().find_map(|&e| {
            let e = e as usize;
            if !in_box(x, &self.boxes[e], gdim) {
                return None;
            }
            invert(mesh, e, x).filter(|xi| inside(simplex, tdim, xi, TOL)).map(|xi| (e, xi))
        })
    }
}

/// The element containing each point and the reference coordinates of the
/// point in it (meshes with `gdim == tdim`), through the mesh's cached
/// [`Locator`]: the first element in increasing index that contains the
/// point (to a tolerance).
pub fn locate(mesh: &Mesh, pts: &[[f64; 3]]) -> Result<Vec<(usize, [f64; 3])>, String> {
    let gdim = mesh.gdim;
    if gdim != mesh.tdim() {
        return Err("points can only be located in meshes whose cells have the dimension of the space".into());
    }
    let loc = mesh.locator();
    pts.iter()
        .map(|x| loc.find(mesh, x).ok_or_else(|| format!("the point {:?} is outside of the mesh", &x[..gdim])))
        .collect()
}

/// Linear index of a grid cell (`gdim` used indices).
fn index(gdim: usize, n: usize, ix: [usize; 3]) -> usize {
    match gdim {
        1 => ix[0],
        2 => ix[0] * n + ix[1],
        _ => (ix[0] * n + ix[1]) * n + ix[2],
    }
}

/// A sparse matrix as `(nrows, rows, cols, values)`.
pub type Triplets = (usize, Vec<usize>, Vec<usize>, Vec<f64>);

/// The matrix of the values of the basis functions at the points:
/// `(rows, cols, values)` of a `(ncomp * npts, N)` matrix, row `c * npts +
/// p` for scalar component `c` (the vector components of each element
/// component in turn), as scikit-fem's `CellBasis.probes`.
pub fn probes(basis: &Basis, pts: &[[f64; 3]]) -> Result<Triplets, String> {
    let mesh = &basis.mesh;
    let elem = &basis.elem;
    if let Some(c) = elem.comps.iter().find(|c| !matches!(c.map(), MapKind::Identity | MapKind::ContravariantPiola | MapKind::CovariantPiola)) {
        return Err(format!("the {:?} map is not implemented yet", c.map()));
    }
    if elem.comps.iter().any(|c| c.piola) && mesh.gdim != mesh.tdim() {
        return Err("H(div)/H(curl) elements on curves and surfaces embedded in a higher dimension are not supported".into());
    }
    let loc = locate(mesh, pts)?;
    let np = pts.len();
    let mut offset = vec![];
    let mut ncomp = 0;
    for c in &elem.comps {
        offset.push(ncomp);
        ncomp += if c.vector { c.vdim } else { 1 };
    }
    let nb = elem.nbfun();
    let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
    let mut tabs: Vec<Vec<f64>> = elem.comps.iter().map(|c| vec![0.0; c.scalar.nbfun()]).collect();
    let mut g = vec![];
    // columns of the values of each local basis function: one for scalar
    // components, the vector components of Piola components
    let w = elem.comps.iter().map(|c| if c.piola { c.vdim } else { 1 }).max().unwrap_or(1);
    let any_piola = elem.comps.iter().any(|c| c.piola);
    let mut pv: Vec<Vec<f64>> = vec![vec![]; elem.comps.len()];
    let mut geom = crate::geometry::Geom::default();
    for (p, (e, xi)) in loc.iter().enumerate() {
        for (c, t) in elem.comps.iter().zip(tabs.iter_mut()) {
            if c.piola {
                continue;
            }
            g.resize(c.scalar.nbfun(), [0.0; 3]);
            c.scalar.eval(xi, t, &mut g);
        }
        if any_piola {
            use crate::geometry::{compute, GeoTab, Needs, QTable};
            let tab = QTable::cell(vec![*xi], vec![1.0]);
            let gt = GeoTab::new(mesh, &[*xi], false);
            compute(mesh, 1, |_| (*e, crate::mesh::NONE), &[tab], &[gt], Needs { full: true, ..Default::default() }, &mut geom);
            for (ci, c) in elem.comps.iter().enumerate() {
                if !c.piola {
                    continue;
                }
                let (ns, vd) = (c.scalar.nbfun(), c.vdim);
                let (mut rv, mut rj) = (vec![0.0; ns * vd], vec![[0.0; 3]; ns * vd]);
                c.scalar.tabulate_vec(std::slice::from_ref(xi), &mut rv, &mut rj);
                crate::geometry::piola_forward(c.map(), &geom, 1, 1, ns, vd, |_| &rv, |_| &rj, [true, false, false, false, false, false, false, false], &mut pv[ci]);
            }
        }
        let ed = &basis.dofs.element_dofs[e * nb..(e + 1) * nb];
        // the values of the (transformed) basis functions of the element
        let mut v = vec![0.0; nb * w];
        for (j, ld) in elem.local.iter().enumerate() {
            let c = &elem.comps[ld.comp];
            if c.piola {
                for k in 0..c.vdim {
                    v[j * w + k] = pv[ld.comp][(ld.s * c.vdim + k) * crate::geometry::PIOLA_SLOTS];
                }
            } else {
                v[j * w] = tabs[ld.comp][ld.s];
            }
        }
        elem.transform_rows(mesh, *e, &mut v, w);
        for (j, ld) in elem.local.iter().enumerate() {
            let c = &elem.comps[ld.comp];
            if c.piola {
                for k in 0..c.vdim {
                    rows.push((offset[ld.comp] + k) * np + p);
                    cols.push(ed[j]);
                    vals.push(v[j * w + k]);
                }
            } else {
                rows.push((offset[ld.comp] + ld.k) * np + p);
                cols.push(ed[j]);
                vals.push(v[j * w]);
            }
        }
    }
    Ok((ncomp * np, rows, cols, vals))
}
