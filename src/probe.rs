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
/// geometry map; one step is exact on affine simplices), if it converges.
fn invert(mesh: &Mesh, e: usize, x: &[f64; 3]) -> Option<[f64; 3]> {
    let cell = mesh.cell;
    let dim = mesh.gdim;
    let geo = mesh.geometry();
    let nn = geo.nn;
    let nodes: Vec<[f64; 3]> = geo.element_nodes(e).iter().map(|&v| geo.node(v)).collect();
    let (mut vals, mut grads) = (vec![0.0; nn], vec![[0.0; 3]; nn]);
    let mut xi = cell.entity_centroid(3, 0);
    let scale = nodes.iter().flat_map(|p| p[..dim].iter().map(|c| c.abs())).fold(0.0f64, f64::max).max(1e-300);
    for _ in 0..40 {
        crate::geometry::shape(mesh, &xi, &mut vals, &mut grads);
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
        if step < 1e-14 || res <= 1e-15 * scale {
            return Some(xi);
        }
    }
    None
}

/// The element containing each point and the reference coordinates of the
/// point in it (meshes with `gdim == tdim`). Elements are searched through
/// a uniform grid of their bounding boxes, in increasing index; the first
/// element that contains the point (to a tolerance) is taken.
pub fn locate(mesh: &Mesh, pts: &[[f64; 3]]) -> Result<Vec<(usize, [f64; 3])>, String> {
    let (gdim, tdim) = (mesh.gdim, mesh.tdim());
    if gdim != tdim {
        return Err("points can only be located in meshes whose cells have the dimension of the space".into());
    }
    let ne = mesh.nelems();
    let geo = mesh.geometry();
    // element bounding boxes, widened a little (curved cells can bulge
    // beyond their nodes)
    let mut boxes = Vec::with_capacity(ne);
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for e in 0..ne {
        let (mut a, mut b) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &v in geo.element_nodes(e) {
            let p = geo.node(v);
            for d in 0..gdim {
                a[d] = a[d].min(p[d]);
                b[d] = b[d].max(p[d]);
            }
        }
        let w = (0..gdim).map(|d| b[d] - a[d]).fold(0.0f64, f64::max);
        for d in 0..gdim {
            a[d] -= 0.1 * w + 1e-12;
            b[d] += 0.1 * w + 1e-12;
            lo[d] = lo[d].min(a[d]);
            hi[d] = hi[d].max(b[d]);
        }
        boxes.push((a, b));
    }
    let n = ((ne as f64).powf(1.0 / gdim as f64).ceil() as usize).max(1);
    let cell_of = |x: f64, d: usize| -> usize {
        let t = (x - lo[d]) / (hi[d] - lo[d]).max(1e-300);
        ((t * n as f64).floor().max(0.0) as usize).min(n - 1)
    };
    let ncells = n.pow(gdim as u32);
    let mut bins: Vec<Vec<usize>> = vec![vec![]; ncells];
    for (e, (a, b)) in boxes.iter().enumerate() {
        let (mut i0, mut i1) = ([0usize; 3], [0usize; 3]);
        for d in 0..gdim {
            i0[d] = cell_of(a[d], d);
            i1[d] = cell_of(b[d], d);
        }
        for i in i0[0]..=i1[0] {
            for j in i0[1]..=i1[1] {
                for k in i0[2]..=i1[2] {
                    bins[index(gdim, n, [i, j, k])].push(e);
                }
            }
        }
    }
    let simplex = mesh.cell.is_simplex();
    let mut out = Vec::with_capacity(pts.len());
    for x in pts {
        let outside = (0..gdim).any(|d| x[d] < lo[d] || x[d] > hi[d]);
        let found = if outside {
            None
        } else {
            let mut ix = [0usize; 3];
            for d in 0..gdim {
                ix[d] = cell_of(x[d], d);
            }
            bins[index(gdim, n, ix)].iter().find_map(|&e| {
                let (a, b) = &boxes[e];
                if (0..gdim).any(|d| x[d] < a[d] || x[d] > b[d]) {
                    return None;
                }
                invert(mesh, e, x).filter(|xi| inside(simplex, tdim, xi, TOL)).map(|xi| (e, xi))
            })
        };
        match found {
            Some(f) => out.push(f),
            None => return Err(format!("the point {:?} is outside of the mesh", &x[..gdim])),
        }
    }
    Ok(out)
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
    if let Some(c) = elem.comps.iter().find(|c| c.map() != MapKind::Identity) {
        return Err(format!("the {:?} map is not implemented yet", c.map()));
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
    for (p, (e, xi)) in loc.iter().enumerate() {
        for (c, t) in elem.comps.iter().zip(tabs.iter_mut()) {
            g.resize(c.scalar.nbfun(), [0.0; 3]);
            c.scalar.eval(xi, t, &mut g);
        }
        let ed = &basis.dofs.element_dofs[e * nb..(e + 1) * nb];
        for (j, ld) in elem.local.iter().enumerate() {
            rows.push((offset[ld.comp] + ld.k) * np + p);
            cols.push(ed[j]);
            vals.push(tabs[ld.comp][ld.s]);
        }
    }
    Ok((ncomp * np, rows, cols, vals))
}
