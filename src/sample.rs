//! Sampling of DOF vectors at reference points of every element, for
//! visualization (`skfemx.visuals.data.sample`).

use crate::assemble::Basis;
use crate::mesh::det3;

pub struct Sampled {
    /// `(nel * nloc, dim)` physical points, element by element
    pub points: Vec<f64>,
    /// `(ncomp, nel * nloc)` values of every scalar component
    pub values: Vec<f64>,
    /// `(ncomp, dim, nel * nloc)` physical gradients (if requested)
    pub grads: Vec<f64>,
    pub ncomp: usize,
}

fn invert(j: &[[f64; 3]; 3], dim: usize) -> [[f64; 3]; 3] {
    let mut inv = [[0.0; 3]; 3];
    if dim == 2 {
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        inv[0][0] = j[1][1] / det;
        inv[0][1] = -j[0][1] / det;
        inv[1][0] = -j[1][0] / det;
        inv[1][1] = j[0][0] / det;
    } else {
        let det = det3(j);
        for a in 0..3 {
            for b in 0..3 {
                let (a1, a2) = ((b + 1) % 3, (b + 2) % 3);
                let (b1, b2) = ((a + 1) % 3, (a + 2) % 3);
                inv[a][b] = (j[a1][b1] * j[a2][b2] - j[a1][b2] * j[a2][b1]) / det;
            }
        }
    }
    inv
}

/// Points (and, with `x`, field values) at the reference points `xi` of the
/// elements `elems`.
pub fn sample(basis: &Basis, x: Option<&[f64]>, xi: &[[f64; 3]], elems: &[usize], grads: bool) -> Result<Sampled, String> {
    let mesh = &basis.mesh;
    let elem = &basis.elem;
    let dim = mesh.dim;
    let nloc = xi.len();
    let nel = elems.len();
    let npts = nel * nloc;
    if let Some(x) = x {
        if x.len() != basis.dofs.n {
            return Err(format!("the DOF vector has {} entries but the basis has {} DOFs", x.len(), basis.dofs.n));
        }
    }
    if elems.iter().any(|&e| e >= mesh.nelems()) {
        return Err("element index out of range".into());
    }
    // geometry tabulated at the reference points
    let nvc = mesh.nvc();
    let mut gv = vec![vec![0.0; nvc]; nloc];
    let mut gg = vec![vec![[0.0; 3]; nvc]; nloc];
    for q in 0..nloc {
        mesh.cell.geom_basis(&xi[q], &mut gv[q], &mut gg[q]);
    }
    let affine = mesh.cell.is_simplex();
    let mut points = vec![0.0; npts * dim];
    for (ie, &e) in elems.iter().enumerate() {
        let tv = mesh.cell_vertices(e);
        for q in 0..nloc {
            let out = &mut points[(ie * nloc + q) * dim..(ie * nloc + q + 1) * dim];
            if affine {
                // p0 + A xi, as scikit-fem's affine mapping
                for d in 0..dim {
                    let p0 = mesh.p[tv[0] * dim + d];
                    let mut s = 0.0;
                    for k in 0..dim {
                        s += (mesh.p[tv[k + 1] * dim + d] - p0) * xi[q][k];
                    }
                    out[d] = s + p0;
                }
            } else {
                for (i, &v) in tv.iter().enumerate() {
                    for d in 0..dim {
                        out[d] += mesh.p[v * dim + d] * gv[q][i];
                    }
                }
            }
        }
    }
    // components: one per scalar of each (vector) element component
    let mut offset = vec![];
    let mut ncomp = 0;
    for c in &elem.comps {
        offset.push(ncomp);
        ncomp += if c.vector { c.vdim } else { 1 };
    }
    let Some(x) = x else {
        return Ok(Sampled { points, values: vec![], grads: vec![], ncomp });
    };
    // scalar bases tabulated at the reference points
    let tabs: Vec<(Vec<f64>, Vec<[f64; 3]>)> = elem
        .comps
        .iter()
        .map(|c| {
            let nb = c.scalar.nbfun();
            let mut v = vec![0.0; nloc * nb];
            let mut g = vec![[0.0; 3]; nloc * nb];
            for q in 0..nloc {
                c.scalar.eval(&xi[q], &mut v[q * nb..(q + 1) * nb], &mut g[q * nb..(q + 1) * nb]);
            }
            (v, g)
        })
        .collect();
    let mut values = vec![0.0; ncomp * npts];
    let mut gout = if grads { vec![0.0; ncomp * dim * npts] } else { vec![] };
    let nb = elem.nbfun();
    for (ie, &e) in elems.iter().enumerate() {
        let ed = &basis.dofs.element_dofs[e * nb..(e + 1) * nb];
        let tv = mesh.cell_vertices(e);
        for q in 0..nloc {
            let pt = ie * nloc + q;
            let inv = if grads {
                let mut j = [[0.0; 3]; 3];
                for (i, &v) in tv.iter().enumerate() {
                    for d in 0..dim {
                        for k in 0..dim {
                            j[d][k] += mesh.p[v * dim + d] * gg[q][i][k];
                        }
                    }
                }
                invert(&j, dim)
            } else {
                [[0.0; 3]; 3]
            };
            for (jl, ld) in elem.local.iter().enumerate() {
                let c = &elem.comps[ld.comp];
                let snb = c.scalar.nbfun();
                let (tv_, tg) = &tabs[ld.comp];
                let comp = offset[ld.comp] + ld.k;
                let coef = x[ed[jl]];
                values[comp * npts + pt] += coef * tv_[q * snb + ld.s];
                if grads {
                    let g = tg[q * snb + ld.s];
                    for d in 0..dim {
                        // physical gradient: J^{-T} reference gradient
                        let mut s = 0.0;
                        for k in 0..dim {
                            s += inv[k][d] * g[k];
                        }
                        gout[(comp * dim + d) * npts + pt] += coef * s;
                    }
                }
            }
        }
    }
    Ok(Sampled { points, values, grads: gout, ncomp })
}

/// scikit-fem's `_weld`: index of the unique point for each point, after
/// quantizing to 20 bits per coordinate relative to the bounding box.
pub fn weld(points: &[f64], gdim: usize) -> Vec<i64> {
    let n = if gdim == 0 { 0 } else { points.len() / gdim };
    if n == 0 {
        return vec![];
    }
    let mut lo = vec![f64::INFINITY; gdim];
    let mut hi = vec![f64::NEG_INFINITY; gdim];
    for i in 0..n {
        for d in 0..gdim {
            lo[d] = lo[d].min(points[i * gdim + d]);
            hi[d] = hi[d].max(points[i * gdim + d]);
        }
    }
    let mut span = (0..gdim).map(|d| hi[d] - lo[d]).fold(f64::NEG_INFINITY, f64::max);
    if span == 0.0 {
        span = 1.0;
    }
    let scale = (1u64 << 20) as f64 - 1.0;
    let keys: Vec<i64> = (0..n)
        .map(|i| {
            let mut key = 0i64;
            for d in 0..gdim {
                let q = ((points[i * gdim + d] - lo[d]) / span * scale).round_ties_even() as i64;
                key = if d == 0 { q } else { (key << 21) | q };
            }
            key
        })
        .collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    sorted.dedup();
    keys.iter().map(|k| sorted.binary_search(k).unwrap() as i64).collect()
}
