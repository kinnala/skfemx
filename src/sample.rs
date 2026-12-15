//! Sampling of DOF vectors at reference points of every element, for
//! visualization (`skfemx.visuals.data.sample`).

use crate::assemble::Basis;
use crate::geometry::{affine_point, compute, push_forward, GeoTab, Geom, Needs, QTable};
use crate::mesh::NONE;

pub struct Sampled {
    /// `(nel * nloc, gdim)` physical points, element by element
    pub points: Vec<f64>,
    /// `(ncomp, nel * nloc)` values of every scalar component
    pub values: Vec<f64>,
    /// `(ncomp, gdim, nel * nloc)` physical gradients (if requested;
    /// tangential gradients on curves and surfaces)
    pub grads: Vec<f64>,
    pub ncomp: usize,
}

/// Points (and, with `x`, field values) at the reference points `xi` of the
/// elements `elems`, through the same geometry code as the assembly.
pub fn sample(basis: &Basis, x: Option<&[f64]>, xi: &[[f64; 3]], elems: &[usize], grads: bool) -> Result<Sampled, String> {
    let mesh = &basis.mesh;
    let elem = &basis.elem;
    let (gdim, tdim) = (mesh.gdim, mesh.tdim());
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
    use crate::element::MapKind;
    if let Some(c) = elem.comps.iter().find(|c| !matches!(c.map(), MapKind::Identity | MapKind::ContravariantPiola | MapKind::CovariantPiola)) {
        return Err(format!("the {:?} map is not implemented yet", c.map()));
    }
    let any_piola = elem.comps.iter().any(|c| c.piola);
    if any_piola && gdim != tdim {
        return Err("H(div)/H(curl) elements on curves and surfaces embedded in a higher dimension are not supported".into());
    }
    if any_piola && grads && x.is_some() && !mesh.affine() {
        return Err("the gradient of H(div)/H(curl) functions is only available on affine cells".into());
    }
    let tab = QTable::cell(xi.to_vec(), vec![0.0; nloc]);
    let gtab = GeoTab::new(mesh, xi, false);
    let mut geom = Geom::default();
    let need_geom = !mesh.affine() || (grads && x.is_some()) || (any_piola && x.is_some());
    if need_geom {
        let needs = Needs { full: any_piola, ..Default::default() };
        compute(mesh, nel, |r| (elems[r], NONE), std::slice::from_ref(&tab), std::slice::from_ref(&gtab), needs, &mut geom);
    }
    let mut points = vec![0.0; npts * gdim];
    for (ie, &e) in elems.iter().enumerate() {
        for q in 0..nloc {
            let pt = ie * nloc + q;
            let out = &mut points[pt * gdim..(pt + 1) * gdim];
            if mesh.affine() {
                // p0 + A xi, as scikit-fem's affine mapping
                affine_point(mesh, e, &xi[q], out);
            } else {
                out.copy_from_slice(&geom.x[pt][..gdim]);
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
    // Piola components: the mapped values (and gradients) at every point
    let pv: Vec<Vec<f64>> = elem
        .comps
        .iter()
        .map(|c| {
            if !c.piola {
                return vec![];
            }
            let (ns, vd) = (c.scalar.nbfun(), c.vdim);
            let (mut rv, mut rj) = (vec![0.0; nloc * ns * vd], vec![[0.0; 3]; nloc * ns * vd]);
            c.scalar.tabulate_vec(xi, &mut rv, &mut rj);
            let mut out = vec![];
            crate::geometry::piola_forward(c.map(), &geom, nel, nloc, ns, vd, |_| &rv, |_| &rj, [true, grads, grads, grads, true, true, true, true], &mut out);
            out
        })
        .collect();
    let tabs: Vec<(Vec<f64>, Vec<[f64; 3]>)> = elem
        .comps
        .iter()
        .map(|c| {
            if c.piola {
                return (vec![], vec![]);
            }
            let nb = c.scalar.nbfun();
            let mut v = vec![0.0; nloc * nb];
            let mut g = vec![[0.0; 3]; nloc * nb];
            for q in 0..nloc {
                c.scalar.eval(&xi[q], &mut v[q * nb..(q + 1) * nb], &mut g[q * nb..(q + 1) * nb]);
            }
            (v, g)
        })
        .collect();
    // physical gradients of every component
    let mut pg: Vec<Vec<[f64; 3]>> = vec![vec![]; elem.comps.len()];
    if grads {
        for (ci, c) in elem.comps.iter().enumerate() {
            if c.piola {
                continue;
            }
            let g = &tabs[ci].1;
            push_forward(c.map(), &geom, gdim, tdim, nel, nloc, c.scalar.nbfun(), |_| g, &mut pg[ci])?;
        }
    }
    let mut values = vec![0.0; ncomp * npts];
    let mut gout = if grads { vec![0.0; ncomp * gdim * npts] } else { vec![] };
    let nb = elem.nbfun();
    let mut lc = vec![0.0; nb];
    for (ie, &e) in elems.iter().enumerate() {
        let ed = &basis.dofs.element_dofs[e * nb..(e + 1) * nb];
        // the coefficients of the untransformed basis functions
        for (c, &g) in lc.iter_mut().zip(ed) {
            *c = x[g];
        }
        elem.transform_coefs(mesh, e, &mut lc);
        for q in 0..nloc {
            let pt = ie * nloc + q;
            for (jl, ld) in elem.local.iter().enumerate() {
                let c = &elem.comps[ld.comp];
                let snb = c.scalar.nbfun();
                if c.piola {
                    const S: usize = crate::geometry::PIOLA_SLOTS;
                    let coef = lc[jl];
                    for k in 0..c.vdim {
                        let b = ((pt * snb + ld.s) * c.vdim + k) * S;
                        let comp = offset[ld.comp] + k;
                        values[comp * npts + pt] += coef * pv[ld.comp][b];
                        if grads {
                            for d in 0..gdim {
                                gout[(comp * gdim + d) * npts + pt] += coef * pv[ld.comp][b + 1 + d];
                            }
                        }
                    }
                    continue;
                }
                let tv_ = &tabs[ld.comp].0;
                let comp = offset[ld.comp] + ld.k;
                let coef = lc[jl];
                values[comp * npts + pt] += coef * tv_[q * snb + ld.s];
                if grads {
                    let g = pg[ld.comp][pt * snb + ld.s];
                    for d in 0..gdim {
                        gout[(comp * gdim + d) * npts + pt] += coef * g[d];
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
