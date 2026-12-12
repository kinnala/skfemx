//! Bases (cell and facet integration) and batched assembly.

use crate::element::Element;
use crate::form::{CompiledForm, FormKind, Term};
use crate::mesh::{det3, Dofs, Mesh, NONE};
use crate::quadrature::{cell_rule, facet_rule};
use crate::sparse::Pattern;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
use rayon::prelude::*;

const CHUNK: usize = 128;

/// Quadrature table in reference cell coordinates.
#[derive(Clone, Debug)]
pub struct QTable {
    pub points: Vec<[f64; 3]>,
    /// reference weights (including the facet parametrisation scale)
    pub weights: Vec<f64>,
    /// reference outward normal (facets only)
    pub nref: [f64; 3],
}

#[derive(Debug)]
pub struct Basis {
    pub mesh: Arc<Mesh>,
    pub elem: Arc<Element>,
    pub dofs: Arc<Dofs>,
    pub order: usize,
    /// integration items: (cell, local facet or NONE)
    pub items: Vec<(usize, usize)>,
    pub facets: Option<Vec<usize>>,
    pub tables: Vec<QTable>,
    /// sparsity patterns of matrices assembled with `cache=True`, keyed by
    /// the address of the test basis
    pub patterns: Mutex<HashMap<usize, Arc<Pattern>>>,
}

impl Basis {
    pub fn new(mesh: Arc<Mesh>, elem: Arc<Element>, order: Option<usize>, facets: Option<Vec<usize>>) -> Result<Basis, String> {
        if elem.cell != mesh.cell {
            return Err(format!(
                "element cell type '{}' does not match mesh cell type '{}'",
                elem.cell.name(),
                mesh.cell.name()
            ));
        }
        // skfem convention: maxdeg is the total degree (degree * dim on quads/hexes)
        let tdeg = |c: &crate::element::Component| {
            if c.scalar.cell.is_simplex() { c.scalar.degree } else { c.scalar.degree * c.scalar.cell.dim() }
        };
        let maxdeg = elem.comps.iter().map(tdeg).max().unwrap();
        let order = order.unwrap_or(2 * maxdeg);
        let dofs = Arc::new(Dofs::new(&mesh, &elem));
        let cell = mesh.cell;
        let (items, tables) = match &facets {
            None => {
                let r = cell_rule(cell, order);
                (
                    (0..mesh.nelems()).map(|e| (e, NONE)).collect(),
                    vec![QTable { points: r.points, weights: r.weights, nref: [0.0; 3] }],
                )
            }
            Some(fs) => {
                let topo = mesh.topo();
                let mut items = Vec::with_capacity(fs.len());
                for &f in fs {
                    if f >= topo.nfacets() {
                        return Err(format!("facet index {f} out of range"));
                    }
                    items.push((topo.f2t[f][0], topo.f2t_local[f][0]));
                }
                let r = facet_rule(cell.facet_type(), order);
                let mut tables = vec![];
                for lf in 0..cell.nfacets() {
                    let (a, cols) = cell.facet_param(lf);
                    // sqrt(det(A^T A))
                    let scale = if cols.len() == 1 {
                        norm(&cols[0])
                    } else {
                        let g11 = dot(&cols[0], &cols[0]);
                        let g22 = dot(&cols[1], &cols[1]);
                        let g12 = dot(&cols[0], &cols[1]);
                        (g11 * g22 - g12 * g12).sqrt()
                    };
                    let points = r
                        .points
                        .iter()
                        .map(|s| {
                            let mut x = a;
                            for (i, c) in cols.iter().enumerate() {
                                for d in 0..3 {
                                    x[d] += s[i] * c[d];
                                }
                            }
                            x
                        })
                        .collect();
                    let weights = r.weights.iter().map(|w| w * scale).collect();
                    tables.push(QTable { points, weights, nref: cell.facet_normal(lf) });
                }
                (items, tables)
            }
        };
        Ok(Basis { mesh, elem, dofs, order, items, facets, tables, patterns: Mutex::new(HashMap::new()) })
    }

    pub fn nq(&self) -> usize {
        self.tables[0].points.len()
    }
    fn table(&self, item: usize) -> usize {
        let lf = self.items[item].1;
        if lf == NONE {
            0
        } else {
            lf
        }
    }
    pub fn is_facet(&self) -> bool {
        self.facets.is_some()
    }
    /// Check that two bases integrate over the same points.
    pub fn compatible(&self, other: &Basis) -> bool {
        Arc::ptr_eq(&self.mesh, &other.mesh) && self.order == other.order && self.items == other.items
    }
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: &[f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Reference basis tables of an element on a quadrature table.
struct RefTab {
    /// per component: vals[q * ns + s], grads[q * ns + s]
    vals: Vec<Vec<f64>>,
    grads: Vec<Vec<[f64; 3]>>,
}

fn ref_tables(elem: &Element, tab: &QTable) -> RefTab {
    let mut vals = vec![];
    let mut grads = vec![];
    for c in &elem.comps {
        let ns = c.scalar.nbfun();
        let nq = tab.points.len();
        let mut v = vec![0.0; nq * ns];
        let mut g = vec![[0.0; 3]; nq * ns];
        for (q, x) in tab.points.iter().enumerate() {
            c.scalar.eval(x, &mut v[q * ns..(q + 1) * ns], &mut g[q * ns..(q + 1) * ns]);
        }
        vals.push(v);
        grads.push(g);
    }
    RefTab { vals, grads }
}

/// Geometry of a batch of items.
struct Geom {
    /// W[r * nq + q]: integration weight
    w: Vec<f64>,
    /// inverse jacobian: invj[(r*nq+q)][e][d] = d xi_e / d x_d
    invj: Vec<[[f64; 3]; 3]>,
    x: Vec<[f64; 3]>,
    n: Vec<[f64; 3]>,
    h: Vec<f64>,
}

fn geometry(basis: &Basis, items: &[usize], gtabs: &[(Vec<f64>, Vec<[f64; 3]>)]) -> Geom {
    let mesh = &basis.mesh;
    let dim = mesh.dim;
    let nq = basis.nq();
    let nvc = mesh.nvc();
    let len = items.len() * nq;
    let mut g = Geom {
        w: vec![0.0; len],
        invj: vec![[[0.0; 3]; 3]; len],
        x: vec![[0.0; 3]; len],
        n: vec![[0.0; 3]; len],
        h: vec![0.0; len],
    };
    for (r, &it) in items.iter().enumerate() {
        let (e, lf) = basis.items[it];
        let ti = basis.table(it);
        let tab = &basis.tables[ti];
        let (gv, gg) = &gtabs[ti];
        let verts = mesh.cell_vertices(e);
        let mut pv = [[0.0f64; 3]; 8];
        for (i, &v) in verts.iter().enumerate() {
            pv[i] = mesh.vertex(v);
        }
        // simplices are affine: the Jacobian is the same at every point
        let affine = mesh.cell.is_simplex();
        let mut cached: Option<(f64, [[f64; 3]; 3], f64)> = None;
        for q in 0..nq {
            let mut x = [0.0; 3];
            for i in 0..nvc {
                let val = gv[q * nvc + i];
                for a in 0..dim {
                    x[a] += val * pv[i][a];
                }
            }
            let (det, inv, hcell) = match cached {
                Some(c) if affine => c,
                _ => {
            let mut j = [[0.0; 3]; 3];
            for i in 0..nvc {
                let gr = gg[q * nvc + i];
                for a in 0..dim {
                    for b in 0..dim {
                        j[a][b] += pv[i][a] * gr[b];
                    }
                }
            }
            let (det, inv) = if dim == 2 {
                let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
                (det, [[j[1][1] / det, -j[0][1] / det, 0.0], [-j[1][0] / det, j[0][0] / det, 0.0], [0.0; 3]])
            } else {
                let det = det3(&j);
                let mut inv = [[0.0; 3]; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        // cofactor transpose
                        let (a1, a2) = ((b + 1) % 3, (b + 2) % 3);
                        let (b1, b2) = ((a + 1) % 3, (a + 2) % 3);
                        inv[a][b] = (j[a1][b1] * j[a2][b2] - j[a1][b2] * j[a2][b1]) / det;
                    }
                }
                (det, inv)
            };
                    let c = (det, inv, det.abs().powf(1.0 / dim as f64));
                    cached = Some(c);
                    c
                }
            };
            let idx = r * nq + q;
            g.invj[idx] = inv;
            g.x[idx] = x;
            if lf == NONE {
                g.w[idx] = tab.weights[q] * det.abs();
                g.h[idx] = hcell;
            } else {
                // n = J^{-T} n_ref
                let mut n = [0.0; 3];
                for d in 0..dim {
                    for e2 in 0..dim {
                        n[d] += inv[e2][d] * tab.nref[e2];
                    }
                }
                let nn = norm(&n);
                for d in 0..dim {
                    n[d] /= nn;
                }
                let ds = det.abs() * nn;
                g.w[idx] = tab.weights[q] * ds;
                g.n[idx] = n;
                // facet measure per unit reference facet
                let fscale = tab.weights.iter().sum::<f64>() * ds;
                g.h[idx] = fscale.powf(1.0 / (dim as f64 - 1.0));
            }
        }
    }
    g
}

/// Physical gradients for every component: grads[c][(r*nq+q)*ns + s]
fn phys_grads(elem: &Element, rt: &[RefTab], basis: &Basis, items: &[usize], geom: &Geom) -> Vec<Vec<[f64; 3]>> {
    let nq = basis.nq();
    let dim = basis.mesh.dim;
    let mut out = vec![];
    for (ci, c) in elem.comps.iter().enumerate() {
        let ns = c.scalar.nbfun();
        let mut g = vec![[0.0; 3]; items.len() * nq * ns];
        for (r, &it) in items.iter().enumerate() {
            let rg = &rt[basis.table(it)].grads[ci];
            for q in 0..nq {
                let inv = &geom.invj[r * nq + q];
                for s in 0..ns {
                    let gh = rg[q * ns + s];
                    let mut gp = [0.0; 3];
                    for d in 0..dim {
                        for e in 0..dim {
                            gp[d] += inv[e][d] * gh[e];
                        }
                    }
                    g[(r * nq + q) * ns + s] = gp;
                }
            }
        }
        out.push(g);
    }
    out
}

/// A field interpolated from a dof vector on some basis over the same mesh.
pub struct Field<'a> {
    pub basis: &'a Basis,
    pub x: &'a [f64],
}

struct Prepared<'a> {
    basis: &'a Basis,
    gtabs: Vec<(Vec<f64>, Vec<[f64; 3]>)>,
}

fn geom_tables(basis: &Basis) -> Vec<(Vec<f64>, Vec<[f64; 3]>)> {
    let nvc = basis.mesh.nvc();
    basis
        .tables
        .iter()
        .map(|t| {
            let nq = t.points.len();
            let mut v = vec![0.0; nq * nvc];
            let mut g = vec![[0.0; 3]; nq * nvc];
            for (q, x) in t.points.iter().enumerate() {
                basis.mesh.cell.geom_basis(x, &mut v[q * nvc..(q + 1) * nvc], &mut g[q * nvc..(q + 1) * nvc]);
            }
            (v, g)
        })
        .collect()
}

/// Output of assembling one chunk.
enum ChunkOut {
    Mat(Vec<usize>, Vec<usize>, Vec<f64>),
    Vec(Vec<(usize, f64)>),
    Scalar(f64),
}

pub enum Assembled {
    Matrix { nrows: usize, ncols: usize, rows: Vec<usize>, cols: Vec<usize>, vals: Vec<f64> },
    Vector(Vec<f64>),
    Scalar(f64),
}

pub fn assemble(
    form: &CompiledForm,
    ubasis: &Basis,
    vbasis: &Basis,
    fields: &[Field],
    keep_zeros: bool,
) -> Result<Assembled, String> {
    if !ubasis.compatible(vbasis) {
        return Err("trial and test bases must share the mesh, integration order and facets".into());
    }
    for f in fields {
        if !Arc::ptr_eq(&f.basis.mesh, &vbasis.mesh) {
            return Err("interpolated fields must live on the same mesh".into());
        }
        if f.x.len() != f.basis.dofs.n {
            return Err(format!("field has length {}, expected {}", f.x.len(), f.basis.dofs.n));
        }
    }
    if let Some(m) = form.max_field() {
        if m >= fields.len() {
            return Err("form refers to a missing field".into());
        }
    }
    if form.uses(|t| matches!(t, Term::N(_))) && !vbasis.is_facet() {
        return Err("w.n is only available on a FacetBasis".into());
    }
    for (role, b) in [(0u8, ubasis), (1u8, vbasis)] {
        for o in &form.outputs {
            let t = if role == 0 { o.trial } else { o.test };
            if let Some(Term::Arg { c, k, .. }) = t {
                let comps = &b.elem.comps;
                if c as usize >= comps.len() || k as usize >= comps[c as usize].vdim {
                    return Err("form arguments do not match the element".into());
                }
            }
        }
    }

    let nq = vbasis.nq();
    // reference tables per quadrature table
    let urt: Vec<RefTab> = ubasis.tables.iter().map(|t| ref_tables(&ubasis.elem, t)).collect();
    let vrt: Vec<RefTab> = vbasis.tables.iter().map(|t| ref_tables(&vbasis.elem, t)).collect();
    let frt: Vec<Vec<RefTab>> = fields
        .iter()
        .map(|f| vbasis.tables.iter().map(|t| ref_tables(&f.basis.elem, t)).collect())
        .collect();
    let prep = Prepared { basis: vbasis, gtabs: geom_tables(vbasis) };

    // which local functions each output touches: (local index, scalar index)
    let sel = |elem: &Element, t: &Option<Term>| -> Vec<(usize, usize)> {
        match t {
            Some(Term::Arg { c, k, .. }) => elem
                .local
                .iter()
                .enumerate()
                .filter(|(_, ld)| ld.comp == *c as usize && ld.k == *k as usize)
                .map(|(j, ld)| (j, ld.s))
                .collect(),
            _ => vec![],
        }
    };
    let usel: Vec<Vec<(usize, usize)>> = form.outputs.iter().map(|o| sel(&ubasis.elem, &o.trial)).collect();
    let vsel: Vec<Vec<(usize, usize)>> = form.outputs.iter().map(|o| sel(&vbasis.elem, &o.test)).collect();

    let nitems = vbasis.items.len();
    let chunks: Vec<(usize, usize)> = (0..nitems).step_by(CHUNK).map(|s| (s, (s + CHUNK).min(nitems))).collect();

    let work = |&(s, e): &(usize, usize)| -> ChunkOut {
        let items: Vec<usize> = (s..e).collect();
        let geom = geometry(prep.basis, &items, &prep.gtabs);
        let ug = phys_grads(&ubasis.elem, &urt, ubasis, &items, &geom);
        let vg = if std::ptr::eq(ubasis, vbasis) { None } else { Some(phys_grads(&vbasis.elem, &vrt, vbasis, &items, &geom)) };
        let vg = vg.as_ref().unwrap_or(&ug);
        let fg: Vec<Vec<Vec<[f64; 3]>>> =
            fields.iter().zip(&frt).map(|(f, rt)| phys_grads(&f.basis.elem, rt, vbasis, &items, &geom)).collect();
        let len = items.len() * nq;
        let mut regs = vec![];
        form.eval(len, &mut regs, |t, out| match *t {
            Term::X(i) => {
                for (o, x) in out.iter_mut().zip(&geom.x) {
                    *o = x[i as usize];
                }
            }
            Term::N(i) => {
                for (o, n) in out.iter_mut().zip(&geom.n) {
                    *o = n[i as usize];
                }
            }
            Term::H => out.copy_from_slice(&geom.h),
            Term::Field { f, c, k, d } => {
                let fb = fields[f as usize].basis;
                let fx = fields[f as usize].x;
                let elem = &fb.elem;
                let ns = elem.comps[c as usize].scalar.nbfun();
                let nb = fb.dofs.nbfun;
                out.fill(0.0);
                for (r, &it) in items.iter().enumerate() {
                    let cell = vbasis.items[it].0;
                    let edofs = &fb.dofs.element_dofs[cell * nb..(cell + 1) * nb];
                    let rv = &frt[f as usize][vbasis.table(it)].vals[c as usize];
                    for (j, ld) in elem.local.iter().enumerate() {
                        if ld.comp != c as usize || ld.k != k as usize {
                            continue;
                        }
                        let coef = fx[edofs[j]];
                        for q in 0..nq {
                            let phi = if d == 0 {
                                rv[q * ns + ld.s]
                            } else {
                                fg[f as usize][c as usize][(r * nq + q) * ns + ld.s][d as usize - 1]
                            };
                            out[r * nq + q] += coef * phi;
                        }
                    }
                }
            }
            Term::Arg { .. } => unreachable!("arguments never appear in coefficient tapes"),
        });
        let reg = |o: &crate::form::Output| &regs[o.reg as usize * len..(o.reg as usize + 1) * len];
        // value of a basis function at (r, q)
        let phi = |elem: &Element, rt: &[RefTab], gr: &Vec<Vec<[f64; 3]>>, t: &Term, it: usize, r: usize, q: usize, s: usize| -> f64 {
            if let Term::Arg { c, d, .. } = *t {
                let ns = elem.comps[c as usize].scalar.nbfun();
                if d == 0 {
                    rt[vbasis.table(it)].vals[c as usize][q * ns + s]
                } else {
                    gr[c as usize][(r * nq + q) * ns + s][d as usize - 1]
                }
            } else {
                0.0
            }
        };
        match form.kind {
            FormKind::Bilinear => {
                let (nu, nv) = (ubasis.elem.nbfun(), vbasis.elem.nbfun());
                let mut rows = Vec::with_capacity(items.len() * nu * nv);
                let mut cols = Vec::with_capacity(items.len() * nu * nv);
                let mut vals = Vec::with_capacity(items.len() * nu * nv);
                let mut k = vec![0.0; nv * nu];
                let mut wa = vec![0.0; nq];
                let mut wav = vec![0.0; nq];
                let mut uval = vec![0.0; nq];
                let mut tv: Vec<f64> = vec![];
                let mut uvv: Vec<f64> = vec![];
                let _ = (&mut wav, &mut uval);
                for (r, &it) in items.iter().enumerate() {
                    k.fill(0.0);
                    for (oi, o) in form.outputs.iter().enumerate() {
                        let a = reg(o);
                        for q in 0..nq {
                            wa[q] = geom.w[r * nq + q] * a[r * nq + q];
                        }
                        let (ta, tb) = (o.trial.as_ref().unwrap(), o.test.as_ref().unwrap());
                        // tabulate test (weighted) and trial values once per item
                        let (vs, us) = (&vsel[oi], &usel[oi]);
                        let cd = |t: &Term| match *t {
                            Term::Arg { c, d, .. } => (c as usize, d as usize),
                            _ => unreachable!(),
                        };
                        let ((vc, vd), (uc, ud)) = (cd(tb), cd(ta));
                        let ti = vbasis.table(it);
                        let vns = vbasis.elem.comps[vc].scalar.nbfun();
                        let uns = ubasis.elem.comps[uc].scalar.nbfun();
                        tv.clear();
                        for &(_, si) in vs {
                            if vd == 0 {
                                let rv = &vrt[ti].vals[vc];
                                tv.extend((0..nq).map(|q| wa[q] * rv[q * vns + si]));
                            } else {
                                let gr = &vg[vc];
                                tv.extend((0..nq).map(|q| wa[q] * gr[(r * nq + q) * vns + si][vd - 1]));
                            }
                        }
                        uvv.clear();
                        for &(_, sj) in us {
                            if ud == 0 {
                                let rv = &urt[ti].vals[uc];
                                uvv.extend((0..nq).map(|q| rv[q * uns + sj]));
                            } else {
                                let gr = &ug[uc];
                                uvv.extend((0..nq).map(|q| gr[(r * nq + q) * uns + sj][ud - 1]));
                            }
                        }
                        for (ii, &(i, _)) in vs.iter().enumerate() {
                            let ti = &tv[ii * nq..(ii + 1) * nq];
                            for (jj, &(j, _)) in us.iter().enumerate() {
                                let uj = &uvv[jj * nq..(jj + 1) * nq];
                                let mut acc = 0.0;
                                for q in 0..nq {
                                    acc += ti[q] * uj[q];
                                }
                                k[i * nu + j] += acc;
                            }
                        }
                    }
                    let (e, _) = vbasis.items[it];
                    let vd = &vbasis.dofs.element_dofs[e * nv..(e + 1) * nv];
                    let ud = &ubasis.dofs.element_dofs[e * nu..(e + 1) * nu];
                    for i in 0..nv {
                        for j in 0..nu {
                            let v = k[i * nu + j];
                            if keep_zeros || v != 0.0 {
                                rows.push(vd[i]);
                                cols.push(ud[j]);
                                vals.push(v);
                            }
                        }
                    }
                }
                ChunkOut::Mat(rows, cols, vals)
            }
            FormKind::Linear => {
                let nv = vbasis.elem.nbfun();
                let mut out = vec![];
                let mut b = vec![0.0; nv];
                for (r, &it) in items.iter().enumerate() {
                    b.fill(0.0);
                    for (oi, o) in form.outputs.iter().enumerate() {
                        let a = reg(o);
                        let tb = o.test.as_ref().unwrap();
                        for &(i, si) in &vsel[oi] {
                            let mut acc = 0.0;
                            for q in 0..nq {
                                acc += geom.w[r * nq + q] * a[r * nq + q] * phi(&vbasis.elem, &vrt, vg, tb, it, r, q, si);
                            }
                            b[i] += acc;
                        }
                    }
                    let (e, _) = vbasis.items[it];
                    let vd = &vbasis.dofs.element_dofs[e * nv..(e + 1) * nv];
                    for i in 0..nv {
                        out.push((vd[i], b[i]));
                    }
                }
                ChunkOut::Vec(out)
            }
            FormKind::Functional => {
                let a = reg(&form.outputs[0]);
                ChunkOut::Scalar((0..len).map(|i| geom.w[i] * a[i]).sum())
            }
        }
    };

    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    let outs: Vec<ChunkOut> = chunks.par_iter().map(work).collect();
    #[cfg(not(all(feature = "parallel", not(target_os = "emscripten"))))]
    let outs: Vec<ChunkOut> = chunks.iter().map(work).collect();

    Ok(match form.kind {
        FormKind::Bilinear => {
            let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
            for o in outs {
                if let ChunkOut::Mat(r, c, v) = o {
                    rows.extend(r);
                    cols.extend(c);
                    vals.extend(v);
                }
            }
            Assembled::Matrix { nrows: vbasis.dofs.n, ncols: ubasis.dofs.n, rows, cols, vals }
        }
        FormKind::Linear => {
            let mut b = vec![0.0; vbasis.dofs.n];
            for o in outs {
                if let ChunkOut::Vec(v) = o {
                    for (i, x) in v {
                        b[i] += x;
                    }
                }
            }
            Assembled::Vector(b)
        }
        FormKind::Functional => Assembled::Scalar(
            outs.into_iter()
                .map(|o| if let ChunkOut::Scalar(s) = o { s } else { 0.0 })
                .sum(),
        ),
    })
}

