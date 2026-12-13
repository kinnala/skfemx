//! Bases (cell and facet integration) and batched assembly.

use crate::element::Element;
use crate::form::{CompiledForm, FormKind, Term};
use crate::mesh::{det3, Dofs, Mesh, NONE};
use crate::quadrature::{cell_rule, facet_rule};
use crate::partition::{Partition, Plan, SyncPtr};
use crate::sparse::Csc;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};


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
    /// sparsity patterns (with entry positions) of matrices assembled with
    /// `cache=True`, keyed by the address of the test basis
    pub patterns: Mutex<HashMap<usize, Arc<Plan>>>,
    /// assembly blocks of the items (built on first use)
    pub partition: OnceLock<Partition>,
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
        Ok(Basis { mesh, elem, dofs, order, items, facets, tables, patterns: Mutex::new(HashMap::new()), partition: OnceLock::new() })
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
#[derive(Default)]
struct Geom {
    /// W[r * nq + q]: integration weight
    w: Vec<f64>,
    /// inverse jacobian: invj[(r*nq+q)][e][d] = d xi_e / d x_d
    invj: Vec<[[f64; 3]; 3]>,
    x: Vec<[f64; 3]>,
    n: Vec<[f64; 3]>,
    h: Vec<f64>,
}

/// Fill `g` (buffers reused between calls) for the given items.
fn geometry(basis: &Basis, items: &[usize], gtabs: &[(Vec<f64>, Vec<[f64; 3]>)], g: &mut Geom) {
    let mesh = &basis.mesh;
    let dim = mesh.dim;
    let nq = basis.nq();
    let nvc = mesh.nvc();
    let len = items.len() * nq;
    fn reset<T: Copy>(v: &mut Vec<T>, len: usize, z: T) {
        v.clear();
        v.resize(len, z);
    }
    reset(&mut g.w, len, 0.0);
    reset(&mut g.invj, len, [[0.0; 3]; 3]);
    reset(&mut g.x, len, [0.0; 3]);
    reset(&mut g.n, len, [0.0; 3]);
    reset(&mut g.h, len, 0.0);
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
}

/// Physical gradients for every component: grads[c][(r*nq+q)*ns + s]
fn phys_grads(elem: &Element, rt: &[RefTab], basis: &Basis, items: &[usize], geom: &Geom, out: &mut Vec<Vec<[f64; 3]>>) {
    let nq = basis.nq();
    let dim = basis.mesh.dim;
    out.resize(elem.comps.len(), vec![]);
    for (ci, c) in elem.comps.iter().enumerate() {
        let ns = c.scalar.nbfun();
        let g = &mut out[ci];
        g.clear();
        g.resize(items.len() * nq * ns, [0.0; 3]);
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
    }
}

/// Work buffers of the element loop.
#[derive(Default)]
struct Scratch {
    geom: Geom,
    ug: Vec<Vec<[f64; 3]>>,
    vg: Vec<Vec<[f64; 3]>>,
    fg: Vec<Vec<Vec<[f64; 3]>>>,
    regs: Vec<f64>,
    tv: Vec<Vec<f64>>,
    tu: Vec<Vec<f64>>,
    k: Vec<f64>,
    h: Vec<f64>,
    kg: Vec<f64>,
    cv: Vec<f64>,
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

pub enum Assembled {
    Matrix(Csc),
    Vector(Vec<f64>),
    Scalar(f64),
}

/// Outputs of a form grouped by (test component, trial component): each group
/// is a small dense coefficient matrix C[d][e](q) over derivative indices
/// d, e (0 = value, 1.. = partial derivatives).
struct Group {
    vc: usize,
    uc: usize,
    /// derivative range of the test function: dlo .. dlo + nd
    dlo: usize,
    nd: usize,
    /// (test derivative d, trial derivative e, output index)
    entries: Vec<(usize, usize, usize)>,
    /// local index of each scalar basis function of the test (trial) component
    vj: Vec<usize>,
    uj: Vec<usize>,
    /// first column of this group in its block's H matrix
    off: usize,
}

/// Groups sharing a test component: one product Tv * [H_g1 | H_g2 | ...].
struct Block {
    vc: usize,
    dlo: usize,
    nd: usize,
    groups: std::ops::Range<usize>,
    /// total number of columns (trial functions over all groups)
    ncols: usize,
}

struct Groups {
    list: Vec<Group>,
    blocks: Vec<Block>,
    vused: Vec<bool>,
    uused: Vec<bool>,
}

fn build_groups(form: &CompiledForm, uelem: &Element, velem: &Element) -> Result<Groups, String> {
    let locals = |elem: &Element, c: usize, k: usize| -> Result<Vec<usize>, String> {
        let ns = elem.comps[c].scalar.nbfun();
        let mut j = vec![NONE; ns];
        for (i, ld) in elem.local.iter().enumerate() {
            if ld.comp == c && ld.k == k {
                j[ld.s] = i;
            }
        }
        if j.contains(&NONE) {
            return Err("internal error: incomplete local dofs of a component".into());
        }
        Ok(j)
    };
    let arg = |t: &Option<Term>| match *t {
        Some(Term::Arg { c, k, d, .. }) => Some((c as usize, k as usize, d as usize)),
        _ => None,
    };
    let mut keys: Vec<(usize, usize, usize, usize)> = vec![];
    let mut list: Vec<Group> = vec![];
    for (oi, o) in form.outputs.iter().enumerate() {
        let Some((vc, vk, d)) = arg(&o.test) else { continue };
        let (uc, uk, e) = arg(&o.trial).unwrap_or((NONE, NONE, 0));
        let key = (vc, vk, uc, uk);
        let gi = match keys.iter().position(|x| *x == key) {
            Some(i) => i,
            None => {
                keys.push(key);
                list.push(Group {
                    vc,
                    uc,
                    dlo: d,
                    nd: 0,
                    entries: vec![],
                    vj: locals(velem, vc, vk)?,
                    uj: if uc == NONE { vec![] } else { locals(uelem, uc, uk)? },
                    off: 0,
                });
                list.len() - 1
            }
        };
        list[gi].entries.push((d, e, oi));
    }
    for g in &mut list {
        let lo = g.entries.iter().map(|x| x.0).min().unwrap();
        let hi = g.entries.iter().map(|x| x.0).max().unwrap();
        g.dlo = lo;
        g.nd = hi - lo + 1;
    }
    // blocks: groups of the same test (component, vector index), stably sorted
    // so that each block is contiguous; the derivative range is their union
    // (a handful of groups: a stable insertion sort, which also keeps a
    // stable-sort instantiation out of the WebAssembly binary)
    let mut order: Vec<usize> = (0..list.len()).collect();
    let kk = |i: usize| (keys[i].0, keys[i].1);
    for i in 1..order.len() {
        let mut j = i;
        while j > 0 && kk(order[j - 1]) > kk(order[j]) {
            order.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut sorted: Vec<Group> = Vec::with_capacity(list.len());
    let mut skeys = vec![];
    for &i in &order {
        skeys.push((keys[i].0, keys[i].1));
    }
    let mut taken: Vec<Option<Group>> = list.into_iter().map(Some).collect();
    for &i in &order {
        sorted.push(taken[i].take().unwrap());
    }
    let mut list = sorted;
    let mut blocks: Vec<Block> = vec![];
    let mut i = 0;
    while i < list.len() {
        let mut j = i;
        while j < list.len() && skeys[j] == skeys[i] {
            j += 1;
        }
        let lo = list[i..j].iter().map(|g| g.dlo).min().unwrap();
        let hi = list[i..j].iter().map(|g| g.dlo + g.nd).max().unwrap();
        let mut off = 0;
        for g in &mut list[i..j] {
            g.off = off;
            off += g.uj.len().max(1);
        }
        blocks.push(Block { vc: list[i].vc, dlo: lo, nd: hi - lo, groups: i..j, ncols: off });
        i = j;
    }
    let mut vused = vec![false; velem.comps.len()];
    let mut uused = vec![false; uelem.comps.len()];
    for g in &list {
        vused[g.vc] = true;
        if g.uc != NONE {
            uused[g.uc] = true;
        }
    }
    Ok(Groups { list, blocks, vused, uused })
}

pub fn assemble(
    form: &CompiledForm,
    ubasis: &Basis,
    vbasis: &Basis,
    fields: &[Field],
    cache: bool,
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

    let groups = build_groups(form, &ubasis.elem, &vbasis.elem)?;
    let dim = vbasis.mesh.dim;
    let nd_all = dim + 1;

    let nitems = vbasis.items.len();

    // Element matrices / vectors of `items` are passed to `sink(item, local)`;
    // functionals return the sum over the items.
    // Buffers are reused across the chunks of one job: allocating them per
    // chunk made threads contend in the allocator (mmap/munmap of large
    // blocks), which cost more than the work itself.
    let work = |items: &[usize], sc: &mut Scratch, sink: &mut dyn FnMut(usize, &[f64])| -> f64 {
        let Scratch { geom, ug, vg, fg, regs, tv, tu, k, h, kg, cv } = sc;
        geometry(prep.basis, items, &prep.gtabs, geom);
        let geom = &*geom;
        phys_grads(&ubasis.elem, &urt, ubasis, items, geom, ug);
        let ug = &*ug;
        let vg = if std::ptr::eq(ubasis, vbasis) {
            ug
        } else {
            phys_grads(&vbasis.elem, &vrt, vbasis, items, geom, vg);
            &*vg
        };
        fg.resize(fields.len(), vec![]);
        for ((f, rt), g) in fields.iter().zip(&frt).zip(fg.iter_mut()) {
            phys_grads(&f.basis.elem, rt, vbasis, items, geom, g);
        }
        let fg = &*fg;
        let len = items.len() * nq;
        form.eval(len, regs, |t, out| match *t {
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
        // per scalar component: test data tv[c][(s * nd_all + d) * nq + q] and
        // trial data tu[c][(d * nq + q) * ns + s], d = 0 value, 1.. derivatives
        let tab_test = |elem: &Element, rt: &[RefTab], gr: &Vec<Vec<[f64; 3]>>, it: usize, r: usize, c: usize, out: &mut Vec<f64>| {
            let ns = elem.comps[c].scalar.nbfun();
            out.resize(ns * nd_all * nq, 0.0);
            let rv = &rt[vbasis.table(it)].vals[c];
            let g = &gr[c][r * nq * ns..(r + 1) * nq * ns];
            for s in 0..ns {
                let o = &mut out[s * nd_all * nq..(s + 1) * nd_all * nq];
                for q in 0..nq {
                    o[q] = rv[q * ns + s];
                }
                for d in 1..nd_all {
                    for q in 0..nq {
                        o[d * nq + q] = g[q * ns + s][d - 1];
                    }
                }
            }
        };
        let tab_trial = |elem: &Element, rt: &[RefTab], gr: &Vec<Vec<[f64; 3]>>, it: usize, r: usize, c: usize, out: &mut Vec<f64>| {
            let ns = elem.comps[c].scalar.nbfun();
            out.resize(nd_all * nq * ns, 0.0);
            let rv = &rt[vbasis.table(it)].vals[c];
            out[..nq * ns].copy_from_slice(&rv[..nq * ns]);
            let g = &gr[c][r * nq * ns..(r + 1) * nq * ns];
            for d in 1..nd_all {
                let o = &mut out[d * nq * ns..(d + 1) * nq * ns];
                for (oi, gi) in o.iter_mut().zip(g) {
                    *oi = gi[d - 1];
                }
            }
        };
        tv.resize(vbasis.elem.comps.len(), vec![]);
        tu.resize(ubasis.elem.comps.len(), vec![]);
        let w_of = |r: usize| &geom.w[r * nq..(r + 1) * nq];
        match form.kind {
            FormKind::Bilinear => {
                let (nu, nv) = (ubasis.elem.nbfun(), vbasis.elem.nbfun());
                k.clear();
                k.resize(nv * nu, 0.0);
                for (r, &it) in items.iter().enumerate() {
                    for c in 0..tv.len() {
                        if groups.vused[c] {
                            tab_test(&vbasis.elem, &vrt, vg, it, r, c, &mut tv[c]);
                        }
                    }
                    for c in 0..tu.len() {
                        if groups.uused[c] {
                            tab_trial(&ubasis.elem, &urt, &ug, it, r, c, &mut tu[c]);
                        }
                    }
                    let w = w_of(r);
                    k.fill(0.0);
                    for blk in &groups.blocks {
                        let kl = blk.nd * nq;
                        let ncols = blk.ncols;
                        // H[(d - dlo, q)][off_g + s] = sum_e w(q) a_de(q) dpsi_s/de(q)
                        h.clear();
                        h.resize(kl * ncols, 0.0);
                        for g in &groups.list[blk.groups.clone()] {
                            let nus = g.uj.len();
                            let tuc = &tu[g.uc];
                            for &(d, e, oi) in &g.entries {
                                let a = &reg(&form.outputs[oi])[r * nq..(r + 1) * nq];
                                for q in 0..nq {
                                    let cw = w[q] * a[q];
                                    let row0 = ((d - blk.dlo) * nq + q) * ncols + g.off;
                                    let row = &mut h[row0..row0 + nus];
                                    let src = &tuc[(e * nq + q) * nus..(e * nq + q + 1) * nus];
                                    for (hs, us) in row.iter_mut().zip(src) {
                                        *hs += cw * us;
                                    }
                                }
                            }
                        }
                        // Kb = Tv[:, dlo.., :] H: (nvs x kl) (kl x ncols)
                        let nvs = groups.list[blk.groups.start].vj.len();
                        kg.clear();
                        kg.resize(nvs * ncols, 0.0);
                        let tvc = &tv[blk.vc];
                        crate::direct::kernels::gemm_small(nvs, ncols, kl, &tvc[blk.dlo * nq..], nd_all * nq, h, kg);
                        for g in &groups.list[blk.groups.clone()] {
                            for (sv, &i) in g.vj.iter().enumerate() {
                                let ki = &mut k[i * nu..(i + 1) * nu];
                                let kr = &kg[sv * ncols + g.off..sv * ncols + g.off + g.uj.len()];
                                for (su, &j) in g.uj.iter().enumerate() {
                                    ki[j] += kr[su];
                                }
                            }
                        }
                    }
                    sink(it, &k);
                }
                0.0
            }
            FormKind::Linear => {
                let nv = vbasis.elem.nbfun();
                let b = k;
                b.clear();
                b.resize(nv, 0.0);
                for (r, &it) in items.iter().enumerate() {
                    for c in 0..tv.len() {
                        if groups.vused[c] {
                            tab_test(&vbasis.elem, &vrt, vg, it, r, c, &mut tv[c]);
                        }
                    }
                    let w = w_of(r);
                    b.fill(0.0);
                    for g in &groups.list {
                        let kl = g.nd * nq;
                        cv.clear();
                        cv.resize(kl, 0.0);
                        for &(d, _, oi) in &g.entries {
                            let a = &reg(&form.outputs[oi])[r * nq..(r + 1) * nq];
                            for q in 0..nq {
                                cv[(d - g.dlo) * nq + q] += w[q] * a[q];
                            }
                        }
                        let tvc = &tv[g.vc];
                        for (sv, &i) in g.vj.iter().enumerate() {
                            let arow = &tvc[(sv * nd_all + g.dlo) * nq..(sv * nd_all + g.dlo) * nq + kl];
                            let mut acc = 0.0;
                            for (x, y) in arow.iter().zip(cv.iter()) {
                                acc += x * y;
                            }
                            b[i] += acc;
                        }
                    }
                    sink(it, &b);
                }
                0.0
            }
            FormKind::Functional => {
                let a = reg(&form.outputs[0]);
                (0..len).map(|i| geom.w[i] * a[i]).sum()
            }
        }
    };

    let par = nitems > 1 && crate::parallel_threads() > 1;
    let (nu, nv) = (ubasis.dofs.nbfun, vbasis.dofs.nbfun);
    let vdofs = |it: usize| {
        let e = vbasis.items[it].0;
        &vbasis.dofs.element_dofs[e * nv..(e + 1) * nv]
    };
    let udofs = |it: usize| {
        let e = vbasis.items[it].0;
        &ubasis.dofs.element_dofs[e * nu..(e + 1) * nu]
    };
    let run_items = |items: &[usize], sink: &mut dyn FnMut(usize, &[f64])| {
        let mut sc = Scratch::default();
        for c in items.chunks(CHUNK) {
            work(c, &mut sc, sink);
        }
    };
    let prof = std::env::var("SKFEMX_PROFILE").is_ok();
    Ok(match form.kind {
        FormKind::Bilinear => {
            let t = std::time::Instant::now();
            let part = vbasis.partition.get_or_init(|| Partition::build(vbasis));
            // With `cache` the full pattern (and the entry positions) is kept on
            // the trial basis; otherwise it is rebuilt and entries that only
            // received exact zeros are dropped, as for triplet assembly.
            let key = vbasis as *const Basis as usize;
            let plan = if cache {
                let cached = ubasis.patterns.lock().unwrap().get(&key).cloned();
                cached.unwrap_or_else(|| {
                    let p = Arc::new(Plan::build(ubasis, vbasis, true));
                    ubasis.patterns.lock().unwrap().insert(key, Arc::clone(&p));
                    p
                })
            } else {
                Arc::new(Plan::build(ubasis, vbasis, false))
            };
            if prof {
                eprintln!("  partition + pattern: {:.1} ms ({} blocks, {} colours)", t.elapsed().as_secs_f64() * 1e3, part.interior.len(), part.colors.len());
            }
            let nnz = plan.rowidx.len();
            let mut vals = crate::direct::tree::zeros_huge(nnz);
            let mut hit = if cache { vec![] } else { vec![0u8; nnz] };
            let (vp, hp) = (SyncPtr(vals.as_mut_ptr()), SyncPtr(hit.as_mut_ptr()));
            let plan_ref = &*plan;
            let len = nu * nv;
            part.run(par, |items| {
                let mut pos = vec![0usize; len];
                run_items(items, &mut |it, k| {
                    // SAFETY: the partition gives concurrently running jobs
                    // disjoint test DOFs, hence disjoint rows and entries.
                    unsafe {
                        if !plan_ref.map.is_empty() {
                            for (&p, &x) in plan_ref.map[it * len..(it + 1) * len].iter().zip(k) {
                                *vp.get().add(p as usize) += x;
                            }
                            return;
                        }
                        plan_ref.positions(vdofs(it), udofs(it), &mut pos);
                        for (&p, &x) in pos.iter().zip(k) {
                            *vp.get().add(p) += x;
                        }
                        if !cache {
                            for (&p, &x) in pos.iter().zip(k) {
                                if x != 0.0 {
                                    *hp.get().add(p) = 1;
                                }
                            }
                        }
                    }
                });
            });
            let csc = if cache {
                {
                use crate::direct::tree::copy_huge;
                Csc { nrows: plan.nrows, ncols: plan.ncols, colptr: copy_huge(&plan.colptr), rowidx: copy_huge(&plan.rowidx), vals, reuse: true }
            }
            } else {
                let plan = Arc::try_unwrap(plan).unwrap();
                let mut colptr = plan.colptr;
                let mut rowidx = plan.rowidx;
                let mut w = 0;
                let mut s = 0;
                for j in 0..plan.ncols {
                    let e = colptr[j + 1];
                    for p in s..e {
                        if hit[p] != 0 {
                            rowidx[w] = rowidx[p];
                            vals[w] = vals[p];
                            w += 1;
                        }
                    }
                    s = e;
                    colptr[j + 1] = w;
                }
                rowidx.truncate(w);
                vals.truncate(w);
                Csc { nrows: plan.nrows, ncols: plan.ncols, colptr, rowidx, vals, reuse: false }
            };
            Assembled::Matrix(csc)
        }
        FormKind::Linear => {
            let part = vbasis.partition.get_or_init(|| Partition::build(vbasis));
            let mut b = vec![0.0; vbasis.dofs.n];
            let bp = SyncPtr(b.as_mut_ptr());
            part.run(par, |items| {
                run_items(items, &mut |it, loc| {
                    // SAFETY: disjoint test DOFs, see above
                    for (&d, &x) in vdofs(it).iter().zip(loc) {
                        unsafe { *bp.get().add(d) += x };
                    }
                });
            });
            Assembled::Vector(b)
        }
        FormKind::Functional => {
            // fixed chunks, summed in order
            let nch = nitems.div_ceil(CHUNK);
            let sums = crate::partition::map_range(nch, par, |c| {
                let items: Vec<usize> = (c * CHUNK..((c + 1) * CHUNK).min(nitems)).collect();
                work(&items, &mut Scratch::default(), &mut |_, _| {})
            });
            Assembled::Scalar(sums.iter().sum())
        }
    })
}
