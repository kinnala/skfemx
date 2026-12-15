//! Geometry of the cells: the map from the reference cell through the
//! geometry element (P1/Q1 for linear meshes, P2/Q2 for quadratic ones),
//! evaluated at quadrature or sampling points, and the push-forward of
//! reference basis functions.
//!
//! The Jacobian `J = dx/dxi` is `gdim x tdim`:
//!
//! * `gdim == tdim`: `det J` and `J^-1` in closed form;
//! * `gdim > tdim` (curves in 2D/3D, surfaces in 3D, scikit-fem's
//!   `MappingManifold`): the measure `sqrt(det(J^T J))` (`|J|` for curves,
//!   `|J_1 x J_2|` for surfaces) and the pseudo-inverse
//!   `J^+ = (J^T J)^-1 J^T`, so that gradients `J^+T grad_ref` have `gdim`
//!   components (tangential gradients).
//!
//! Facet normals are `J^-T n_ref` (or `J^+T n_ref`) normalized: the outward
//! normal for `gdim == tdim`, the outward in-plane conormal on surfaces in 3D
//! and `+-t` at the end points of curves.
//!
//! Meshes that existed before line, quadratic and manifold meshes (linear
//! geometry, `gdim == tdim >= 2`) take `square_linear`, which is the
//! previous code unchanged, so their results are bitwise identical; all
//! other meshes take `general`.

use crate::element::{MapKind, ScalarElement};
use crate::mesh::{det3, Mesh, NONE};
use crate::refcell::CellType;
use std::sync::OnceLock;

/// What the points of a quadrature table integrate over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TabKind {
    /// the cell
    Cell,
    /// local facet `lf` of the cell; with `flip` the normal (and the global
    /// orientation sign) is negated: the traces of the second side of an
    /// interior facet carry the normal of the first side, as in scikit-fem
    Facet { lf: usize, flip: bool },
    /// an edge of a 3D cell: the points run along the reference direction
    /// `tref` (the reference edge vector, for a parameter in [0, 1]); the
    /// tangent is `tsign * J tref / |J tref|`
    Edge { tref: [f64; 3], tsign: f64 },
}

/// Quadrature (or sampling) points in reference cell coordinates.
#[derive(Clone, Debug)]
pub struct QTable {
    pub points: Vec<[f64; 3]>,
    /// reference weights (including the facet parametrisation scale)
    pub weights: Vec<f64>,
    /// reference outward normal (facets only)
    pub nref: [f64; 3],
    pub kind: TabKind,
}

impl QTable {
    /// A table of cell points.
    pub fn cell(points: Vec<[f64; 3]>, weights: Vec<f64>) -> QTable {
        QTable { points, weights, nref: [0.0; 3], kind: TabKind::Cell }
    }
}

fn quadratic_element(cell: CellType) -> &'static ScalarElement {
    static ELEMS: [OnceLock<ScalarElement>; 5] = [OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new()];
    let i = match cell {
        CellType::Line => 0,
        CellType::Tri => 1,
        CellType::Quad => 2,
        CellType::Tet => 3,
        CellType::Hex => 4,
    };
    ELEMS[i].get_or_init(|| ScalarElement::new(cell, 2).unwrap())
}

/// Shape functions of the geometry element of `mesh` and their reference
/// gradients at `xi`.
pub fn shape(mesh: &Mesh, xi: &[f64; 3], vals: &mut [f64], grads: &mut [[f64; 3]]) {
    if mesh.quadratic.is_none() {
        mesh.cell.geom_basis(xi, vals, grads)
    } else {
        quadratic_element(mesh.cell).eval(xi, vals, grads)
    }
}

/// The geometry element tabulated at the points of a table.
#[derive(Clone, Debug)]
pub struct GeoTab {
    /// geometry nodes per element
    pub nn: usize,
    /// `vals[q * nn + i]`
    pub vals: Vec<f64>,
    /// `grads[q * nn + i][b]`: d N_i / d xi_b
    pub grads: Vec<[f64; 3]>,
    /// `hess[q * nn + i][b][c]`: d^2 N_i / d xi_b d xi_c (empty unless requested)
    pub hess: Vec<[[f64; 3]; 3]>,
}

impl GeoTab {
    pub fn new(mesh: &Mesh, points: &[[f64; 3]], hess: bool) -> GeoTab {
        let nn = mesh.geometry().nn;
        let nq = points.len();
        let mut vals = vec![0.0; nq * nn];
        let mut grads = vec![[0.0; 3]; nq * nn];
        for (q, x) in points.iter().enumerate() {
            shape(mesh, x, &mut vals[q * nn..(q + 1) * nn], &mut grads[q * nn..(q + 1) * nn]);
        }
        let mut h = vec![];
        if hess {
            h = vec![[[0.0; 3]; 3]; nq * nn];
            let lin;
            let el = if mesh.quadratic.is_none() {
                lin = ScalarElement::new(mesh.cell, 1).unwrap();
                &lin
            } else {
                quadratic_element(mesh.cell)
            };
            for (q, x) in points.iter().enumerate() {
                el.eval_hess(x, &mut h[q * nn..(q + 1) * nn]);
            }
        }
        GeoTab { nn, vals, grads, hess: h }
    }
}

/// What to compute besides the weights, inverse Jacobians, points, facet
/// normals and mesh parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    /// the Jacobian and its signed determinant at every point
    pub full: bool,
    /// unit tangents of curves (`w.t`)
    pub tangent: bool,
    /// unit normals of codimension-one cells (`w.n` on cell bases of curves
    /// in 2D and surfaces in 3D)
    pub cell_normal: bool,
    /// global orientation sign of the facets (facet bases)
    pub facet_sign: bool,
    /// second derivatives of the geometry map (opt-in, needs a `GeoTab` with
    /// `hess`)
    pub hess: bool,
}

/// Geometry of a batch of items (cells, or facets of cells), point by point:
/// entry `r * nq + q` is point `q` of item `r`.
#[derive(Default)]
pub struct Geom {
    /// integration weight: reference weight times the cell (or facet) measure
    pub w: Vec<f64>,
    /// inverse Jacobian `invj[p][e][d] = d xi_e / d x_d` (`e < tdim`,
    /// `d < gdim`): `J^-1` if `gdim == tdim`, the pseudo-inverse
    /// `J^+ = (J^T J)^-1 J^T` on curves and surfaces embedded in a higher
    /// dimension; physical gradients are `sum_e invj[e][d] dphi/dxi_e`
    pub invj: Vec<[[f64; 3]; 3]>,
    /// physical points
    pub x: Vec<[f64; 3]>,
    /// facets: unit outward normal (conormal on surfaces, `+-t` on curves);
    /// cells (with `Needs::cell_normal`): unit normal of the cell
    pub n: Vec<[f64; 3]>,
    /// mesh parameter (`|det J|^(1/tdim)`, facets: the facet measure per unit
    /// reference facet to the power `1/(tdim - 1)`, 1 for points)
    pub h: Vec<f64>,
    /// with `Needs::full`: the Jacobian `jac[p][a][b] = dx_a / dxi_b`
    /// (`a < gdim`, `b < tdim`)
    pub jac: Vec<[[f64; 3]; 3]>,
    /// with `Needs::full`: the signed `det J` (`gdim == tdim`), or the
    /// measure `sqrt(det(J^T J))` on curves and surfaces, whose orientation
    /// is given by the element's vertex order (`w.t`, `w.n`)
    pub detj: Vec<f64>,
    /// with `Needs::tangent`: unit tangent of curves
    pub t: Vec<[f64; 3]>,
    /// with `Needs::facet_sign` on facets: +1 or -1 such that `fsign * n` is
    /// the global normal of the facet, the same from both sides (scikit-fem's
    /// `entity_normal` of the facet's vertices sorted by global index; on
    /// point facets the direction of increasing reference coordinate)
    pub fsign: Vec<f64>,
    /// with `Needs::hess`: `hess[p][a][b][c] = d^2 x_a / dxi_b dxi_c`
    pub hess: Vec<[[[f64; 3]; 3]; 3]>,
}

fn reset<T: Copy>(v: &mut Vec<T>, len: usize, z: T) {
    v.clear();
    v.resize(len, z);
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: &[f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Measure of the reference facet in its own coordinates (the unit
/// interval or square, the reference triangle of measure 1/2).
fn ref_facet_measure(cell: CellType) -> f64 {
    if matches!(cell.facet_type(), crate::refcell::FacetType::Tri) {
        0.5
    } else {
        1.0
    }
}

/// Sign `s` with `entity_normal(local vertex order) = s * outward normal` of
/// local facet `lf` on the reference cell (points: the outward normal
/// itself, so that +1 is the direction of increasing coordinate).
pub fn facet_ref_sign(cell: CellType, lf: usize) -> f64 {
    let nout = cell.facet_normal(lf);
    if cell.dim() == 1 {
        return nout[0];
    }
    let (_, cols) = cell.facet_param(lf);
    let raw = if cols.len() == 1 {
        [cols[0][1], -cols[0][0], 0.0]
    } else {
        let (u, w) = (cols[0], cols[1]);
        [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]
    };
    if dot(&raw, &nout) > 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// The global orientation sign of local facet `lf` of element `e` at a point
/// where the signed `det J` is `detj` (see `Geom::fsign`).
fn facet_sign(mesh: &Mesh, e: usize, lf: usize, detj: f64) -> f64 {
    let cell = mesh.cell;
    let mut s = facet_ref_sign(cell, lf);
    if cell.dim() > 1 {
        let tv = mesh.cell_vertices(e);
        let fv = cell.facets()[lf];
        let mut g = [0usize; 4];
        for (i, &v) in fv.iter().enumerate() {
            g[i] = tv[v];
        }
        let code = crate::numbering::orientation_code(&g[..fv.len()]);
        if crate::numbering::orientation_is_odd(fv.len(), code) {
            s = -s;
        }
    }
    if mesh.gdim == cell.dim() && detj < 0.0 {
        s = -s;
    }
    s
}

/// Fill `g` (buffers reused between calls) for the items `item(r)` =
/// (element, table index, `NONE` meaning table 0), `r < nitems`. The kind of
/// the table (cell, facet or edge) says what the points integrate over; the
/// geometry element is tabulated at its points in `gtabs`.
pub fn compute(
    mesh: &Mesh,
    nitems: usize,
    item: impl Fn(usize) -> (usize, usize),
    tables: &[QTable],
    gtabs: &[GeoTab],
    needs: Needs,
    g: &mut Geom,
) {
    let nq = tables[0].points.len();
    let len = nitems * nq;
    reset(&mut g.w, len, 0.0);
    reset(&mut g.invj, len, [[0.0; 3]; 3]);
    reset(&mut g.x, len, [0.0; 3]);
    reset(&mut g.n, len, [0.0; 3]);
    reset(&mut g.h, len, 0.0);
    let opt = |on: bool| if on { len } else { 0 };
    reset(&mut g.jac, opt(needs.full), [[0.0; 3]; 3]);
    reset(&mut g.detj, opt(needs.full), 0.0);
    reset(&mut g.t, opt(needs.tangent), [0.0; 3]);
    reset(&mut g.fsign, opt(needs.facet_sign), 0.0);
    reset(&mut g.hess, opt(needs.hess), [[[0.0; 3]; 3]; 3]);
    let tdim = mesh.tdim();
    if mesh.quadratic.is_none() && mesh.gdim == tdim && tdim >= 2 {
        square_linear(mesh, nitems, &item, tables, gtabs, needs, g);
    } else {
        general(mesh, nitems, &item, tables, gtabs, needs, g);
    }
    if needs.hess {
        hessians(mesh, nitems, &item, gtabs, g);
    }
}

/// Linear geometry, `gdim == tdim` in 2D and 3D (the code before curved and
/// embedded meshes, kept as it was).
fn square_linear(
    mesh: &Mesh,
    nitems: usize,
    item: &impl Fn(usize) -> (usize, usize),
    tables: &[QTable],
    gtabs: &[GeoTab],
    needs: Needs,
    g: &mut Geom,
) {
    let dim = mesh.gdim;
    let nq = tables[0].points.len();
    let nvc = mesh.nvc();
    for r in 0..nitems {
        let (e, ti) = item(r);
        let ti = if ti == NONE { 0 } else { ti };
        let tab = &tables[ti];
        let (gv, gg) = (&gtabs[ti].vals, &gtabs[ti].grads);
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
            let jac = |q: usize| {
                let mut j = [[0.0; 3]; 3];
                for i in 0..nvc {
                    let gr = gg[q * nvc + i];
                    for a in 0..dim {
                        for b in 0..dim {
                            j[a][b] += pv[i][a] * gr[b];
                        }
                    }
                }
                j
            };
            let (det, inv, hcell) = match cached {
                Some(c) if affine => c,
                _ => {
                    let j = jac(q);
                    let (det, inv) = square_inverse(&j, dim);
                    let c = (det, inv, det.abs().powf(1.0 / dim as f64));
                    cached = Some(c);
                    c
                }
            };
            let idx = r * nq + q;
            g.invj[idx] = inv;
            g.x[idx] = x;
            if needs.full {
                // recomputed (cheap, and only when asked for)
                g.jac[idx] = jac(q);
                g.detj[idx] = det;
            }
            match tab.kind {
                TabKind::Cell => {
                    g.w[idx] = tab.weights[q] * det.abs();
                    g.h[idx] = hcell;
                }
                TabKind::Facet { lf, flip } => {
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
                    if flip {
                        n = n.map(|c| -c);
                    }
                    g.n[idx] = n;
                    // facet measure per unit reference facet (scikit-fem's
                    // |det DG|: the reference triangle has measure 1/2)
                    let fscale = tab.weights.iter().sum::<f64>() * ds / ref_facet_measure(mesh.cell);
                    g.h[idx] = fscale.powf(1.0 / (dim as f64 - 1.0));
                    if needs.facet_sign {
                        let s = facet_sign(mesh, e, lf, det);
                        g.fsign[idx] = if flip { -s } else { s };
                    }
                }
                TabKind::Edge { tref, tsign } => {
                    let j = jac(q);
                    edge_point(&j, dim, &tref, tsign, tab.weights[q], idx, needs, g);
                }
            }
        }
    }
}

/// `det J` and `J^-1` of a square Jacobian (`dim` = 1, 2 or 3).
#[inline]
pub fn square_inverse(j: &[[f64; 3]; 3], dim: usize) -> (f64, [[f64; 3]; 3]) {
    match dim {
        1 => (j[0][0], [[1.0 / j[0][0], 0.0, 0.0], [0.0; 3], [0.0; 3]]),
        2 => {
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            (det, [[j[1][1] / det, -j[0][1] / det, 0.0], [-j[1][0] / det, j[0][0] / det, 0.0], [0.0; 3]])
        }
        _ => {
            let det = det3(j);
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
        }
    }
}

/// The measure and the (pseudo-)inverse of a `gdim x tdim` Jacobian:
/// `(signed det J or sqrt(det(J^T J)), invj[e][d])`.
#[inline]
pub fn inverse(j: &[[f64; 3]; 3], gdim: usize, tdim: usize) -> (f64, [[f64; 3]; 3]) {
    if gdim == tdim {
        return square_inverse(j, gdim);
    }
    // metric G = J^T J (tdim x tdim), J^+ = G^-1 J^T
    let mut gm = [[0.0; 3]; 3];
    for b in 0..tdim {
        for c in 0..tdim {
            for a in 0..gdim {
                gm[b][c] += j[a][b] * j[a][c];
            }
        }
    }
    let (detg, ginv) = square_inverse(&gm, tdim);
    let mut inv = [[0.0; 3]; 3];
    for b in 0..tdim {
        for a in 0..gdim {
            for c in 0..tdim {
                inv[b][a] += ginv[b][c] * j[a][c];
            }
        }
    }
    (detg.sqrt(), inv)
}

/// Unit normal of a codimension-one cell (curve in 2D: `(J_2, -J_1)`, surface
/// in 3D: `J_1 x J_2`), oriented by the vertex order as in scikit-fem's
/// `MappingManifold.cell_normals`.
#[inline]
fn cell_normal(j: &[[f64; 3]; 3], gdim: usize, tdim: usize) -> [f64; 3] {
    let mut n = if gdim == 2 && tdim == 1 {
        [j[1][0], -j[0][0], 0.0]
    } else if gdim == 3 && tdim == 2 {
        [
            j[1][0] * j[2][1] - j[2][0] * j[1][1],
            j[2][0] * j[0][1] - j[0][0] * j[2][1],
            j[0][0] * j[1][1] - j[1][0] * j[0][1],
        ]
    } else {
        return [0.0; 3];
    };
    let l = norm(&n);
    for c in &mut n {
        *c /= l;
    }
    n
}

/// Every other geometry: curves, surfaces in 3D, line meshes and quadratic
/// (isoparametric) meshes.
fn general(
    mesh: &Mesh,
    nitems: usize,
    item: &impl Fn(usize) -> (usize, usize),
    tables: &[QTable],
    gtabs: &[GeoTab],
    needs: Needs,
    g: &mut Geom,
) {
    let (gdim, tdim) = (mesh.gdim, mesh.tdim());
    let geo = mesh.geometry();
    let nn = geo.nn;
    let nq = tables[0].points.len();
    let affine = mesh.affine();
    let mut pv = vec![[0.0f64; 3]; nn];
    for r in 0..nitems {
        let (e, ti) = item(r);
        let ti = if ti == NONE { 0 } else { ti };
        let tab = &tables[ti];
        let (gv, gg) = (&gtabs[ti].vals, &gtabs[ti].grads);
        for (i, &v) in geo.element_nodes(e).iter().enumerate() {
            pv[i] = geo.node(v);
        }
        let mut cached: Option<([[f64; 3]; 3], f64, [[f64; 3]; 3])> = None;
        for q in 0..nq {
            let mut x = [0.0; 3];
            for i in 0..nn {
                let val = gv[q * nn + i];
                for a in 0..gdim {
                    x[a] += val * pv[i][a];
                }
            }
            let (j, det, inv) = match cached {
                Some(c) if affine => c,
                _ => {
                    let mut j = [[0.0; 3]; 3];
                    for i in 0..nn {
                        let gr = gg[q * nn + i];
                        for a in 0..gdim {
                            for b in 0..tdim {
                                j[a][b] += pv[i][a] * gr[b];
                            }
                        }
                    }
                    let (det, inv) = inverse(&j, gdim, tdim);
                    let c = (j, det, inv);
                    cached = Some(c);
                    c
                }
            };
            let idx = r * nq + q;
            g.invj[idx] = inv;
            g.x[idx] = x;
            if needs.full {
                g.jac[idx] = j;
                g.detj[idx] = det;
            }
            if needs.tangent && tdim == 1 {
                let l = (0..gdim).map(|a| j[a][0] * j[a][0]).sum::<f64>().sqrt();
                for a in 0..gdim {
                    g.t[idx][a] = j[a][0] / l;
                }
            }
            let (lf, flip) = match tab.kind {
                TabKind::Cell => {
                    g.w[idx] = tab.weights[q] * det.abs();
                    g.h[idx] = det.abs().powf(1.0 / tdim as f64);
                    if needs.cell_normal {
                        g.n[idx] = cell_normal(&j, gdim, tdim);
                    }
                    continue;
                }
                TabKind::Edge { tref, tsign } => {
                    edge_point(&j, gdim, &tref, tsign, tab.weights[q], idx, needs, g);
                    continue;
                }
                TabKind::Facet { lf, flip } => (lf, flip),
            };
            {
                // n = J^{-T} n_ref (J^{+T} n_ref on manifolds: the conormal)
                let mut n = [0.0; 3];
                for d in 0..gdim {
                    for e2 in 0..tdim {
                        n[d] += inv[e2][d] * tab.nref[e2];
                    }
                }
                let nn_ = norm(&n);
                for d in 0..gdim {
                    n[d] /= nn_;
                }
                g.n[idx] = if flip { n.map(|c| -c) } else { n };
                if tdim == 1 {
                    // a point: measure 1
                    g.w[idx] = tab.weights[q];
                    g.h[idx] = 1.0;
                } else {
                    // Nanson: |det J| |J^-T n_ref| (sqrt(det G) |J^+T n_ref|
                    // on surfaces, the length element of the boundary edge)
                    let ds = det.abs() * nn_;
                    g.w[idx] = tab.weights[q] * ds;
                    let fscale = tab.weights.iter().sum::<f64>() * ds / ref_facet_measure(mesh.cell);
                    g.h[idx] = fscale.powf(1.0 / (tdim as f64 - 1.0));
                }
                if needs.facet_sign {
                    let s = facet_sign(mesh, e, lf, det);
                    g.fsign[idx] = if flip { -s } else { s };
                }
            }
        }
    }
}

/// An edge point: the weight `w |J tref|`, the mesh parameter `|J tref|`
/// (the edge length on straight edges, scikit-fem's `detDH`) and, if asked
/// for, the unit tangent.
#[inline]
#[allow(clippy::too_many_arguments)]
fn edge_point(j: &[[f64; 3]; 3], gdim: usize, tref: &[f64; 3], tsign: f64, w: f64, idx: usize, needs: Needs, g: &mut Geom) {
    let mut t = [0.0; 3];
    for a in 0..gdim {
        for b in 0..3 {
            t[a] += j[a][b] * tref[b];
        }
    }
    let l = norm(&t);
    g.w[idx] = w * l;
    g.h[idx] = l;
    if needs.tangent {
        g.t[idx] = t.map(|c| tsign * c / l);
    }
}

/// Second derivatives of the geometry map, `d^2 x_a / dxi_b dxi_c`.
fn hessians(mesh: &Mesh, nitems: usize, item: &impl Fn(usize) -> (usize, usize), gtabs: &[GeoTab], g: &mut Geom) {
    let (gdim, tdim) = (mesh.gdim, mesh.tdim());
    let geo = mesh.geometry();
    let nn = geo.nn;
    let nq = if nitems == 0 { 0 } else { g.x.len() / nitems };
    for r in 0..nitems {
        let (e, ti) = item(r);
        let gt = &gtabs[if ti == NONE { 0 } else { ti }];
        assert!(!gt.hess.is_empty(), "second derivatives of the geometry were not tabulated");
        let nodes = geo.element_nodes(e);
        for q in 0..nq {
            let mut h = [[[0.0; 3]; 3]; 3];
            for (i, &v) in nodes.iter().enumerate() {
                let x = geo.node(v);
                let hi = &gt.hess[q * nn + i];
                for a in 0..gdim {
                    for b in 0..tdim {
                        for c in 0..tdim {
                            h[a][b][c] += x[a] * hi[b][c];
                        }
                    }
                }
            }
            g.hess[r * nq + q] = h;
        }
    }
}

/// Physical basis data of one element component from its reference tables.
///
/// `ref_grads(r)` is the reference table of item `r` of the batch, `ns`
/// functions per point: `[q * ns + s][b] = d phi_s / d xi_b`. On return
/// `out[(r * nq + q) * ns + s]` holds the physical derivatives.
///
/// * `Identity` (H1): values are unchanged and are read from the reference
///   tables; gradients are `J^-T grad_ref` (`J^+T grad_ref` with `gdim`
///   components on curves and surfaces). Implemented.
///
/// The other maps are declared for the H(div), H(curl) and C1 elements to
/// come and return an error:
///
/// * `ContravariantPiola` (Raviart-Thomas, BDM): `phi = J phi_ref / det J`,
///   `div phi = div_ref phi_ref / det J` (signed `det J`: normal components
///   keep their orientation, as scikit-fem's `ElementHdiv.gbasis`);
/// * `CovariantPiola` (Nedelec): `phi = J^-T phi_ref`, with
///   `curl phi = J curl_ref phi_ref / det J` in 3D and
///   `curl_ref phi_ref / det J` in 2D;
/// * `DoubleContravariantPiola` (Hellan-Herrmann-Johnson):
///   `S = J S_ref J^T / det J^2`;
/// * `ElementTransform` (Hermite, Morley, Argyris): `phi = M_e phi_ref` with
///   a per-element matrix `M_e` built from `J` and the facet normals and
///   tangents (Kirby's general transformation of finite elements), instead
///   of scikit-fem's per-element Vandermonde solve in `ElementGlobal`.
///
/// The non-identity maps need `Needs::full` (`Geom::jac`, `Geom::detj`).
pub fn push_forward<'a>(
    kind: MapKind,
    geom: &Geom,
    gdim: usize,
    tdim: usize,
    nitems: usize,
    nq: usize,
    ns: usize,
    ref_grads: impl Fn(usize) -> &'a [[f64; 3]],
    out: &mut Vec<[f64; 3]>,
) -> Result<(), String> {
    match kind {
        MapKind::Identity => {
            out.clear();
            out.resize(nitems * nq * ns, [0.0; 3]);
            // dimensions as constants: the loops unroll (the summation order
            // is the same for every instantiation)
            match (gdim, tdim) {
                (1, 1) => identity_grads::<1, 1>(geom, nitems, nq, ns, &ref_grads, out),
                (2, 2) => identity_grads::<2, 2>(geom, nitems, nq, ns, &ref_grads, out),
                (3, 3) => identity_grads::<3, 3>(geom, nitems, nq, ns, &ref_grads, out),
                (2, 1) => identity_grads::<2, 1>(geom, nitems, nq, ns, &ref_grads, out),
                (3, 1) => identity_grads::<3, 1>(geom, nitems, nq, ns, &ref_grads, out),
                (3, 2) => identity_grads::<3, 2>(geom, nitems, nq, ns, &ref_grads, out),
                _ => return Err(format!("unsupported dimensions gdim={gdim}, tdim={tdim}")),
            }
            Ok(())
        }
        other => Err(format!("the {other:?} map is not implemented yet")),
    }
}

/// Number of derivative slots of the Piola tables: 0 value, 1..=3
/// gradient, 4 divergence, 5..=7 curl (the `d` of `Term::Arg`).
pub const PIOLA_SLOTS: usize = 8;

/// The physical values and derivatives of a Piola-mapped vector element
/// (`ContravariantPiola`, `CovariantPiola`; see [`push_forward`] for the
/// formulas) from the reference values `ref_vals(r)[(q * ns + s) * vd + b]`
/// and Jacobians `ref_jac(r)[(q * ns + s) * vd + b][e] = d phi_b / d xi_e`:
/// `out[(((r * nq + q) * ns + s) * vd + k) * PIOLA_SLOTS + slot]`, the
/// value of component k (slot 0), its gradient (slots 1..=gdim, with
/// `grads`: only valid on affine cells, where `J` is constant), and in
/// component 0 the divergence (slot 4, H(div)) or the curl (slots 5..,
/// H(curl): one in 2D, three in 3D). Needs `Needs::full`. Only the
/// slots in `want` (`want[slot]`) are computed; the others stay zero.
#[allow(clippy::too_many_arguments)]
pub fn piola_forward<'a>(
    kind: MapKind,
    geom: &Geom,
    nitems: usize,
    nq: usize,
    ns: usize,
    vd: usize,
    ref_vals: impl Fn(usize) -> &'a [f64],
    ref_jac: impl Fn(usize) -> &'a [[f64; 3]],
    want: [bool; PIOLA_SLOTS],
    out: &mut Vec<f64>,
) {
    const S: usize = PIOLA_SLOTS;
    let grads = want[1] || want[2] || want[3];
    let (wdiv, wcurl) = (want[4], want[5] || want[6] || want[7]);
    out.clear();
    out.resize(nitems * nq * ns * vd * S, 0.0);
    for r in 0..nitems {
        let (rv, rj) = (ref_vals(r), ref_jac(r));
        for q in 0..nq {
            let p = r * nq + q;
            let (j, inv, det) = (&geom.jac[p], &geom.invj[p], geom.detj[p]);
            for s in 0..ns {
                let base = (q * ns + s) * vd;
                let o = &mut out[((p * ns + s) * vd) * S..((p * ns + s) * vd + vd) * S];
                let v = &rv[base..base + vd];
                let jh = &rj[base..base + vd];
                match kind {
                    MapKind::ContravariantPiola => {
                        for a in 0..vd {
                            let mut x = 0.0;
                            for b in 0..vd {
                                x += j[a][b] * v[b];
                            }
                            o[a * S] = x / det;
                        }
                        if wdiv {
                            let dv: f64 = jh.iter().enumerate().map(|(b, row)| row[b]).sum();
                            o[4] = dv / det;
                        }
                        if grads {
                            for a in 0..vd {
                                for d in 0..vd {
                                    let mut x = 0.0;
                                    for b in 0..vd {
                                        for e in 0..vd {
                                            x += j[a][b] * jh[b][e] * inv[e][d];
                                        }
                                    }
                                    o[a * S + 1 + d] = x / det;
                                }
                            }
                        }
                    }
                    MapKind::CovariantPiola => {
                        for a in 0..vd {
                            let mut x = 0.0;
                            for b in 0..vd {
                                x += inv[b][a] * v[b];
                            }
                            o[a * S] = x;
                        }
                        if !wcurl {
                        } else if vd == 2 {
                            o[5] = (jh[1][0] - jh[0][1]) / det;
                        } else {
                            let c = [jh[2][1] - jh[1][2], jh[0][2] - jh[2][0], jh[1][0] - jh[0][1]];
                            for a in 0..3 {
                                o[5 + a] = (j[a][0] * c[0] + j[a][1] * c[1] + j[a][2] * c[2]) / det;
                            }
                        }
                        if grads {
                            for a in 0..vd {
                                for d in 0..vd {
                                    let mut x = 0.0;
                                    for b in 0..vd {
                                        for e in 0..vd {
                                            x += inv[b][a] * jh[b][e] * inv[e][d];
                                        }
                                    }
                                    o[a * S + 1 + d] = x;
                                }
                            }
                        }
                    }
                    _ => unreachable!("piola_forward: not a Piola map"),
                }
            }
        }
    }
}

#[inline(always)]
fn identity_grads<'a, const G: usize, const T: usize>(
    geom: &Geom,
    nitems: usize,
    nq: usize,
    ns: usize,
    ref_grads: &impl Fn(usize) -> &'a [[f64; 3]],
    out: &mut [[f64; 3]],
) {
    for r in 0..nitems {
        let rg = &ref_grads(r)[..nq * ns];
        let o = &mut out[r * nq * ns..(r + 1) * nq * ns];
        for q in 0..nq {
            let inv = &geom.invj[r * nq + q];
            for s in 0..ns {
                let gh = rg[q * ns + s];
                let mut gp = [0.0; 3];
                for d in 0..G {
                    for e in 0..T {
                        gp[d] += inv[e][d] * gh[e];
                    }
                }
                o[q * ns + s] = gp;
            }
        }
    }
}

/// `p0 + A xi`, scikit-fem's affine mapping of a reference point (used for
/// the points of the viewer on straight-sided simplices).
pub fn affine_point(mesh: &Mesh, e: usize, xi: &[f64; 3], out: &mut [f64]) {
    let tv = mesh.cell_vertices(e);
    let (gdim, tdim) = (mesh.gdim, mesh.tdim());
    for d in 0..gdim {
        let p0 = mesh.p[tv[0] * gdim + d];
        let mut s = 0.0;
        for k in 0..tdim {
            s += (mesh.p[tv[k + 1] * gdim + d] - p0) * xi[k];
        }
        out[d] = s + p0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri3d(rot: &[[f64; 3]; 3], scale: f64) -> Mesh {
        let p2 = [[0.1, 0.2], [1.3, 0.1], [0.4, 0.9], [1.2, 1.1]];
        let mut p = vec![];
        for x in p2 {
            for a in 0..3 {
                p.push(scale * (rot[a][0] * x[0] + rot[a][1] * x[1]) + 0.5 * a as f64);
            }
        }
        Mesh::new(CellType::Tri, 3, p, vec![0, 1, 2, 1, 3, 2]).unwrap()
    }

    fn rotation() -> [[f64; 3]; 3] {
        let (a, b) = (0.5f64, 0.3f64);
        let rz = [[a.cos(), -a.sin(), 0.0], [a.sin(), a.cos(), 0.0], [0.0, 0.0, 1.0]];
        let rx = [[1.0, 0.0, 0.0], [0.0, b.cos(), -b.sin()], [0.0, b.sin(), b.cos()]];
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    r[i][j] += rz[i][k] * rx[k][j];
                }
            }
        }
        r
    }

    /// Mass and stiffness on rotated and scaled triangles embedded in 3D
    /// equal those of the planar triangles.
    #[test]
    fn embedded_triangle_matrices() {
        use crate::assemble::{assemble, Assembled, Basis};
        use crate::element::Element;
        use crate::form::{compile, FormKind, TNode};
        use std::sync::Arc;
        let node = |op: &str, args: Vec<usize>, ints: Vec<i64>, floats: Vec<f64>, shape: Vec<usize>| TNode { op: op.into(), args, ints, floats, shape };
        // sum(grad u * grad v) + u v, with grad of length gdim
        let form = |gdim: usize| {
            let nodes = vec![
                node("trial", vec![], vec![0, 1], vec![], vec![gdim]),
                node("test", vec![], vec![0, 1], vec![], vec![gdim]),
                node("mul", vec![0, 1], vec![], vec![], vec![gdim]),
                node("sum", vec![2], vec![], vec![], vec![]),
                node("trial", vec![], vec![0, 0], vec![], vec![]),
                node("test", vec![], vec![0, 0], vec![], vec![]),
                node("mul", vec![4, 5], vec![], vec![], vec![]),
                node("add", vec![3, 6], vec![], vec![], vec![]),
            ];
            compile(&nodes, 7, FormKind::Bilinear).unwrap()
        };
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let flat = {
            let m = tri3d(&id, 1.0);
            let p: Vec<f64> = (0..4).flat_map(|v| [m.p[3 * v], m.p[3 * v + 1]]).collect();
            Mesh::new(CellType::Tri, 2, p, m.t.clone()).unwrap()
        };
        for spec in ["TriP1", "TriP2"] {
            let mat = |m: Mesh, gdim: usize| {
                let b = Basis::new(Arc::new(m), Arc::new(Element::parse(spec).unwrap()), None, None).unwrap();
                match assemble(&form(gdim), &b, &b, &[], false).unwrap() {
                    Assembled::Matrix(c) => {
                        let mut d = vec![0.0; c.nrows * c.ncols];
                        for i in 0..c.nrows {
                            for k in c.rowptr[i]..c.rowptr[i + 1] {
                                d[i * c.ncols + c.colidx[k]] += c.vals[k];
                            }
                        }
                        d
                    }
                    _ => unreachable!(),
                }
            };
            let a = mat(flat.clone(), 2);
            let b = mat(tri3d(&rotation(), 1.0), 3);
            assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-12), "{spec}");
            // scaled by 2 in 3D against the planar triangles scaled by 2:
            // the same matrices, and for the stiffness part (planar, scale 1
            // vs 2) the same values, as the 2D stiffness is scale invariant
            let flat2 = {
                let p: Vec<f64> = flat.p.iter().map(|x| 2.0 * x).collect();
                Mesh::new(CellType::Tri, 2, p, flat.t.clone()).unwrap()
            };
            let c = mat(tri3d(&rotation(), 2.0), 3);
            let d = mat(flat2, 2);
            assert!(c.iter().zip(&d).all(|(x, y)| (x - y).abs() < 1e-11), "{spec} scaled");
            assert!(c.iter().zip(&a).any(|(x, y)| (x - y).abs() > 1e-3), "{spec}: the mass part scales");
        }
    }

    /// The pseudo-inverse of an embedded Jacobian is a left inverse, and the
    /// measure is |J1 x J2|.
    #[test]
    fn pseudo_inverse() {
        let j = [[1.0, 0.3, 0.0], [0.2, 1.5, 0.0], [0.4, -0.7, 0.0]];
        let (m, inv) = inverse(&j, 3, 2);
        for b in 0..2 {
            for c in 0..2 {
                let s: f64 = (0..3).map(|a| inv[b][a] * j[a][c]).sum();
                assert!((s - if b == c { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
        let cr = [j[1][0] * j[2][1] - j[2][0] * j[1][1], j[2][0] * j[0][1] - j[0][0] * j[2][1], j[0][0] * j[1][1] - j[1][0] * j[0][1]];
        assert!((m - norm(&cr)).abs() < 1e-14);
        // curves: |J|
        let j = [[3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0; 3]];
        let (m, inv) = inverse(&j, 2, 1);
        assert!((m - 5.0).abs() < 1e-15 && (inv[0][0] - 3.0 / 25.0).abs() < 1e-15);
    }

    /// Second derivatives of the geometry map against finite differences of
    /// the Jacobian, for P1/Q1 and P2/Q2 geometries.
    #[test]
    fn geometry_hessian_matches_finite_differences() {
        let cells = [CellType::Line, CellType::Tri, CellType::Quad, CellType::Tet, CellType::Hex];
        for cell in cells {
            let tdim = cell.dim();
            // one element, nodes perturbed by a smooth nonlinear map
            let nv = cell.nverts();
            let p: Vec<f64> = cell.vertices().iter().flat_map(|v| v[..tdim].to_vec()).collect();
            let lin = Mesh::new(cell, tdim, p, (0..nv).collect()).unwrap();
            for quadratic in [false, true] {
                let mut m = lin.to_quadratic();
                let geo = m.quadratic.as_ref().unwrap();
                let mut dl = geo.doflocs.clone();
                for n in 0..dl.len() / tdim {
                    let x: Vec<f64> = dl[n * tdim..(n + 1) * tdim].to_vec();
                    for a in 0..tdim {
                        dl[n * tdim + a] = x[a] + 0.1 * (x[(a + 1) % tdim] * x[a] + 0.3 * x[(a + tdim - 1) % tdim].powi(2));
                    }
                }
                m = if quadratic { lin.with_quadratic(dl).unwrap() } else { lin.clone() };
                let xi = [0.23, 0.31, 0.17];
                let qt = |pts: Vec<[f64; 3]>| QTable::cell(pts.clone(), vec![1.0; pts.len()]);
                let eps = 1e-6;
                let mut pts = vec![xi];
                for b in 0..tdim {
                    for s in [-1.0, 1.0] {
                        let mut y = xi;
                        y[b] += s * eps;
                        pts.push(y);
                    }
                }
                let tab = qt(pts.clone());
                let gt = GeoTab::new(&m, &pts, true);
                let mut g = Geom::default();
                compute(&m, 1, |_| (0, NONE), &[tab], &[gt], Needs { full: true, hess: true, ..Default::default() }, &mut g);
                for a in 0..tdim {
                    for b in 0..tdim {
                        for c in 0..tdim {
                            let fd = (g.jac[2 + 2 * c][a][b] - g.jac[1 + 2 * c][a][b]) / (2.0 * eps);
                            assert!((g.hess[0][a][b][c] - fd).abs() < 1e-7, "{cell:?} quadratic={quadratic} {a}{b}{c}");
                        }
                    }
                }
            }
        }
    }
}
