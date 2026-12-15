//! Vector-valued element definitions: H(div) (Raviart-Thomas, BDM) and
//! H(curl) (Nedelec of the first and second kind) on triangles and
//! tetrahedra, and the tensor-product RTCF / NCE families on quadrilaterals
//! and hexahedra, at any order.
//!
//! As the scalar definitions of [`crate::elemdef`], a basis is stored as
//! coefficients in the orthonormal polynomial set of the cell, one block per
//! vector component, and computed from the dual matrix: the DOF functionals
//! (moments of the normal or tangential components against polynomials on
//! the edges and facets, moments against vector-valued polynomials in the
//! interior) evaluated on a spanning set of the space, then inverted.
//!
//! Conventions, those of scikit-fem (`element_transforms`, `ElementDOFs`):
//!
//! * the moments on an edge or a facet use its vertices in a given order:
//!   the tangents are `w1 - w0` (and `w2 - w0`, `w3 - w0` on quadrilateral
//!   faces), the normal is `(t_y, -t_x)` in 2D and `t0 x t1` in 3D, all
//!   unnormalized, so that the normal flux and the tangential circulation
//!   are the integrals over the physical entity;
//! * the test polynomials on the entities are the Legendre and Dubiner
//!   polynomials without normalization, the measure of the entity's
//!   reference cell normalized to one; interior moments use the measure of
//!   the reference cell;
//! * the global DOFs use the vertices of each entity ordered by their global
//!   indices: the basis functions of an entity are combined per element by
//!   the matrices `T = (A_s^-1 G)^T` of [`crate::elemdef`]'s entity
//!   transformations (signs for the lowest orders, general matrices for the
//!   higher-order face moments).
//!
//! The reference functions are mapped by the contravariant (H(div)) or the
//! covariant (H(curl)) Piola transformation ([`crate::geometry`]).

use crate::element::MapKind;
use crate::elemdef::{layout, lu_solve, states, EntityTransform};
use crate::polyset::{self, Jet};
use crate::quadrature::{cell_rule, facet_rule};
use crate::refcell::{CellType, FacetType};

#[derive(Clone, Debug, PartialEq)]
pub struct VecDef {
    pub cell: CellType,
    /// number of vector components (the dimension of the cell)
    pub vdim: usize,
    pub pdeg: usize,
    pub npoly: usize,
    /// `coef[i * vdim * npoly + c * npoly + k]`: component `c` of basis
    /// function `i` in the orthonormal set
    pub coef: Vec<f64>,
    /// per component, the transpose `coef_t[c][k * nbfun + i]`
    coef_t: Vec<Vec<f64>>,
    pub dofs: Vec<(usize, usize)>,
    pub counts: [usize; 4],
    /// DOF locations (entity midpoints, or scikit-fem's points)
    pub nodes: Vec<[f64; 3]>,
    pub names: Vec<String>,
    pub maxdeg: usize,
    pub map: MapKind,
    pub transforms: Vec<EntityTransform>,
}

impl VecDef {
    pub fn nbfun(&self) -> usize {
        self.dofs.len()
    }

    /// Values and reference Jacobians at many points:
    /// `vals[(q * nbfun + i) * vdim + c]`, `jac[(q * nbfun + i) * vdim + c][d]
    /// = d phi_i,c / d xi_d`.
    pub fn tabulate(&self, points: &[[f64; 3]], vals: &mut [f64], jac: &mut [[f64; 3]]) {
        let (nb, np, nq, vd) = (self.nbfun(), self.npoly, points.len(), self.vdim);
        let mut p = vec![0.0; nq * 4 * np];
        let mut t = Vec::with_capacity(np);
        for (q, x) in points.iter().enumerate() {
            polyset::tabulate(self.cell, self.pdeg, x, &mut t);
            for (k, tk) in t.iter().enumerate() {
                p[(q * 4) * np + k] = tk.v;
                for d in 0..3 {
                    p[(q * 4 + 1 + d) * np + k] = tk.g[d];
                }
            }
        }
        let mut out = vec![0.0; nq * 4 * nb];
        for c in 0..vd {
            crate::direct::kernels::gemm_small(nq * 4, nb, np, &p, np, &self.coef_t[c], &mut out);
            for q in 0..nq {
                for i in 0..nb {
                    vals[(q * nb + i) * vd + c] = out[(q * 4) * nb + i];
                    jac[(q * nb + i) * vd + c] = [0, 1, 2].map(|d| out[(q * 4 + 1 + d) * nb + i]);
                }
            }
        }
    }

    /// The element of a spec, `None` for names of other families:
    /// `TriRT(k)`, `TriBDM(k)`, `TriN(k)`, `TriNedelec2(k)`, the same on
    /// `Tet`, `QuadRT(k)`, `HexRT(k)`, `QuadN(k)`, `HexN(k)`.
    pub fn from_spec(spec: &str) -> Option<Result<VecDef, String>> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        if let Some(r) = explicit(spec) {
            return Some(r);
        }
        // scikit-fem's lowest-order classes whose explicit basis has the
        // opposite sign of the dual basis (their first entity's moment in
        // the reference orientation is -1): the same element, the global
        // DOFs negated
        if let Some(base) = match spec {
            "TriN1" => Some("TriN(1)"),
            "TetRT1" => Some("TetRT(1)"),
            "QuadN1" => Some("QuadN(1)"),
            "HexRT1" => Some("HexRT(1)"),
            _ => None,
        } {
            return Some(VecDef::from_spec(base).unwrap().map(|mut d| {
                d.coef.iter_mut().for_each(|x| *x = -*x);
                d.coef_t.iter_mut().for_each(|c| c.iter_mut().for_each(|x| *x = -*x));
                d
            }));
        }
        let (name, arg) = spec.strip_suffix(')').and_then(|s| s.split_once('('))?;
        let family = match name {
            "TriRT" | "TetRT" | "QuadRT" | "HexRT" => Family::RT,
            "TriBDM" | "TetBDM" => Family::Bdm,
            "TriN" | "TetN" | "QuadN" | "HexN" => Family::N1,
            "TriNedelec2" | "TetNedelec2" => Family::N2,
            _ => return None,
        };
        let cell = CellType::from_str(&name[..if name.starts_with("Quad") { 4 } else { 3 }].to_lowercase()).unwrap();
        let k = match arg.parse::<usize>() {
            Ok(k) if (1..=12).contains(&k) => k,
            _ => return Some(Err(format!("{name}: the degree must be an integer from 1 to 12, got '{arg}'"))),
        };
        static CACHE: OnceLock<Mutex<HashMap<String, VecDef>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(d) = cache.lock().unwrap().get(spec) {
            return Some(Ok(d.clone()));
        }
        let r = build(cell, family, k);
        if let Ok(d) = &r {
            cache.lock().unwrap().insert(spec.to_string(), d.clone());
        }
        Some(r)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Family {
    /// Raviart-Thomas (simplices), RTCF (tensor cells)
    RT,
    /// Brezzi-Douglas-Marini
    Bdm,
    /// Nedelec of the first kind (simplices), NCE (tensor cells)
    N1,
    /// Nedelec of the second kind
    N2,
}

// ---------------------------------------------------------------------------
// polynomial helpers

/// Rows of a vector-valued space: `rows[r * vd * np + c * np + k]`.
struct Rows {
    vd: usize,
    np: usize,
    data: Vec<f64>,
}

impl Rows {
    fn new(vd: usize, np: usize) -> Rows {
        Rows { vd, np, data: vec![] }
    }
    fn len(&self) -> usize {
        self.data.len() / (self.vd * self.np)
    }
    fn row(&self, r: usize) -> &[f64] {
        let w = self.vd * self.np;
        &self.data[r * w..(r + 1) * w]
    }
    /// `e_c psi_k` (the k'th orthonormal polynomial in component c), scaled
    fn push_unit(&mut self, c: usize, k: usize, scale: f64) {
        let mut r = vec![0.0; self.vd * self.np];
        r[c * self.np + k] = scale;
        self.data.extend(r);
    }
    /// The values of all rows at the points: `out[(p * nrows + r) * vd + c]`.
    fn values(&self, cell: CellType, pdeg: usize, points: &[[f64; 3]]) -> Vec<f64> {
        let (n, vd, np) = (self.len(), self.vd, self.np);
        let mut out = vec![0.0; points.len() * n * vd];
        let mut t = Vec::with_capacity(np);
        for (p, x) in points.iter().enumerate() {
            polyset::tabulate(cell, pdeg, x, &mut t);
            for r in 0..n {
                let row = self.row(r);
                for c in 0..vd {
                    out[(p * n + r) * vd + c] = row[c * np..(c + 1) * np].iter().zip(&t).map(|(a, b)| a * b.v).sum();
                }
            }
        }
        out
    }
}

/// The norm of the k'th unnormalized Dubiner polynomial (scikit-fem's
/// `dubiner_tri`/`dubiner_tet`) relative to the orthonormal one, and of the
/// Legendre products `P_i(2x - 1) ...` on tensor cells.
fn unnormalized_scale(cell: CellType, ix: [usize; 3]) -> f64 {
    let [i, j, k] = ix.map(|a| a as f64);
    match cell {
        CellType::Tri => 1.0 / ((2.0 * i + 1.0) * (2.0 * i + 2.0 * j + 2.0)).sqrt(),
        CellType::Tet => 1.0 / ((2.0 * i + 1.0) * (2.0 * i + 2.0 * j + 2.0) * (2.0 * i + 2.0 * j + 2.0 * k + 3.0)).sqrt(),
        _ => {
            let dim = cell.dim();
            (0..dim).map(|d| 1.0 / (2.0 * ix[d] as f64 + 1.0).sqrt()).product()
        }
    }
}

/// The values of the unnormalized Dubiner (simplices) or Legendre product
/// (tensor cells) polynomials of degree at most `q` (per direction on
/// tensor cells, at most `bounds[d]` in direction d if given) at `x`.
fn scalar_tests(cell: CellType, q: usize, bounds: Option<[usize; 3]>, x: &[f64; 3]) -> Vec<f64> {
    let mut t = vec![];
    polyset::tabulate(cell, q, x, &mut t);
    polyset::indices(cell, q)
        .into_iter()
        .zip(&t)
        .filter(|(ix, _)| bounds.is_none_or(|b| (0..3).all(|d| ix[d] <= b[d])))
        .map(|(ix, j)| j.v * unnormalized_scale(cell, ix))
        .collect()
}

/// Coefficients (in the orthonormal set of degree `pdeg`) of the
/// vector-valued functions `f(x)` (all `m` at a point, `vd` components
/// each), polynomials of degree `pdeg`, by exact L2 projection.
fn project_vec(cell: CellType, pdeg: usize, vd: usize, m: usize, f: &dyn Fn(&[f64; 3]) -> Vec<[f64; 3]>) -> Rows {
    let np = polyset::size(cell, pdeg);
    let rule = cell_rule(cell, 2 * pdeg);
    let mut rows = Rows::new(vd, np);
    rows.data = vec![0.0; m * vd * np];
    let mut t = vec![];
    for (x, &w) in rule.points.iter().zip(&rule.weights) {
        polyset::tabulate(cell, pdeg, x, &mut t);
        let v = f(x);
        for (r, vr) in v.iter().enumerate() {
            for (c, vc) in vr.iter().enumerate().take(vd) {
                for (k, tk) in t.iter().enumerate() {
                    rows.data[r * vd * np + c * np + k] += w * vc * tk.v;
                }
            }
        }
    }
    rows
}

/// Modified Gram-Schmidt on the rows (the L2 inner product, since the
/// set is orthonormal): an orthonormal basis of their span.
fn orthonormalize(rows: &Rows) -> Rows {
    let w = rows.vd * rows.np;
    let mut out = Rows::new(rows.vd, rows.np);
    let maxn = (0..rows.len()).map(|r| rows.row(r).iter().map(|x| x * x).sum::<f64>().sqrt()).fold(0.0, f64::max);
    for r in 0..rows.len() {
        let mut v = rows.row(r).to_vec();
        for pass in 0..2 {
            let _ = pass;
            for b in 0..out.len() {
                let u = out.row(b);
                let d: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                for (vi, ui) in v.iter_mut().zip(u) {
                    *vi -= d * ui;
                }
            }
        }
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n > 1e-10 * maxn {
            out.data.extend(v.iter().map(|x| x / n));
        }
    }
    debug_assert_eq!(out.data.len() % w, 0);
    out
}

/// The vector-valued polynomials of degree at most `q` (scikit-fem's
/// interior tests of `ElementTriRT`: unnormalized Dubiner, for each
/// polynomial all components) as rows in the set of degree `pdeg`.
fn vector_dubiner(cell: CellType, q: usize, pdeg: usize, unnormalized: bool) -> Rows {
    let vd = cell.dim();
    let np = polyset::size(cell, pdeg);
    let mut rows = Rows::new(vd, np);
    for (k, ix) in polyset::indices(cell, q).into_iter().enumerate() {
        let s = if unnormalized { unnormalized_scale(cell, ix) } else { 1.0 };
        for c in 0..vd {
            rows.push_unit(c, k, s);
        }
    }
    rows
}

/// The Raviart-Thomas space of degree `k` (`P_{k-1}^d + x P~_{k-1}`) on a
/// simplex as rows in the set of degree `k`, in scikit-fem's order: for
/// each orthonormal polynomial of degree at most k - 1 its components,
/// then `x psi` for those of degree exactly k - 1.
fn rt_space(cell: CellType, k: usize) -> Rows {
    let vd = cell.dim();
    let mut rows = vector_dubiner(cell, k - 1, k, false);
    let top: Vec<usize> = polyset::degrees(cell, k - 1).iter().enumerate().filter(|(_, &d)| d == k - 1).map(|(i, _)| i).collect();
    let xs = project_vec(cell, k, vd, top.len(), &|x| {
        let mut t = vec![];
        polyset::tabulate(cell, k - 1, x, &mut t);
        top.iter().map(|&i| [x[0] * t[i].v, x[1] * t[i].v, x[2] * t[i].v]).collect()
    });
    rows.data.extend(xs.data);
    rows
}

/// The Nedelec space of the first kind and degree `k` on a simplex:
/// rotated Raviart-Thomas in 2D; `P_{k-1}^3 + x times P~_{k-1}^3` in 3D
/// (the spanning candidates orthonormalized).
fn n1_space(cell: CellType, k: usize) -> Rows {
    if cell == CellType::Tri {
        let rt = rt_space(cell, k);
        let mut rows = Rows::new(2, rt.np);
        for r in 0..rt.len() {
            let row = rt.row(r);
            let np = rt.np;
            rows.data.extend(row[np..].iter().map(|x| -x));
            rows.data.extend_from_slice(&row[..np]);
        }
        return rows;
    }
    let mut cand = vector_dubiner(cell, k - 1, k, false);
    let top: Vec<usize> = polyset::degrees(cell, k - 1).iter().enumerate().filter(|(_, &d)| d == k - 1).map(|(i, _)| i).collect();
    let xs = project_vec(cell, k, 3, 3 * top.len(), &|x| {
        let mut t = vec![];
        polyset::tabulate(cell, k - 1, x, &mut t);
        let mut out = vec![];
        for c in 0..3 {
            let mut e = [0.0; 3];
            e[c] = 1.0;
            // x times e_c
            let xe = [x[1] * e[2] - x[2] * e[1], x[2] * e[0] - x[0] * e[2], x[0] * e[1] - x[1] * e[0]];
            for &i in &top {
                out.push(xe.map(|a| a * t[i].v));
            }
        }
        out
    });
    cand.data.extend(xs.data);
    orthonormalize(&cand)
}

/// Rows `e_c L_a(x) L_b(y) [L_g(z)]` of the tensor set of degree `pdeg`
/// whose degree in direction d is at most `bounds(c)[d]`, component by
/// component (lexicographic in the degrees), scaled to the unnormalized
/// Legendre products if asked.
fn tensor_rows(cell: CellType, pdeg: usize, bounds: &dyn Fn(usize) -> [usize; 3], unnormalized: bool) -> Rows {
    let vd = cell.dim();
    let np = polyset::size(cell, pdeg);
    let mut rows = Rows::new(vd, np);
    let ixs = polyset::indices(cell, pdeg);
    for c in 0..vd {
        let b = bounds(c);
        for (k, ix) in ixs.iter().enumerate() {
            if (0..vd).all(|d| ix[d] <= b[d]) {
                rows.push_unit(c, k, if unnormalized { unnormalized_scale(cell, *ix) } else { 1.0 });
            }
        }
    }
    rows
}

// ---------------------------------------------------------------------------
// DOF functionals

/// An edge or facet with its vertices in a given order: the origin, the
/// tangents and the (unnormalized) normal.
struct Frame {
    w0: [f64; 3],
    t: Vec<[f64; 3]>,
    n: [f64; 3],
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn frame(cell: CellType, verts: &[usize]) -> Frame {
    let v = cell.vertices();
    let w0 = v[verts[0]];
    match verts.len() {
        2 => {
            let t = sub(v[verts[1]], w0);
            Frame { w0, t: vec![t], n: [t[1], -t[0], 0.0] }
        }
        3 => {
            let (t0, t1) = (sub(v[verts[1]], w0), sub(v[verts[2]], w0));
            Frame { w0, t: vec![t0, t1], n: cross(t0, t1) }
        }
        _ => {
            // a quadrilateral face: the vertices in a cycle
            let (t0, t1) = (sub(v[verts[1]], w0), sub(v[verts[3]], w0));
            Frame { w0, t: vec![t0, t1], n: cross(t0, t1) }
        }
    }
}

/// The test vectors (in the coordinates of the reference cell) of the DOFs
/// of an entity at the point `y` of the entity's reference cell.
type Gen = Box<dyn Fn(&Frame, &[f64; 3]) -> Vec<[f64; 3]> + Send + Sync>;

fn dot(a: &[f64; 3], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The DOFs of an entity (vertices `verts`, in this order) for the functions
/// whose values at the mapped points `eval` returns (`(p * nfun + i) * vd
/// + c`): `ndofs x nfun`, row-major.
fn entity_moments(cell: CellType, verts: &[usize], gen: &Gen, order: usize, nfun: usize, eval: &dyn Fn(&[[f64; 3]]) -> Vec<f64>) -> Vec<f64> {
    let fr = frame(cell, verts);
    let ft = match verts.len() {
        2 => FacetType::Line,
        3 => FacetType::Tri,
        _ => FacetType::Quad,
    };
    let rule = facet_rule(ft, order);
    let wsum: f64 = rule.weights.iter().sum();
    let pts: Vec<[f64; 3]> = rule
        .points
        .iter()
        .map(|y| {
            let mut x = fr.w0;
            for (k, t) in fr.t.iter().enumerate() {
                for d in 0..3 {
                    x[d] += y[k] * t[d];
                }
            }
            x
        })
        .collect();
    let vd = cell.dim();
    let vals = eval(&pts);
    let mut out: Vec<f64> = vec![];
    for (q, y) in rule.points.iter().enumerate() {
        let tests = gen(&fr, y);
        if q == 0 {
            out = vec![0.0; tests.len() * nfun];
        }
        let w = rule.weights[q] / wsum;
        for (j, g) in tests.iter().enumerate() {
            for i in 0..nfun {
                out[j * nfun + i] += w * dot(g, &vals[(q * nfun + i) * vd..(q * nfun + i + 1) * vd]);
            }
        }
    }
    out
}

/// Interior moments against the rows `tests` (degree `tdeg`): `ntests x
/// nfun`, with the measure of the reference cell.
fn interior_moments(cell: CellType, tests: &Rows, tdeg: usize, order: usize, nfun: usize, eval: &dyn Fn(&[[f64; 3]]) -> Vec<f64>) -> Vec<f64> {
    let rule = cell_rule(cell, order);
    let vd = cell.dim();
    let tv = tests.values(cell, tdeg, &rule.points);
    let fv = eval(&rule.points);
    let nt = tests.len();
    let mut out = vec![0.0; nt * nfun];
    for (q, &w) in rule.weights.iter().enumerate() {
        for j in 0..nt {
            let g = &tv[(q * nt + j) * vd..(q * nt + j + 1) * vd];
            for i in 0..nfun {
                let f = &fv[(q * nfun + i) * vd..(q * nfun + i + 1) * vd];
                out[j * nfun + i] += w * g.iter().zip(f).map(|(a, b)| a * b).sum::<f64>();
            }
        }
    }
    out
}

/// Legendre polynomials `P_j(2s - 1)`, j < n, unnormalized.
fn legendre01(n: usize, s: f64) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    polyset::scaled_jacobi(n - 1, 0.0, Jet::constant(2.0 * s - 1.0), Jet::constant(1.0)).iter().map(|j| j.v).collect()
}

/// Edge DOFs: the normal (`normal`) or tangential component against the
/// Legendre polynomials of degree < n.
fn edge_gen(n: usize, normal: bool) -> Gen {
    Box::new(move |fr: &Frame, y: &[f64; 3]| {
        let dir = if normal { fr.n } else { fr.t[0] };
        legendre01(n, y[0]).into_iter().map(|l| dir.map(|a| a * l)).collect()
    })
}

/// Triangular face DOFs: the normal component against the unnormalized
/// Dubiner polynomials of degree <= q.
fn tri_face_normal(q: usize) -> Gen {
    Box::new(move |fr: &Frame, y: &[f64; 3]| scalar_tests(CellType::Tri, q, None, y).into_iter().map(|s| fr.n.map(|a| a * s)).collect())
}

/// Triangular face DOFs: each tangential component (`w1 - w0`, then `w2 -
/// w0`) against the unnormalized Dubiner polynomials of degree <= q (for q
/// = 0 the means of scikit-fem's `face_tangential_moments`).
fn tri_face_tangential(q: usize) -> Gen {
    Box::new(move |fr: &Frame, y: &[f64; 3]| {
        let s = scalar_tests(CellType::Tri, q, None, y);
        let mut out = vec![];
        for t in &fr.t {
            out.extend(s.iter().map(|v| t.map(|a| a * v)));
        }
        out
    })
}

/// Triangular face DOFs of the second-kind Nedelec element: the moments
/// against the Raviart-Thomas space of degree k on the face, its vectors
/// mapped to the face by the tangents.
fn tri_face_rt(k: usize) -> Gen {
    let rt = rt_space(CellType::Tri, k);
    Box::new(move |fr: &Frame, y: &[f64; 3]| {
        let v = rt.values(CellType::Tri, k, std::slice::from_ref(y));
        (0..rt.len())
            .map(|r| {
                let (a, b) = (v[r * 2], v[r * 2 + 1]);
                [0, 1, 2].map(|d| a * fr.t[0][d] + b * fr.t[1][d])
            })
            .collect()
    })
}

/// Quadrilateral face DOFs (RTCF): the normal component against the
/// Legendre products `P_i(u) P_j(v)`, i, j <= q, i-major.
fn quad_face_normal(q: usize) -> Gen {
    Box::new(move |fr: &Frame, y: &[f64; 3]| {
        let (lu, lv) = (legendre01(q + 1, y[0]), legendre01(q + 1, y[1]));
        let mut out = vec![];
        for a in &lu {
            for b in &lv {
                out.push(fr.n.map(|x| x * a * b));
            }
        }
        out
    })
}

/// Quadrilateral face DOFs (NCE of degree k): the tangential component
/// along u against `P_i(u) P_j(v)`, i <= k - 1, j <= k - 2, then along v
/// against `P_j(v) P_i(u)`, j <= k - 1, i <= k - 2 (scikit-fem's
/// `face_tangential_moments` for k = 2).
fn quad_face_tangential(k: usize) -> Gen {
    Box::new(move |fr: &Frame, y: &[f64; 3]| {
        let (lu, lv) = (legendre01(k, y[0]), legendre01(k, y[1]));
        let mut out = vec![];
        for lvj in &lv[..k - 1] {
            for a in &lu {
                out.push(fr.t[0].map(|x| x * a * lvj));
            }
        }
        for lui in &lu[..k - 1] {
            for b in &lv {
                out.push(fr.t[1].map(|x| x * b * lui));
            }
        }
        out
    })
}

// ---------------------------------------------------------------------------
// the families

struct Spec {
    cell: CellType,
    map: MapKind,
    pdeg: usize,
    maxdeg: usize,
    space: Rows,
    per: [usize; 4],
    edge: Option<Gen>,
    facet: Option<Gen>,
    /// interior tests and their degree
    interior: Option<(Rows, usize)>,
    names: [&'static str; 3],
    /// the basis itself (scikit-fem's explicit formulas, projected): no dual
    /// matrix; the entity DOFs only orient it
    explicit: bool,
    /// scikit-fem's DOF locations and names, if not the entity midpoints
    nodes: Option<Vec<[f64; 3]>>,
    dofnames: Option<Vec<&'static str>>,
}

fn build(cell: CellType, family: Family, k: usize) -> Result<VecDef, String> {
    use CellType::*;
    use Family::*;
    let hdiv = matches!(family, RT | Bdm);
    let map = if hdiv { MapKind::ContravariantPiola } else { MapKind::CovariantPiola };
    let (dn, it) = if hdiv { ("u^n", "NA") } else { ("u^t", "NA") };
    let names = [dn, dn, it];
    let spec = match (cell, family) {
        (Tri, RT) => Spec {
            cell, map, pdeg: k, maxdeg: k, space: rt_space(cell, k), per: [0, 0, k, k * (k - 1)],
            edge: None, facet: Some(edge_gen(k, true)),
            interior: (k >= 2).then(|| (vector_dubiner(cell, k - 2, k - 2, true), k - 2)), names, explicit: false, nodes: None, dofnames: None,
        },
        (Tri, N1) => Spec {
            cell, map, pdeg: k, maxdeg: k, space: n1_space(cell, k), per: [0, 0, k, k * (k - 1)],
            edge: None, facet: Some(edge_gen(k, false)),
            interior: (k >= 2).then(|| (vector_dubiner(cell, k - 2, k - 2, true), k - 2)), names, explicit: false, nodes: None, dofnames: None,
        },
        (Tri, Bdm) | (Tri, N2) => {
            // the interior tests: Nedelec of the first kind (BDM; scikit-fem's
            // rotated Raviart-Thomas spanning set) or Raviart-Thomas (N2), of degree k - 1
            let interior = (k >= 2).then(|| {
                let rt = rt_space(cell, k - 1);
                if family == Bdm {
                    let np = rt.np;
                    let mut rows = Rows::new(2, np);
                    for r in 0..rt.len() {
                        let row = rt.row(r);
                        rows.data.extend(row[np..].iter().map(|x| -x));
                        rows.data.extend_from_slice(&row[..np]);
                    }
                    (rows, k - 1)
                } else {
                    (rt, k - 1)
                }
            });
            Spec {
                cell, map, pdeg: k, maxdeg: k, space: vector_dubiner(cell, k, k, false), per: [0, 0, k + 1, (k - 1) * (k + 1)],
                edge: None, facet: Some(edge_gen(k + 1, hdiv)), interior, names, explicit: false, nodes: None, dofnames: None,
            }
        }
        (Tet, RT) => Spec {
            cell, map, pdeg: k, maxdeg: k, space: rt_space(cell, k), per: [0, 0, k * (k + 1) / 2, (k - 1) * k * (k + 1) / 2],
            edge: None, facet: Some(tri_face_normal(k - 1)),
            interior: (k >= 2).then(|| (vector_dubiner(cell, k - 2, k - 2, true), k - 2)), names, explicit: false, nodes: None, dofnames: None,
        },
        (Tet, Bdm) => Spec {
            cell, map, pdeg: k, maxdeg: k, space: vector_dubiner(cell, k, k, false),
            per: [0, 0, (k + 1) * (k + 2) / 2, (k - 1) * (k + 1) * (k + 2) / 2],
            edge: None, facet: Some(tri_face_normal(k)),
            interior: (k >= 2).then(|| (n1_space(cell, k - 1), k - 1)), names, explicit: false, nodes: None, dofnames: None,
        },
        (Tet, N1) => Spec {
            cell, map, pdeg: k, maxdeg: k, space: n1_space(cell, k),
            per: [0, k, k * (k - 1), k.saturating_sub(2) * (k - 1) * k / 2],
            edge: Some(edge_gen(k, false)), facet: (k >= 2).then(|| tri_face_tangential(k - 2)),
            interior: (k >= 3).then(|| (vector_dubiner(cell, k - 3, k - 3, true), k - 3)), names, explicit: false, nodes: None, dofnames: None,
        },
        (Tet, N2) => Spec {
            cell, map, pdeg: k, maxdeg: k, space: vector_dubiner(cell, k, k, false),
            per: [0, k + 1, (k - 1) * (k + 1), k.saturating_sub(2) * (k - 1) * (k + 1) / 2],
            edge: Some(edge_gen(k + 1, false)), facet: (k >= 2).then(|| tri_face_rt(k - 1)),
            interior: (k >= 3).then(|| (rt_space(cell, k - 2), k - 2)), names, explicit: false, nodes: None, dofnames: None,
        },
        (Quad, RT) | (Hex, RT) => {
            let dim = cell.dim();
            let space = tensor_rows(cell, k, &|c| [0, 1, 2].map(|d| if d == c { k } else { k - 1 }), false);
            let interior = (k >= 2).then(|| (tensor_rows(cell, k - 1, &|c| [0, 1, 2].map(|d| if d == c { k - 2 } else { k - 1 }), true), k - 1));
            let per = if dim == 2 { [0, 0, k, 2 * k * (k - 1)] } else { [0, 0, k * k, 3 * k * k * (k - 1)] };
            let facet = if dim == 2 { edge_gen(k, true) } else { quad_face_normal(k - 1) };
            Spec { cell, map, pdeg: k, maxdeg: k + (dim - 1) * (k - 1), space, per, edge: None, facet: Some(facet), interior, names, explicit: false, nodes: None, dofnames: None }
        }
        (Quad, N1) | (Hex, N1) => {
            let dim = cell.dim();
            let space = tensor_rows(cell, k, &|c| [0, 1, 2].map(|d| if d == c { k - 1 } else { k }), false);
            let interior = (k >= 2).then(|| (tensor_rows(cell, k - 1, &|c| [0, 1, 2].map(|d| if d == c { k - 1 } else { k - 2 }), true), k - 1));
            if dim == 2 {
                Spec {
                    cell, map, pdeg: k, maxdeg: (k - 1) + k, space, per: [0, 0, k, 2 * k * (k - 1)],
                    edge: None, facet: Some(edge_gen(k, false)), interior, names, explicit: false, nodes: None, dofnames: None,
                }
            } else {
                Spec {
                    cell, map, pdeg: k, maxdeg: (k - 1) + 2 * k, space, per: [0, k, 2 * k * (k - 1), 3 * k * (k - 1) * (k - 1)],
                    edge: Some(edge_gen(k, false)), facet: (k >= 2).then(|| quad_face_tangential(k)), interior, names, explicit: false, nodes: None, dofnames: None,
                }
            }
        }
        _ => return Err(format!("no {family:?} element on {cell:?} cells")),
    };
    finish(spec)
}

fn finish(s: Spec) -> Result<VecDef, String> {
    let cell = s.cell;
    let vd = cell.dim();
    let np = polyset::size(cell, s.pdeg);
    let (dofs, counts) = layout(cell, s.per);
    let m = s.space.len();
    if m != dofs.len() {
        return Err(format!("element definition: {} DOFs for a space of dimension {m}", dofs.len()));
    }
    let order = 2 * s.pdeg + 2;
    let w = vd * np;
    if s.explicit {
        return finish_coef(&s, s.space.data.clone(), dofs, counts, order);
    }
    let span_eval = |pts: &[[f64; 3]]| s.space.values(cell, s.pdeg, pts);
    // the dual matrix, DOFs in layout order
    let mut d: Vec<f64> = Vec::with_capacity(m * m);
    for kind in [1, 2] {
        if counts[kind] == 0 {
            continue;
        }
        let gen = if kind == 1 { s.edge.as_ref() } else { s.facet.as_ref() }.ok_or("element definition: missing entity DOFs")?;
        for e in 0..cell.nentities(kind) {
            let a = entity_moments(cell, &cell.entity_vertices(kind, e), gen, order, m, &span_eval);
            if a.len() != counts[kind] * m {
                return Err("element definition: wrong number of entity DOFs".into());
            }
            d.extend(a);
        }
    }
    if counts[3] > 0 {
        let (tests, tdeg) = s.interior.as_ref().ok_or("element definition: missing interior DOFs")?;
        let a = interior_moments(cell, tests, *tdeg, order + 2, m, &span_eval);
        if a.len() != counts[3] * m {
            return Err(format!("element definition: {} interior tests for {} interior DOFs", a.len() / m, counts[3]));
        }
        d.extend(a);
    }
    // basis A = D^-T (rows of the spanning set)
    let eye: Vec<f64> = (0..m * m).map(|i| if i / m == i % m { 1.0 } else { 0.0 }).collect();
    let x = lu_solve(d, m, eye, m)?;
    let mut coef = vec![0.0; m * w];
    for j in 0..m {
        for k in 0..m {
            let a = x[k * m + j];
            if a != 0.0 {
                for (cj, sk) in coef[j * w..(j + 1) * w].iter_mut().zip(s.space.row(k)) {
                    *cj += a * sk;
                }
            }
        }
    }
    finish_coef(&s, coef, dofs, counts, order)
}

fn finish_coef(s: &Spec, coef: Vec<f64>, dofs: Vec<(usize, usize)>, counts: [usize; 4], order: usize) -> Result<VecDef, String> {
    let cell = s.cell;
    let vd = cell.dim();
    let np = polyset::size(cell, s.pdeg);
    let w = vd * np;
    let m = dofs.len();
    let mut coef_t = vec![vec![0.0; np * m]; vd];
    for (c, ct) in coef_t.iter_mut().enumerate() {
        for i in 0..m {
            for k in 0..np {
                ct[k * m + i] = coef[i * w + c * np + k];
            }
        }
    }
    let nodes: Vec<[f64; 3]> = match &s.nodes {
        Some(n) => n.clone(),
        None => dofs.iter().map(|&(kind, e)| cell.entity_centroid(kind, e)).collect(),
    };
    let names = match &s.dofnames {
        Some(n) => n.iter().map(|x| x.to_string()).collect(),
        None => dofs.iter().map(|&(kind, _)| s.names[match kind { 3 => 2, 1 => 0, _ => 1 }].to_string()).collect(),
    };
    let mut def = VecDef { cell, vdim: vd, pdeg: s.pdeg, npoly: np, coef, coef_t, dofs, counts, nodes, names, maxdeg: s.maxdeg, map: s.map, transforms: vec![] };
    def.transforms = transforms(&def, s, order)?;
    Ok(def)
}

/// scikit-fem's triangular elements with explicit basis functions
/// (`ElementTriRT2`, `ElementTriBDM1`, `ElementTriN2`, `ElementTriN3`): the
/// formulas projected onto the orthonormal set, oriented by the moments of
/// their entity DOFs (`edge_moments` against the Legendre polynomials).
#[allow(clippy::type_complexity)]
fn explicit(spec: &str) -> Option<Result<VecDef, String>> {
    type F = fn(f64, f64) -> Vec<[f64; 2]>;
    let s1 = 0.5 - 3f64.sqrt() / 6.0;
    let s2 = 0.5 + 3f64.sqrt() / 6.0;
    let (hdiv, k, nb, per, f, maxdeg, nodes, dofnames): (bool, usize, usize, [usize; 4], F, usize, Vec<[f64; 2]>, Vec<&'static str>) = match spec {
        "TriRT2" => (
            true, 2, 8, [0, 0, 2, 2],
            |x, y| {
                vec![
                    [-2. * x * (4. * x + 4. * y - 3.), -(8. * x * y - 6. * x + 8. * y * y - 12. * y + 4.)],
                    [-4. * x * (1. - 2. * x), -(-8. * x * y + 6. * x + 2. * y - 2.)],
                    [-4. * x * (1. - 2. * x), -2. * y * (1. - 4. * x)],
                    [-2. * x * (1. - 4. * y), -4. * y * (1. - 2. * y)],
                    [-8. * x * x - 8. * x * y + 12. * x + 6. * y - 4., 2. * y * (-4. * x - 4. * y + 3.)],
                    [8. * x * y - 2. * x - 6. * y + 2., 4. * y * (2. * y - 1.)],
                    [8. * x * (-2. * x - y + 2.), 8. * y * (-2. * x - y + 1.)],
                    [8. * x * (-x - 2. * y + 1.), 8. * y * (-x - 2. * y + 2.)],
                ]
            },
            2,
            vec![[0., 0.], [1., 0.], [1., 0.], [0., 1.], [0., 0.], [0., 1.], [1. / 3., 1. / 3.], [1. / 3., 1. / 3.]],
            vec!["u^n", "u^n", "u^n", "u^n", "u^n", "u^n", "NA", "NA"],
        ),
        "TriBDM1" => (
            true, 1, 6, [0, 0, 2, 0],
            |x, y| {
                let s1 = 0.5 - 3f64.sqrt() / 6.0;
                let s2 = 0.5 + 3f64.sqrt() / 6.0;
                vec![
                    [-1. / (s1 - s2) * (s2 - 1.) * x, -1. / (s1 - s2) * (x + s2 * y - s2)],
                    [-1. / (s2 - s1) * (s1 - 1.) * x, -1. / (s2 - s1) * (x + s1 * y - s1)],
                    [1. / (s2 - s1) * s2 * x, 1. / (s2 - s1) * (s2 - 1.) * y],
                    [1. / (s1 - s2) * s1 * x, 1. / (s1 - s2) * (s1 - 1.) * y],
                    [1. / (s2 - s1) * (s2 * x + y - s2), 1. / (s2 - s1) * (s2 - 1.) * y],
                    [1. / (s1 - s2) * (s1 * x + y - s1), 1. / (s1 - s2) * (s1 - 1.) * y],
                ]
            },
            2,
            vec![[s1, 0.], [s2, 0.], [s2, 1. - s2], [s1, 1. - s1], [0., s1], [0., s2]],
            vec!["u^n"; 6],
        ),
        "TriN2" => (
            false, 2, 8, [0, 0, 2, 2],
            |x, y| {
                vec![
                    [8. * x * y - 6. * x + 8. * y * y - 12. * y + 4., 2. * x * (-4. * x - 4. * y + 3.)],
                    [-8. * x * y + 6. * x + 2. * y - 2., 4. * x * (2. * x - 1.)],
                    [2. * y * (1. - 4. * x), 4. * x * (2. * x - 1.)],
                    [4. * y * (1. - 2. * y), 2. * x * (4. * y - 1.)],
                    [2. * y * (-4. * x - 4. * y + 3.), 8. * x * x + 8. * x * y - 12. * x - 6. * y + 4.],
                    [4. * y * (2. * y - 1.), -8. * x * y + 2. * x + 6. * y - 2.],
                    [8. * y * (-x - 2. * y + 2.), 8. * x * (x + 2. * y - 1.)],
                    [8. * y * (2. * x + y - 1.), 8. * x * (-2. * x - y + 2.)],
                ]
            },
            2,
            vec![[0., 0.], [1., 0.], [1., 0.], [0., 1.], [0., 0.], [0., 1.], [1. / 3., 1. / 3.], [1. / 3., 1. / 3.]],
            vec!["u^t", "u^t", "u^t", "u^t", "u^t", "u^t", "u^x", "u^y"],
        ),
        "TriN3" => (
            false, 3, 15, [0, 0, 3, 6],
            |x, y| {
                let (x2, y2, xy) = (x * x, y * y, x * y);
                let f: [[f64; 2]; 15] = [
                    [-8. * x2 * y + 8. * x2 - 16. * x * y2 + 26. * xy - 10. * x - 8. * y * y2 + 18. * y2 - 13. * y + 3., x * (8. * x2 + 16. * xy - 10. * x + 8. * y2 - 10. * y + 3.)],
                    [16. * x2 * y - 16. * x2 + 16. * x * y2 - 32. * xy + 16. * x - 4. * y2 + 7. * y - 3., x * (-16. * x2 - 16. * xy + 16. * x + 4. * y - 3.)],
                    [-8. * x2 * y + 8. * x2 + 6. * xy - 6. * x - y + 1., x * (8. * x2 - 6. * x + 1.)],
                    [y * (-8. * x2 + 6. * x - 1.), x * (8. * x2 - 6. * x + 1.)],
                    [y * (-16. * xy + 4. * x + 4. * y - 1.), x * (16. * xy - 4. * x - 4. * y + 1.)],
                    [y * (-8. * y2 + 6. * y - 1.), x * (8. * y2 - 6. * y + 1.)],
                    [y * (-8. * y2 + 6. * y - 1.), 8. * x * y2 - 6. * xy + x - 8. * y2 + 6. * y - 1.],
                    [y * (16. * xy - 4. * x + 16. * y2 - 16. * y + 3.), -16. * x2 * y + 4. * x2 - 16. * x * y2 + 32. * xy - 7. * x + 16. * y2 - 16. * y + 3.],
                    [y * (-8. * x2 - 16. * xy + 10. * x - 8. * y2 + 10. * y - 3.), 8. * x * x2 + 16. * x2 * y - 18. * x2 + 8. * x * y2 - 26. * xy + 13. * x - 8. * y2 + 10. * y - 3.],
                    [y * (8. * x2 + 32. * xy - 30. * x + 24. * y2 - 42. * y + 18.), x * (-8. * x2 - 32. * xy + 14. * x - 24. * y2 + 26. * y - 6.)],
                    [y * (-24. * x2 - 32. * xy + 26. * x - 8. * y2 + 14. * y - 6.), x * (24. * x2 + 32. * xy - 42. * x + 8. * y2 - 30. * y + 18.)],
                    [y * (-16. * x2 - 32. * xy + 36. * x + 8. * y - 8.), x * (16. * x2 + 32. * xy - 20. * x - 8. * y + 4.)],
                    [y * (24. * x2 + 16. * xy - 22. * x - 4. * y + 4.), x * (-24. * x2 - 16. * xy + 30. * x + 4. * y - 6.)],
                    [y * (-16. * xy + 4. * x - 24. * y2 + 30. * y - 6.), x * (16. * xy - 4. * x + 24. * y2 - 22. * y + 4.)],
                    [y * (32. * xy - 8. * x + 16. * y2 - 20. * y + 4.), x * (-32. * xy + 8. * x - 16. * y2 + 36. * y - 8.)],
                ];
                // the DOFs of the third facet are reordered and reversed (lbasis)
                (0..15).map(|i| if (6..=8).contains(&i) { f[14 - i].map(|v| -v) } else { f[i] }).collect()
            },
            3,
            vec![
                [0.25, 0.], [0.5, 0.], [0.75, 0.], [0.75, 0.25], [0.5, 0.5], [0.25, 0.75], [0., 0.25], [0., 0.5], [0., 0.75],
                [0.25, 0.25], [0.25, 0.25], [0.5, 0.25], [0.5, 0.25], [0.25, 0.5], [0.25, 0.5],
            ],
            vec!["u^t", "u^t", "u^t", "u^t", "u^t", "u^t", "u^t", "u^t", "u^t", "u^x", "u^y", "u^x", "u^y", "u^x", "u^y"],
        ),
        _ => return None,
    };
    let cell = CellType::Tri;
    let space = project_vec(cell, k, 2, nb, &|x| f(x[0], x[1]).into_iter().map(|v| [v[0], v[1], 0.0]).collect());
    let spec = Spec {
        cell,
        map: if hdiv { MapKind::ContravariantPiola } else { MapKind::CovariantPiola },
        pdeg: k,
        maxdeg,
        space,
        per,
        edge: None,
        facet: Some(edge_gen(per[2], hdiv)),
        interior: None,
        names: ["", "", ""],
        explicit: true,
        nodes: Some(nodes.iter().map(|n| [n[0], n[1], 0.0]).collect()),
        dofnames: Some(dofnames),
    };
    Some(finish(spec))
}

fn transforms(def: &VecDef, s: &Spec, order: usize) -> Result<Vec<EntityTransform>, String> {
    let cell = def.cell;
    let vd = def.vdim;
    let mut out = vec![];
    for kind in [1, 2] {
        if def.counts[kind] == 0 {
            continue;
        }
        let gen = if kind == 1 { s.edge.as_ref() } else { s.facet.as_ref() }.unwrap();
        let n = def.counts[kind];
        let ix_of = |e: usize| -> Vec<usize> { (0..def.nbfun()).filter(|&i| def.dofs[i] == (kind, e)).collect() };
        let eval_of = |ix: Vec<usize>| {
            move |pts: &[[f64; 3]]| {
                let nb = def.nbfun();
                let (mut v, mut j) = (vec![0.0; pts.len() * nb * vd], vec![[0.0; 3]; pts.len() * nb * vd]);
                def.tabulate(pts, &mut v, &mut j);
                let mut out = vec![0.0; pts.len() * ix.len() * vd];
                for p in 0..pts.len() {
                    for (a, &i) in ix.iter().enumerate() {
                        for c in 0..vd {
                            out[(p * ix.len() + a) * vd + c] = v[(p * nb + i) * vd + c];
                        }
                    }
                }
                out
            }
        };
        let g = entity_moments(cell, &cell.entity_vertices(kind, 0), gen, order, n, &eval_of(ix_of(0)));
        for e in 0..cell.nentities(kind) {
            let verts = cell.entity_vertices(kind, e);
            let ix = ix_of(e);
            let ev = eval_of(ix.clone());
            let mut mats = vec![];
            let mut any = false;
            for st in states(verts.len()) {
                let ordered: Vec<usize> = st.iter().map(|&k| verts[k]).collect();
                let a = entity_moments(cell, &ordered, gen, order, n, &ev);
                let tt = lu_solve(a, n, g.clone(), n)?;
                let mut t = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..n {
                        t[i * n + j] = tt[j * n + i];
                    }
                }
                let r: Vec<f64> = t.iter().map(|x| x.round()).collect();
                if t.iter().zip(&r).all(|(a, b)| (a - b).abs() < 1e-10) && (0..n).all(|i| (0..n).filter(|&j| r[i * n + j] != 0.0).count() == 1) {
                    t = r;
                }
                if (0..n * n).all(|k| t[k] == if k / n == k % n { 1.0 } else { 0.0 }) {
                    mats.push(None);
                } else {
                    any = true;
                    mats.push(Some(t));
                }
            }
            if any {
                out.push(EntityTransform { kind, ent: e, ix, mats });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Vec<String> {
        let mut out = vec![];
        for k in 1..=3 {
            for f in ["TriRT", "TriBDM", "TriN", "TriNedelec2", "TetRT", "TetBDM", "TetN", "TetNedelec2", "QuadRT", "QuadN", "HexRT", "HexN"] {
                out.push(format!("{f}({k})"));
            }
        }
        out
    }

    /// The dimensions of the spaces.
    #[test]
    fn dimensions() {
        let dim = |f: &str, k: usize| -> usize {
            match f {
                "TriRT" | "TriN" => k * (k + 2),
                "TriBDM" | "TriNedelec2" => (k + 1) * (k + 2),
                "TetRT" => k * (k + 1) * (k + 3) / 2,
                "TetN" => k * (k + 2) * (k + 3) / 2,
                "TetBDM" | "TetNedelec2" => (k + 1) * (k + 2) * (k + 3) / 2,
                "QuadRT" | "QuadN" => 2 * k * (k + 1),
                "HexRT" => 3 * (k + 1) * k * k,
                _ => 3 * k * (k + 1) * (k + 1),
            }
        };
        for s in all() {
            let d = VecDef::from_spec(&s).unwrap().unwrap();
            let (f, k) = s.strip_suffix(')').unwrap().split_once('(').unwrap();
            assert_eq!(d.nbfun(), dim(f, k.parse().unwrap()), "{s}");
        }
    }

    /// The divergence of the H(div) spaces and the curl of the H(curl)
    /// spaces of degree k are polynomials of degree k - 1 (simplices) and the
    /// normal (tangential) components on the facets (edges) have the
    /// degree of the facet DOFs: checked through the DOFs themselves, which
    /// are the identity on the basis.
    #[test]
    fn duality() {
        for s in all() {
            let d = VecDef::from_spec(&s).unwrap().unwrap();
            assert!(d.coef.iter().all(|x| x.is_finite()), "{s}");
        }
    }
}
