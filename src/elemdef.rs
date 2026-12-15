//! Element definitions on orthonormal polynomial sets.
//!
//! An element is a set of polynomials on the reference cell, stored as the
//! coefficients of its basis functions in the orthonormal set of the cell
//! ([`crate::polyset`]), together with the DOF layout (which entity every
//! basis function belongs to, in scikit-fem's local order), the nodes of
//! point DOFs, the DOF names, scikit-fem's `maxdeg` and the entity
//! transformations ([`EntityTransform`]). The basis comes either
//!
//! * from the dual matrix: the DOF functionals (point values) tabulated on a
//!   spanning set of the space and inverted (nodal elements: P3/P4 on
//!   triangles, Crouzeix-Raviart, the conforming CR on tetrahedra), or
//! * from scikit-fem's explicit basis functions, projected onto the
//!   orthonormal set with exact quadrature (the hierarchical `ElementTriP`,
//!   `ElementTetP`, `ElementLinePp`, `ElementQuadP`, the Mini and bubble
//!   elements), so that the basis functions agree with scikit-fem's to
//!   rounding.
//!
//! Values, gradients and Hessians are then the orthonormal set's (computed by
//! recurrences on jets) contracted with the coefficients.
//!
//! **Entity transformations** (scikit-fem's `element_transforms`). The DOFs
//! of an edge or facet with several DOFs depend on the order of its
//! vertices (point values along an edge, moments against polynomials of a
//! parameter). The global DOFs use the vertices ordered by their global
//! indices; on each element the basis functions of an entity are combined
//! by the matrix `T` of the entity's orientation, `phi'_j = sum_m T[j][m]
//! phi_{ix[m]}`, with `T = (A_s^-1 G)^T` where `A_s` are the DOFs of the
//! entity in the vertex order `s` and `G` those of the first entity of the
//! kind in the reference order (signs for reversed edges, permutations for
//! point values, general matrices for the face DOFs of `ElementTetP`).

use crate::polyset::{self, Jet};
use crate::quadrature::{cell_rule, facet_rule};
use crate::refcell::{CellType, FacetType};

/// The transformations of the DOFs of one entity of the reference cell.
#[derive(Clone, Debug, PartialEq)]
pub struct EntityTransform {
    /// 1 = edge (3D), 2 = facet
    pub kind: usize,
    pub ent: usize,
    /// the local indices of the basis functions of the entity
    pub ix: Vec<usize>,
    /// per orientation code of the entity ([`crate::mesh::Orientations`]):
    /// `T` (`n x n`, row-major), `None` for the identity
    pub mats: Vec<Option<Vec<f64>>>,
}

/// How the DOFs of an entity are evaluated, for the transformations.
#[derive(Clone, Copy, Debug, PartialEq)]
enum EntityDofs {
    /// one DOF per entity or symmetric DOFs: no transformations
    None,
    /// values at the equispaced interior points of an edge
    EdgeValues,
    /// coefficients of the entity's own functions in the trace, in the
    /// hierarchical basis of degree `p` of the entity (`ElementLinePp`,
    /// `ElementTriP`, `ElementQuadP` in the entity's parametrization)
    Trace(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ElemDef {
    pub cell: CellType,
    /// the degree of the orthonormal set
    pub pdeg: usize,
    pub npoly: usize,
    /// `coef[i * npoly + k]`: basis function `i` in the orthonormal set
    pub coef: Vec<f64>,
    /// the transpose, `coef_t[k * nbfun + i]`
    pub coef_t: Vec<f64>,
    /// (entity kind, local entity) of each basis function, scikit-fem order
    pub dofs: Vec<(usize, usize)>,
    /// number of DOFs per entity of kind [vertex, edge, facet, interior]
    pub counts: [usize; 4],
    /// reference coordinates of point DOFs (NaN for the others)
    pub nodes: Vec<[f64; 3]>,
    /// scikit-fem's DOF names
    pub names: Vec<String>,
    /// scikit-fem's `maxdeg` (the default integration order is twice this)
    pub maxdeg: usize,
    pub transforms: Vec<EntityTransform>,
}

const NAN3: [f64; 3] = [f64::NAN; 3];

impl ElemDef {
    pub fn nbfun(&self) -> usize {
        self.dofs.len()
    }

    /// Values and reference gradients of all basis functions at `x`.
    pub fn eval(&self, x: &[f64; 3], vals: &mut [f64], grads: &mut [[f64; 3]]) {
        let mut t = Vec::with_capacity(self.npoly);
        polyset::tabulate(self.cell, self.pdeg, x, &mut t);
        let np = self.npoly;
        for (i, (vi, gi)) in vals.iter_mut().zip(grads.iter_mut()).take(self.nbfun()).enumerate() {
            let c = &self.coef[i * np..(i + 1) * np];
            let (mut v, mut g) = (0.0, [0.0; 3]);
            for (ck, tk) in c.iter().zip(&t) {
                v += ck * tk.v;
                for (gd, td) in g.iter_mut().zip(&tk.g) {
                    *gd += ck * td;
                }
            }
            *vi = v;
            *gi = g;
        }
    }

    /// Values and reference gradients at many points, `vals[q * nbfun + i]`:
    /// the orthonormal set tabulated at all points, times the coefficients
    /// in one matrix product.
    pub fn tabulate(&self, points: &[[f64; 3]], vals: &mut [f64], grads: &mut [[f64; 3]]) {
        let (nb, np, nq) = (self.nbfun(), self.npoly, points.len());
        // P[(q * 4 + d) * np + k]: value (d = 0) and gradient of polynomial k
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
        crate::direct::kernels::gemm_small(nq * 4, nb, np, &p, np, &self.coef_t, &mut out);
        for q in 0..nq {
            for i in 0..nb {
                vals[q * nb + i] = out[(q * 4) * nb + i];
                grads[q * nb + i] = [0, 1, 2].map(|d| out[(q * 4 + 1 + d) * nb + i]);
            }
        }
    }

    /// Reference Hessians of all basis functions at `x`.
    pub fn eval_hess(&self, x: &[f64; 3], hess: &mut [[[f64; 3]; 3]]) {
        let mut t = Vec::with_capacity(self.npoly);
        polyset::tabulate(self.cell, self.pdeg, x, &mut t);
        let np = self.npoly;
        for (i, hi) in hess.iter_mut().take(self.nbfun()).enumerate() {
            let c = &self.coef[i * np..(i + 1) * np];
            let mut h = [0.0; 6];
            for (ck, tk) in c.iter().zip(&t) {
                for (hk, tk) in h.iter_mut().zip(&tk.h) {
                    *hk += ck * tk;
                }
            }
            *hi = Jet { v: 0.0, g: [0.0; 3], h }.hess();
        }
    }

    #[cfg(test)]
    fn values(&self, x: &[f64; 3]) -> Vec<f64> {
        let n = self.nbfun();
        let (mut v, mut g) = (vec![0.0; n], vec![[0.0; 3]; n]);
        self.eval(x, &mut v, &mut g);
        v
    }

    /// The values of the basis functions `ix` at the points: `out[q * n + i]`.
    fn values_of(&self, points: &[[f64; 3]], ix: &[usize]) -> Vec<f64> {
        let (np, n) = (self.npoly, ix.len());
        let mut out = vec![0.0; points.len() * n];
        let mut t = Vec::with_capacity(np);
        for (q, x) in points.iter().enumerate() {
            polyset::tabulate(self.cell, self.pdeg, x, &mut t);
            for (i, &j) in ix.iter().enumerate() {
                let c = &self.coef[j * np..(j + 1) * np];
                out[q * n + i] = c.iter().zip(&t).map(|(a, b)| a * b.v).sum();
            }
        }
        out
    }

    /// Build a definition from the layout and the coefficients, then the
    /// entity transformations.
    #[allow(clippy::too_many_arguments)]
    fn finish(cell: CellType, pdeg: usize, coef: Vec<f64>, per: [usize; 4], nodes: Vec<[f64; 3]>, names: Vec<String>, maxdeg: usize, edofs: EntityDofs) -> Result<ElemDef, String> {
        let (dofs, counts) = layout(cell, per);
        if nodes.len() != dofs.len() || names.len() != dofs.len() || coef.len() != dofs.len() * polyset::size(cell, pdeg) {
            return Err("element definition: inconsistent sizes".into());
        }
        let (nb, np) = (dofs.len(), polyset::size(cell, pdeg));
        let mut coef_t = vec![0.0; nb * np];
        for i in 0..nb {
            for k in 0..np {
                coef_t[k * nb + i] = coef[i * np + k];
            }
        }
        let mut d = ElemDef { cell, pdeg, npoly: np, coef, coef_t, dofs, counts, nodes, names, maxdeg, transforms: vec![] };
        d.transforms = transforms(&d, edofs)?;
        Ok(d)
    }

    /// The element of a spec of the generic families, `None` for other names:
    /// `TriP3`, `TriP4`, `TriP(p)`, `TetP(p)`, `LinePp(p)`, `QuadP(p)`,
    /// `HexP(p)`, `TriMini`, `TetMini`, `LineMini`, `TriCR`, `TetCR`,
    /// `TriCCR`, `TetCCR`, `LineBubble`, `TriBubble`, `TetBubble`.
    pub fn from_spec(spec: &str) -> Option<Result<ElemDef, String>> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        // the definitions are built once per spec (projections, duals and
        // transformations cost up to a second for degree 8 hexahedra)
        static CACHE: OnceLock<Mutex<HashMap<String, ElemDef>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(d) = cache.lock().unwrap().get(spec) {
            return Some(Ok(d.clone()));
        }
        let r = ElemDef::build(spec)?;
        if let Ok(d) = &r {
            cache.lock().unwrap().insert(spec.to_string(), d.clone());
        }
        Some(r)
    }

    fn build(spec: &str) -> Option<Result<ElemDef, String>> {
        if let Some((name, arg)) = spec.strip_suffix(')').and_then(|s| s.split_once('(')) {
            let p = match arg.parse::<usize>() {
                Ok(p) if p >= 1 => p,
                _ => return Some(Err(format!("{name}: the degree must be a positive integer, got '{arg}'"))),
            };
            if p > 20 {
                return Some(Err(format!("{name}({p}): degrees above 20 are not supported")));
            }
            return Some(match name {
                "TriP" => hierarchical(CellType::Tri, p),
                "TetP" => hierarchical(CellType::Tet, p),
                "LinePp" => hierarchical(CellType::Line, p),
                "QuadP" => hierarchical(CellType::Quad, p),
                "HexP" => hierarchical(CellType::Hex, p),
                _ => return None,
            });
        }
        Some(match spec {
            "TriP3" => nodal_equispaced(3),
            "TriP4" => nodal_equispaced(4),
            "TriMini" | "TetMini" | "LineMini" => mini(CellType::from_str(&spec[..spec.len() - 4].to_lowercase()).unwrap()),
            "LineBubble" | "TriBubble" | "TetBubble" => bubble(CellType::from_str(&spec[..spec.len() - 6].to_lowercase()).unwrap()),
            "TriCR" | "TetCR" => crouzeix_raviart(if spec == "TriCR" { CellType::Tri } else { CellType::Tet }),
            "TriCCR" => tri_ccr(),
            "TetCCR" => tet_ccr(),
            _ => return None,
        })
    }
}

/// The local DOFs in scikit-fem's order (vertices, edges in 3D, facets,
/// interior; entity by entity) for `per[kind]` DOFs per entity.
pub(crate) fn layout(cell: CellType, per: [usize; 4]) -> (Vec<(usize, usize)>, [usize; 4]) {
    let mut dofs = vec![];
    let mut counts = [0; 4];
    for kind in 0..4 {
        if kind == 1 && cell.dim() < 3 {
            continue;
        }
        // facets of lines are their vertices
        if kind == 2 && cell.dim() == 1 {
            continue;
        }
        counts[kind] = per[kind];
        for ent in 0..cell.nentities(kind) {
            for _ in 0..per[kind] {
                dofs.push((kind, ent));
            }
        }
    }
    (dofs, counts)
}

// ---------------------------------------------------------------------------
// dense linear algebra for the small systems of the definitions

/// Solve `A X = B` (`A` n x n, `B` n x m, row-major) with partial pivoting.
pub fn lu_solve(mut a: Vec<f64>, n: usize, mut b: Vec<f64>, m: usize) -> Result<Vec<f64>, String> {
    for k in 0..n {
        let piv = (k..n).max_by(|&i, &j| a[i * n + k].abs().partial_cmp(&a[j * n + k].abs()).unwrap()).unwrap();
        let amax = (0..n * n).map(|i| a[i].abs()).fold(0.0, f64::max);
        if a[piv * n + k].abs() <= 1e-13 * amax {
            return Err("element definition: singular dual matrix (the DOFs are not unisolvent)".into());
        }
        if piv != k {
            for j in 0..n {
                a.swap(k * n + j, piv * n + j);
            }
            for j in 0..m {
                b.swap(k * m + j, piv * m + j);
            }
        }
        for i in k + 1..n {
            let f = a[i * n + k] / a[k * n + k];
            if f == 0.0 {
                continue;
            }
            for j in k..n {
                a[i * n + j] -= f * a[k * n + j];
            }
            for j in 0..m {
                b[i * m + j] -= f * b[k * m + j];
            }
        }
    }
    for k in (0..n).rev() {
        for j in 0..m {
            let mut s = b[k * m + j];
            for i in k + 1..n {
                s -= a[k * n + i] * b[i * m + j];
            }
            b[k * m + j] = s / a[k * n + k];
        }
    }
    Ok(b)
}

/// Least-squares solution of `A X = B` (`A` r x c with r >= c of full rank,
/// `B` r x m) by Householder QR.
pub fn lstsq(mut a: Vec<f64>, r: usize, c: usize, mut b: Vec<f64>, m: usize) -> Vec<f64> {
    for k in 0..c {
        let norm = (k..r).map(|i| a[i * c + k] * a[i * c + k]).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if a[k * c + k] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (k..r).map(|i| a[i * c + k]).collect();
        v[0] -= alpha;
        let vn = v.iter().map(|x| x * x).sum::<f64>();
        if vn == 0.0 {
            continue;
        }
        for j in k..c {
            let s = (k..r).map(|i| v[i - k] * a[i * c + j]).sum::<f64>() * 2.0 / vn;
            for i in k..r {
                a[i * c + j] -= s * v[i - k];
            }
        }
        for j in 0..m {
            let s = (k..r).map(|i| v[i - k] * b[i * m + j]).sum::<f64>() * 2.0 / vn;
            for i in k..r {
                b[i * m + j] -= s * v[i - k];
            }
        }
    }
    let mut x = vec![0.0; c * m];
    for j in 0..m {
        for k in (0..c).rev() {
            let mut s = b[k * m + j];
            for i in k + 1..c {
                s -= a[k * c + i] * x[i * m + j];
            }
            x[k * m + j] = s / a[k * c + k];
        }
    }
    x
}

// ---------------------------------------------------------------------------
// the two constructions

/// The coefficients of the functions `f(x)` (all `nb` values at a point),
/// polynomials of degree `pdeg`, by L2 projection with exact quadrature.
fn project(cell: CellType, pdeg: usize, nb: usize, f: &dyn Fn(&[f64; 3]) -> Vec<f64>) -> Vec<f64> {
    let np = polyset::size(cell, pdeg);
    let rule = cell_rule(cell, 2 * pdeg);
    let nq = rule.points.len();
    // coef = F^T (W T): F[q][i] = f_i(x_q), T[q][k] = psi_k(x_q)
    let mut ft = vec![0.0; nb * nq];
    let mut wt = vec![0.0; nq * np];
    let mut t = vec![];
    for (q, (x, &w)) in rule.points.iter().zip(&rule.weights).enumerate() {
        polyset::tabulate(cell, pdeg, x, &mut t);
        for (k, tk) in t.iter().enumerate() {
            wt[q * np + k] = w * tk.v;
        }
        for (i, v) in f(x).into_iter().enumerate() {
            ft[i * nq + q] = v;
        }
    }
    let mut coef = vec![0.0; nb * np];
    crate::direct::kernels::gemm_small(nb, np, nq, &ft, nq, &wt, &mut coef);
    coef
}

/// The nodal basis of the space spanned by the rows of `space` (`m x
/// npoly`; `None`: the whole set) for the point values at `points`.
fn dual_points(cell: CellType, pdeg: usize, space: Option<&[f64]>, points: &[[f64; 3]]) -> Result<Vec<f64>, String> {
    let np = polyset::size(cell, pdeg);
    let eye;
    let space = match space {
        Some(s) => s,
        None => {
            eye = (0..np * np).map(|i| if i / np == i % np { 1.0 } else { 0.0 }).collect::<Vec<_>>();
            &eye
        }
    };
    let m = space.len() / np;
    if points.len() != m {
        return Err(format!("element definition: {} DOFs for a space of dimension {m}", points.len()));
    }
    // D[i][k] = l_i(s_k)
    let mut d = vec![0.0; m * m];
    let mut t = vec![];
    for (i, x) in points.iter().enumerate() {
        polyset::tabulate(cell, pdeg, x, &mut t);
        for k in 0..m {
            d[i * m + k] = (0..np).map(|l| space[k * np + l] * t[l].v).sum();
        }
    }
    // basis A = D^-T: D X = I, A = X^T
    let eye_m: Vec<f64> = (0..m * m).map(|i| if i / m == i % m { 1.0 } else { 0.0 }).collect();
    let x = lu_solve(d, m, eye_m, m)?;
    let mut coef = vec![0.0; m * np];
    for j in 0..m {
        for k in 0..m {
            let a = x[k * m + j];
            if a == 0.0 {
                continue;
            }
            for l in 0..np {
                coef[j * np + l] += a * space[k * np + l];
            }
        }
    }
    Ok(coef)
}

// ---------------------------------------------------------------------------
// the families

fn bary(cell: CellType, x: &[f64; 3]) -> Vec<Jet> {
    let dim = cell.dim();
    let mut l0 = Jet::constant(1.0);
    let mut lam = vec![];
    for d in 0..dim {
        let c = Jet::coord(d, x);
        l0 = l0 - c;
        lam.push(c);
    }
    lam.insert(0, l0);
    lam
}

/// `t^k L_k(s / t)`, k = 0..=n, with `L_k` the integral of `P_{k-1}`
/// (scikit-fem's `_scaled_integrated_legendre`); entries 0 and 1 unused.
fn int_legendre(n: usize, s: Jet, t: Jet) -> Vec<Jet> {
    let p = polyset::scaled_jacobi(n, 0.0, s, t);
    let t2 = t * t;
    let mut l = vec![Jet::default(); n + 1];
    for k in 2..=n {
        l[k] = (p[k] - t2 * p[k - 2]).scale(1.0 / (2.0 * k as f64 - 1.0));
    }
    l
}

/// scikit-fem's `ElementLinePp(p)` basis in the parameter `y` (a jet):
/// `1 - y`, `y`, then the integrated Legendre polynomials scaled by
/// `sqrt((2n - 1) / 2)`.
fn line_pp(p: usize, y: Jet) -> Vec<Jet> {
    let one = Jet::constant(1.0);
    let z = y.scale(2.0) - one;
    let leg = polyset::scaled_jacobi(p, 0.0, z, one);
    let mut out = vec![one - y, y];
    for n in 2..=p {
        let nf = n as f64;
        out.push((leg[n] - leg[n - 2]).scale(1.0 / (2.0 * nf - 1.0) * ((2.0 * nf - 1.0) / 2.0).sqrt()));
    }
    out
}

/// scikit-fem's `ElementTriP(p)` basis at `x`.
fn tri_p(p: usize, x: &[f64; 3]) -> Vec<Jet> {
    let lam = bary(CellType::Tri, x);
    let one = Jet::constant(1.0);
    let mut out = lam.clone();
    for f in CellType::Tri.facets() {
        let (a, b) = (f[0], f[1]);
        let l = int_legendre(p, lam[b] - lam[a], lam[a] + lam[b]);
        out.extend_from_slice(&l[2..]);
    }
    for d in 3..=p {
        for m in (2..d).rev() {
            let n = d - 1 - m;
            let f = int_legendre(m, lam[1] - lam[0], lam[0] + lam[1])[m];
            let pj = polyset::scaled_jacobi(n, 2.0 * m as f64 - 1.0, lam[2].scale(2.0) - one, one)[n];
            out.push(f * (lam[2] * pj));
        }
    }
    out
}

/// `lam_c s^n P_n^(alpha, 0)((2 lam_c - s) / s)` (scikit-fem's `_jacobi` of
/// `ElementTetP`).
fn tet_jacobi(n: usize, alpha: f64, lam: &[Jet], c: usize, s: Jet) -> Jet {
    let pj = polyset::scaled_jacobi(n, alpha, lam[c].scale(2.0) - s, s)[n];
    lam[c] * pj
}

/// scikit-fem's `ElementTetP(p)` basis at `x`.
fn tet_p(p: usize, x: &[f64; 3]) -> Vec<Jet> {
    let lam = bary(CellType::Tet, x);
    let one = Jet::constant(1.0);
    let mut out = lam.clone();
    for [a, b] in CellType::Tet.edges() {
        let l = int_legendre(p, lam[*b] - lam[*a], lam[*a] + lam[*b]);
        out.extend_from_slice(&l[2..]);
    }
    let face: Vec<(usize, usize)> = (3..=p).flat_map(|d| (2..d).rev().map(move |i| (i, d - 1 - i))).collect();
    for f in CellType::Tet.facets() {
        let (a, b, c) = (f[0], f[1], f[2]);
        for &(m, n) in &face {
            let e = int_legendre(m, lam[b] - lam[a], lam[a] + lam[b])[m];
            let g = tet_jacobi(n, 2.0 * m as f64 - 1.0, &lam, c, lam[a] + lam[b] + lam[c]);
            out.push(e * g);
        }
    }
    for d in 4..=p {
        for i in (2..=d - 2).rev() {
            for j in (0..=d - 2 - i).rev() {
                let (k, m, n) = (i, j, d - 2 - i - j);
                let f = int_legendre(k, lam[1] - lam[0], lam[0] + lam[1])[k];
                let g = tet_jacobi(m, 2.0 * k as f64 - 1.0, &lam, 2, lam[0] + lam[1] + lam[2]);
                let h = tet_jacobi(n, 2.0 * (k + m + 1) as f64 - 1.0, &lam, 3, one);
                out.push(f * g * h);
            }
        }
    }
    out
}

/// scikit-fem's `ElementQuadP(p)` basis at `x`.
fn quad_p(p: usize, x: &[f64; 3]) -> Vec<Jet> {
    let px = line_pp(p, Jet::coord(0, x));
    let py = line_pp(p, Jet::coord(1, x));
    let mut out = vec![];
    for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
        out.push(px[i] * py[j]);
    }
    for n in 0..4 {
        for ind in 2..=p {
            out.push(match n {
                0 => px[ind] * py[0],
                1 => px[1] * py[ind],
                // from the vertex 2 to the vertex 3: L_k(1 - x) = (-1)^k L_k(x)
                2 => (px[ind] * py[1]).scale(if ind % 2 == 0 { 1.0 } else { -1.0 }),
                _ => px[0] * py[ind],
            });
        }
    }
    for pxi in &px[2..] {
        for pyi in &py[2..] {
            out.push(*pxi * *pyi);
        }
    }
    out
}

/// The hierarchical basis of degree `p` on hexahedra (skfemx's analogue of
/// `ElementQuadP`; scikit-fem has none): trilinear vertex functions; on each
/// edge the `ElementLinePp` functions of the parameter from its first to
/// its second vertex times the bilinear blending of the other two
/// coordinates; on each face (vertices in a cycle a, b, c, d) the products
/// `L_i(u) L_j(v)` of the parameters from a towards b and towards d, i-major,
/// times the linear blending of the normal coordinate; in the interior
/// `L_i(x) L_j(y) L_k(z)`, i-major.
fn hex_p(p: usize, x: &[f64; 3]) -> Vec<Jet> {
    let v = CellType::Hex.vertices();
    let one = Jet::constant(1.0);
    let coord = |d: usize| Jet::coord(d, x);
    // the coordinate d increasing from the side of vertex a, or its blending
    let param = |a: usize, d: usize| if v[a][d] == 0.0 { coord(d) } else { one - coord(d) };
    let blend = |a: usize, d: usize| if v[a][d] == 1.0 { coord(d) } else { one - coord(d) };
    let dir = |a: usize, b: usize| (0..3).find(|&d| v[a][d] != v[b][d]).unwrap();
    let mut out = vec![];
    for a in 0..8 {
        out.push(blend(a, 0) * blend(a, 1) * blend(a, 2));
    }
    for [a, b] in CellType::Hex.edges() {
        let d = dir(*a, *b);
        let l = line_pp(p, param(*a, d));
        let mut w = one;
        for e in (0..3).filter(|&e| e != d) {
            w = w * blend(*a, e);
        }
        for ln in &l[2..] {
            out.push(*ln * w);
        }
    }
    for f in CellType::Hex.facets() {
        let (a, b, d4) = (f[0], f[1], f[3]);
        let (du, dv) = (dir(a, b), dir(a, d4));
        let dn = 3 - du - dv;
        let (lu, lv) = (line_pp(p, param(a, du)), line_pp(p, param(a, dv)));
        let w = blend(a, dn);
        for lui in &lu[2..] {
            for lvj in &lv[2..] {
                out.push(*lui * *lvj * w);
            }
        }
    }
    let l: Vec<Vec<Jet>> = (0..3).map(|d| line_pp(p, coord(d))).collect();
    for i in 2..=p {
        for j in 2..=p {
            for k in 2..=p {
                out.push(l[0][i] * l[1][j] * l[2][k]);
            }
        }
    }
    out
}

/// The hierarchical basis of the family on `cell` at `x`.
fn hierarchical_basis(cell: CellType, p: usize, x: &[f64; 3]) -> Vec<Jet> {
    match cell {
        CellType::Line => line_pp(p, Jet::coord(0, x)),
        CellType::Tri => tri_p(p, x),
        CellType::Tet => tet_p(p, x),
        CellType::Quad => quad_p(p, x),
        CellType::Hex => hex_p(p, x),
    }
}

/// `ElementTriP(p)`, `ElementTetP(p)`, `ElementLinePp(p)`, `ElementQuadP(p)`
/// and `ElementHexP(p)`: hierarchical bases whose vertex DOFs are nodal.
fn hierarchical(cell: CellType, p: usize) -> Result<ElemDef, String> {
    let q = p.saturating_sub(1);
    let per = match cell {
        CellType::Line => [1, 0, 0, q],
        CellType::Tri => [1, 0, q, q * q.saturating_sub(1) / 2],
        CellType::Tet => [1, q, q * q.saturating_sub(1) / 2, q * q.saturating_sub(1) * q.saturating_sub(2) / 6],
        CellType::Quad => [1, 0, q, q * q],
        CellType::Hex => [1, q, q * q, q * q * q],
    };
    let nb: usize = layout(cell, per).0.len();
    let coef = project(cell, p, nb, &|x| hierarchical_basis(cell, p, x).iter().map(|j| j.v).collect());
    let mut nodes = vec![NAN3; nb];
    nodes[..cell.nverts()].copy_from_slice(cell.vertices());
    let maxdeg = match cell {
        CellType::Quad => p * p,
        CellType::Hex => 3 * p,
        _ => p,
    };
    ElemDef::finish(cell, p, coef, per, nodes, vec!["u".into(); nb], maxdeg, EntityDofs::Trace(p))
}

/// `ElementTriP3`, `ElementTriP4`: nodal, at equispaced points (scikit-fem's
/// node order: the edge nodes from the first to the second vertex).
fn nodal_equispaced(p: usize) -> Result<ElemDef, String> {
    let cell = CellType::Tri;
    let v = cell.vertices();
    let mut nodes: Vec<[f64; 3]> = v.to_vec();
    for f in cell.facets() {
        let (a, b) = (v[f[0]], v[f[1]]);
        for k in 1..p {
            let s = k as f64 / p as f64;
            nodes.push([0, 1, 2].map(|d| a[d] + s * (b[d] - a[d])));
        }
    }
    let h = 1.0 / p as f64;
    let interior: Vec<[f64; 3]> = match p {
        3 => vec![[h, h, 0.0]],
        _ => vec![[h, h, 0.0], [2.0 * h, h, 0.0], [h, 2.0 * h, 0.0]],
    };
    nodes.extend(interior);
    let coef = dual_points(cell, p, None, &nodes)?;
    let per = [1, 0, p - 1, if p == 3 { 1 } else { 3 }];
    let nb = nodes.len();
    ElemDef::finish(cell, p, coef, per, nodes, vec!["u".into(); nb], p, EntityDofs::EdgeValues)
}

/// The products of barycentric coordinates `lam_a lam_b ...` as a function.
fn bubble_fn(cell: CellType, x: &[f64; 3]) -> f64 {
    bary(cell, x).iter().map(|j| j.v).product()
}

/// scikit-fem's bubble scaling: 4, 27 and 256 on lines, triangles and tets.
fn bubble_scale(cell: CellType) -> f64 {
    match cell {
        CellType::Line => 4.0,
        CellType::Tri => 27.0,
        _ => 256.0,
    }
}

/// `ElementLineMini`, `ElementTriMini` (`ElementTriP1B`), `ElementTetMini`:
/// the linear functions and a bubble (DOF name "NA").
fn mini(cell: CellType) -> Result<ElemDef, String> {
    let nv = cell.nverts();
    let pdeg = cell.dim() + 1;
    let coef = project(cell, pdeg, nv + 1, &|x| {
        let mut out: Vec<f64> = bary(cell, x).iter().map(|j| j.v).collect();
        out.push(bubble_scale(cell) * bubble_fn(cell, x));
        out
    });
    let mut nodes = cell.vertices().to_vec();
    nodes.push(NAN3);
    let mut names = vec!["u".to_string(); nv];
    names.push("NA".into());
    ElemDef::finish(cell, pdeg, coef, [1, 0, 0, 1], nodes, names, pdeg, EntityDofs::None)
}

/// `ElementLineBubble`, `ElementTriBubble`, `ElementTetBubble`.
fn bubble(cell: CellType) -> Result<ElemDef, String> {
    let pdeg = cell.dim() + 1;
    let coef = project(cell, pdeg, 1, &|x| vec![bubble_scale(cell) * bubble_fn(cell, x)]);
    // scikit-fem locates the DOF at the centroid
    ElemDef::finish(cell, pdeg, coef, [0, 0, 0, 1], vec![cell.entity_centroid(3, 0)], vec!["u".into()], pdeg, EntityDofs::None)
}

/// `ElementTriCR`, `ElementTetCR`: linear, nodal at the facet centroids.
fn crouzeix_raviart(cell: CellType) -> Result<ElemDef, String> {
    let nodes: Vec<[f64; 3]> = (0..cell.nfacets()).map(|f| cell.entity_centroid(2, f)).collect();
    let coef = dual_points(cell, 1, None, &nodes)?;
    let n = nodes.len();
    ElemDef::finish(cell, 1, coef, [0, 0, 1, 0], nodes, vec!["u".into(); n], 1, EntityDofs::None)
}

/// `ElementTriCCR` (`ElementTriP2B`): the quadratic Lagrange functions and a
/// cubic bubble (DOF name "NA").
fn tri_ccr() -> Result<ElemDef, String> {
    let cell = CellType::Tri;
    let p2 = crate::element::ScalarElement::new(cell, 2)?;
    let coef = project(cell, 3, 7, &|x| {
        let (mut v, mut g) = (vec![0.0; 6], vec![[0.0; 3]; 6]);
        p2.eval(x, &mut v, &mut g);
        v.push(27.0 * bubble_fn(cell, x));
        v
    });
    let mut nodes = p2.nodes.clone();
    nodes.push(NAN3);
    let names = ["u", "u", "u", "u", "u", "u", "NA"].map(String::from).to_vec();
    ElemDef::finish(cell, 3, coef, [1, 0, 1, 1], nodes, names, 3, EntityDofs::None)
}

/// `ElementTetCCR`: nodal at the vertices, edge midpoints, face centroids
/// and the centroid; the space is P2 plus the face bubbles and the interior
/// bubble.
fn tet_ccr() -> Result<ElemDef, String> {
    let cell = CellType::Tet;
    let pdeg = 4;
    let np = polyset::size(cell, pdeg);
    // P2: the first 10 polynomials of the degree-graded set
    let mut space = vec![0.0; 15 * np];
    for k in 0..10 {
        space[k * np + k] = 1.0;
    }
    type Bubble = Box<dyn Fn(&[f64; 3]) -> f64>;
    let mut bubbles: Vec<Bubble> = vec![];
    for f in cell.facets() {
        let f = f.to_vec();
        bubbles.push(Box::new(move |x: &[f64; 3]| {
            let lam = bary(CellType::Tet, x);
            f.iter().map(|&i| lam[i].v).product()
        }));
    }
    bubbles.push(Box::new(|x: &[f64; 3]| bubble_fn(CellType::Tet, x)));
    let bc = project(cell, pdeg, 5, &|x| bubbles.iter().map(|b| b(x)).collect());
    space[10 * np..].copy_from_slice(&bc);
    let mut nodes = vec![];
    for kind in 0..4 {
        for e in 0..cell.nentities(kind) {
            nodes.push(cell.entity_centroid(kind, e));
        }
    }
    let coef = dual_points(cell, pdeg, Some(&space), &nodes)?;
    ElemDef::finish(cell, pdeg, coef, [1, 1, 1, 1], nodes, vec!["u".into(); 15], 4, EntityDofs::None)
}

/// The nodal Lagrange element of degree 0, 1 or 2 with skfemx's (and
/// scikit-fem's) nodes, from the dual matrix: the generic counterpart of
/// the closed forms of [`crate::element::ScalarElement`].
pub fn lagrange(cell: CellType, degree: usize) -> Result<ElemDef, String> {
    let s = crate::element::ScalarElement::new(cell, degree)?;
    let coef = dual_points(cell, degree, None, &s.nodes)?;
    let mut per = [0; 4];
    per.copy_from_slice(&s.counts);
    let n = s.nodes.len();
    let maxdeg = if cell.is_simplex() { degree } else { degree * cell.dim() };
    ElemDef::finish(cell, degree, coef, per, s.nodes.clone(), vec!["u".into(); n], maxdeg, EntityDofs::None)
}

// ---------------------------------------------------------------------------
// entity transformations

/// The orientations of an entity with `n` vertices as vertex orders, in the
/// order of the orientation codes (scikit-fem's `_states`).
pub fn states(n: usize) -> Vec<Vec<usize>> {
    match n {
        2 => vec![vec![0, 1], vec![1, 0]],
        3 => vec![vec![0, 1, 2], vec![0, 2, 1], vec![1, 0, 2], vec![1, 2, 0], vec![2, 0, 1], vec![2, 1, 0]],
        4 => {
            let mut out = vec![];
            for k0 in 0..4i64 {
                for d in [1i64, -1] {
                    out.push((0..4).map(|m| (k0 + d * m).rem_euclid(4) as usize).collect());
                }
            }
            out
        }
        _ => vec![vec![0]],
    }
}

/// The DOFs of an entity given the order of its vertices, for the basis
/// functions `ix`: (number of DOFs of the entity) x `ix.len()`, row-major.
fn entity_dofs(d: &ElemDef, edofs: EntityDofs, verts: &[usize], ix: &[usize]) -> Vec<f64> {
    let cv = d.cell.vertices();
    let w0 = cv[verts[0]];
    // the tangents (columns of the map from the entity's reference cell)
    let tang: Vec<[f64; 3]> = match verts.len() {
        2 => vec![sub3(cv[verts[1]], w0)],
        3 => vec![sub3(cv[verts[1]], w0), sub3(cv[verts[2]], w0)],
        _ => vec![sub3(cv[verts[1]], w0), sub3(cv[verts[3]], w0)],
    };
    let map = |y: &[f64; 3]| {
        let mut x = w0;
        for (k, t) in tang.iter().enumerate() {
            for dd in 0..3 {
                x[dd] += y[k] * t[dd];
            }
        }
        x
    };
    match edofs {
        EntityDofs::None => unreachable!(),
        EntityDofs::EdgeValues => {
            let n = ix.len();
            let pts: Vec<[f64; 3]> = (0..n).map(|k| map(&[(k + 1) as f64 / (n + 1) as f64, 0.0, 0.0])).collect();
            d.values_of(&pts, ix)
        }
        EntityDofs::Trace(p) => {
            let (ecell, ft) = match verts.len() {
                2 => (CellType::Line, FacetType::Line),
                3 => (CellType::Tri, FacetType::Tri),
                _ => (CellType::Quad, FacetType::Quad),
            };
            let rule = facet_rule(ft, 2 * p + 2);
            let nq = rule.points.len();
            let tb: Vec<Vec<f64>> = rule.points.iter().map(|y| hierarchical_basis(ecell, p, y).iter().map(|j| j.v).collect()).collect();
            let nt = tb[0].len();
            let mut a = vec![0.0; nq * nt];
            let pts: Vec<[f64; 3]> = rule.points.iter().map(&map).collect();
            let mut b = d.values_of(&pts, ix);
            for q in 0..nq {
                let sw = rule.weights[q].sqrt();
                for k in 0..nt {
                    a[q * nt + k] = sw * tb[q][k];
                }
                for v in &mut b[q * ix.len()..(q + 1) * ix.len()] {
                    *v *= sw;
                }
            }
            let c = lstsq(a, nq, nt, b, ix.len());
            // the coefficients of the entity's own functions: the last ones
            let n = ix.len();
            c[(nt - n) * n..].to_vec()
        }
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn transforms(d: &ElemDef, edofs: EntityDofs) -> Result<Vec<EntityTransform>, String> {
    if edofs == EntityDofs::None {
        return Ok(vec![]);
    }
    let cell = d.cell;
    let mut out = vec![];
    for kind in [1, 2] {
        if d.counts[kind] == 0 {
            continue;
        }
        if (kind == 1 && cell.dim() < 3) || (kind == 2 && cell.dim() < 2) {
            continue;
        }
        let n = d.counts[kind];
        let ix_of = |e: usize| -> Vec<usize> { (0..d.nbfun()).filter(|&i| d.dofs[i] == (kind, e)).collect() };
        let g = entity_dofs(d, edofs, &cell.entity_vertices(kind, 0), &ix_of(0));
        for e in 0..cell.nentities(kind) {
            let verts = cell.entity_vertices(kind, e);
            let ix = ix_of(e);
            let mut mats = vec![];
            let mut any = false;
            for st in states(verts.len()) {
                let ordered: Vec<usize> = st.iter().map(|&k| verts[k]).collect();
                let a = entity_dofs(d, edofs, &ordered, &ix);
                // T^T = A_s^-1 G
                let tt = lu_solve(a, n, g.clone(), n)?;
                let mut t = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..n {
                        t[i * n + j] = tt[j * n + i];
                    }
                }
                // signed permutations exactly
                let r: Vec<f64> = t.iter().map(|x| x.round()).collect();
                let close = t.iter().zip(&r).all(|(a, b)| (a - b).abs() < 1e-10);
                let one_per_row = (0..n).all(|i| (0..n).filter(|&j| r[i * n + j] != 0.0).count() == 1);
                if close && one_per_row {
                    t = r;
                }
                let identity = (0..n * n).all(|k| t[k] == if k / n == k % n { 1.0 } else { 0.0 });
                if identity {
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
    use crate::element::ScalarElement;

    const CELLS: [CellType; 5] = [CellType::Line, CellType::Tri, CellType::Quad, CellType::Tet, CellType::Hex];

    fn points(cell: CellType) -> Vec<[f64; 3]> {
        let mut pts = cell_rule(cell, 5).points;
        pts.extend_from_slice(cell.vertices());
        pts
    }

    /// The generic nodal P0-P2/Q0-Q2 agree with the closed forms.
    #[test]
    fn lagrange_matches_closed_forms() {
        for cell in CELLS {
            for deg in 0..=2 {
                let s = ScalarElement::new(cell, deg).unwrap();
                let d = lagrange(cell, deg).unwrap();
                let n = s.nbfun();
                assert_eq!(d.nbfun(), n);
                assert_eq!(d.counts, s.counts);
                assert_eq!(d.dofs, s.dofs);
                for x in points(cell) {
                    let (mut v0, mut g0, mut v1, mut g1) = (vec![0.0; n], vec![[0.0; 3]; n], vec![0.0; n], vec![[0.0; 3]; n]);
                    s.eval(&x, &mut v0, &mut g0);
                    d.eval(&x, &mut v1, &mut g1);
                    let (mut h0, mut h1) = (vec![[[0.0; 3]; 3]; n], vec![[[0.0; 3]; 3]; n]);
                    s.eval_hess(&x, &mut h0);
                    d.eval_hess(&x, &mut h1);
                    for i in 0..n {
                        assert!((v0[i] - v1[i]).abs() < 1e-14, "{cell:?} P{deg} {i}: {} {}", v0[i], v1[i]);
                        for a in 0..3 {
                            assert!((g0[i][a] - g1[i][a]).abs() < 1e-13, "{cell:?} P{deg} grad");
                            for b in 0..3 {
                                assert!((h0[i][a][b] - h1[i][a][b]).abs() < 1e-12, "{cell:?} P{deg} hess");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The projected bases reproduce the explicit functions, with their
    /// derivatives, and the vertex DOFs are nodal.
    #[test]
    fn hierarchical_bases() {
        for cell in CELLS {
            for p in 1..=(if cell.dim() == 3 { 5 } else { 8 }) {
                let d = hierarchical(cell, p).unwrap();
                let n = d.nbfun();
                assert_eq!(n, polyset::size(cell, p));
                for x in points(cell) {
                    let ex = hierarchical_basis(cell, p, &x);
                    assert_eq!(ex.len(), n);
                    let (mut v, mut g) = (vec![0.0; n], vec![[0.0; 3]; n]);
                    d.eval(&x, &mut v, &mut g);
                    for i in 0..n {
                        assert!((v[i] - ex[i].v).abs() < 1e-12, "{cell:?} p={p} {i}: {} {}", v[i], ex[i].v);
                        for a in 0..3 {
                            assert!((g[i][a] - ex[i].g[a]).abs() < 1e-10, "{cell:?} p={p} {i} grad");
                        }
                    }
                }
                for (k, x) in cell.vertices().iter().enumerate() {
                    let v = d.values(x);
                    for (i, vi) in v.iter().enumerate() {
                        let e = if i == k { 1.0 } else { 0.0 };
                        assert!((vi - e).abs() < 1e-12, "{cell:?} p={p} vertex {k} function {i}");
                    }
                }
            }
        }
    }

    /// The dimension of the spaces: P_p on simplices, Q_p on tensor cells.
    #[test]
    fn dimensions() {
        for p in 1..=6 {
            assert_eq!(hierarchical(CellType::Tri, p).unwrap().nbfun(), (p + 1) * (p + 2) / 2);
            assert_eq!(hierarchical(CellType::Tet, p).unwrap().nbfun(), (p + 1) * (p + 2) * (p + 3) / 6);
            assert_eq!(hierarchical(CellType::Quad, p).unwrap().nbfun(), (p + 1) * (p + 1));
            assert_eq!(hierarchical(CellType::Line, p).unwrap().nbfun(), p + 1);
        }
        for p in 1..=4 {
            assert_eq!(hierarchical(CellType::Hex, p).unwrap().nbfun(), (p + 1) * (p + 1) * (p + 1));
        }
    }

    /// Nodal elements: the basis is the identity at the nodes.
    #[test]
    fn nodal_elements() {
        for spec in ["TriP3", "TriP4", "TriCR", "TetCR", "TetCCR"] {
            let d = ElemDef::from_spec(spec).unwrap().unwrap();
            for (k, x) in d.nodes.iter().enumerate() {
                let v = d.values(x);
                for (i, vi) in v.iter().enumerate() {
                    let e = if i == k { 1.0 } else { 0.0 };
                    assert!((vi - e).abs() < 1e-12, "{spec} node {k} function {i}: {vi}");
                }
            }
        }
    }

    /// The transformations of P3 edges are the reversal, those of the
    /// hierarchical edges signs, of the TetP faces general matrices.
    #[test]
    fn transforms_kinds() {
        let d = ElemDef::from_spec("TriP3").unwrap().unwrap();
        assert_eq!(d.transforms.len(), 3);
        for t in &d.transforms {
            assert!(t.mats[0].is_none());
            assert_eq!(t.mats[1].as_deref(), Some(&[0.0, 1.0, 1.0, 0.0][..]));
        }
        let d = ElemDef::from_spec("TriP(4)").unwrap().unwrap();
        for t in &d.transforms {
            // L_k(1 - s) = (-1)^k L_k(s): the odd degrees change sign
            assert_eq!(t.mats[1].as_deref(), Some(&[1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0][..]));
        }
        let d = ElemDef::from_spec("TetP(4)").unwrap().unwrap();
        let faces: Vec<&EntityTransform> = d.transforms.iter().filter(|t| t.kind == 2).collect();
        assert_eq!(faces.len(), 4);
        assert!(faces[0].mats.iter().skip(1).all(|m| m.is_some()));
        assert!(ElemDef::from_spec("TriP(2)").unwrap().unwrap().transforms.is_empty());
        assert!(ElemDef::from_spec("TriMini").unwrap().unwrap().transforms.is_empty());
        let d = ElemDef::from_spec("HexP(3)").unwrap().unwrap();
        assert_eq!(d.transforms.iter().filter(|t| t.kind == 2).count(), 6);
    }
}
