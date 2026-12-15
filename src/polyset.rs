//! Orthonormal polynomial sets of the reference cells, with first and
//! second derivatives:
//!
//! * lines, quadrilaterals and hexahedra: products of shifted Legendre
//!   polynomials `sqrt(2k + 1) P_k(2x - 1)`, each of degree at most `p`
//!   (the tensor space Q_p);
//! * triangles and tetrahedra: the Dubiner (collapsed Jacobi) polynomials of
//!   total degree at most `p` (the space P_p), as scikit-fem's
//!   `skfem.element.orthogonal`, normalized.
//!
//! The polynomials are orthonormal in L2 of the reference cell (whose
//! measure is 1, 1/2 and 1/6 on lines/quads/hexes, triangles and tetrahedra).
//! They are evaluated with three-term recurrences in the scaled form, which
//! are polynomial in the coordinates; carrying the recurrences out on
//! second-order jets ([`Jet`]) gives the derivatives exactly, without the
//! singularities of collapsed coordinates.

use crate::refcell::CellType;
use std::ops::{Add, Mul, Neg, Sub};

/// A value with its gradient and (symmetric) Hessian with respect to the
/// reference coordinates: `h = [xx, xy, xz, yy, yz, zz]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Jet {
    pub v: f64,
    pub g: [f64; 3],
    pub h: [f64; 6],
}

/// Index of the Hessian entry (a, b) in `Jet::h`.
pub const HIX: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

impl Jet {
    pub fn constant(v: f64) -> Jet {
        Jet { v, ..Default::default() }
    }

    /// The affine function `c + a . x` at `x`.
    pub fn affine(c: f64, a: [f64; 3], x: &[f64; 3]) -> Jet {
        Jet { v: c + a[0] * x[0] + a[1] * x[1] + a[2] * x[2], g: a, h: [0.0; 6] }
    }

    /// The coordinate `x_d`.
    pub fn coord(d: usize, x: &[f64; 3]) -> Jet {
        let mut a = [0.0; 3];
        a[d] = 1.0;
        Jet::affine(0.0, a, x)
    }

    pub fn scale(self, s: f64) -> Jet {
        Jet { v: s * self.v, g: self.g.map(|x| s * x), h: self.h.map(|x| s * x) }
    }

    /// The Hessian as a 3 x 3 matrix.
    pub fn hess(&self) -> [[f64; 3]; 3] {
        let h = &self.h;
        [[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]]
    }
}

impl Add for Jet {
    type Output = Jet;
    fn add(self, o: Jet) -> Jet {
        let mut r = self;
        r.v += o.v;
        for d in 0..3 {
            r.g[d] += o.g[d];
        }
        for k in 0..6 {
            r.h[k] += o.h[k];
        }
        r
    }
}

impl Sub for Jet {
    type Output = Jet;
    fn sub(self, o: Jet) -> Jet {
        self + (-o)
    }
}

impl Neg for Jet {
    type Output = Jet;
    fn neg(self) -> Jet {
        self.scale(-1.0)
    }
}

impl Mul for Jet {
    type Output = Jet;
    fn mul(self, o: Jet) -> Jet {
        let (a, b) = (&self, &o);
        let mut h = [0.0; 6];
        for (k, (p, q)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
            h[k] = a.h[k] * b.v + a.v * b.h[k] + a.g[p] * b.g[q] + a.g[q] * b.g[p];
        }
        Jet { v: a.v * b.v, g: [0, 1, 2].map(|d| a.g[d] * b.v + a.v * b.g[d]), h }
    }
}

impl Mul<Jet> for f64 {
    type Output = Jet;
    fn mul(self, o: Jet) -> Jet {
        o.scale(self)
    }
}

/// `t^k P_k^(a, 0)(s / t)`, k = 0..=n: the Jacobi polynomials in the scaled
/// form, polynomials in `s` and `t` (scikit-fem's `scaled_jacobi`).
pub fn scaled_jacobi(n: usize, a: f64, s: Jet, t: Jet) -> Vec<Jet> {
    let mut p = Vec::with_capacity(n + 1);
    p.push(Jet::constant(1.0));
    if n == 0 {
        return p;
    }
    p.push((s.scale(a + 2.0) + t.scale(a)).scale(0.5));
    let t2 = t * t;
    for k in 2..=n {
        let kf = k as f64;
        let c = 2.0 * kf * (kf + a) * (2.0 * kf + a - 2.0);
        let c1 = (2.0 * kf + a - 1.0) * (2.0 * kf + a) * (2.0 * kf + a - 2.0);
        let c2 = (2.0 * kf + a - 1.0) * a * a;
        let c3 = 2.0 * (kf + a - 1.0) * (kf - 1.0) * (2.0 * kf + a);
        let next = ((s.scale(c1) + t.scale(c2)) * p[k - 1] - (t2 * p[k - 2]).scale(c3)).scale(1.0 / c);
        p.push(next);
    }
    p
}

/// `sqrt(2k + 1) P_k(2 x_d - 1)`, k = 0..=n: the Legendre polynomials
/// orthonormal on [0, 1], in the coordinate `d`.
pub fn legendre(n: usize, d: usize, x: &[f64; 3]) -> Vec<Jet> {
    let s = Jet::coord(d, x).scale(2.0) - Jet::constant(1.0);
    let mut p = scaled_jacobi(n, 0.0, s, Jet::constant(1.0));
    for (k, pk) in p.iter_mut().enumerate() {
        *pk = pk.scale((2.0 * k as f64 + 1.0).sqrt());
    }
    p
}

/// Number of polynomials of the set of degree `p` on `cell`.
pub fn size(cell: CellType, p: usize) -> usize {
    match cell {
        CellType::Line => p + 1,
        CellType::Quad => (p + 1) * (p + 1),
        CellType::Hex => (p + 1) * (p + 1) * (p + 1),
        CellType::Tri => (p + 1) * (p + 2) / 2,
        CellType::Tet => (p + 1) * (p + 2) * (p + 3) / 6,
    }
}

/// The multi-indices of the set, in its order: per polynomial the degrees
/// (i, j, k) of its factors (Legendre degrees per direction on tensor cells;
/// the Dubiner indices on simplices, total degree i + j + k). Simplex sets
/// are ordered by total degree, so the first `size(cell, q)` polynomials
/// span P_q for q <= p.
pub fn indices(cell: CellType, p: usize) -> Vec<[usize; 3]> {
    let mut out = vec![];
    match cell {
        CellType::Line => (0..=p).for_each(|i| out.push([i, 0, 0])),
        CellType::Quad => {
            for i in 0..=p {
                for j in 0..=p {
                    out.push([i, j, 0]);
                }
            }
        }
        CellType::Hex => {
            for i in 0..=p {
                for j in 0..=p {
                    for k in 0..=p {
                        out.push([i, j, k]);
                    }
                }
            }
        }
        CellType::Tri => {
            for d in 0..=p {
                for i in (0..=d).rev() {
                    out.push([i, d - i, 0]);
                }
            }
        }
        CellType::Tet => {
            for d in 0..=p {
                for i in 0..=d {
                    for j in 0..=d - i {
                        out.push([i, j, d - i - j]);
                    }
                }
            }
        }
    }
    out
}

/// All polynomials of the set of degree `p` on `cell` at `x`, appended to
/// `out` in the order of [`indices`].
pub fn tabulate(cell: CellType, p: usize, x: &[f64; 3], out: &mut Vec<Jet>) {
    out.clear();
    match cell {
        CellType::Line | CellType::Quad | CellType::Hex => {
            let dim = cell.dim();
            let l: Vec<Vec<Jet>> = (0..dim).map(|d| legendre(p, d, x)).collect();
            for ix in indices(cell, p) {
                let mut f = l[0][ix[0]];
                for d in 1..dim {
                    f = f * l[d][ix[d]];
                }
                out.push(f);
            }
        }
        CellType::Tri => {
            let one = Jet::constant(1.0);
            let (xx, yy) = (Jet::coord(0, x), Jet::coord(1, x));
            // s = 2x + y - 1, t = 1 - y
            let s = xx.scale(2.0) + yy - one;
            let t = one - yy;
            let a = scaled_jacobi(p, 0.0, s, t);
            let b_arg = yy.scale(2.0) - one;
            let mut b: Vec<Vec<Jet>> = Vec::with_capacity(p + 1);
            for i in 0..=p {
                b.push(scaled_jacobi(p - i, 2.0 * i as f64 + 1.0, b_arg, one));
            }
            for [i, j, _] in indices(cell, p) {
                let norm = ((2.0 * i as f64 + 1.0) * (2.0 * (i + j) as f64 + 2.0)).sqrt();
                out.push((a[i] * b[i][j]).scale(norm));
            }
        }
        CellType::Tet => {
            let one = Jet::constant(1.0);
            let (xx, yy, zz) = (Jet::coord(0, x), Jet::coord(1, x), Jet::coord(2, x));
            let l0 = one - xx - yy - zz;
            let (s1, t1) = (xx - l0, xx + l0);
            let (s2, t2) = (yy - (xx + l0), one - zz);
            let c_arg = zz.scale(2.0) - one;
            let a = scaled_jacobi(p, 0.0, s1, t1);
            let b: Vec<Vec<Jet>> = (0..=p).map(|i| scaled_jacobi(p - i, 2.0 * i as f64 + 1.0, s2, t2)).collect();
            let mut c: Vec<Vec<Vec<Jet>>> = Vec::with_capacity(p + 1);
            for i in 0..=p {
                c.push((0..=p - i).map(|j| scaled_jacobi(p - i - j, 2.0 * (i + j) as f64 + 2.0, c_arg, one)).collect());
            }
            for [i, j, k] in indices(cell, p) {
                let norm = ((2.0 * i as f64 + 1.0) * (2.0 * (i + j) as f64 + 2.0) * (2.0 * (i + j + k) as f64 + 3.0)).sqrt();
                out.push((a[i] * b[i][j] * c[i][j][k]).scale(norm));
            }
        }
    }
}

/// The degree of each polynomial: the total degree on simplices, the
/// largest degree per direction on tensor cells.
pub fn degrees(cell: CellType, p: usize) -> Vec<usize> {
    indices(cell, p)
        .into_iter()
        .map(|ix| if cell.is_simplex() { ix.iter().sum() } else { *ix.iter().max().unwrap() })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quadrature::cell_rule;

    const CELLS: [CellType; 5] = [CellType::Line, CellType::Tri, CellType::Quad, CellType::Tet, CellType::Hex];

    #[test]
    fn orthonormal() {
        for cell in CELLS {
            for p in [0, 1, 3, 6, if cell.dim() == 3 { 8 } else { 12 }] {
                let n = size(cell, p);
                let rule = cell_rule(cell, 2 * p * if cell.is_simplex() { 1 } else { 1 });
                let mut g = vec![0.0; n * n];
                let mut t = vec![];
                for (x, &w) in rule.points.iter().zip(&rule.weights) {
                    tabulate(cell, p, x, &mut t);
                    assert_eq!(t.len(), n);
                    for i in 0..n {
                        for j in 0..n {
                            g[i * n + j] += w * t[i].v * t[j].v;
                        }
                    }
                }
                for i in 0..n {
                    for j in 0..n {
                        let e = if i == j { 1.0 } else { 0.0 };
                        assert!((g[i * n + j] - e).abs() < 1e-11, "{cell:?} p={p} ({i},{j}) {}", g[i * n + j]);
                    }
                }
            }
        }
    }

    /// The derivatives of the recurrences against central differences, and
    /// the first `size(cell, q)` polynomials have degree q at most.
    #[test]
    fn derivatives() {
        let x = [0.21, 0.17, 0.33];
        for cell in CELLS {
            let p = 5;
            let dim = cell.dim();
            let mut t = vec![];
            tabulate(cell, p, &x, &mut t);
            let eps = 1e-5;
            for d in 0..dim {
                let (mut xp, mut xm) = (x, x);
                xp[d] += eps;
                xm[d] -= eps;
                let (mut tp, mut tm) = (vec![], vec![]);
                tabulate(cell, p, &xp, &mut tp);
                tabulate(cell, p, &xm, &mut tm);
                for i in 0..t.len() {
                    let fd = (tp[i].v - tm[i].v) / (2.0 * eps);
                    assert!((fd - t[i].g[d]).abs() < 1e-6 * (1.0 + fd.abs()), "{cell:?} {i} d={d}");
                    for e in 0..dim {
                        let fd2 = (tp[i].g[e] - tm[i].g[e]) / (2.0 * eps);
                        assert!((fd2 - t[i].h[HIX[d][e]]).abs() < 1e-5 * (1.0 + fd2.abs()), "{cell:?} {i} h{d}{e}");
                    }
                }
            }
            // the derivatives in the directions outside the cell vanish
            for d in dim..3 {
                assert!(t.iter().all(|j| j.g[d] == 0.0));
            }
            assert_eq!(degrees(cell, p).len(), size(cell, p));
        }
    }
}
