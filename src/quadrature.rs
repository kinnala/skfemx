//! Quadrature rules: Gauss-Legendre on [0,1], tensor products for quads and
//! hexes, and for simplices tabulated rules of low degree and above them
//! Stroud's conical products of Gauss-Jacobi rules. Arbitrary order.

use crate::refcell::{CellType, FacetType};

/// Gauss-Legendre rule with `n` points on [0, 1].
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let n = n.max(1);
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n {
        // initial guess (on [-1, 1])
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let mut p0 = 1.0;
            let mut p1 = z;
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let pn = if n == 1 { z } else { p1 };
            let pnm1 = if n == 1 { 1.0 } else { p0 };
            dp = n as f64 * (z * pn - pnm1) / (z * z - 1.0);
            let dz = pn / dp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        let wi = 2.0 / ((1.0 - z * z) * dp * dp);
        x[i] = 0.5 * (1.0 - z);
        w[i] = 0.5 * wi;
    }
    (x, w)
}

/// Gauss-Jacobi rule with `n` points on [0, 1] for the weight `(1 - x)^alpha`:
/// the nodes are the eigenvalues of the Jacobi matrix (bisection with Sturm
/// counts), polished with Newton's method on the three-term recurrence; the
/// weights are `2^(alpha+1) / ((1 - z^2) P_n'(z)^2)` on [-1, 1].
pub fn gauss_jacobi(n: usize, alpha: f64) -> (Vec<f64>, Vec<f64>) {
    let n = n.max(1);
    let a = alpha;
    // the Jacobi matrix of P^(a, 0) on [-1, 1]
    let diag: Vec<f64> = (0..n)
        .map(|k| {
            let k = k as f64;
            if k == 0.0 {
                -a / (a + 2.0)
            } else {
                -a * a / ((2.0 * k + a) * (2.0 * k + a + 2.0))
            }
        })
        .collect();
    let off2: Vec<f64> = (0..n)
        .map(|k| {
            if k == 0 {
                return 0.0;
            }
            let k = k as f64;
            let s = 2.0 * k + a;
            4.0 * k * k * (k + a) * (k + a) / (s * s * (s + 1.0) * (s - 1.0))
        })
        .collect();
    // number of eigenvalues below x
    let count = |x: f64| -> usize {
        let mut c = 0;
        let mut q = diag[0] - x;
        if q < 0.0 {
            c += 1;
        }
        for k in 1..n {
            let qq = if q == 0.0 { 1e-300 } else { q };
            q = diag[k] - x - off2[k] / qq;
            if q < 0.0 {
                c += 1;
            }
        }
        c
    };
    // P_n and its derivative by the recurrence
    let eval = |z: f64| -> (f64, f64) {
        let (mut p0, mut d0) = (1.0, 0.0);
        if n == 0 {
            return (p0, d0);
        }
        let (mut p1, mut d1) = (((a + 2.0) * z + a) / 2.0, (a + 2.0) / 2.0);
        for k in 2..=n {
            let kf = k as f64;
            let c = 2.0 * kf * (kf + a) * (2.0 * kf + a - 2.0);
            let c1 = (2.0 * kf + a - 1.0) * (2.0 * kf + a) * (2.0 * kf + a - 2.0);
            let c2 = (2.0 * kf + a - 1.0) * a * a;
            let c3 = 2.0 * (kf + a - 1.0) * (kf - 1.0) * (2.0 * kf + a);
            let p2 = ((c1 * z + c2) * p1 - c3 * p0) / c;
            let d2 = ((c1 * z + c2) * d1 + c1 * p1 - c3 * d0) / c;
            (p0, d0, p1, d1) = (p1, d1, p2, d2);
        }
        (p1, d1)
    };
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n {
        // the (i + 1)'th smallest eigenvalue
        let (mut lo, mut hi) = (-1.0f64, 1.0f64);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if count(mid) > i {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let mut z = 0.5 * (lo + hi);
        for _ in 0..5 {
            let (p, d) = eval(z);
            let dz = p / d;
            z -= dz;
            if dz.abs() < 1e-16 {
                break;
            }
        }
        let dp = eval(z).1;
        let wi = 2f64.powf(a + 1.0) / ((1.0 - z * z) * dp * dp);
        x[i] = 0.5 * (z + 1.0);
        w[i] = wi / 2f64.powf(a + 1.0);
    }
    (x, w)
}

/// A quadrature rule: points stored as `[f64; 3]` (unused coordinates zero).
#[derive(Clone, Debug)]
pub struct Rule {
    pub points: Vec<[f64; 3]>,
    pub weights: Vec<f64>,
}

fn line_rule(order: usize) -> Rule {
    let (x, w) = gauss_legendre((order + 2) / 2);
    Rule {
        points: x.iter().map(|&s| [s, 0.0, 0.0]).collect(),
        weights: w,
    }
}

/// Points from barycentric orbits: each entry is (barycentric coordinates,
/// weight for one point); all distinct permutations are generated.
fn orbits(dim: usize, orbs: &[(&[f64], f64)]) -> Rule {
    let mut points = vec![];
    let mut weights = vec![];
    for &(bary, w) in orbs {
        let mut perms: Vec<Vec<f64>> = vec![];
        permute(&mut bary.to_vec(), 0, &mut perms);
        for p in perms {
            let mut x = [0.0; 3];
            x[..dim].copy_from_slice(&p[1..=dim]);
            if !points.iter().any(|q: &[f64; 3]| (0..3).all(|d| (q[d] - x[d]).abs() < 1e-14)) {
                points.push(x);
                weights.push(w);
            }
        }
    }
    Rule { points, weights }
}

fn permute(v: &mut Vec<f64>, k: usize, out: &mut Vec<Vec<f64>>) {
    if k == v.len() {
        out.push(v.clone());
        return;
    }
    for i in k..v.len() {
        v.swap(k, i);
        permute(v, k + 1, out);
        v.swap(k, i);
    }
}

/// Tabulated triangle rules (reference area 1/2): degrees 1, 2, 4 (Strang-Fix
/// / Dunavant 6 points) and 5 (Dunavant 7 points).
fn tri_table(order: usize) -> Option<Rule> {
    let h = 0.5;
    Some(match order {
        0 | 1 => orbits(2, &[(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], h)]),
        2 => orbits(2, &[(&[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0], h / 3.0)]),
        3 | 4 => {
            let (a, b) = (0.445948490915965, 0.091576213509771);
            orbits(
                2,
                &[
                    (&[a, a, 1.0 - 2.0 * a], h * 0.223381589678011),
                    (&[b, b, 1.0 - 2.0 * b], h * 0.109951743655322),
                ],
            )
        }
        5 => {
            let (a, b) = (0.470142064105115, 0.101286507323456);
            orbits(
                2,
                &[
                    (&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], h * 0.225),
                    (&[a, a, 1.0 - 2.0 * a], h * 0.132394152788506),
                    (&[b, b, 1.0 - 2.0 * b], h * 0.125939180544827),
                ],
            )
        }
        _ => return None,
    })
}

/// Tabulated tetrahedron rules (reference volume 1/6): degree 1 (centroid),
/// 2 (4 points) and 4 (Keast, 11 points, one negative weight).
fn tet_table(order: usize) -> Option<Rule> {
    Some(match order {
        0 | 1 => orbits(3, &[(&[0.25, 0.25, 0.25, 0.25], 1.0 / 6.0)]),
        2 => {
            let a = 0.1381966011250105;
            orbits(3, &[(&[a, a, a, 1.0 - 3.0 * a], 1.0 / 24.0)])
        }
        3 | 4 => {
            let (b, c) = (0.0714285714285714, 0.399403576166799);
            orbits(
                3,
                &[
                    (&[0.25, 0.25, 0.25, 0.25], -0.0131555555555556),
                    (&[b, b, b, 1.0 - 3.0 * b], 0.00762222222222222),
                    (&[c, c, 0.5 - c, 0.5 - c], 0.0248888888888889),
                ],
            )
        }
        _ => return None,
    })
}

/// Tabulated rules up to degree 5, then Stroud's conical product
/// (Gauss-Jacobi with the weight 1 - s times Gauss-Legendre): (p/2 + 1)^2
/// points for degree p.
fn tri_rule(order: usize) -> Rule {
    if let Some(r) = tri_table(order) {
        return r;
    }
    let n = order / 2 + 1;
    let (xs, ws) = gauss_jacobi(n, 1.0);
    let (xt, wt) = gauss_legendre(n);
    let mut points = vec![];
    let mut weights = vec![];
    for i in 0..n {
        for j in 0..n {
            let (s, t) = (xs[i], xt[j]);
            points.push([s, t * (1.0 - s), 0.0]);
            weights.push(ws[i] * wt[j]);
        }
    }
    Rule { points, weights }
}

fn quad_rule(order: usize) -> Rule {
    let (x, w) = gauss_legendre((order + 2) / 2);
    let mut points = vec![];
    let mut weights = vec![];
    for i in 0..x.len() {
        for j in 0..x.len() {
            points.push([x[i], x[j], 0.0]);
            weights.push(w[i] * w[j]);
        }
    }
    Rule { points, weights }
}

/// Tabulated rules up to degree 4, then Stroud's conical product
/// (Gauss-Jacobi with the weights (1 - r)^2 and 1 - s, Gauss-Legendre):
/// (p/2 + 1)^3 points for degree p.
fn tet_rule(order: usize) -> Rule {
    if let Some(r) = tet_table(order) {
        return r;
    }
    let n = order / 2 + 1;
    let (xr, wr) = gauss_jacobi(n, 2.0);
    let (xs, ws) = gauss_jacobi(n, 1.0);
    let (xt, wt) = gauss_legendre(n);
    let mut points = vec![];
    let mut weights = vec![];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let (r, s, t) = (xr[i], xs[j], xt[k]);
                points.push([r, s * (1.0 - r), t * (1.0 - r) * (1.0 - s)]);
                weights.push(wr[i] * ws[j] * wt[k]);
            }
        }
    }
    Rule { points, weights }
}

fn hex_rule(order: usize) -> Rule {
    let (x, w) = gauss_legendre((order + 2) / 2);
    let mut points = vec![];
    let mut weights = vec![];
    for i in 0..x.len() {
        for j in 0..x.len() {
            for k in 0..x.len() {
                points.push([x[i], x[j], x[k]]);
                weights.push(w[i] * w[j] * w[k]);
            }
        }
    }
    Rule { points, weights }
}

pub fn cell_rule(cell: CellType, order: usize) -> Rule {
    match cell {
        CellType::Line => line_rule(order),
        CellType::Tri => tri_rule(order),
        CellType::Quad => quad_rule(order),
        CellType::Tet => tet_rule(order),
        CellType::Hex => hex_rule(order),
    }
}

pub fn facet_rule(ft: FacetType, order: usize) -> Rule {
    match ft {
        // a vertex: one point of weight 1 (its coordinates are not used)
        FacetType::Point => Rule { points: vec![[0.0; 3]], weights: vec![1.0] },
        FacetType::Line => line_rule(order),
        FacetType::Tri => tri_rule(order),
        FacetType::Quad => quad_rule(order),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gauss-Jacobi integrates (1 - x)^alpha x^k exactly for k < 2n, and
    /// with alpha = 0 it reproduces Gauss-Legendre.
    #[test]
    fn gauss_jacobi_rules() {
        for n in 1..=25 {
            let (x, w) = gauss_jacobi(n, 0.0);
            let (xl, wl) = gauss_legendre(n);
            let mut xs: Vec<(f64, f64)> = xl.into_iter().zip(wl).collect();
            xs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            for i in 0..n {
                assert!((x[i] - xs[i].0).abs() < 1e-14 && (w[i] - xs[i].1).abs() < 1e-14, "n={n}");
            }
            for alpha in [1.0, 2.0] {
                let (x, w) = gauss_jacobi(n, alpha);
                for k in 0..2 * n {
                    let q: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(k as i32)).sum();
                    // B(k + 1, alpha + 1) = k! alpha! / (k + alpha + 1)!
                    let a = alpha as usize;
                    let exact = fact(k) * fact(a) / fact(k + a + 1);
                    assert!((q - exact).abs() < 1e-14 * exact.max(1e-2), "n={n} alpha={alpha} k={k}: {q} {exact}");
                }
            }
        }
    }

    fn fact(n: usize) -> f64 {
        (1..=n).map(|k| k as f64).product()
    }

    /// Every monomial up to the rule's degree is integrated exactly:
    /// int_T x^a y^b z^c = a! b! c! / (a + b + c + dim)!
    #[test]
    fn simplex_rules_are_exact() {
        let degs: Vec<usize> = (1..=30).collect();
        for (dim, degs) in [(2usize, &degs), (3, &degs)] {
            for &deg in degs {
                let r = if dim == 2 { tri_rule(deg) } else { tet_rule(deg) };
                for a in 0..=deg {
                    for b in 0..=deg - a {
                        for c in 0..=(if dim == 3 { deg - a - b } else { 0 }) {
                            let q: f64 = r
                                .points
                                .iter()
                                .zip(&r.weights)
                                .map(|(x, w)| w * x[0].powi(a as i32) * x[1].powi(b as i32) * x[2].powi(c as i32))
                                .sum();
                            let exact = fact(a) * fact(b) * fact(c) / fact(a + b + c + dim);
                            assert!((q - exact).abs() < 1e-13 * exact.max(1e-3), "dim {dim} deg {deg} ({a},{b},{c}): {q} vs {exact}");
                        }
                    }
                }
            }
        }
    }
}
