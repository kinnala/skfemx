//! Quadrature rules: Gauss-Legendre on [0,1], tensor products for quads and
//! hexes, and collapsed (Duffy) Gauss rules for simplices. Arbitrary order.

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

fn tri_rule(order: usize) -> Rule {
    if let Some(r) = tri_table(order) {
        return r;
    }
    let (x, w) = gauss_legendre((order + 3) / 2);
    let mut points = vec![];
    let mut weights = vec![];
    for i in 0..x.len() {
        for j in 0..x.len() {
            let (s, t) = (x[i], x[j]);
            points.push([s, t * (1.0 - s), 0.0]);
            weights.push(w[i] * w[j] * (1.0 - s));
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

fn tet_rule(order: usize) -> Rule {
    if let Some(r) = tet_table(order) {
        return r;
    }
    let (x, w) = gauss_legendre((order + 4) / 2);
    let mut points = vec![];
    let mut weights = vec![];
    for i in 0..x.len() {
        for j in 0..x.len() {
            for k in 0..x.len() {
                let (r, s, t) = (x[i], x[j], x[k]);
                points.push([r, s * (1.0 - r), t * (1.0 - r) * (1.0 - s)]);
                weights.push(w[i] * w[j] * w[k] * (1.0 - r) * (1.0 - r) * (1.0 - s));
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

    fn fact(n: usize) -> f64 {
        (1..=n).map(|k| k as f64).product()
    }

    /// Every monomial up to the rule's degree is integrated exactly:
    /// int_T x^a y^b z^c = a! b! c! / (a + b + c + dim)!
    #[test]
    fn simplex_rules_are_exact() {
        for (dim, degs) in [(2usize, [1usize, 2, 4, 5, 6, 8]), (3, [1, 2, 4, 5, 6, 8])] {
            for &deg in &degs {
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
                            assert!((q - exact).abs() < 1e-12, "dim {dim} deg {deg} ({a},{b},{c}): {q} vs {exact}");
                        }
                    }
                }
            }
        }
    }
}
