//! Robust geometric predicates.
//!
//! Each predicate is evaluated in floating point first. When the result is
//! smaller than a bound on its rounding error, it is evaluated again exactly
//! with [`Expansion`]s, from the raw coordinates (no rounded differences), so
//! its sign is always right (Shewchuk 1997). Error bounds are those of a
//! forward error analysis with a safety margin; the exact path makes them a
//! matter of speed only, as long as they are not too small.
//!
//! The power test is made total by a symbolic perturbation of the weights
//! (Devillers and Teillaud 2011): when five weighted points are exactly
//! co-orthospherical, the tie is broken as if every weight `w_i` were
//! `w_i + δ_i`, with `δ_i` infinitesimal and decreasing so fast with the
//! points' rank (lexicographic order of the coordinates, largest first) that
//! the largest point decides. This is a real perturbation of the input, so
//! the triangulation built with it is the regular triangulation of the
//! perturbed points: unique, and independent of the insertion order.

use crate::expansion::{product_into, scale_into, sign_of, sum_into, two_sum, Expansion};

pub type P3 = [f64; 3];

const EPS: f64 = f64::EPSILON / 2.0; // unit roundoff, 2^-53
const ORIENT_BOUND: f64 = (8.0 + 64.0 * EPS) * EPS;
const POWER_BOUND: f64 = (32.0 + 1024.0 * EPS) * EPS;

#[inline]
fn sub(a: &P3, b: &P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `det[u, v, w]` (rows) in floating point and its permanent (the same sum
/// with absolute values), for the error bound.
#[inline]
fn det3_perm(u: &P3, v: &P3, w: &P3) -> (f64, f64) {
    let m0 = v[1] * w[2] - v[2] * w[1];
    let m1 = v[0] * w[2] - v[2] * w[0];
    let m2 = v[0] * w[1] - v[1] * w[0];
    let p0 = (v[1] * w[2]).abs() + (v[2] * w[1]).abs();
    let p1 = (v[0] * w[2]).abs() + (v[2] * w[0]).abs();
    let p2 = (v[0] * w[1]).abs() + (v[1] * w[0]).abs();
    (u[0] * m0 - u[1] * m1 + u[2] * m2, u[0].abs() * p0 + u[1].abs() * p1 + u[2].abs() * p2)
}

/// `det[[p q r]]` of raw coordinates (rows), exactly.
fn det3_exact(p: &P3, q: &P3, r: &P3) -> Expansion {
    let minor = |a: usize, b: usize| Expansion::product(q[a], r[b]).sub(&Expansion::product(q[b], r[a]));
    minor(1, 2).scale(p[0]).sub(&minor(0, 2).scale(p[1])).add(&minor(0, 1).scale(p[2]))
}

/// `det[[a 1] [b 1] [c 1] [d 1]]` (rows of four), exactly.
fn det4_exact(a: &P3, b: &P3, c: &P3, d: &P3) -> Expansion {
    // along the column of ones: - |bcd| + |acd| - |abd| + |abc|
    det3_exact(a, b, c)
        .sub(&det3_exact(a, b, d))
        .add(&det3_exact(a, c, d))
        .sub(&det3_exact(b, c, d))
}

/// `a - b` when it is exact in floating point.
#[inline]
fn exact_sub(a: f64, b: f64) -> Option<f64> {
    let (d, err) = two_sum(a, -b);
    (err == 0.0).then_some(d)
}

#[inline]
fn exact_sub3(a: &P3, b: &P3) -> Option<P3> {
    Some([exact_sub(a[0], b[0])?, exact_sub(a[1], b[1])?, exact_sub(a[2], b[2])?])
}

/// `det[u, v, w]` (rows of doubles) exactly, into `out` (24 places).
fn det3_into(u: &P3, v: &P3, w: &P3, out: &mut [f64]) -> usize {
    let mut acc = [0.0; 24];
    let mut acc_n = 0;
    for (k, (a, b), sign) in [(0, (1, 2), 1.0), (1, (0, 2), -1.0), (2, (0, 1), 1.0)] {
        let (mut p, mut q, mut m, mut t) = ([0.0; 2], [0.0; 2], [0.0; 4], [0.0; 8]);
        let np = product_into(v[a], w[b], &mut p);
        let nq = product_into(-v[b], w[a], &mut q);
        let nm = sum_into(&p[..np], &q[..nq], &mut m);
        let nt = scale_into(&m[..nm], sign * u[k], &mut t);
        let mut next = [0.0; 24];
        let n = sum_into(&acc[..acc_n], &t[..nt], &mut next);
        acc[..n].copy_from_slice(&next[..n]);
        acc_n = n;
    }
    out[..acc_n].copy_from_slice(&acc[..acc_n]);
    acc_n
}

/// The orientation of `d` against the plane of `a`, `b`, `c`:
/// `sign det[b - a, c - a, d - a]`. Positive when `a`, `b`, `c` turn
/// counter-clockwise seen from `d` (`orient3d(0, x, y, z) = 1`).
pub fn orient3d(a: &P3, b: &P3, c: &P3, d: &P3) -> i32 {
    let (det, perm) = det3_perm(&sub(b, a), &sub(c, a), &sub(d, a));
    let bound = ORIENT_BOUND * perm;
    if det > bound {
        1
    } else if det < -bound {
        -1
    } else {
        orient3d_exact(a, b, c, d)
    }
}

/// [`orient3d`] evaluated exactly.
pub fn orient3d_exact(a: &P3, b: &P3, c: &P3, d: &P3) -> i32 {
    // when the differences are exact (points on a grid, nearby points), the
    // translated determinant is evaluated exactly without allocating
    if let (Some(u), Some(v), Some(w)) = (exact_sub3(b, a), exact_sub3(c, a), exact_sub3(d, a)) {
        let mut out = [0.0; 24];
        let n = det3_into(&u, &v, &w, &mut out);
        return sign_of(&out[..n]);
    }
    // det[b-a, c-a, d-a] = -det[[a 1][b 1][c 1][d 1]]
    -det4_exact(a, b, c, d).sign()
}

/// The sign of the power test of `p[4]` against the cell `p[0..4]`,
/// unperturbed: the 5x5 lifted determinant `det[[x y z |x|^2-w 1]]` (rows
/// `p[0]` … `p[4]`). For a positively oriented cell it is negative when
/// `p[4]` is in conflict with the cell: its power distance to the cell's
/// orthosphere is negative (inside the circumsphere, for zero weights).
pub fn power_sign(p: [&P3; 5], w: [f64; 5]) -> i32 {
    // translated to p[4], the determinant is det4 of rows [d, |d|^2 - (w - w4)]
    let e = p[4];
    let mut d = [[0.0; 3]; 4];
    let mut lift = [0.0; 4];
    let mut lmag = [0.0; 4];
    for i in 0..4 {
        d[i] = sub(p[i], e);
        let r2 = d[i][0] * d[i][0] + d[i][1] * d[i][1] + d[i][2] * d[i][2];
        let dw = w[i] - w[4];
        lift[i] = r2 - dw;
        lmag[i] = r2 + dw.abs();
    }
    // along the lift column: sum_i (-1)^(i+1) lift_i det3(rows j != i)
    let mut det = 0.0;
    let mut perm = 0.0;
    for i in 0..4 {
        let r = OTHERS3[i];
        let (m, pm) = det3_perm(&d[r[0]], &d[r[1]], &d[r[2]]);
        let s = if i % 2 == 0 { -1.0 } else { 1.0 };
        det += s * lift[i] * m;
        perm += lmag[i] * pm;
    }
    let bound = POWER_BOUND * perm;
    if det > bound {
        1
    } else if det < -bound {
        -1
    } else {
        power_sign_exact(p, w)
    }
}

/// The other three of four indices, in order.
const OTHERS3: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];

/// [`power_sign`] on translated coordinates, exactly, when the differences
/// to `p[4]` and of the weights are exact: no allocation.
fn power_sign_translated(p: [&P3; 5], w: [f64; 5]) -> Option<i32> {
    let mut d = [[0.0; 3]; 4];
    let mut lift = [[0.0; 7]; 4];
    let mut nl = [0usize; 4];
    for i in 0..4 {
        d[i] = exact_sub3(p[i], p[4])?;
        let dw = exact_sub(w[i], w[4])?;
        let (mut a, mut b, mut c) = ([0.0; 2], [0.0; 2], [0.0; 2]);
        let na = product_into(d[i][0], d[i][0], &mut a);
        let nb = product_into(d[i][1], d[i][1], &mut b);
        let nc = product_into(d[i][2], d[i][2], &mut c);
        let (mut ab, mut abc) = ([0.0; 4], [0.0; 6]);
        let nab = sum_into(&a[..na], &b[..nb], &mut ab);
        let nabc = sum_into(&ab[..nab], &c[..nc], &mut abc);
        let negw = [-dw];
        nl[i] = sum_into(&abc[..nabc], if dw == 0.0 { &[] } else { &negw }, &mut lift[i]);
    }
    let mut acc = [0.0; 1400];
    let mut acc_n = 0;
    let mut tmp = [0.0; 1400];
    for i in 0..4 {
        let r = OTHERS3[i];
        let mut m = [0.0; 24];
        let nm = det3_into(&d[r[0]], &d[r[1]], &d[r[2]], &mut m);
        // term = ± lift_i * m: scale m by each component of lift_i
        let sign = if i % 2 == 0 { -1.0 } else { 1.0 };
        for &l in &lift[i][..nl[i]] {
            let mut t = [0.0; 48];
            let nt = scale_into(&m[..nm], sign * l, &mut t);
            tmp[..acc_n].copy_from_slice(&acc[..acc_n]);
            acc_n = sum_into(&tmp[..acc_n], &t[..nt], &mut acc);
        }
    }
    Some(sign_of(&acc[..acc_n]))
}

/// [`power_sign`] evaluated exactly.
pub fn power_sign_exact(p: [&P3; 5], w: [f64; 5]) -> i32 {
    if let Some(s) = power_sign_translated(p, w) {
        return s;
    }
    power_sign_raw(p, w)
}

/// [`power_sign`] exactly from the raw coordinates (any input).
fn power_sign_raw(p: [&P3; 5], w: [f64; 5]) -> i32 {
    // along the lift column: det5 = sum_i (-1)^(i+1) l_i N_i (rows 0-based),
    // N_i = det4 of the other points with a column of ones
    let mut acc = Expansion::zero();
    for i in 0..5 {
        let q = p[i];
        let l = Expansion::product(q[0], q[0])
            .add(&Expansion::product(q[1], q[1]))
            .add(&Expansion::product(q[2], q[2]))
            .add_f64(-w[i]);
        let o: Vec<&P3> = (0..5).filter(|&j| j != i).map(|j| p[j]).collect();
        let n = det4_exact(o[0], o[1], o[2], o[3]);
        let term = l.mul(&n);
        acc = if i % 2 == 0 { acc.sub(&term) } else { acc.add(&term) };
    }
    acc.sign()
}

/// Lexicographic order of points (x, then y, then z).
#[inline]
fn lex_less(a: &P3, b: &P3) -> bool {
    a.partial_cmp(b) == Some(std::cmp::Ordering::Less)
}

/// The perturbed power test: [`power_sign`] where it is not zero, else the
/// sign that the symbolic perturbation of the weights gives. Never zero when
/// the cell `p[0..4]` is not flat. The points must be distinct.
pub fn power_test(p: [&P3; 5], w: [f64; 5]) -> i32 {
    let s = power_sign(p, w);
    if s != 0 {
        return s;
    }
    // w_i -> w_i + δ_i lowers l_i by δ_i: det5(δ) = det5 - Σ_i (-1)^(i+1) δ_i N_i;
    // the largest point with N_i != 0 decides: sign = (-1)^i sign(N_i) (0-based i)
    let mut order = [0usize, 1, 2, 3, 4];
    order.sort_by(|&i, &j| {
        if lex_less(p[j], p[i]) {
            std::cmp::Ordering::Less
        } else if lex_less(p[i], p[j]) {
            std::cmp::Ordering::Greater
        } else {
            j.cmp(&i)
        }
    });
    for &i in &order {
        let o: Vec<&P3> = (0..5).filter(|&j| j != i).map(|j| p[j]).collect();
        // N_i = det4 = -orient3d
        let n = -orient3d(o[0], o[1], o[2], o[3]);
        if n != 0 {
            return if i % 2 == 0 { n } else { -n };
        }
    }
    0
}

/// The orthocentre of a weighted tetrahedron: the centre of the sphere
/// orthogonal to its four weighted points (the circumcentre, for zero
/// weights), in floating point.
pub fn orthocenter(p: [&P3; 4], w: [f64; 4]) -> P3 {
    // 2 d_i . x = |d_i|^2 - (w_i - w_0), d_i = p_i - p_0, centre = p_0 + x
    let d: Vec<P3> = (1..4).map(|i| sub(p[i], p[0])).collect();
    let r: Vec<f64> = (0..3).map(|i| 0.5 * (d[i][0] * d[i][0] + d[i][1] * d[i][1] + d[i][2] * d[i][2] - (w[i + 1] - w[0]))).collect();
    let (det, _) = det3_perm(&d[0], &d[1], &d[2]);
    let cross = |a: &P3, b: &P3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let (c12, c20, c01) = (cross(&d[1], &d[2]), cross(&d[2], &d[0]), cross(&d[0], &d[1]));
    let x: Vec<f64> = (0..3).map(|k| (r[0] * c12[k] + r[1] * c20[k] + r[2] * c01[k]) / det).collect();
    [p[0][0] + x[0], p[0][1] + x[1], p[0][2] + x[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    const O: P3 = [0.0, 0.0, 0.0];
    const X: P3 = [1.0, 0.0, 0.0];
    const Y: P3 = [0.0, 1.0, 0.0];
    const Z: P3 = [0.0, 0.0, 1.0];

    #[test]
    fn orientation() {
        assert_eq!(orient3d(&O, &X, &Y, &Z), 1);
        assert_eq!(orient3d(&O, &Y, &X, &Z), -1);
        assert_eq!(orient3d(&O, &X, &Y, &[0.3, 0.4, 0.0]), 0);
        // nearly flat: decided exactly
        let tiny = [0.5, 0.5, 1e-300];
        assert_eq!(orient3d(&O, &X, &Y, &tiny), 1);
        // the classic near-degenerate grid (Kettner et al.): compare with exact
        let a = [0.5, 0.5, 0.0];
        let b = [12.0, 12.0, 0.0];
        let c = [24.0, 24.0, 0.0];
        for i in 0..64 {
            for j in 0..64 {
                let d = [0.5 + i as f64 * f64::EPSILON, 0.5 + j as f64 * f64::EPSILON, 0.0];
                let e = [d[0], d[1], 1e-30];
                assert_eq!(orient3d(&a, &b, &c, &d), orient3d_exact(&a, &b, &c, &d));
                assert_eq!(orient3d(&a, &b, &e, &c), orient3d_exact(&a, &b, &e, &c));
            }
        }
    }

    #[test]
    fn power_in_and_out() {
        let w = [0.0; 5];
        assert_eq!(orient3d(&O, &X, &Y, &Z), 1);
        // the circumcentre of the corner tet is inside its circumsphere: conflict
        let c = [0.5, 0.5, 0.5];
        assert_eq!(power_sign([&O, &X, &Y, &Z, &c], w), -1);
        assert_eq!(power_sign([&O, &X, &Y, &Z, &[2.0, 2.0, 2.0]], w), 1);
        // on the sphere: zero, then perturbed
        let s = [1.0, 1.0, 1.0];
        assert_eq!(power_sign([&O, &X, &Y, &Z, &s], w), 0);
        assert_ne!(power_test([&O, &X, &Y, &Z, &s], w), 0);
        // a large weight at the query makes it conflict; a negative one does not
        assert_eq!(power_sign([&O, &X, &Y, &Z, &s], [0.0, 0.0, 0.0, 0.0, 0.1]), -1);
        assert_eq!(power_sign([&O, &X, &Y, &Z, &s], [0.0, 0.0, 0.0, 0.0, -0.1]), 1);
        // the filter and the exact evaluation agree
        let mut seed: u64 = 7;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..2000 {
            let pts: Vec<P3> = (0..5).map(|_| [rnd(), rnd(), rnd()]).collect();
            let ws = [rnd() * 0.1, rnd() * 0.1, rnd() * 0.1, rnd() * 0.1, rnd() * 0.1];
            let p = [&pts[0], &pts[1], &pts[2], &pts[3], &pts[4]];
            assert_eq!(power_sign(p, ws), power_sign_exact(p, ws));
        }
    }

    #[test]
    fn perturbation_is_consistent() {
        // eight cube corners are co-spherical; the perturbed test must order
        // every 5-subset consistently: for the two cells sharing a facet in
        // any 5 co-spherical points, exactly one of the two configurations
        // is regular. Check: flipping the cell orientation flips the sign.
        let pts: Vec<P3> = (0..8).map(|k| [(k & 1) as f64, ((k >> 1) & 1) as f64, ((k >> 2) & 1) as f64]).collect();
        let w = [0.0; 5];
        for a in 0..8 {
            for b in 0..8 {
                for c in 0..8 {
                    for d in 0..8 {
                        for e in 0..8 {
                            let ids = [a, b, c, d, e];
                            let mut s = ids;
                            s.sort();
                            if s.windows(2).any(|x| x[0] == x[1]) {
                                continue;
                            }
                            let o = orient3d(&pts[a], &pts[b], &pts[c], &pts[d]);
                            if o == 0 {
                                continue;
                            }
                            let t = power_test([&pts[a], &pts[b], &pts[c], &pts[d], &pts[e]], w);
                            assert_ne!(t, 0);
                            let t2 = power_test([&pts[b], &pts[a], &pts[c], &pts[d], &pts[e]], w);
                            assert_eq!(t, -t2, "swapping two rows flips the determinant");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn exact_stages_agree() {
        // points on a grid and dyadic weights: the translated stage applies;
        // it must agree with the raw one, zeros included
        let mut seed: u64 = 99;
        let mut rnd = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m) as f64
        };
        let mut zeros = 0;
        for _ in 0..3000 {
            let pts: Vec<P3> = (0..5).map(|_| [rnd(4), rnd(4), rnd(4)]).collect();
            let ws: [f64; 5] = [0, 1, 2, 3, 4].map(|_| rnd(3) / 4.0);
            let p = [&pts[0], &pts[1], &pts[2], &pts[3], &pts[4]];
            let t = power_sign_translated(p, ws).expect("exact differences");
            assert_eq!(t, power_sign_raw(p, ws));
            zeros += (t == 0) as i32;
            let (a, b, c, d) = (&pts[0], &pts[1], &pts[2], &pts[3]);
            assert_eq!(orient3d_exact(a, b, c, d), -det4_exact(a, b, c, d).sign());
        }
        assert!(zeros > 100, "degenerate cases are exercised ({zeros})");
    }

    #[test]
    fn orthocentre() {
        let c = orthocenter([&O, &X, &Y, &Z], [0.0; 4]);
        assert!(c.iter().all(|&v| (v - 0.5).abs() < 1e-15));
        // a weight pushes the orthocentre away from its point
        let c = orthocenter([&O, &X, &Y, &Z], [0.2, 0.0, 0.0, 0.0]);
        assert!(c[0] > 0.5 && c[1] > 0.5 && c[2] > 0.5);
        // orthogonality: |c - p|^2 - w is the same for the four points
        let w = [0.2, 0.05, -0.1, 0.0];
        let c = orthocenter([&O, &X, &Y, &Z], w);
        let pw = |p: &P3, w: f64| (0..3).map(|k| (c[k] - p[k]).powi(2)).sum::<f64>() - w;
        let r = pw(&O, w[0]);
        for (p, wi) in [(X, w[1]), (Y, w[2]), (Z, w[3])] {
            assert!((pw(&p, wi) - r).abs() < 1e-14);
        }
    }
}
