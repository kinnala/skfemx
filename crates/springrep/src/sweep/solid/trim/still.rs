//! Whether two patches of a swept sheet along an edge of its domain where its derivative drops to
//! rank one meet only on that edge.
//!
//! Where the motion stops, or carries the swept edge along its own line, the sheet's derivative
//! along a direction `k` across the edge vanishes all along it, and the sheet is the fold
//! `(s, y) ↦ (s², y)` followed by a regular map (Whitney, "On singularities of mappings of
//! Euclidean spaces. I. Mappings of the plane into the plane", Ann. of Math. 62, 1955): its
//! normal stays defined but the derivative's nets span no plane, so a search that clears
//! neighbors by their tangents cannot settle there. With `s` the distance from the edge along `k`
//! and `y` along it,
//!
//! `T(s, y) = p(y) + s·e(y) + s²·g(s, y)`,  `g(0, y) = a(y)/2`,
//!
//! for `e` what is left of the derivative along `k` and `a` the second derivative along it there. Two
//! places `(s₁, y₁) ≠ (s₂, y₂)` with one point give, for `α = (s₁² − s₂²)/2` and `h = y₁ − y₂`,
//!
//! `[a p']·(α, h) = −F`,  `|F| ≤ |s₁ − s₂|·|e| + c_α·|α| + c_h·|h|`,
//!
//! so `(s₁ + s₂)/2 ≤ |e| / (λ − |(c_α, c_h)|)` for `λ` the least singular value of `[a p']`, or of
//! its columns each scaled to a unit against the error terms scaled alike: both lie within a band
//! along the edge as wide as the leftover derivative makes it. Where that band stays within the
//! tolerance of the edge, any meeting there is the edge itself. So it is where the strip the
//! two patches span from the edge lies within the tolerance of it whole, `r·|e| + r²·|T_ss|/2`
//! for its width `r`.

use crate::{
    geom::{
        Bezier, NurbsSurface,
        nets::{at, cut, partial},
    },
    math::{Vec2, Vec3},
    tol,
};

/// Whether every place `n` meets itself between `p` and `q` lies within the tolerance of an edge
/// of its domain both patches run along.
pub(super) fn clear(n: &NurbsSurface, p: &Bezier, q: &Bezier) -> bool {
    if n.weights().is_some() {
        return false;
    }
    let (lo, hi) = (
        Vec2::new(p.lo.x.min(q.lo.x), p.lo.y.min(q.lo.y)),
        Vec2::new(p.hi.x.max(q.hi.x), p.hi.y.max(q.hi.y)),
    );
    let (du, dv) = n.domain();
    // Across u from its nearer end, then across v from its nearer end.
    let near = |(a, b): (f64, f64), l: f64, h: f64| if l - a <= b - h { (a, h) } else { (b, l) };
    let (u0, uf) = near(du, lo.x, hi.x);
    let (v0, vf) = near(dv, lo.y, hi.y);
    on_edge(n, false, u0, uf, (lo.y, hi.y)) || on_edge(n, true, v0, vf, (lo.x, hi.x))
}

/// [`clear`] for the strip from the edge `x = x0` to `far`, over `ys` along it; `x` is v when
/// `across_v`, else u. `s` runs along `k = (1, −κ)`, the kernel of the derivative at the strip's
/// middle on the edge, so the strip in `(s, y)` reaches `|κ|·r` past `ys` both ways, and the
/// bounds are taken over the box holding all of it.
fn on_edge(n: &NurbsSurface, across_v: bool, x0: f64, far: f64, ys: (f64, f64)) -> bool {
    let r = (far - x0).abs();
    let yc = 0.5 * (ys.0 + ys.1);
    let uv = |x: f64, y: f64| {
        if across_v {
            Vec2::new(y, x)
        } else {
            Vec2::new(x, y)
        }
    };
    let ij = |i: usize, j: usize| if across_v { (j, i) } else { (i, j) };
    let c = uv(x0, yc);
    let at_c = |i: usize, j: usize| value(n, c, ij(i, j));
    let (Some(sx), Some(sy), Some(sxx), Some(sxy), Some(syy)) =
        (at_c(1, 0), at_c(0, 1), at_c(2, 0), at_c(1, 1), at_c(0, 2))
    else {
        return false;
    };
    let size = sy.norm2();
    if size.is_nan() || size <= 0.0 {
        return false;
    }
    let kappa = sx.dot(sy) / sy.norm2();
    let m = kappa.abs();
    let e_c = sx - sy * kappa;
    let a = sxx - sxy * (2.0 * kappa) + syy * (kappa * kappa);
    // Across the edge, along `a` less its part along it, only that part of `e` forces a fold:
    // the rest moves the sheet along the edge.
    let t = sy * (1.0 / sy.norm());
    let normal = a - t * a.dot(t);
    let lift = normal.norm();
    // Neither bound below can hold where its terms at the strip's middle alone do not: an edge
    // the derivative keeps its rank along is left before any net is cut.
    let whole_may = r * e_c.norm() + 0.5 * r * r * a.norm() <= tol::LINEAR;
    let band_may =
        lift > 0.0 && 2.0 * e_c.dot(normal).abs() * e_c.norm() <= tol::LINEAR * lift * lift;
    if !(whole_may || band_may) {
        return false;
    }
    let half = 0.5 * (ys.1 - ys.0) + m * r;
    let wide = (ys.0 - 2.0 * m * r, ys.1 + 2.0 * m * r);
    let bound = |(i, j): (usize, usize), xs: (f64, f64), along: Option<Vec3>| {
        largest(n, ij(i, j), uv(xs.0, wide.0), uv(xs.1, wide.1), along)
    };
    let (line, xs) = ((x0, x0), (x0.min(far), x0.max(far)));
    let b = |i, j| bound((i, j), xs, None);
    // `|D^k S[k_dir^a, e_y^b]|` from the partials' bounds, `k_dir = (1, −κ)`.
    let k2 = b(2, 0) + 2.0 * m * b(1, 1) + m * m * b(0, 2);
    let k3 = b(3, 0) + 3.0 * m * b(2, 1) + 3.0 * m * m * b(1, 2) + m * m * m * b(0, 3);
    let k21 = b(2, 1) + 2.0 * m * b(1, 2) + m * m * b(0, 3);
    let p2 = bound((0, 2), line, None);
    let e1 = bound((1, 1), line, None) + m * p2;
    let e = e_c.norm() + half * e1;
    // The strip whole within the tolerance of the edge: each place of it lies `s ≤ r` along
    // `k` from the edge, where the derivative along `k` is `e` at most and grows by `k2` at most.
    if r * e + 0.5 * r * r * k2 <= tol::LINEAR {
        return true;
    }
    let c_a = 0.5 * r * k3 + half * k21;
    let c_h = half * p2 + r * e1 + 0.5 * r * r * k21;
    // `|(α, h)| ≤ |s₁ − s₂|·|e| / room`, from the equation whole.
    let room = least_singular(a, sy) - c_a.hypot(c_h);
    // The same with each column weighed against its own error: for `x = (|a|·α, |p'|·h)` the
    // matrix has unit columns and the error is `|(c_α/|a|, c_h/|p'|)|·|x|`, and `|h| ≤ |x|/|p'|`.
    // A second derivative far steeper than the derivative along the edge then carries its own
    // error term, which the least singular value of the columns as they are, no more than the
    // shorter, cannot.
    let (wa, wy) = (a.norm(), sy.norm());
    let even = if wa > 0.0 {
        (least_singular(a * (1.0 / wa), sy * (1.0 / wy)) - (c_a / wa).hypot(c_h / wy)) * wy
    } else {
        0.0
    };
    let room = room.max(even);
    if room.is_nan() || room <= 0.0 || lift.is_nan() || c_a.is_nan() || lift <= c_a {
        return false;
    }
    let nu = normal * (1.0 / lift);
    let e1n = bound((1, 1), line, Some(nu)) + m * bound((0, 2), line, Some(nu));
    let en = e_c.dot(nu).abs() + half * e1n;
    let c_hn = half * p2 + r * e1n + 0.5 * r * r * k21;
    let band = 2.0 * (en + c_hn * e / room) / (lift - c_a);
    band * e + 0.5 * band * band * k2 <= tol::LINEAR
}

/// The largest point of the net of `∂ᵢ_u ∂ⱼ_v n` over the box from `a` to `b`, or of its part
/// `along` a unit vector, bounding that there.
fn largest(n: &NurbsSurface, (i, j): (usize, usize), a: Vec2, b: Vec2, along: Option<Vec3>) -> f64 {
    n.beziers()
        .iter()
        .filter(|z| z.lo.x <= b.x && a.x <= z.hi.x && z.lo.y <= b.y && a.y <= z.hi.y)
        .map(|z| {
            let local = |x: f64, lo: f64, hi: f64| ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
            let s = (local(a.x, z.lo.x, z.hi.x), local(b.x, z.lo.x, z.hi.x));
            let t = (local(a.y, z.lo.y, z.hi.y), local(b.y, z.lo.y, z.hi.y));
            let (rows, cols, net) = partial(z, i, j);
            cut(rows, cols, &net, s, t)
                .iter()
                .map(|p| along.map_or(p.norm(), |d| p.dot(d).abs()))
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max)
}

/// `∂ᵢ_u ∂ⱼ_v n` at `w`, from the patch holding it.
fn value(n: &NurbsSurface, w: Vec2, (i, j): (usize, usize)) -> Option<Vec3> {
    let z = n
        .beziers()
        .iter()
        .find(|z| z.lo.x <= w.x && w.x <= z.hi.x && z.lo.y <= w.y && w.y <= z.hi.y)?;
    let s = (w.x - z.lo.x) / (z.hi.x - z.lo.x);
    let t = (w.y - z.lo.y) / (z.hi.y - z.lo.y);
    let (rows, cols, net) = partial(z, i, j);
    Some(at(rows, cols, &net, s, t))
}

/// The least singular value of the 3×2 matrix with columns `a` and `b`: their cross product's
/// length over the largest, which keeps it accurate where they are nearly parallel.
fn least_singular(a: Vec3, b: Vec3) -> f64 {
    let (x, y, z) = (a.norm2(), a.dot(b), b.norm2());
    let most = (0.5 * (x + z) + (0.25 * (x - z) * (x - z) + y * y).sqrt()).sqrt();
    if most > 0.0 {
        a.cross(b).norm() / most
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Point3;

    /// The flat sheet `(x, y) ↦ (y, s² + lift·s, 0)`, `s = 1 − x`, over the unit square: still
    /// across `x = 1` with no lift, and folded within `lift²/4` of that edge with a lift below 0.
    fn stilled(lift: f64) -> NurbsSurface {
        // Bernstein coefficients in x of `s² + lift·s`.
        let pts: Vec<Point3> = [1.0 + lift, 0.5 * lift, 0.0]
            .into_iter()
            .flat_map(|c| (0..2).map(move |j| Point3::new(j as f64, c, 0.0)))
            .collect();
        let knots = (vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], vec![0.0, 0.0, 1.0, 1.0]);
        NurbsSurface::new((2, 1), knots, (3, 2), pts, None).unwrap()
    }

    /// Two patches of `n` side by side along `x = 1`.
    fn neighbors(n: &NurbsSurface) -> (Bezier, Bezier) {
        let mut on: Vec<&Bezier> = n.beziers().iter().filter(|b| b.hi.x == 1.0).collect();
        on.sort_by(|a, b| a.lo.y.total_cmp(&b.lo.y));
        assert!(on.len() >= 2 && on[0].hi.y == on[1].lo.y);
        (on[0].clone(), on[1].clone())
    }

    #[test]
    fn neighbors_along_a_still_edge_meet_only_on_it() {
        let n = stilled(0.0);
        let (p, q) = neighbors(&n);
        assert!(clear(&n, &p, &q));
    }

    #[test]
    fn a_fold_along_the_edge_deeper_than_the_tolerance_is_not_cleared() {
        // `lift = −1e-2` folds the sheet `2.5e-5` deep; `−1e-5`, `2.5e-11`.
        let n = stilled(-1e-2);
        let (p, q) = neighbors(&n);
        assert!(!clear(&n, &p, &q));
        let n = stilled(-1e-5);
        let (p, q) = neighbors(&n);
        assert!(clear(&n, &p, &q));
    }

    // The sheet `(y, 100·s² + 30·s³, 0)`, `s = 1 − x`: one-to-one over the square, its second
    // derivative across the edge two hundred times its derivative along it. The third
    // derivative's part of the error, 90 over the strip, is under that second derivative and far
    // over the derivative along the edge: the two columns are weighed each against its own.
    #[test]
    fn a_still_edge_with_a_steep_second_derivative_is_cleared() {
        // Bernstein coefficients in x of `s²·(100 + 30·s)`.
        let pts: Vec<Point3> = [130.0, 100.0 / 3.0, 0.0, 0.0]
            .into_iter()
            .flat_map(|c| (0..2).map(move |j| Point3::new(j as f64, c, 0.0)))
            .collect();
        let knots = (
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
        );
        let n = NurbsSurface::new((3, 1), knots, (4, 2), pts, None).unwrap();
        let on = n.beziers().iter().find(|b| b.hi.x == 1.0).unwrap();
        let [p, q] = on.halves(false);
        assert!(p.hi.x == 1.0 && q.hi.x == 1.0 && p.hi.y == q.lo.y);
        assert!(clear(&n, &p, &q));
    }
}
