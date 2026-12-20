//! Whether a surface lies behind a plane through one of its points wherever it comes within a
//! distance of that point, decided from control points rather than samples: a rational Bézier
//! piece with positive weights lies in the convex hull of its control points (L. Piegl and W.
//! Tiller, *The NURBS Book*, 2nd ed., 1997, ch. 1), so a piece whose points all lie behind the
//! plane does too, and so does one whose points all lie past a plane at the distance from the
//! point, which keeps it out of reach. A piece that is neither is halved (de Casteljau) until it is
//! one or the halving gives out.

use crate::{
    geom::{Curve, NurbsSurface, spline_piece},
    loft::rail::Rail,
    math::{Point3, Vec3},
    tol,
};

/// How often a piece may be halved before the answer is no.
const MOST_HALVINGS: u32 = 24;

/// What a piece's control points show.
enum Shown {
    Behind,
    OutOfReach,
    Neither,
}

/// Where `points`, the control points of a piece, lie: all behind the plane through `at` with
/// normal `n` (to the tolerance), all past the plane square to the way from `at` to their middle
/// at `reach` from `at`, or neither.
fn shown(points: &[Point3], at: Point3, n: Vec3, reach: f64) -> Shown {
    if points.iter().all(|&p| (p - at).dot(n) <= tol::LINEAR) {
        return Shown::Behind;
    }
    let middle = points.iter().fold(Vec3::ZERO, |a, &p| a + (p - at)) * (1.0 / points.len() as f64);
    match middle.unit() {
        Some(u) if points.iter().all(|&p| (p - at).dot(u) > reach) => Shown::OutOfReach,
        _ => Shown::Neither,
    }
}

fn dehomogenized(h: &[[f64; 4]]) -> Vec<Point3> {
    h.iter()
        .map(|q| Point3::new(q[0] / q[3], q[1] / q[3], q[2] / q[3]))
        .collect()
}

/// The two halves of the Bézier curve of homogeneous control points `h`.
fn curve_halves(h: &[[f64; 4]]) -> [Vec<[f64; 4]>; 2] {
    let n = h.len();
    let (mut first, mut second) = (Vec::with_capacity(n), vec![[0.0; 4]; n]);
    let mut level = h.to_vec();
    for step in 0..n {
        first.push(level[0]);
        second[n - 1 - step] = level[n - 1 - step];
        for k in 0..n - 1 - step {
            level[k] = std::array::from_fn(|c| 0.5 * (level[k][c] + level[k + 1][c]));
        }
    }
    [first, second]
}

fn curve_piece_behind(
    h: &[[f64; 4]],
    flat: &dyn Fn(Point3) -> Point3,
    at: Point3,
    n: Vec3,
    reach: f64,
    depth: u32,
) -> bool {
    let points: Vec<Point3> = dehomogenized(h).into_iter().map(flat).collect();
    match shown(&points, at, n, reach) {
        Shown::Behind | Shown::OutOfReach => true,
        Shown::Neither if depth < MOST_HALVINGS => curve_halves(h)
            .iter()
            .all(|half| curve_piece_behind(half, flat, at, n, reach, depth + 1)),
        Shown::Neither => false,
    }
}

/// Whether the surface swept by `curve` along `dir` lies behind the plane through `at` with normal
/// `n`, square to `dir`, wherever it is within `reach` of `at`. A point swept along `dir` lies no
/// nearer `at` than its foot on the plane through `at` square to `dir`, and on the same side of
/// the plane through `at` with normal `n`, so the curve's feet decide.
pub(super) fn extrusion_behind(curve: &Curve, dir: Vec3, at: Point3, n: Vec3, reach: f64) -> bool {
    let Some(dir) = dir.unit() else {
        return false;
    };
    if dir.dot(n).abs() > tol::ANGULAR {
        return false;
    }
    let (t0, t1) = curve.domain();
    if !(t0.is_finite() && t1.is_finite()) {
        return matches!(curve, Curve::Line(_));
    }
    let Ok(rail) = Rail::of_curve(curve, t0, t1) else {
        return false;
    };
    let flat = |p: Point3| p - dir * (p - at).dot(dir);
    let p = rail.degree;
    rail.knots.windows(2).filter(|k| k[0] < k[1]).all(|k| {
        let (_, piece) = spline_piece(p, &rail.knots, &rail.pw, (k[0], k[1]));
        curve_piece_behind(&piece, &flat, at, n, reach, 0)
    })
}

/// Whether the B-spline surface `s` lies behind the plane through `at` with normal `n` wherever it
/// is within `reach` of `at`, over its whole domain, patch by patch.
pub(super) fn nurbs_behind(s: &NurbsSurface, at: Point3, n: Vec3, reach: f64) -> bool {
    fn patch_behind(b: &crate::geom::Bezier, at: Point3, n: Vec3, reach: f64, depth: u32) -> bool {
        match shown(&dehomogenized(b.points()), at, n, reach) {
            Shown::Behind | Shown::OutOfReach => true,
            Shown::Neither if depth < MOST_HALVINGS => b
                .halves(depth.is_multiple_of(2))
                .iter()
                .all(|half| patch_behind(half, at, n, reach, depth + 1)),
            Shown::Neither => false,
        }
    }
    s.beziers().iter().all(|b| patch_behind(b, at, n, reach, 0))
}
