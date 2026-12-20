//! The pipe about a plane curve, the points at a fixed distance from it, and the B-spline surface
//! a pipe's face is stored as: exact round the pipe, fitted along it.

use std::f64::consts::FRAC_1_SQRT_2;

use super::{Curve, NurbsSurface};
use crate::{
    Result,
    math::{Point3, Vec3},
    tol,
};

/// How far a pipe's surface may stray from the true pipe: a tenth of the linear tolerance, so the
/// edges traced on it keep their own budget.
pub(crate) const PIPE_FIT: f64 = 0.1 * tol::LINEAR;

/// The most spans along the spine a pipe's surface is fitted with before it is refused.
const MOST_SPANS: usize = 1 << 13;

/// The points at `radius` from a plane curve, its spine, over the spine's parameters `range`:
/// `c(u) + r·(cos v·n + sin v·m(u))`, with `n` the unit normal of the spine's plane and `m(u) =
/// n × T(u)` square to the spine's unit tangent `T` in that plane. A pipe's points are the same
/// whatever frame turns about its spine, but its parameters are not: a frame got by integrating
/// along the spine, as one that turns as little as it can (Wang, Jüttler, Zheng and Liu,
/// *Computation of rotation minimizing frames*, ACM Transactions on Graphics 27(1), 2008), is
/// known only as nearly as the integration goes. A plane curve's frame is exact in closed form:
/// `n` is fixed and `m` is the tangent turned a quarter turn in the plane, defined wherever the
/// spine is regular. A spine off every plane has no such frame and is not made a pipe. The radial
/// direction `cos v·n + sin v·m` is the pipe's outward normal while the radius is less than the
/// spine's radius of curvature.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Pipe {
    pub spine: Curve,
    pub range: (f64, f64),
    pub radius: f64,
    pub normal: Vec3,
}

impl Pipe {
    /// The pipe of `radius` about `spine` over `range`, if the spine lies in a plane: a line in
    /// every plane through it, a circle or an ellipse in its frame's, a spline in its control
    /// points' when they are coplanar (it lies in their hull). `None` for a spine off every plane
    /// or a radius not above the tolerance.
    pub(crate) fn new(spine: Curve, range: (f64, f64), radius: f64) -> Option<Pipe> {
        if !(radius > tol::LINEAR && radius.is_finite()) {
            return None;
        }
        let normal = plane_normal(&spine, range)?;
        Some(Pipe {
            spine,
            range,
            radius,
            normal,
        })
    }

    /// The spine's point and derivative at `u`, the unit vector `m(u)` and its derivative.
    pub(crate) fn frame(&self, u: f64) -> (Point3, Vec3, Vec3, Vec3) {
        let (c, d, dd) = self.spine.d2(u);
        let n = self.normal;
        let w = n.cross(d);
        let len = w.norm().max(1e-300);
        let m = w * (1.0 / len);
        let dw = n.cross(dd);
        let dm = dw * (1.0 / len) - w * (w.dot(dw) / (len * len * len));
        (c, d, m, dm)
    }

    /// The pipe's point at `(u, v)`, exactly.
    #[cfg(test)]
    pub(crate) fn at(&self, u: f64, v: f64) -> Point3 {
        let (c, _, m, _) = self.frame(u);
        let (sv, cv) = v.sin_cos();
        c + (self.normal * cv + m * sv) * self.radius
    }

    /// The B-spline surface of the pipe over its range, its circles exact and its run along the
    /// spine fitted to [`PIPE_FIT`]; each circle starts at the angle `start` and turns the way `v`
    /// does, so a face that keeps to one side of the pipe need not cross the surface's seam.
    ///
    /// Round the pipe each section is the circle of radius `r` about `c(u)` in the plane of `n` and
    /// `m(u)`, the rational quadratic of nine control points on the square about it, weights 1 and
    /// √2/2 by turns (Piegl and Tiller, *The NURBS Book*, 2nd ed., §7.5); its control points are
    /// `c + r·(α·n + β·m)` for the square's corners and sides `(α, β)`. Along the spine, `c` and `m`
    /// are each the C¹ cubic through their values and exact derivatives at the same nodes: the
    /// spine's breakpoints, four even steps between each, and the middles of the spans halved
    /// until they fit. Interpolation is linear, so every control column is `c̃ + r·(α·n + β·m̃)`
    /// and each section is exactly a circle about `c̃(u)` of radius `r·|m̃(u)|`, `m̃` keeping square
    /// to `n`. The surface then strays from the pipe by no more than `|c̃ − c| + r·|m̃ − m|`. That is
    /// read at every span's middle, where the error of the cubic through a smooth function's
    /// values and slopes at a span's ends, `f⁗(ξ)·(u − a)²(u − b)²/24`, peaks, and a span is halved
    /// until it is within [`PIPE_FIT`] there. `None` where that takes more than [`MOST_SPANS`]
    /// spans.
    pub(crate) fn fitted(&self, start: f64) -> Option<NurbsSurface> {
        let (t0, t1) = self.range;
        let mut cuts = vec![t0];
        cuts.extend(
            self.spine
                .breakpoints(t0, t1)
                .into_iter()
                .filter(|&k| k > t0 + 1e-12 && k < t1 - 1e-12),
        );
        cuts.push(t1);
        let column = |u: f64| {
            let (c, d, m, dm) = self.frame(u);
            (
                vec![c.x, c.y, c.z, m.x, m.y, m.z],
                vec![d.x, d.y, d.z, dm.x, dm.y, dm.z],
            )
        };
        let strays = |fit: &[f64], exact: &[f64]| {
            let (c, m) = (gap(fit, exact, 0), gap(fit, exact, 3));
            c + self.radius * m
        };
        let (knots, columns) = hermite(&cuts, column, strays)?;
        let cs: Vec<Vec3> = columns.iter().map(|k| point(k, 0)).collect();
        let ms: Vec<Vec3> = columns.iter().map(|k| point(k, 3)).collect();
        self.net(&knots, &cs, &ms, start).ok()
    }

    /// The surface of control columns `c + r·(α·n + β·m)` for the circle's nine points.
    fn net(&self, knots: &[f64], cs: &[Vec3], ms: &[Vec3], start: f64) -> Result<NurbsSurface> {
        let (s, c) = start.sin_cos();
        let w = FRAC_1_SQRT_2;
        // The square's corners and sides from the angle `start`, turned the way `v` runs.
        let square = [
            (1.0, 0.0, 1.0),
            (1.0, 1.0, w),
            (0.0, 1.0, 1.0),
            (-1.0, 1.0, w),
            (-1.0, 0.0, 1.0),
            (-1.0, -1.0, w),
            (0.0, -1.0, 1.0),
            (1.0, -1.0, w),
            (1.0, 0.0, 1.0),
        ]
        .map(|(x, y, wt)| (x * c - y * s, x * s + y * c, wt));
        let n = self.normal;
        let mut ctrl = Vec::with_capacity(cs.len() * 9);
        let mut weights = Vec::with_capacity(cs.len() * 9);
        for (cc, m) in cs.iter().zip(ms) {
            for &(a, b, wt) in &square {
                ctrl.push(*cc + (n * a + *m * b) * self.radius);
                weights.push(wt);
            }
        }
        let vknots = vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        NurbsSurface::new(
            (3, 2),
            (knots.to_vec(), vknots),
            (cs.len(), 9),
            ctrl,
            Some(weights),
        )
    }
}

/// The unit normal of a plane `c` lies in over `range`, exactly: the frame's for a conic, the
/// normal of its control points' plane for a spline, which lies in their hull; for a line, any
/// direction square to it. `None` where no plane holds it.
fn plane_normal(c: &Curve, (t0, t1): (f64, f64)) -> Option<Vec3> {
    let coplanar = |pts: &[Point3]| -> Option<Vec3> {
        let o = *pts.first()?;
        let size = pts.iter().map(|p| p.dist(o)).fold(0.0, f64::max).max(1.0);
        let n = pts.iter().find_map(|a| {
            pts.iter().find_map(|b| {
                let k = (*a - o).cross(*b - o);
                (k.norm() > 1e-9 * size * size).then(|| k.unit()).flatten()
            })
        })?;
        pts.iter()
            .all(|p| n.dot(*p - o).abs() <= tol::LINEAR)
            .then_some(n)
    };
    match c {
        Curve::Line(l) => {
            let hint = if l.dir.x.abs() < 0.9 {
                Vec3::X
            } else {
                Vec3::Y
            };
            l.dir.cross(hint).unit()
        }
        Curve::Circle(k) => Some(k.frame.z),
        Curve::Ellipse(k) => Some(k.frame.z),
        Curve::BSpline(s) => coplanar(s.control_points()),
        Curve::Intersection(x) => coplanar(x.approx.control_points()),
        Curve::Nurbs(s) => coplanar(s.control_points()),
    }
    .filter(|_| t1 > t0)
}

/// The point of `k`'s three coordinates from `at`.
fn point(k: &[f64], at: usize) -> Point3 {
    Point3::new(k[at], k[at + 1], k[at + 2])
}

/// How far apart the points of `a`'s and `b`'s three coordinates from `at` lie.
fn gap(a: &[f64], b: &[f64], at: usize) -> f64 {
    point(a, at).dist(point(b, at))
}

/// Values along a spine, as flat coordinates, and their derivatives.
type Column = (Vec<f64>, Vec<f64>);

/// The C¹ cubics through the values and exact derivatives `column(u)` gives at nodes over
/// `cuts`, as one B-spline: its knots, and its control values, each as long as a column. The
/// nodes are the cuts, four even steps between each, and the middles of the spans halved until
/// they fit: each span's fit is read at its middle, where the cubic through its ends' values and
/// slopes is `(f₀ + f₁)/2 + h·(f₀′ − f₁′)/8` and its error, `f⁗(ξ)·(u − a)²(u − b)²/24`, peaks, as
/// `strays(fitted, exact)`, and a span is halved until that is within [`PIPE_FIT`]. Every inner
/// node is a double knot, the two control values beside it carrying its value, which lies between
/// them in the ratio of the spans. `None` where that takes more than [`MOST_SPANS`] spans.
fn hermite(
    cuts: &[f64],
    column: impl Fn(f64) -> Column,
    strays: impl Fn(&[f64], &[f64]) -> f64,
) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let (t0, t1) = (*cuts.first()?, *cuts.last()?);
    let steps: Vec<f64> = cuts
        .windows(2)
        .flat_map(|w| (0..4).map(move |k| w[0] + (w[1] - w[0]) * k as f64 / 4.0))
        .chain([t1])
        .collect();
    let mut nodes: Vec<(f64, Column)> = steps.iter().map(|&u| (u, column(u))).collect();
    loop {
        let mut next = vec![nodes[0].clone()];
        let mut split = false;
        for w in nodes.windows(2) {
            let ((a, fa), (b, fb)) = (&w[0], &w[1]);
            let (h, u) = (b - a, 0.5 * (a + b));
            let f = column(u);
            let fit: Vec<f64> = (0..fa.0.len())
                .map(|k| 0.5 * (fa.0[k] + fb.0[k]) + (fa.1[k] - fb.1[k]) * (h / 8.0))
                .collect();
            if strays(&fit, &f.0) > PIPE_FIT {
                next.push((u, f));
                split = true;
            }
            next.push(w[1].clone());
        }
        nodes = next;
        if !split {
            break;
        }
        if nodes.len() > MOST_SPANS {
            return None;
        }
    }
    let along = |f: &Column, d: f64| -> Vec<f64> {
        f.0.iter().zip(&f.1).map(|(v, dv)| v + dv * d).collect()
    };
    let mut columns = vec![nodes[0].1.0.clone()];
    let mut knots = vec![t0; 4];
    for (j, w) in nodes.windows(2).enumerate() {
        let ((a, fa), (b, fb)) = (&w[0], &w[1]);
        let h = b - a;
        columns.extend([along(fa, h / 3.0), along(fb, -h / 3.0)]);
        if j + 2 < nodes.len() {
            knots.extend([*b, *b]);
        }
    }
    columns.push(nodes[nodes.len() - 1].1.0.clone());
    knots.extend([t1; 4]);
    Some((knots, columns))
}

/// One section of the strip a ball leaves between two contacts as its center runs along a spine:
/// the center `c`, and the unit directions `d1` and `d2` from it to the two contacts, each with
/// its derivative along the spine. Both directions are square to the spine's tangent, so the arc
/// between their contacts lies on the ball's characteristic circle, where the ball touches the
/// surface it sweeps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BallSection {
    pub c: Point3,
    pub dc: Vec3,
    pub d1: Vec3,
    pub dd1: Vec3,
    pub d2: Vec3,
    pub dd2: Vec3,
}

/// The B-spline surface of the strip a ball of `radius` leaves between two contacts as its
/// center runs along a spine over `range`, `section(u)` the ball there ([`BallSection`]): `v` runs
/// from the first contact, at `v = 0`, to the second, at `v = 1`, along the shorter arc of the
/// great circle through them, which must be less than a half turn.
///
/// Each section is that arc exactly, the rational quadratic with control points `p0 = c + r·d1`,
/// `p1 = c + r·(d1 + d2)/(1 + d1·d2)` and `p2 = c + r·d2` and weights 1, `w = cos(ψ/2) = √((1 +
/// d1·d2)/2)` and 1, `ψ` the arc's angle (Piegl and Tiller, *The NURBS Book*, 2nd ed., §7.3). The
/// sections need no frame turning about the spine: the arc's own ends fix it. Along the spine
/// each homogeneous control point, `p0`, `w·p1` with `w`, and `p2`, is the C¹ cubic through its
/// values and exact derivatives at the nodes of [`hermite`], so the end sections are exact and
/// the side at `v = 0` is a cubic through the first contacts. A section of the fit is the
/// rational quadratic of the fitted control points, which lie `δ` from the true ones at most,
/// and of the fitted middle weight `w̃`. Its points are those of the true arc's weights moved by
/// `δ`, then moved by changing the weight, which shifts at most `|w̃ − w|/(4·min(w, w̃)²)` of the
/// whole weight onto `p1`, `r/w` from the center, from the ends, `r` from it: by no more than
/// `δ + (r/w)·|w̃ − w|/(2·min(w, w̃)²)`. That is what the fit holds within [`PIPE_FIT`] at each
/// span's middle. `None` for a radius not above the tolerance, an arc of a half turn or more, or a
/// fit of more than [`MOST_SPANS`] spans.
pub(crate) fn ball_strip(
    radius: f64,
    range: (f64, f64),
    section: impl Fn(f64) -> BallSection,
) -> Option<NurbsSurface> {
    let r = radius;
    if !(r > tol::LINEAR && r.is_finite())
        || range.0.is_nan()
        || range.1.is_nan()
        || range.1 <= range.0
    {
        return None;
    }
    // The homogeneous control points and their derivatives: `p0`, `w·p1` and `w`, `p2`.
    let column = |u: f64| -> Column {
        let BallSection {
            c,
            dc,
            d1,
            dd1,
            d2,
            dd2,
        } = section(u);
        let k = 1.0 + d1.dot(d2);
        let dk = dd1.dot(d2) + d1.dot(dd2);
        let w = (0.5 * k).max(0.0).sqrt();
        let dw = if w > 0.0 { dk / (4.0 * w) } else { 0.0 };
        let (s, ds) = (d1 + d2, dd1 + dd2);
        let p0 = c + d1 * r;
        let p2 = c + d2 * r;
        let p1 = c + s * (r / k);
        let dp1 = dc + (ds * (1.0 / k) - s * (dk / (k * k))) * r;
        let h = p1 * w;
        let dh = dp1 * w + p1 * dw;
        let (dp0, dp2) = (dc + dd1 * r, dc + dd2 * r);
        (
            vec![p0.x, p0.y, p0.z, h.x, h.y, h.z, w, p2.x, p2.y, p2.z],
            vec![
                dp0.x, dp0.y, dp0.z, dh.x, dh.y, dh.z, dw, dp2.x, dp2.y, dp2.z,
            ],
        )
    };
    let middle = |k: &[f64]| point(k, 3) * (1.0 / k[6]);
    // Less than a half turn at both ends, the weight stays clear of nought along a fit that holds.
    for u in [range.0, range.1] {
        if column(u).0[6] <= f64::EPSILON.sqrt() {
            return None;
        }
    }
    let strays = |fit: &[f64], exact: &[f64]| {
        let (w, wf) = (exact[6], fit[6]);
        if wf <= 0.0 || w <= 0.0 {
            return f64::INFINITY;
        }
        let moved = gap(fit, exact, 0)
            .max(middle(fit).dist(middle(exact)))
            .max(gap(fit, exact, 7));
        moved + (r / w) * (wf - w).abs() / (2.0 * w.min(wf).powi(2))
    };
    let (knots, columns) = hermite(&[range.0, range.1], column, strays)?;
    let mut ctrl = Vec::with_capacity(columns.len() * 3);
    let mut weights = Vec::with_capacity(columns.len() * 3);
    for k in &columns {
        if k[6] <= 0.0 {
            return None;
        }
        ctrl.extend([point(k, 0), middle(k), point(k, 7)]);
        weights.extend([1.0, k[6], 1.0]);
    }
    NurbsSurface::new(
        (3, 2),
        (knots, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        (columns.len(), 3),
        ctrl,
        Some(weights),
    )
    .ok()
}
