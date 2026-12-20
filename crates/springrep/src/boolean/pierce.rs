//! Where a curve passes through a polynomial spline surface, on every sheet of it: the roots of
//! `F(t, u, v) = C(t) − S(u, v)`, each stretch of the curve against each Bézier patch its box
//! meets, the pair halved until Krawczyk's operator over it either misses the box, which then
//! holds no root, or falls inside it, which then holds exactly one, found by Newton's method from
//! its middle (Krawczyk, "Newton-Algorithmen zur Bestimmung von Nullstellen mit
//! Fehlerschranken", Computing 4, 1969; Moore, "A test for existence of solutions to nonlinear
//! systems", SIAM J. Numer. Anal. 14, 1977). A pair halved to within the tolerance of one point
//! with neither settled is a place the curve touches the surface, or runs along it.
//!
//! A search that follows the surface's nearest point along the curve reads one sheet: where the
//! surface passes near itself, a root on the other sheet beside a touch of the first is missed.

use super::fold::{Iv, boxed, cut as curve_cut, inverse};
use crate::{
    geom::{
        Bezier, Curve, NurbsSurface,
        nets::{cut as net_cut, partial},
    },
    hash::HashMap,
    math::{Aabb, Point3, Vec2, Vec3},
    tol,
};

/// How many pairs are tested at most: past it the search gives up.
const BUDGET: usize = 400_000;

/// A point of the curve on the surface: the curve's parameter, the surface's, and whether the
/// curve passes through the surface there (a root proved alone in its box) or was only found
/// within the tolerance of it (a touch, or a root on a patch's side).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pierce {
    pub t: f64,
    pub uv: Vec2,
    pub through: bool,
}

/// A stretch of a curve: a polynomial piece by its Bézier points, or a stretch of a circle or an
/// ellipse.
#[derive(Clone)]
enum Arc<'a> {
    Poly(Vec<Vec3>, (f64, f64)),
    Conic(&'a Curve, (f64, f64)),
}

impl Arc<'_> {
    fn range(&self) -> (f64, f64) {
        match self {
            Arc::Poly(_, r) | Arc::Conic(_, r) => *r,
        }
    }

    /// A box that holds the stretch.
    fn bbox(&self) -> Aabb {
        match self {
            Arc::Poly(pts, _) => {
                let mut bb = Aabb::EMPTY;
                for &p in pts {
                    bb.add(p);
                }
                bb
            }
            Arc::Conic(c, (a, b)) => c.bbox(*a, *b),
        }
    }

    /// Bounds on the stretch's derivative: a polynomial's from its hodograph's points; a conic's
    /// derivative is the conic about the origin a quarter turn on.
    fn slopes(&self) -> [Iv; 3] {
        match self {
            Arc::Poly(pts, (a, b)) => {
                let k = (pts.len() - 1) as f64 / (b - a);
                let steps: Vec<Vec3> = pts.windows(2).map(|w| (w[1] - w[0]) * k).collect();
                boxed(std::iter::once(steps.as_slice()))
            }
            Arc::Conic(..) => self.turned(std::f64::consts::FRAC_PI_2),
        }
    }

    /// Bounds on the stretch's second derivative: a polynomial's from its second differences; a
    /// conic's is the conic about the origin half a turn on.
    fn bends(&self) -> [Iv; 3] {
        match self {
            Arc::Poly(pts, (a, b)) => {
                if pts.len() < 3 {
                    return [Iv(0.0, 0.0); 3];
                }
                let n = (pts.len() - 1) as f64;
                let k = n * (n - 1.0) / ((b - a) * (b - a));
                let steps: Vec<Vec3> = pts
                    .windows(3)
                    .map(|w| (w[2] - w[1] * 2.0 + w[0]) * k)
                    .collect();
                boxed(std::iter::once(steps.as_slice()))
            }
            Arc::Conic(..) => self.turned(std::f64::consts::PI),
        }
    }

    /// The box of a conic stretch about the origin, `by` further round.
    fn turned(&self, by: f64) -> [Iv; 3] {
        let Arc::Conic(c, (a, b)) = self else {
            unreachable!("a conic stretch");
        };
        let about = match c {
            Curve::Circle(ci) => {
                let mut ci = ci.clone();
                ci.frame.origin = Vec3::ZERO;
                Curve::Circle(ci)
            }
            Curve::Ellipse(e) => {
                let mut e = e.clone();
                e.frame.origin = Vec3::ZERO;
                Curve::Ellipse(e)
            }
            _ => unreachable!("a conic stretch is a circle's or an ellipse's"),
        };
        let bb = about.bbox(a + by, b + by);
        [
            Iv(bb.min.x, bb.max.x),
            Iv(bb.min.y, bb.max.y),
            Iv(bb.min.z, bb.max.z),
        ]
    }

    fn halves(&self) -> [Self; 2] {
        match self {
            Arc::Poly(pts, (a, b)) => {
                let m = 0.5 * (a + b);
                [
                    Arc::Poly(curve_cut(pts, 0.0, 0.5), (*a, m)),
                    Arc::Poly(curve_cut(pts, 0.5, 1.0), (m, *b)),
                ]
            }
            Arc::Conic(c, (a, b)) => {
                let m = 0.5 * (a + b);
                [Arc::Conic(c, (*a, m)), Arc::Conic(c, (m, *b))]
            }
        }
    }
}

/// The stretches of `c` over `range`; `None` for a curve neither polynomial nor a conic.
fn arcs(c: &Curve, (t0, t1): (f64, f64)) -> Option<Vec<Arc<'_>>> {
    let (a, z) = (t0.min(t1), t0.max(t1));
    if z.is_nan() || a.is_nan() || z <= a {
        return Some(Vec::new());
    }
    match c {
        Curve::Line(_) => Some(vec![Arc::Poly(vec![c.eval(a), c.eval(z)], (a, z))]),
        Curve::Circle(_) | Curve::Ellipse(_) => {
            // No stretch over more than an eighth of a turn, so its derivative's box is tight.
            let n = ((z - a) / std::f64::consts::FRAC_PI_4).ceil().max(1.0) as usize;
            Some(
                (0..n)
                    .map(|k| {
                        let at = |k: usize| a + (z - a) * k as f64 / n as f64;
                        Arc::Conic(c, (at(k), at(k + 1)))
                    })
                    .collect(),
            )
        }
        Curve::BSpline(s) if !s.is_periodic() => {
            let mut ks = vec![a];
            ks.extend(s.breakpoints(a, z));
            ks.push(z);
            ks.windows(2)
                .filter(|w| w[1] > w[0])
                .map(|w| {
                    s.segment(w[0], w[1])
                        .ok()
                        .map(|x| Arc::Poly(x.control_points().to_vec(), x.domain()))
                })
                .collect()
        }
        _ => None,
    }
}

fn meets(a: &Aabb, b: &Aabb) -> bool {
    (0..3).all(|k| a.min[k] <= b.max[k] + tol::LINEAR && b.min[k] <= a.max[k] + tol::LINEAR)
}

/// What Krawczyk's operator makes of a stretch against a patch.
enum Verdict {
    /// It misses the box: no root there.
    Missed,
    /// It falls inside the box: exactly one root there.
    One,
    /// Neither.
    Open,
}

/// Every point where `c` over `range` meets `s` over its patches that `keep` holds, in order
/// along the curve; `None` where the curve or the surface is not one the search reads (a
/// rational surface, a curve neither polynomial nor a conic) or it runs past its budget, as
/// where the curve lies along the surface.
#[cfg(test)]
pub(crate) fn pierce(
    c: &Curve,
    range: (f64, f64),
    s: &NurbsSurface,
    keep: &dyn Fn(&Bezier) -> bool,
) -> Option<Vec<Pierce>> {
    search(c, range, s, keep, true)
}

/// The points of [`pierce`] over the whole of `s` that are roots, where `c` is on `s`: not the
/// places where it only comes within the tolerance of `s`, which a box that holds no root is
/// ruled out without. Where the curve leaves the surface at a shallow angle, or runs beside it,
/// that is settled in boxes far wider than the tolerance, which the search for touches must
/// come down to all along such a stretch.
pub(crate) fn roots(c: &Curve, range: (f64, f64), s: &NurbsSurface) -> Option<Vec<Pierce>> {
    search(c, range, s, &|_| true, false)
}

/// [`roots`] over the patches of `s` that `keep` holds.
pub(crate) fn roots_in(
    c: &Curve,
    range: (f64, f64),
    s: &NurbsSurface,
    keep: &dyn Fn(&Bezier) -> bool,
) -> Option<Vec<Pierce>> {
    search(c, range, s, keep, false)
}

/// Whether `c` over `range` is proved to keep within the tolerance of `s` all along: `false`
/// where it does not, and where that is not proved.
///
/// A stretch of the curve from `a` to `b` has a point of the surface found near each end, at
/// `p` and `q` of its parameters. Against the surface's curve along the straight way from `p` to
/// `q`, `D(t) = C(t) − S(p + (q − p)(t − a)/(b − a))`, the stretch is no farther from the
/// surface than `|D|`, which from the nearer end grows no faster than `|D′|` is bounded, by the
/// mean value theorem: by the bounds of `C′` over the stretch and of `S_u` and `S_v` over the
/// box of `p` and `q`. Where the curve lies along the surface those bounds close on zero as the
/// stretch is halved, the distance bound with the square of its length, but with the curvatures
/// of the curve and of the surface's each counted whole. Where the way from `p` to `q` keeps to
/// one patch, `D` is no farther from the line through its values at the two ends than an eighth
/// of the stretch's length squared times a bound of `|D″|`, as an interpolant's error is
/// (Davis, "Interpolation and Approximation", 1963, §3.1): there the two curvatures are taken
/// from each other, and what is left is small where the curve lies along the surface. A stretch
/// neither bound settles is halved, down to one within a quarter of the tolerance of a point.
pub(crate) fn along(c: &Curve, range: (f64, f64), s: &NurbsSurface) -> bool {
    let a = range.0.min(range.1);
    along_from(c, range, s, s.project(c.eval(a))).is_some()
}

/// [`along`], from the point of the surface at `from` of its parameters, found near the curve's
/// point at the lesser end of `range`: the parameters of one near its point at the other end,
/// where the curve is proved to lie along the surface between.
fn along_from(c: &Curve, range: (f64, f64), s: &NurbsSurface, mut from: Vec2) -> Option<Vec2> {
    if s.weights().is_some() {
        return None;
    }
    let arcs = arcs(c, range)?;
    if arcs.is_empty() {
        return None;
    }
    let gap = |t: f64, uv: Vec2| c.eval(t).dist(s.eval(uv.x, uv.y));
    // Each stretch is settled before the next is looked at, from the point of the surface the
    // last ended at: a curve that leaves the surface is found out where it first does.
    let mut count = 0;
    for arc in arcs {
        let (a, b) = arc.range();
        if gap(a, from) > tol::LINEAR {
            return None;
        }
        let to = s.project_near(c.eval(b), from);
        if !along_arc(c, s, arc, (from, to), &mut count) {
            return None;
        }
        from = to;
    }
    Some(from)
}

/// How a curve meets a surface over the whole of both.
#[derive(Debug)]
pub(crate) enum Whole {
    /// The curve lies along the surface from end to end.
    Along,
    /// At these places, in order along the curve.
    At(Vec<Pierce>),
}

/// How `c` over `range` meets `s`, as [`pierce`] finds it over the whole of `s`, where the
/// curve may end on the surface and leave it at a shallow angle, or touching it: it then keeps
/// within the tolerance of the surface for a stretch from that end, which the search would
/// halve down to the tolerance all along. The stretch from each end that is proved to lie along
/// the surface ([`along`]) is a meeting at each of its own two ends, and the search is made
/// over the rest.
pub(crate) fn meetings_from_ends(c: &Curve, range: (f64, f64), s: &NurbsSurface) -> Option<Whole> {
    let (a, b) = (range.0.min(range.1), range.0.max(range.1));
    if s.weights().is_some() {
        return None;
    }
    if a.is_nan() || b.is_nan() || b <= a {
        return Some(Whole::At(Vec::new()));
    }
    arcs(c, (a, b))?;
    // The surface's point at an end, where the curve is within the tolerance of it there.
    let on = |t: f64| {
        let uv = s.project(c.eval(t));
        (c.eval(t).dist(s.eval(uv.x, uv.y)) <= tol::LINEAR).then_some(uv)
    };
    let (foot0, foot1) = (on(a), on(b));
    let x0 = foot0.map_or(a, |uv| lead(c, s, a, b, uv));
    if x0 >= b {
        return Some(Whole::Along);
    }
    let x1 = foot1.map_or(b, |uv| lead(c, s, b, x0, uv));
    if x1 <= x0 {
        return Some(Whole::Along);
    }
    let mut hits = search(c, (x0, x1), s, &|_| true, true)?;
    // A touch the curve reaches from a proved stretch without leaving the surface is that
    // stretch's meeting; a root is a meeting of its own.
    for (x, foot, end) in [(x0, foot0, a), (x1, foot1, b)] {
        // An end on the surface with no stretch proved from it is in the search's range.
        let Some(uv) = foot.filter(|_| x != end) else {
            continue;
        };
        hits.retain(|h| h.through || !(h.t == x || along(c, (x, h.t), s)));
        // The stretch's two ends, each unless a root is found there.
        for (t, uv) in [(end, uv), (x, s.project_near(c.eval(x), uv))] {
            let p = c.eval(t);
            if !hits.iter().any(|h| c.eval(h.t).dist(p) <= tol::LINEAR) {
                hits.push(Pierce {
                    t,
                    uv,
                    through: false,
                });
            }
        }
    }
    hits.sort_by(|p, q| p.t.total_cmp(&q.t));
    Some(Whole::At(hits))
}

/// How far from `from` toward `to` the curve is proved to lie along the surface ([`along`]),
/// from the surface's point at `foot` of its parameters, within the tolerance of the curve's at
/// `from`: a stretch is added while it is proved to lie along the surface, and halved where it
/// is not, down to the tolerance.
fn lead(c: &Curve, s: &NurbsSurface, from: f64, to: f64, mut foot: Vec2) -> f64 {
    let (mut x, mut h) = (from, to - from);
    while x != to && h.abs() * c.d1(x).1.norm() > tol::LINEAR {
        if (to - x).abs() < h.abs() {
            h = to - x;
        }
        let y = if (to - x).abs() == h.abs() { to } else { x + h };
        // The stretch is proved from its lesser end: on from the foot, or back to it from the
        // surface's point found near the stretch's other end.
        let proved = if y > x {
            along_from(c, (x, y), s, foot)
        } else {
            let start = s.project_near(c.eval(y), foot);
            along_from(c, (y, x), s, start).map(|_| start)
        };
        match proved {
            Some(at) => (x, foot) = (y, at),
            None => h *= 0.5,
        }
    }
    x
}

/// [`along`] for one stretch of the curve, with the surface's points found near its two ends.
fn along_arc(c: &Curve, s: &NurbsSurface, arc: Arc, feet: (Vec2, Vec2), count: &mut usize) -> bool {
    let gap = |t: f64, uv: Vec2| c.eval(t).dist(s.eval(uv.x, uv.y));
    let beziers = s.beziers();
    // The nets of the first and second derivatives of each patch come to, and with each stretch
    // the patches its box of the surface's parameters meets, which are among its parent's.
    let mut nets: HashMap<usize, [(usize, usize, Vec<Vec3>); 5]> = HashMap::default();
    let mut stack = vec![(arc, feet.0, feet.1, (0..beziers.len()).collect::<Vec<_>>())];
    while let Some((arc, p, q, within)) = stack.pop() {
        *count += 1;
        if *count > BUDGET {
            return false;
        }
        let (a, b) = arc.range();
        let ends = gap(a, p).max(gap(b, q));
        if ends > tol::LINEAR {
            return false;
        }
        let dc = arc.slopes();
        // How far the stretch reaches from end to end at most.
        let reach = (b - a)
            * dc.iter()
                .map(|x| x.0.abs().max(x.1.abs()).powi(2))
                .sum::<f64>()
                .sqrt();
        let (lo, hi) = (
            Vec2::new(p.x.min(q.x), p.y.min(q.y)),
            Vec2::new(p.x.max(q.x), p.y.max(q.y)),
        );
        let within: Vec<usize> = within
            .into_iter()
            .filter(|&k| {
                let b = &beziers[k];
                b.lo.x <= hi.x && lo.x <= b.hi.x && b.lo.y <= hi.y && lo.y <= b.hi.y
            })
            .collect();
        if within.is_empty() {
            return false;
        }
        // Each derivative's bounds over the box: `S_u`, `S_v`, `S_uu`, `S_uv` and `S_vv`.
        let mut cuts: [Vec<Vec<Vec3>>; 5] = Default::default();
        for &k in &within {
            let b = &beziers[k];
            let local = |x: f64, a: f64, z: f64| ((x - a) / (z - a)).clamp(0.0, 1.0);
            let su = (local(lo.x, b.lo.x, b.hi.x), local(hi.x, b.lo.x, b.hi.x));
            let sv = (local(lo.y, b.lo.y, b.hi.y), local(hi.y, b.lo.y, b.hi.y));
            let of = nets.entry(k).or_insert_with(|| {
                [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2)].map(|(i, j)| partial(b, i, j))
            });
            for (cut, (rows, cols, net)) in cuts.iter_mut().zip(of.iter()) {
                cut.push(net_cut(*rows, *cols, net, su, sv));
            }
        }
        // A derivative past the patch's degree has no net, and is nothing.
        let over = |w: usize| {
            if cuts[w].iter().all(Vec::is_empty) {
                [Iv(0.0, 0.0); 3]
            } else {
                boxed(cuts[w].iter().map(Vec::as_slice))
            }
        };
        let (qu, qv) = (over(0), over(1));
        // The bound of `|D′|`, from each coordinate's value farthest from zero.
        let (ku, kv) = ((q.x - p.x) / (b - a), (q.y - p.y) / (b - a));
        let scaled = |x: Iv, k: f64| Iv((x.0 * k).min(x.1 * k), (x.0 * k).max(x.1 * k));
        let rate = (0..3)
            .map(|k| {
                let (u, v) = (scaled(qu[k], ku), scaled(qv[k], kv));
                let (least, most) = (dc[k].0 - u.1 - v.1, dc[k].1 - u.0 - v.0);
                least.abs().max(most.abs()).powi(2)
            })
            .sum::<f64>()
            .sqrt();
        // No point of the stretch is farther along it from the nearer end than half its reach.
        let bound = ends + 0.5 * ((b - a) * rate).min(reach);
        if bound * (1.0 + 64.0 * f64::EPSILON) <= tol::LINEAR {
            continue;
        }
        // Within one patch `D` has a second derivative all along:
        // `C″ − (S_uu·u′² + 2·S_uv·u′·v′ + S_vv·v′²)`.
        if within.len() == 1 {
            let (ddc, quu, quv, qvv) = (arc.bends(), over(2), over(3), over(4));
            let bend = (0..3)
                .map(|k| {
                    let terms = [
                        scaled(quu[k], ku * ku),
                        scaled(quv[k], 2.0 * ku * kv),
                        scaled(qvv[k], kv * kv),
                    ];
                    let (least, most) = terms
                        .iter()
                        .fold((ddc[k].0, ddc[k].1), |(l, m), x| (l - x.1, m - x.0));
                    least.abs().max(most.abs()).powi(2)
                })
                .sum::<f64>()
                .sqrt();
            let bound = ends + 0.125 * (b - a) * (b - a) * bend;
            if bound * (1.0 + 64.0 * f64::EPSILON) <= tol::LINEAR {
                continue;
            }
        }
        if reach <= 0.25 * tol::LINEAR {
            return false;
        }
        let m = 0.5 * (a + b);
        let at = s.project_near(c.eval(m), (p + q) * 0.5);
        let [first, second] = arc.halves();
        stack.push((first, p, at, within.clone()));
        stack.push((second, at, q, within));
    }
    true
}

fn search(
    c: &Curve,
    range: (f64, f64),
    s: &NurbsSurface,
    keep: &dyn Fn(&Bezier) -> bool,
    touches: bool,
) -> Option<Vec<Pierce>> {
    if s.weights().is_some() {
        return None;
    }
    let beziers = s.beziers();
    let tree = s.patch_tree();
    let mut stack: Vec<(Arc, Bezier)> = Vec::new();
    // Where the curve's pieces end: the range's ends, and its knots between.
    let mut joins: Vec<f64> = Vec::new();
    for arc in arcs(c, range)? {
        joins.extend([arc.range().0, arc.range().1]);
        let bb = arc.bbox();
        let pad = Vec3::new(tol::LINEAR, tol::LINEAR, tol::LINEAR);
        let mut near = Vec::new();
        tree.query(
            &Aabb {
                min: bb.min - pad,
                max: bb.max + pad,
            },
            &mut near,
        );
        for k in near {
            if keep(&beziers[k]) {
                stack.push((arc.clone(), beziers[k].clone()));
            }
        }
    }
    let mut out: Vec<Pierce> = Vec::new();
    let mut count = 0;
    let (start, end) = (range.0.min(range.1), range.0.max(range.1));
    // The stretches about the touches found that are proved to lie along the surface.
    let mut lying: Vec<(f64, f64)> = Vec::new();
    while let Some((arc, patch)) = stack.pop() {
        count += 1;
        if count > BUDGET {
            return None;
        }
        let (ab, pb) = (arc.bbox(), patch.bbox());
        if !meets(&ab, &pb) {
            continue;
        }
        let (ta, tb) = arc.range();
        let dc = arc.slopes();
        let (r1, c1, ou) = partial(&patch, 1, 0);
        let (r2, c2, ov) = partial(&patch, 0, 1);
        if r1 * c1 == 0 || r2 * c2 == 0 {
            return None;
        }
        let (qu, qv) = (
            boxed(std::iter::once(ou.as_slice())),
            boxed(std::iter::once(ov.as_slice())),
        );
        let x0 = [
            0.5 * (ta + tb),
            0.5 * (patch.lo.x + patch.hi.x),
            0.5 * (patch.lo.y + patch.hi.y),
        ];
        let rad = [
            0.5 * (tb - ta),
            0.5 * (patch.hi.x - patch.lo.x),
            0.5 * (patch.hi.y - patch.lo.y),
        ];
        // How far the pair reaches in space each way.
        let most = |b: &[Iv; 3]| {
            b.iter()
                .map(|x| x.0.abs().max(x.1.abs()).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let extent = [
            2.0 * rad[0] * most(&dc),
            2.0 * rad[1] * most(&qu),
            2.0 * rad[2] * most(&qv),
        ];
        let (pc, ct) = c.d1(x0[0]);
        let (ps, su, sv) = s.d1(x0[1], x0[2]);
        let f0 = pc - ps;
        // Within the tolerance of one point: where the two meet there, they touch, or the root
        // lies on a side of the patch, its neighbour's too.
        if extent.iter().all(|&e| e <= 0.25 * tol::LINEAR) {
            if f0.norm() <= tol::LINEAR {
                // A root on a side of the box is in neither half alone, and comes down to here
                // from both: where the derivative has its full rank there, Newton's method
                // reaches the root from within the tolerance of it.
                let near: [f64; 3] = std::array::from_fn(|i| {
                    let rate = [ct, su, sv][i].norm();
                    rad[i] + 4.0 * tol::LINEAR / rate.max(f64::MIN_POSITIVE)
                });
                let found = match newton(c, s, x0, near) {
                    Some((t, uv)) => Pierce {
                        t: t.clamp(start, end),
                        uv,
                        through: true,
                    },
                    None if !touches => continue,
                    None => Pierce {
                        t: x0[0],
                        uv: Vec2::new(x0[1], x0[2]),
                        through: false,
                    },
                };
                // A stretch the curve lies along the surface for is searched in pairs no
                // wider than a quarter of the tolerance, each counted: one longer than those
                // the search has left would cover, it would not come to the end of. The
                // stretch about a touch is proved in steps from it, each twice the last.
                if touches && !lying.iter().any(|r| r.0 <= found.t && found.t <= r.1) {
                    let step = 4.0 * tol::LINEAR / ct.norm().max(f64::MIN_POSITIVE);
                    let reach = |to: f64| {
                        let (mut x, mut foot, mut h) =
                            (found.t, found.uv, step.copysign(to - found.t));
                        while (to - x).abs() > h.abs() {
                            let y = x + h;
                            let proved = if y > x {
                                along_from(c, (x, y), s, foot)
                            } else {
                                let from = s.project_near(c.eval(y), foot);
                                along_from(c, (y, x), s, from).map(|_| from)
                            };
                            let Some(at) = proved else {
                                break;
                            };
                            (x, foot, h) = (y, at, 2.0 * h);
                        }
                        x
                    };
                    let stretch = (reach(start), reach(end));
                    lying.push((stretch.0.min(found.t - step), stretch.1.max(found.t + step)));
                    let chord = c.eval(stretch.0).dist(c.eval(stretch.1));
                    if chord > (BUDGET - count) as f64 * 0.25 * tol::LINEAR {
                        return None;
                    }
                }
                out.push(found);
            }
            continue;
        }
        // The two points' difference is known to the rounding of each.
        let noise = 64.0 * f64::EPSILON * (pc.norm() + ps.norm());
        // Along a direction `n` the difference changes over the box by no more than its
        // derivative's bounds along `n` times the box's half-widths, by the mean value theorem:
        // where it is further from zero than that at the middle, it vanishes nowhere in the
        // box. Along the surface's normal that rules out a curve that leaves the surface at a
        // shallow angle, or runs beside it, from boxes far wider than its distance, which
        // Krawczyk's test, with the derivative near to losing its rank there, leaves open down
        // to boxes of that distance. It holds no root, though the two may be within the
        // tolerance of each other there.
        let apart = |n: Vec3| {
            let reach: f64 = [dc, neg(qu), neg(qv)]
                .iter()
                .zip(rad)
                .map(|(j, r)| {
                    let (mid, half) = (0..3).fold((0.0, 0.0), |(m, h), k| {
                        (m + n[k] * j[k].mid(), h + n[k].abs() * j[k].rad())
                    });
                    (f64::abs(mid) + half) * r
                })
                .sum();
            n.dot(f0).abs() - 2.0 * noise > reach * (1.0 + 8.0 * f64::EPSILON)
        };
        if !touches
            && [su.cross(sv), f0]
                .iter()
                .any(|n| n.unit().is_some_and(apart))
        {
            continue;
        }
        let verdict = krawczyk(f0, noise, [ct, -su, -sv], [dc, neg(qu), neg(qv)], rad);
        match verdict {
            Verdict::Missed => continue,
            Verdict::One => {
                if let Some((t, uv)) = newton(c, s, x0, rad) {
                    out.push(Pierce {
                        t,
                        uv,
                        through: true,
                    });
                    continue;
                }
            }
            Verdict::Open => {}
        }
        let way = (0..3)
            .max_by(|&a, &b| extent[a].total_cmp(&extent[b]))
            .unwrap_or(0);
        match way {
            0 => {
                for half in arc.halves() {
                    stack.push((half, patch.clone()));
                }
            }
            w => {
                for half in patch.halves(w == 1) {
                    stack.push((arc.clone(), half));
                }
            }
        }
    }
    // A root is found from each patch it lies on a side of, and a touch from every pair along
    // the band where the curve keeps within the tolerance of the surface: along the curve, the
    // finds that follow one another on one sheet within the tolerance are one meeting, a proved
    // root where it holds one, else the place the two come nearest.
    out.sort_by(|a, b| a.t.total_cmp(&b.t));
    let gap = |x: &Pierce| c.eval(x.t).dist(s.eval(x.uv.x, x.uv.y));
    let mut groups: Vec<Vec<Pierce>> = Vec::new();
    for x in out {
        let p = c.eval(x.t);
        let joins = |g: &Vec<Pierce>| {
            g.iter()
                .rev()
                .take(8)
                .any(|k| c.eval(k.t).dist(p) <= 4.0 * tol::LINEAR && same_sheet(s, k.uv, x.uv))
        };
        match groups.iter_mut().rev().find(|g| joins(g)) {
            Some(g) => g.push(x),
            None => groups.push(vec![x]),
        }
    }
    let mut kept: Vec<Pierce> = Vec::new();
    for g in groups {
        let roots: Vec<Pierce> = g.iter().copied().filter(|x| x.through).collect();
        if roots.is_empty() {
            kept.extend(g.into_iter().min_by(|a, b| gap(a).total_cmp(&gap(b))));
            continue;
        }
        for x in roots {
            let p = c.eval(x.t);
            if !kept.iter().any(|k| {
                k.through && c.eval(k.t).dist(p) <= tol::LINEAR && same_sheet(s, k.uv, x.uv)
            }) {
                kept.push(x);
            }
        }
    }
    // A root is known to the accuracy Newton's method is held to: one that near an end of the
    // range or a knot of the curve, where the curve's point there is as near the surface, is
    // at it. A curve cut where it meets a surface has an end or a knot on the surface.
    let exact = 1e-3 * tol::LINEAR;
    joins.extend([start, end]);
    for x in &mut kept {
        for &e in &joins {
            let p = c.eval(e);
            if x.through
                && x.t != e
                && c.eval(x.t).dist(p) <= exact
                && s.eval(x.uv.x, x.uv.y).dist(p) <= exact
            {
                x.t = e;
            }
        }
    }
    kept.sort_by(|a, b| a.t.total_cmp(&b.t));
    Some(kept)
}

/// Where two curves pass within the tolerance of each other.
#[derive(Debug)]
pub(crate) enum Meet {
    /// At these places, one for each stretch along which they keep that near.
    At(Vec<Met>),
    /// Along a stretch too long to search to its end, as where one lies along the other.
    Along,
    /// One of the curves is not one the search reads (neither polynomial nor a conic).
    Unread,
}

/// A stretch of a curve within the tolerance of another: where the two come nearest, and the
/// stretch's two ends, each to within the tolerance.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Met {
    pub at: Point3,
    pub ends: (Point3, Point3),
}

/// Where `c1` over `r1` and `c2` over `r2` pass within the tolerance of each other: the stretches
/// of the two are halved, the longer first, while their boxes are within the tolerance of each
/// other, down to a quarter of the tolerance, where the two meet if their middles are within the
/// tolerance. The finds that follow one another along `c1` within the tolerance are one meeting,
/// at the place the curves come nearest.
pub(crate) fn meetings(c1: &Curve, r1: (f64, f64), c2: &Curve, r2: (f64, f64)) -> Meet {
    let (Some(a), Some(b)) = (arcs(c1, r1), arcs(c2, r2)) else {
        return Meet::Unread;
    };
    let mut stack: Vec<(Arc, Arc)> = Vec::new();
    for x in &a {
        for y in &b {
            stack.push((x.clone(), y.clone()));
        }
    }
    // Each find: the parameter on `c1`, its point, and the gap to `c2` there.
    let mut found: Vec<(f64, Point3, f64)> = Vec::new();
    let mut count = 0;
    while let Some((x, y)) = stack.pop() {
        count += 1;
        if count > BUDGET {
            return Meet::Along;
        }
        let (bx, by) = (x.bbox(), y.bbox());
        if !meets(&bx, &by) {
            continue;
        }
        let (dx, dy) = (bx.diagonal(), by.diagonal());
        if dx.max(dy) <= 0.25 * tol::LINEAR {
            let (tx, ty) = (x.range(), y.range());
            let (p, q) = (c1.eval(0.5 * (tx.0 + tx.1)), c2.eval(0.5 * (ty.0 + ty.1)));
            if p.dist(q) <= tol::LINEAR {
                found.push((0.5 * (tx.0 + tx.1), p, p.dist(q)));
            }
            continue;
        }
        if dx >= dy {
            for half in x.halves() {
                stack.push((half, y.clone()));
            }
        } else {
            for half in y.halves() {
                stack.push((x.clone(), half));
            }
        }
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(Met, f64)> = Vec::new();
    for (_, p, gap) in found {
        match out.last_mut() {
            Some((met, best)) if met.ends.1.dist(p) <= 4.0 * tol::LINEAR => {
                met.ends.1 = p;
                if gap < *best {
                    (met.at, *best) = (p, gap);
                }
            }
            _ => out.push((
                Met {
                    at: p,
                    ends: (p, p),
                },
                gap,
            )),
        }
    }
    Meet::At(out.into_iter().map(|x| x.0).collect())
}

/// Whether two parameters of `s` a hair apart in space lie a hair apart on it too: the way from
/// one to the other in the parameters is no longer on the surface than a few times the tolerance.
fn same_sheet(s: &NurbsSurface, a: Vec2, b: Vec2) -> bool {
    let (_, su, sv) = s.d1(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
    let d = b - a;
    (su * d.x + sv * d.y).norm() <= 16.0 * tol::LINEAR
}

fn neg(b: [Iv; 3]) -> [Iv; 3] {
    b.map(|x| Iv(-x.1, -x.0))
}

/// Krawczyk's operator `x₀ − Y·F(x₀) + (I − Y·J(X))·(X − x₀)` for the box of half-widths `rad`
/// about `x₀`, with `F(x₀) = f0`, `F`'s derivative at `x₀` the columns `j0`, `Y` its inverse and
/// `J(X)` the columns' bounds `jx` over the box. `f0` is known to within `noise` in each
/// coordinate, and the verdict holds whatever it is within that: a root on a side of the box,
/// which the operator's image reaches exactly, is not ruled out by rounding from that box and
/// from its neighbour both.
fn krawczyk(f0: Vec3, noise: f64, j0: [Vec3; 3], jx: [[Iv; 3]; 3], rad: [f64; 3]) -> Verdict {
    let m: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|k| j0[k][r]));
    let Some(y) = inverse(m) else {
        return Verdict::Open;
    };
    let f = [f0.x, f0.y, f0.z];
    let mut inside = true;
    for i in 0..3 {
        let shift: f64 = (0..3).map(|k| y[i][k] * f[k]).sum();
        // How far the shift may be out, and the sum of its terms' own rounding.
        let slack = (0..3).map(|k| y[i][k].abs()).sum::<f64>() * noise
            + 4.0 * f64::EPSILON * (0..3).map(|k| (y[i][k] * f[k]).abs()).sum::<f64>();
        let mut spread = 0.0;
        for j in 0..3 {
            let mid: f64 = (0..3).map(|k| y[i][k] * jx[j][k].mid()).sum();
            let r: f64 = (0..3).map(|k| y[i][k].abs() * jx[j][k].rad()).sum();
            let delta = if i == j { 1.0 } else { 0.0 };
            spread += ((delta - mid).abs() + r) * rad[j];
        }
        if !shift.is_finite() || !spread.is_finite() {
            return Verdict::Open;
        }
        if shift.abs() - slack > (spread + rad[i]) * (1.0 + 4.0 * f64::EPSILON) {
            return Verdict::Missed;
        }
        inside &= shift.abs() + slack + spread < rad[i];
    }
    if inside { Verdict::One } else { Verdict::Open }
}

/// The root of `C(t) = S(u, v)` in the box of half-widths `rad` about `x0`, which holds exactly
/// one, by Newton's method from `x0`.
fn newton(c: &Curve, s: &NurbsSurface, x0: [f64; 3], rad: [f64; 3]) -> Option<(f64, Vec2)> {
    let mut x = x0;
    for _ in 0..40 {
        let (pc, ct) = c.d1(x[0]);
        let (ps, su, sv) = s.d1(x[1], x[2]);
        let f = pc - ps;
        let m: [[f64; 3]; 3] = std::array::from_fn(|r| [ct[r], -su[r], -sv[r]]);
        let y = inverse(m)?;
        let step: [f64; 3] =
            std::array::from_fn(|i| -(y[i][0] * f.x + y[i][1] * f.y + y[i][2] * f.z));
        for i in 0..3 {
            x[i] += step[i];
        }
        if (0..3).any(|i| (x[i] - x0[i]).abs() > rad[i] * (1.0 + 1e-9) + 1e-15) {
            return None;
        }
        if (0..3).all(|i| step[i].abs() <= 1e-15 * (1.0 + x[i].abs())) || f.norm() == 0.0 {
            break;
        }
    }
    let gap = c.eval(x[0]).dist(s.eval(x[1], x[2]));
    (gap <= 1e-3 * tol::LINEAR).then_some((x[0], Vec2::new(x[1], x[2])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Line;

    /// Two sheets of one surface a thousandth apart: the strip `y ∈ [0, 1]` of the plane `z = 0`
    /// folded over at `x = 1` and brought back above itself, leaning down to meet it at `x = 0`.
    fn folded() -> NurbsSurface {
        let h = 1e-3;
        // Across u: out along x, round the fold, and back, the upper sheet a thousandth above.
        let rows = [
            (0.0, 0.0),
            (0.5, 0.0),
            (1.0, 0.0),
            (1.2, 0.5 * h),
            (1.0, h),
            (0.5, h),
            (0.0, h),
        ];
        let mut ctrl = Vec::new();
        for (x, z) in rows {
            for y in [0.0, 1.0] {
                ctrl.push(Point3::new(x, y, z));
            }
        }
        let knots = (
            vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
        );
        NurbsSurface::new((3, 1), knots, (7, 2), ctrl, None).unwrap()
    }

    #[test]
    fn a_line_through_two_sheets_a_hair_apart_meets_both() {
        let s = folded();
        let (line, len) =
            Line::through(Point3::new(0.4, 0.5, -0.01), Point3::new(0.6, 0.5, 0.01)).unwrap();
        let c = Curve::Line(line);
        let hits = pierce(&c, (0.0, len), &s, &|_| true).expect("a search");
        assert_eq!(hits.len(), 2, "{hits:?}");
        assert!(hits.iter().all(|h| h.through), "{hits:?}");
        for h in &hits {
            let gap = c.eval(h.t).dist(s.eval(h.uv.x, h.uv.y));
            assert!(gap <= 1e-3 * tol::LINEAR, "{gap:e}");
        }
        // One on each sheet: the lower before the fold in u, the upper past it.
        assert!(hits[0].uv.x < 0.5 && hits[1].uv.x > 0.5, "{hits:?}");
    }

    #[test]
    fn a_line_between_two_sheets_a_hair_apart_meets_neither() {
        let s = folded();
        let (line, len) =
            Line::through(Point3::new(0.3, 0.5, 5e-4), Point3::new(0.7, 0.5, 5e-4)).unwrap();
        let c = Curve::Line(line);
        let hits = pierce(&c, (0.0, len), &s, &|_| true).expect("a search");
        assert!(hits.is_empty(), "{hits:?}");
    }

    #[test]
    fn two_lines_that_cross_meet_at_the_one_point() {
        let (a, la) =
            Line::through(Point3::new(-1.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)).unwrap();
        let (b, lb) =
            Line::through(Point3::new(0.5, -1.0, 0.0), Point3::new(0.5, 3.0, 0.0)).unwrap();
        let Meet::At(found) = meetings(&Curve::Line(a), (0.0, la), &Curve::Line(b), (0.0, lb))
        else {
            panic!("a search")
        };
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].at.dist(Point3::new(0.5, 0.0, 0.0)) <= tol::LINEAR,
            "{found:?}"
        );
    }

    #[test]
    fn a_line_past_a_line_a_hair_off_meets_it_and_one_farther_off_does_not() {
        let (a, la) =
            Line::through(Point3::new(-1.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)).unwrap();
        let over = |z: f64| {
            let (b, lb) =
                Line::through(Point3::new(0.5, -1.0, z), Point3::new(0.5, 3.0, z)).unwrap();
            match meetings(
                &Curve::Line(a.clone()),
                (0.0, la),
                &Curve::Line(b),
                (0.0, lb),
            ) {
                Meet::At(found) => found,
                other => panic!("{other:?}"),
            }
        };
        // Half the tolerance above: the two pass within it of each other, about (0.5, 0, 0).
        let near = over(0.5 * tol::LINEAR);
        assert_eq!(near.len(), 1, "{near:?}");
        assert!(
            near[0].at.dist(Point3::new(0.5, 0.0, 0.0)) <= tol::LINEAR,
            "{near:?}"
        );
        assert!(over(3.0 * tol::LINEAR).is_empty());
    }

    #[test]
    fn a_line_along_a_line_is_not_searched_to_the_end() {
        let (a, la) =
            Line::through(Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)).unwrap();
        let (b, lb) =
            Line::through(Point3::new(0.25, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)).unwrap();
        let met = meetings(&Curve::Line(a), (0.0, la), &Curve::Line(b), (0.0, lb));
        assert!(matches!(met, Meet::Along), "{met:?}");
    }

    #[test]
    fn lines_that_part_at_a_small_angle_meet_along_the_stretch_from_where_they_part() {
        // From the origin, one along x and one a part in a hundred off it: they keep within
        // the tolerance of each other out to x = 1e-5.
        let (a, la) = Line::through(Point3::ZERO, Point3::new(1.0, 0.0, 0.0)).unwrap();
        let (b, lb) = Line::through(Point3::ZERO, Point3::new(1.0, 1e-2, 0.0)).unwrap();
        let Meet::At(found) = meetings(&Curve::Line(a), (0.0, la), &Curve::Line(b), (0.0, lb))
        else {
            panic!("a search")
        };
        assert_eq!(found.len(), 1, "{found:?}");
        let (from, to) = found[0].ends;
        assert!(from.dist(Point3::ZERO) <= tol::LINEAR, "{found:?}");
        assert!((to.x - 1e-5).abs() <= 2.0 * tol::LINEAR, "{found:?}");
    }
    // The trough x = 29.9 + u², y = 1 + u, v from 0 to 4 up from z = −1, is one patch, halved
    // at v = 2 and then at v = 1 and v = 3. A circle of radius 30 about the z axis passes through
    // both its walls at any height, on a halving line as anywhere else: there the root lies on
    // the side of both halves, and neither may rule it out by rounding.
    #[test]
    fn a_root_on_a_line_a_patch_is_halved_at_is_found() {
        use crate::{geom::Circle, math::Frame};
        let ctrl = [(30.9, 0.0), (28.9, 1.0), (30.9, 2.0)]
            .iter()
            .flat_map(|&(x, y)| [Vec3::new(x, y, -1.0), Vec3::new(x, y, 3.0)])
            .collect();
        let knots = (
            vec![-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 4.0, 4.0],
        );
        let trough = NurbsSurface::new((2, 1), knots, (3, 2), ctrl, None).unwrap();
        // Where the circle is at y = 1 + u, it is on the sheet where x² + y² = 900.
        let off = |u: f64| (29.9 + u * u).powi(2) + (1.0 + u).powi(2) - 900.0;
        for z in [-0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5] {
            let circle = Curve::Circle(Circle {
                frame: Frame::new(Vec3::new(0.0, 0.0, z), Vec3::Z, Vec3::X).unwrap(),
                radius: 30.0,
            });
            let found = pierce(&circle, (0.0, std::f64::consts::TAU), &trough, &|_| true).unwrap();
            assert_eq!(found.len(), 2, "at z = {z}: {found:?}");
            assert!(found[0].uv.x < 0.0 && found[1].uv.x > 0.0, "{found:?}");
            for x in &found {
                assert!((x.uv.y - (z + 1.0)).abs() <= tol::LINEAR, "{x:?}");
                // The sheet's x changes by 2u for one of u, and 60 times its error is that of x².
                assert!(off(x.uv.x).abs() <= 60.0 * tol::LINEAR, "{x:?}");
            }
        }
    }
    // The dome's curve at v = 1/2 bent up off it from its start, by a hundred thousandth of `t²`: it
    // leaves the dome touching it, and keeps within the tolerance of it for a tenth of its
    // length, which the search for every meeting halves down to the tolerance all along and
    // does not end. Proved to lie along the dome from its start, that stretch is one meeting.
    #[test]
    fn a_curve_that_leaves_a_surface_touching_it_at_its_end_meets_it_once_there() {
        use crate::geom::BSpline;
        let (s, at) = dome();
        let pts = (0..3)
            .map(|i| {
                let lift = Vec3::new(0.0, 0.0, if i == 2 { 1e-5 } else { 0.0 });
                at(i, 0) * 0.25 + at(i, 1) * 0.5 + at(i, 2) * 0.25 + lift
            })
            .collect();
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let c = Curve::BSpline(BSpline::new(2, knots, pts).unwrap());
        assert!(pierce(&c, (0.0, 1.0), &s, &|_| true).is_none());
        // It is a hundred thousandth of `t²` off the dome: within the tolerance to about `t = 0.1`.
        for range in [(0.0, 1.0), (1.0, 0.0)] {
            let found = places(meetings_from_ends(&c, range, &s));
            assert_eq!(found.len(), 2, "{found:?}");
            assert_eq!(found[0].t, 0.0, "{found:?}");
            assert!(found[1].t > 0.05 && found[1].t < 0.2, "{found:?}");
        }
        // A line through the dome ends on it nowhere: its one meeting is the root.
        let p = s.eval(0.5, 0.5);
        let (line, len) = Line::through(p - Vec3::Z, p + Vec3::Z).unwrap();
        let found = places(meetings_from_ends(&Curve::Line(line), (0.0, len), &s));
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].through && (found[0].t - 0.5 * len).abs() <= tol::LINEAR,
            "{found:?}"
        );
    }

    // A dome, one patch of degree 2 each way, and the curve along its middle swung up off it
    // about its start, to a ten thousandth above at its end: a curve that is on the surface where
    // it starts and leaves it at a shallow angle. The search for roots finds that one, and rules
    // the rest of the curve out along the surface's normal without coming down to boxes the
    // size of the tolerance all along the stretch where the two are that near.
    #[test]
    fn a_curve_that_leaves_the_surface_at_a_shallow_angle_has_its_one_root_found() {
        use crate::geom::BSpline;
        let heights = [[0.0, 0.5, 0.1], [0.4, 1.2, 0.6], [0.1, 0.7, 0.0]];
        let at = |i: usize, j: usize| Vec3::new(i as f64 + 0.2 * j as f64, j as f64, heights[i][j]);
        let ctrl = (0..3).flat_map(|i| (0..3).map(move |j| at(i, j))).collect();
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let dome =
            NurbsSurface::new((2, 2), (knots.clone(), knots.clone()), (3, 3), ctrl, None).unwrap();
        // The dome's curve at v = 1/2: each of its points is a quarter, a half and a quarter of
        // a row's three.
        let swung = (0..3)
            .map(|i| {
                let lift = Vec3::new(0.0, 0.0, 5e-5 * i as f64);
                at(i, 0) * 0.25 + at(i, 1) * 0.5 + at(i, 2) * 0.25 + lift
            })
            .collect();
        let c = Curve::BSpline(BSpline::new(2, knots, swung).unwrap());
        let found = roots(&c, (0.0, 1.0), &dome).expect("a search that ends");
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].t.abs() <= 1e-9, "{found:?}");
        assert!(
            (found[0].uv - Vec2::new(0.0, 0.5)).norm() <= 1e-9,
            "{found:?}"
        );
    }

    /// A dome of one biquadratic patch, and its control points.
    fn dome() -> (NurbsSurface, impl Fn(usize, usize) -> Vec3) {
        let heights = [[0.0, 0.5, 0.1], [0.4, 1.2, 0.6], [0.1, 0.7, 0.0]];
        let at =
            move |i: usize, j: usize| Vec3::new(i as f64 + 0.2 * j as f64, j as f64, heights[i][j]);
        let ctrl = (0..3).flat_map(|i| (0..3).map(move |j| at(i, j))).collect();
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let s = NurbsSurface::new((2, 2), (knots.clone(), knots), (3, 3), ctrl, None).unwrap();
        (s, at)
    }

    /// The dome's curve at v = 1/2, each of its points a quarter, a half and a quarter of a
    /// row's three, raised to a cubic with its two inner points moved by `bump` and `−bump`:
    /// the curve moved by `6·bump·t(t − ½)(t − 1)`, which leaves it where it was at its ends
    /// and its middle and moves it by 0.29 of `bump` at most between.
    fn mid_line(bump: Vec3) -> Curve {
        use crate::geom::BSpline;
        let (_, at) = dome();
        let p: Vec<Vec3> = (0..3)
            .map(|i| at(i, 0) * 0.25 + at(i, 1) * 0.5 + at(i, 2) * 0.25)
            .collect();
        let pts = vec![
            p[0],
            (p[0] + p[1] * 2.0) * (1.0 / 3.0) + bump,
            (p[1] * 2.0 + p[2]) * (1.0 / 3.0) - bump,
            p[2],
        ];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        Curve::BSpline(BSpline::new(3, knots, pts).unwrap())
    }

    #[test]
    fn a_curve_searched_from_a_hair_before_one_of_its_knots_has_its_root_found() {
        use crate::geom::BSpline;
        let (s, _) = dome();
        // Down through the dome in two pieces that join at the knot 1/2, a unit above it.
        let top = s.eval(0.5, 0.5);
        let pts = (0..4).map(|k| top + Vec3::Z * (2.5 - k as f64)).collect();
        let knots = vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0];
        let c = Curve::BSpline(BSpline::new(2, knots, pts).unwrap());
        let whole = roots(&c, (0.0, 1.0), &s).expect("a search that ends");
        assert_eq!(whole.len(), 1, "{whole:?}");
        let found = roots(&c, (0.5 - 1e-13, 1.0), &s).expect("a search that ends");
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            (found[0].t - whole[0].t).abs() <= 1e-12,
            "{found:?} {whole:?}"
        );
        assert!(!along(&c, (0.5 - 1e-13, 0.5), &s));
    }

    #[test]
    fn a_parameter_line_of_a_surface_lies_along_it() {
        let (s, _) = dome();
        assert!(along(&mid_line(Vec3::ZERO), (0.0, 1.0), &s));
        assert!(along(&mid_line(Vec3::ZERO), (0.2, 0.7), &s));
    }

    #[test]
    fn a_curve_on_a_surface_at_its_ends_and_middle_that_leaves_it_between_does_not_lie_along_it() {
        let (s, _) = dome();
        let c = mid_line(Vec3::new(0.0, 0.0, 1e-4));
        for t in [0.0, 0.5, 1.0] {
            let p = c.eval(t);
            let uv = s.project(p);
            assert!(p.dist(s.eval(uv.x, uv.y)) <= 1e-12, "{t}");
        }
        assert!(!along(&c, (0.0, 1.0), &s));
    }

    #[test]
    fn a_curve_within_the_tolerance_of_a_surface_lies_along_it_and_one_beyond_it_does_not() {
        let (s, _) = dome();
        // Off by three hundredths of the tolerance at most, then by three times it.
        assert!(along(&mid_line(Vec3::new(0.0, 0.0, 1e-8)), (0.0, 1.0), &s));
        assert!(!along(&mid_line(Vec3::new(0.0, 0.0, 1e-6)), (0.0, 1.0), &s));
    }

    /// The places a search that ended found a curve to meet a surface it does not lie along.
    fn places(found: Option<Whole>) -> Vec<Pierce> {
        match found {
            Some(Whole::At(found)) => found,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_curve_that_lies_along_a_surface_meets_it_along_the_whole_of_both() {
        let (s, _) = dome();
        let found = meetings_from_ends(&mid_line(Vec3::ZERO), (0.0, 1.0), &s);
        assert!(matches!(found, Some(Whole::Along)), "{found:?}");
    }

    // The dome's curve at v = 1/2 lifted off it between a third and two thirds of the way
    // along: it lies along the dome for a third of its length at each end, which the search for
    // every meeting would halve down to the tolerance all along. Each is one meeting.
    #[test]
    fn a_curve_along_a_surface_at_both_ends_and_off_it_between_meets_it_at_each_end() {
        use crate::geom::BSpline;
        let (s, at) = dome();
        let p: Vec<Vec3> = (0..3)
            .map(|i| at(i, 0) * 0.25 + at(i, 1) * 0.5 + at(i, 2) * 0.25)
            .collect();
        let line = BSpline::new(2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], p).unwrap();
        // The same curve in three pieces, the middle one's inner points lifted.
        let cut = line
            .with_knot(1.0 / 3.0, 2)
            .and_then(|c| c.with_knot(2.0 / 3.0, 2))
            .unwrap();
        let mut pts = cut.control_points().to_vec();
        pts[3] += Vec3::Z * 0.01;
        let c = Curve::BSpline(BSpline::new(2, cut.knots().to_vec(), pts).unwrap());
        let found = places(meetings_from_ends(&c, (0.0, 1.0), &s));
        let ts: Vec<f64> = found.iter().map(|x| x.t).collect();
        assert_eq!(ts.len(), 4, "{found:?}");
        assert_eq!((ts[0], ts[3]), (0.0, 1.0), "{found:?}");
        assert!(
            (ts[1] - 1.0 / 3.0).abs() <= 1e-4 && (ts[2] - 2.0 / 3.0).abs() <= 1e-4,
            "{ts:?}"
        );
        // Lifted at its ends instead, it lies along the dome for the third between, which the
        // search does not settle: it says so on the first touch it finds there, the stretch
        // proved about it longer than the search could cover.
        let mut pts = cut.control_points().to_vec();
        for k in [0, 1, 5, 6] {
            pts[k] += Vec3::Z * 0.01;
        }
        let c = Curve::BSpline(BSpline::new(2, cut.knots().to_vec(), pts).unwrap());
        assert!(meetings_from_ends(&c, (0.0, 1.0), &s).is_none());
    }

    /// A roof: the planes `z = x` and `z = 2 − x` over `y ∈ [0, 1]`, from the eaves at `x = 0`
    /// and `x = 2` to the ridge they meet along at `x = 1`.
    fn roof() -> NurbsSurface {
        let mut ctrl = Vec::new();
        for (x, z) in [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)] {
            for y in [0.0, 1.0] {
                ctrl.push(Point3::new(x, y, z));
            }
        }
        let knots = (vec![0.0, 0.0, 0.5, 1.0, 1.0], vec![0.0, 0.0, 1.0, 1.0]);
        NurbsSurface::new((1, 1), knots, (3, 2), ctrl, None).unwrap()
    }

    #[test]
    fn a_line_through_a_slope_s_plane_past_its_eave_has_no_root() {
        let roof = roof();
        // Through the plane `z = x` at `x = −0.2`, past the eave: the roof's nearest point is
        // on the eave from both sides of the plane, and the side of it the line is on changes.
        let (past, len) =
            Line::through(Point3::new(-0.2, 0.5, -1.0), Point3::new(-0.2, 0.5, 1.0)).unwrap();
        let found = roots(&Curve::Line(past), (0.0, len), &roof).expect("a search that ends");
        assert!(found.is_empty(), "{found:?}");
        // Through the slope itself.
        let (through, len) =
            Line::through(Point3::new(0.2, 0.5, -1.0), Point3::new(0.2, 0.5, 1.0)).unwrap();
        let found = roots(&Curve::Line(through), (0.0, len), &roof).expect("a search that ends");
        assert_eq!(found.len(), 1, "{found:?}");
        assert!((found[0].t - 1.2).abs() <= 1e-12, "{found:?}");
    }

    #[test]
    fn a_line_under_a_ridge_from_one_of_its_slopes_to_the_other_does_not_lie_along_it() {
        // The roof has no second derivative across its ridge.
        let roof = roof();
        // On the roof at both ends, half a unit under the ridge between.
        let (under, len) =
            Line::through(Point3::new(0.5, 0.5, 0.5), Point3::new(1.5, 0.5, 0.5)).unwrap();
        assert!(!along(&Curve::Line(under), (0.0, len), &roof));
        // Up one slope, short of the ridge.
        let (up, len) =
            Line::through(Point3::new(0.1, 0.2, 0.1), Point3::new(0.9, 0.7, 0.9)).unwrap();
        assert!(along(&Curve::Line(up), (0.0, len), &roof));
    }

    #[test]
    fn a_line_through_a_surface_does_not_lie_along_it() {
        let (s, _) = dome();
        let p = s.eval(0.5, 0.5);
        let (line, len) = Line::through(p - Vec3::Z, p + Vec3::Z).unwrap();
        let c = Curve::Line(line);
        assert!(!along(&c, (0.0, len), &s));
        // From the surface on.
        assert!(!along(&c, (0.5 * len, len), &s));
    }

    #[test]
    fn the_roots_on_the_patches_asked_for_are_the_only_ones_found() {
        let s = folded();
        let (line, len) =
            Line::through(Point3::new(0.4, 0.5, -0.01), Point3::new(0.6, 0.5, 0.01)).unwrap();
        let c = Curve::Line(line);
        let all = roots(&c, (0.0, len), &s).expect("a search that ends");
        assert_eq!(all.len(), 2, "{all:?}");
        // The lower sheet is the patches before the fold in u.
        let low = roots_in(&c, (0.0, len), &s, &|b| b.hi.x <= 0.5).expect("a search that ends");
        assert_eq!(low.len(), 1, "{low:?}");
        assert!((low[0].t - all[0].t).abs() <= 1e-12, "{low:?} {all:?}");
    }

    #[test]
    fn a_stretch_that_ends_a_hair_before_a_knot_is_read_at_its_own_parameters() {
        use crate::geom::BSpline;
        // The second span's parameters run far longer, so the curve all but stops before t = 1.
        let ctrl = [0.0, 1.0, 2.0, 3.0, 4.0].map(|x| Vec3::new(x, x * x, 0.0));
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1e10, 1e10, 1e10, 1e10];
        let c = Curve::BSpline(BSpline::new(3, knots, ctrl.to_vec()).unwrap());
        for arc in arcs(&c, (0.0, 0.999)).unwrap() {
            let Arc::Poly(pts, (a, b)) = arc.halves()[0].clone() else {
                panic!("a polynomial stretch")
            };
            assert!(pts[0].dist(c.eval(a)) <= tol::LINEAR);
            assert!(pts[pts.len() - 1].dist(c.eval(b)) <= tol::LINEAR);
        }
    }
}
