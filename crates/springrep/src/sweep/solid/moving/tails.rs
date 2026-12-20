//! Where the sheet a face's grazing curve sweeps folds back over itself near an end of the span: a
//! swallowtail of the envelope (V. I. Arnold, *Catastrophe Theory*, 3rd ed., ch. 6; J. W. Bruce
//! and P. J. Giblin, *Curves and Singularities*, 2nd ed., ch. 7 and 11). Over the plane of
//! `(τ, x)` the sheet is `P(τ, x)`, the curve's point carried by the pose. It folds along its
//! cusp edge, where `P_τ × P_x` vanishes; that edge turns, at a swallowtail point, where it runs
//! along its own kernel. From there the sheet crosses itself along its double curve, two places
//! `a` and `b` of the plane with one point, and it crosses the body at the span's end where the
//! fold runs out of the span. All of it is found from closed forms: the sheet's jets carry its
//! derivatives exactly, and each curve is followed by Newton steps on its own equations.

use super::charmap::CharMap;
use crate::{
    geom::Surface,
    math::{Point3, Transform, Vec2, Vec3},
    numeric::jet::{Jet, Jet3},
};

/// The sheet near a place of the plane: its point and its normal, as jets in `τ` and `x`.
struct Local {
    p: Jet3,
    n: Jet3,
}

/// The sheet a grazing curve sweeps, read through its exact jets.
pub(super) struct Sheet<'m, 'c, 'a> {
    map: &'m CharMap<'c, 'a>,
    /// The plane's corner and extent, its coordinates' scale.
    pub lo: Vec2,
    pub len: Vec2,
}

/// The solution of the square system `a·x = b`, by elimination with partial pivoting.
fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for c in 0..N {
        let p = (c..N).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() <= 1e-300 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..N {
            let f = a[r][c] / a[c][c];
            if f == 0.0 {
                continue;
            }
            let pivot = a[c];
            for (x, &y) in a[r][c..].iter_mut().zip(&pivot[c..]) {
                *x -= f * y;
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0; N];
    for c in (0..N).rev() {
        let s: f64 = (c + 1..N).map(|k| a[c][k] * x[k]).sum();
        x[c] = (b[c] - s) / a[c][c];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

fn norm<const N: usize>(x: &[f64; N]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// The values of `N − 1` equations in `N` unknowns at a point, and their Jacobian there.
pub(super) type Values<const N: usize> = Option<(Vec<f64>, Vec<[f64; N]>)>;

/// `N − 1` equations in `N` unknowns, and their Jacobian, at a point.
pub(super) type System<'f, const N: usize> = dyn Fn(&[f64; N]) -> Values<N> + 'f;

/// The square system of `f`'s equations and the plane through `at` square to `dir`.
fn bordered<const N: usize>(
    f: &System<N>,
    y: &[f64; N],
    at: &[f64; N],
    dir: &[f64; N],
) -> Option<([[f64; N]; N], [f64; N])> {
    let (r, j) = f(y)?;
    let mut a = [[0.0; N]; N];
    let mut b = [0.0; N];
    for i in 0..N - 1 {
        a[i] = j[i];
        b[i] = -r[i];
    }
    a[N - 1] = *dir;
    b[N - 1] = -(0..N).map(|k| dir[k] * (y[k] - at[k])).sum::<f64>();
    Some((a, b))
}

/// The point of `f`'s curve on the plane through `at` square to `dir`, by Newton steps from `at`.
pub(super) fn settle<const N: usize>(
    f: &System<N>,
    at: [f64; N],
    dir: &[f64; N],
) -> Option<[f64; N]> {
    let mut y = at;
    let mut last = f64::INFINITY;
    // The iterate the equations are met best at, and how well.
    let mut best: Option<(f64, [f64; N])> = None;
    for k in 0..16 {
        let (a, b) = bordered(f, &y, &at, dir)?;
        let miss = b[..N - 1].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if best.is_none_or(|b| miss < b.0) {
            best = Some((miss, y));
        }
        let d = solve(a, b)?;
        for k in 0..N {
            y[k] += d[k];
        }
        let size = norm(&d) / (1.0 + norm(&y));
        // Settled once the steps reach the rounding of the equations, where they stop falling.
        if size <= 1e-14 || (k >= 3 && size <= 1e-9 && size >= 0.5 * last) {
            let (r, _) = f(&y)?;
            return r.iter().all(|v| v.is_finite()).then_some(y);
        }
        last = size;
    }
    // Near a singular point of the equations the steps wander within the equations' rounding,
    // grown by the system's condition, along the direction the solutions barely move the
    // sheet's point: the iterate that meets them best, to their rounding, is the point.
    best.filter(|b| b.0 <= 1e-11).map(|b| b.1)
}

/// The unit direction along `f`'s curve at `y`, on the side of `prev`.
pub(super) fn tangent<const N: usize>(
    f: &System<N>,
    y: &[f64; N],
    prev: &[f64; N],
) -> Option<[f64; N]> {
    let (_, j) = f(y)?;
    let mut a = [[0.0; N]; N];
    a[..(N - 1)].copy_from_slice(&j[..(N - 1)]);
    a[N - 1] = *prev;
    let mut b = [0.0; N];
    b[N - 1] = 1.0;
    let t = solve(a, b)?;
    let n = norm(&t);
    (n > 0.0).then(|| t.map(|v| v / n))
}

/// The rounding the sheet's jets carry in their second derivatives, as a multiple of machine
/// rounding: some six hundred times, measured where the places are near unit size.
pub(super) const JETS: f64 = 1e3;

/// Whether a curve followed by [`follow`] goes on past a point.
pub(super) enum Step {
    On,
    Stop,
}

/// The points of `f`'s curve from `start`, leaving along `dir`, by steps of at most `h` along it
/// (E. L. Allgower and K. Georg, *Introduction to Numerical Continuation Methods*, ch. 2: an Euler
/// predictor and Newton's corrector on the plane square to the step), until `stop` says to stop
/// at a point or the curve has run `limit` steps. `None` where a step cannot be made.
pub(super) fn follow<const N: usize>(
    f: &System<N>,
    start: [f64; N],
    dir: [f64; N],
    h: f64,
    limit: usize,
    stop: &mut dyn FnMut(&[f64; N]) -> Step,
) -> Option<Vec<[f64; N]>> {
    let mut pts = vec![start];
    let mut t = tangent(f, &start, &dir)?;
    let mut step = h;
    for _ in 0..limit {
        let y = *pts.last().expect("a curve has a point");
        let mut made = None;
        while step >= h * 1e-6 {
            let guess: [f64; N] = std::array::from_fn(|k| y[k] + step * t[k]);
            if let Some(next) = settle(f, guess, &t)
                && let Some(nt) = tangent(f, &next, &t)
            {
                let moved: [f64; N] = std::array::from_fn(|k| next[k] - y[k]);
                let turn: f64 = (0..N).map(|k| nt[k] * t[k]).sum();
                if norm(&moved) <= 2.0 * step && turn >= 0.98 {
                    made = Some((next, nt));
                    break;
                }
            }
            step *= 0.5;
        }
        let (next, nt) = made?;
        pts.push(next);
        t = nt;
        step = (step * 1.5).min(h);
        if matches!(stop(&next), Step::Stop) {
            return Some(pts);
        }
    }
    None
}

impl<'m, 'c, 'a> Sheet<'m, 'c, 'a> {
    pub(super) fn new(map: &'m CharMap<'c, 'a>) -> Sheet<'m, 'c, 'a> {
        let (lo, hi) = map.bounds();
        Sheet {
            map,
            lo,
            len: hi - lo,
        }
    }

    fn local(&self, q: Vec2) -> Option<Local> {
        let (p, n) = self.map.sheet_jet(q)?;
        Some(Local { p, n })
    }

    /// The plane's point at the scaled coordinates `z`.
    pub(super) fn at(&self, z: [f64; 2]) -> Vec2 {
        Vec2::new(self.lo.x + self.len.x * z[0], self.lo.y + self.len.y * z[1])
    }

    /// The scaled coordinates of the plane's point `q`.
    pub(super) fn scaled(&self, q: Vec2) -> [f64; 2] {
        [
            (q.x - self.lo.x) / self.len.x,
            (q.y - self.lo.y) / self.len.y,
        ]
    }

    /// The sheet's point at `q` and its derivatives along the scaled coordinates.
    pub(super) fn d1(&self, q: Vec2) -> Option<(Point3, Vec3, Vec3)> {
        let l = self.local(q)?;
        Some((l.p.value(), l.p.d1(0) * self.len.x, l.p.d1(1) * self.len.y))
    }

    /// The cusp function `(P_τ × P_x)·n` near `q`, a jet good to the second order, and the
    /// kernel of the sheet's derivative there, `(P_x·P_x, −P_τ·P_x)` or its like, good to the
    /// second order too: along it the sheet stands still where it folds.
    fn fold(&self, q: Vec2) -> Option<(Jet, (Jet, Jet))> {
        let l = self.local(q)?;
        let (pt, px) = (l.p.diff(0), l.p.diff(1));
        let c = pt.cross(px).dot(l.n);
        // In the scaled coordinates, from the larger of the two derivatives.
        let (sx, sy) = (self.len.x, self.len.y);
        let (pt, px) = (pt.times(sx), px.times(sy));
        // `(P_x·P_x, −P_τ·P_x)` vanishes where `P_x` does, and `(−P_τ·P_x, P_τ·P_τ)` where `P_τ`
        // does; where the sheet folds `P_τ = λ·P_x` and the second is `−λ` times the first. So
        // the first less the second times the cosine between them is `(1 + |λ|)` times the first
        // there: one way along the kernel all along the fold.
        let (a, b) = (px.dot(px), pt.dot(pt));
        let m = pt.dot(px);
        let cos = m / (a * b).sqrt();
        let k = (a + m * cos, -m - b * cos);
        Some((c, k))
    }

    /// The cusp function at `q` and its gradient along the scaled coordinates.
    pub(super) fn cusp(&self, q: Vec2) -> Option<(f64, [f64; 2])> {
        let (c, _) = self.fold(q)?;
        let g = c.grad();
        Some((c.value(), [g[0] * self.len.x, g[1] * self.len.y]))
    }

    /// The cusp function and its rate along the kernel at `q`, which vanish together at a
    /// swallowtail point, with their Jacobian along the scaled coordinates.
    pub(super) fn tail(&self, q: Vec2) -> Option<([f64; 2], [[f64; 2]; 2])> {
        let (c, (k0, k1)) = self.fold(q)?;
        let (cs, ct) = (c.diff(0) * self.len.x, c.diff(1) * self.len.y);
        let kk = cs * k0 + ct * k1;
        let (gc, gk) = (c.grad(), kk.grad());
        let (sx, sy) = (self.len.x, self.len.y);
        Some((
            [c.value(), kk.value()],
            [[gc[0] * sx, gc[1] * sy], [gk[0] * sx, gk[1] * sy]],
        ))
    }

    /// The rate along the kernel at `q`, as [`Sheet::tail`] gives it, and how far that reading may
    /// stand off its true value: the rounding of the two terms it is the sum of, at [`JETS`] times
    /// machine rounding each, and its change over the distance `q` stands off the fold, the cusp
    /// function's value over its gradient.
    pub(super) fn tail_read(&self, q: Vec2) -> Option<(f64, f64)> {
        let (c, (k0, k1)) = self.fold(q)?;
        let (cs, ct) = (c.diff(0) * self.len.x, c.diff(1) * self.len.y);
        let kk = cs * k0 + ct * k1;
        let terms = (cs.value() * k0.value()).abs() + (ct.value() * k1.value()).abs();
        let (gc, gk) = (c.grad(), kk.grad());
        let (sx, sy) = (self.len.x, self.len.y);
        let gc = (gc[0] * sx).hypot(gc[1] * sy);
        let gk = (gk[0] * sx).hypot(gk[1] * sy);
        let off = if gc > 0.0 {
            c.value().abs() / gc
        } else {
            f64::INFINITY
        };
        Some((kk.value(), JETS * f64::EPSILON * terms + gk * off))
    }

    /// The kernel direction at `q`, in the scaled coordinates, unit.
    pub(super) fn kernel(&self, q: Vec2) -> Option<[f64; 2]> {
        let (_, (k0, k1)) = self.fold(q)?;
        let (a, b) = (k0.value(), k1.value());
        let n = a.hypot(b);
        (n > 0.0).then(|| [a / n, b / n])
    }

    /// The places along the line `τ = tau` where the cusp function changes sign: bisected
    /// between `n` steps along the plane's `x`, then settled by Newton steps.
    pub(super) fn roots_along(&self, tau: f64, n: usize) -> Vec<f64> {
        let f = |x: f64| self.cusp(Vec2::new(tau, x)).map(|c| c.0);
        let xs: Vec<f64> = (0..=n)
            .map(|i| self.lo.y + self.len.y * i as f64 / n as f64)
            .collect();
        let vals: Vec<Option<f64>> = xs.iter().map(|&x| f(x)).collect();
        let mut out = Vec::new();
        for i in 0..n {
            let (Some(a), Some(b)) = (vals[i], vals[i + 1]) else {
                continue;
            };
            if (a >= 0.0) == (b >= 0.0) {
                continue;
            }
            let (mut lo, mut hi, pos) = (xs[i], xs[i + 1], a >= 0.0);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                match f(mid) {
                    Some(v) if (v >= 0.0) == pos => lo = mid,
                    Some(_) => hi = mid,
                    None => break,
                }
            }
            out.push(0.5 * (lo + hi));
        }
        out
    }
}

/// The swallowtail at `q`, near which the cusp function's rate along the kernel changes sign:
/// the place where both vanish, by Newton steps.
pub(super) fn swallowtail(sheet: &Sheet, q: Vec2) -> Option<Vec2> {
    let mut z = sheet.scaled(q);
    for _ in 0..30 {
        let (r, j) = sheet.tail(sheet.at(z))?;
        let d = solve(j, [-r[0], -r[1]])?;
        z = [z[0] + d[0], z[1] + d[1]];
        if d[0].hypot(d[1]) <= 1e-15 {
            return Some(sheet.at(z));
        }
    }
    None
}

/// The double curve's equations in its blown-up unknowns `(m, θ, ε)`, scaled: the places
/// `a, b = m ± ε·(cos θ, sin θ)` of the plane where the sheet has one point,
/// `(P(a) − P(b))/(2ε) = 0`, which stay regular as `ε` falls to zero at a swallowtail.
pub(super) fn double<'s>(sheet: &'s Sheet) -> impl Fn(&[f64; 4]) -> Values<4> + 's {
    move |y: &[f64; 4]| {
        let (m, th, e) = ([y[0], y[1]], y[2], y[3]);
        let (s, c) = th.sin_cos();
        if e.abs() < 1e-4 {
            return double_near(sheet, m, th, e);
        }
        let a = sheet.at([m[0] + e * c, m[1] + e * s]);
        let b = sheet.at([m[0] - e * c, m[1] - e * s]);
        let (pa, ta, xa) = sheet.d1(a)?;
        let (pb, tb, xb) = sheet.d1(b)?;
        if e.abs() <= 1e-300 {
            return None;
        }
        let r = (pa - pb) / (2.0 * e);
        let dm0 = (ta - tb) / (2.0 * e);
        let dm1 = (xa - xb) / (2.0 * e);
        let dth = ((ta + tb) * (-s) + (xa + xb) * c) * 0.5;
        let de = (((ta + tb) * c + (xa + xb) * s) * 0.5 - r) / e;
        let row = |k: usize| {
            let g = |v: Vec3| [v.x, v.y, v.z][k];
            [g(dm0), g(dm1), g(dth), g(de)]
        };
        Some((vec![r.x, r.y, r.z], vec![row(0), row(1), row(2)]))
    }
}

/// [`double`]'s equations where `ε` is small, from the sheet's jet at `m`: `(P(m + εu) − P(m −
/// εu))/(2ε) = D¹P·u + ε²/6·D³P·u³`, good to `ε⁴`, which the difference loses to rounding there.
/// Its Jacobian leaves out the terms in `ε²` of the derivatives along `m`, which the jet does not
/// carry.
fn double_near(sheet: &Sheet, m: [f64; 2], th: f64, e: f64) -> Values<4> {
    let l = sheet.local(sheet.at(m))?;
    let d = |o: [u8; 3]| Vec3::new(l.p.x.d(o), l.p.y.d(o), l.p.z.d(o));
    let (lt, lx) = (sheet.len.x, sheet.len.y);
    let (s, c) = th.sin_cos();
    // Derivatives along the scaled coordinates.
    let (u, du) = ([c * lt, s * lx], [-s * lt, c * lx]);
    let d1 = |v: [f64; 2]| d([1, 0, 0]) * v[0] + d([0, 1, 0]) * v[1];
    let d2 = |v: [f64; 2], w: [f64; 2]| {
        d([2, 0, 0]) * (v[0] * w[0])
            + d([1, 1, 0]) * (v[0] * w[1] + v[1] * w[0])
            + d([0, 2, 0]) * (v[1] * w[1])
    };
    let d3 = |v: [f64; 2], w: [f64; 2]| {
        // D³P·v·v·w.
        d([3, 0, 0]) * (v[0] * v[0] * w[0])
            + d([2, 1, 0]) * (v[0] * v[0] * w[1] + 2.0 * v[0] * v[1] * w[0])
            + d([1, 2, 0]) * (v[1] * v[1] * w[0] + 2.0 * v[0] * v[1] * w[1])
            + d([0, 3, 0]) * (v[1] * v[1] * w[1])
    };
    let r = d1(u) + d3(u, u) * (e * e / 6.0);
    let dm0 = d2(u, [lt, 0.0]);
    let dm1 = d2(u, [0.0, lx]);
    let dth = d1(du) + d3(u, du) * (e * e / 2.0);
    let de = d3(u, u) * (e / 3.0);
    let row = |k: usize| {
        let g = |v: Vec3| [v.x, v.y, v.z][k];
        [g(dm0), g(dm1), g(dth), g(de)]
    };
    Some((vec![r.x, r.y, r.z], vec![row(0), row(1), row(2)]))
}

/// The places `a` and `b` of the double curve's unknowns `y`.
pub(super) fn ends_of(sheet: &Sheet, y: &[f64; 4]) -> (Vec2, Vec2) {
    let (s, c) = y[2].sin_cos();
    (
        sheet.at([y[0] + y[3] * c, y[1] + y[3] * s]),
        sheet.at([y[0] - y[3] * c, y[1] - y[3] * s]),
    )
}

/// The signed distance of the body point `p` from the plane, cylinder, cone, sphere or torus `s`,
/// a jet: positive on the side its normal points to.
fn level(s: &Surface, p: Jet3) -> Option<Jet> {
    let local = |f: &crate::math::Frame| {
        let d = p - Jet3::constant(f.origin);
        let c = Jet3::constant;
        (d.dot(c(f.x)), d.dot(c(f.y)), d.dot(c(f.z)))
    };
    let (l, flip) = match s {
        Surface::Plane(s) => (local(&s.frame).2, false),
        Surface::Cylinder(s) => {
            let (a, b, _) = local(&s.frame);
            ((a * a + b * b).sqrt() + -s.radius, false)
        }
        Surface::Cone(s) => {
            let (a, b, c) = local(&s.frame);
            let (sa, ca) = s.half_angle.sin_cos();
            (((a * a + b * b).sqrt() + -s.radius) * ca - c * sa, false)
        }
        Surface::Sphere(s) => {
            let (a, b, c) = local(&s.frame);
            ((a * a + b * b + c * c).sqrt() + -s.radius, false)
        }
        Surface::Torus(s) => {
            let (a, b, c) = local(&s.frame);
            let rho = (a * a + b * b).sqrt() + -s.major;
            ((rho * rho + c * c).sqrt() + -s.minor, false)
        }
        _ => return None,
    };
    Some(if flip { -l } else { l })
}

/// Where [`cap_crossing`]'s readings hand over, in from the end line in the scaled plane. The
/// quotient loses the rounding of the places over `w²`, which at a tenth of the span is near a
/// hundred times the rounding of the places themselves; inside it the integral is read by a fixed
/// composite rule.
pub(super) const NEAR: f64 = 0.1;

/// The largest turn of the body over one panel of [`cap_crossing`]'s rule, in radians: the
/// twenty-four-point rule reads the integral over a tenth of the span of a ring turned half a radian
/// there to the rounding of its integrand (a test checks it), and a panel holds half that turn.
const TURN: f64 = 0.25;

/// The sheet's crossing with the body's face at an end of the span, `pose` the pose there: where
/// the sheet meets the face off the grazing curve it is tangent to it along. Its signed distance
/// `i` from the face rises from that line `w` in as `w²`, and the crossing is where `i / w²`
/// vanishes, regular as `w` falls to zero at the cusp edge's end. In the scaled plane coordinates,
/// `end` the end's (0 or 1).
///
/// `i` and its rate across the line vanish along it, so near it `i` is a small difference of the
/// sheet's and the face's places, and `i / w²` read from it loses the rounding of those places
/// over `w²`: more than Newton's method can settle within, a little way in. There it is read by
/// Taylor's theorem with the integral remainder instead, `i / w² = ∫₀¹ (1 − t)·i_ww(w·t) dt`,
/// whose second derivatives carry no such loss, by the twenty-four-point Gauss–Legendre rule on
/// panels each holding at most [`TURN`] of the body's turn, the same panels for the value and both
/// rates.
pub(super) fn cap_crossing<'s>(
    sheet: &'s Sheet,
    pose: Transform,
    end: f64,
) -> impl Fn(&[f64; 2]) -> Values<2> + 's {
    let back = pose.inverse();
    let inward = if end >= 0.5 { 1.0 } else { -1.0 };
    let surface = sheet.map.surface_of();
    // The body's turn per unit of `w` across the band the rule reads.
    let (lt, lo) = (sheet.len.x, sheet.lo.x);
    let spin = |z0: f64| sheet.map.twist(lo + lt * z0).omega.norm() * lt;
    let rate = spin(end).max(spin(end - inward * NEAR));
    let rule = crate::numeric::gauss(24);
    move |z: &[f64; 2]| {
        let w = inward * (end - z[0]);
        let (lt, lx) = (sheet.len.x, sheet.len.y);
        let r = &back.r;
        let turn = |v: Jet3| {
            Jet3::new(
                v.x * r[0][0] + v.y * r[0][1] + v.z * r[0][2],
                v.x * r[1][0] + v.y * r[1][1] + v.z * r[1][2],
                v.x * r[2][0] + v.y * r[2][1] + v.z * r[2][2],
            )
        };
        let level_at = |zz: [f64; 2]| -> Option<Jet> {
            let l = sheet.local(sheet.at(zz))?;
            level(surface, turn(l.p) + Jet3::constant(back.t))
        };
        if w >= NEAR {
            let i = level_at(*z)?;
            let g = i.grad();
            let w2 = w * w;
            let gw = -inward * g[0] * lt;
            let dz0 = -inward * (gw / w2 - 2.0 * i.value() / (w2 * w));
            Some((vec![i.value() / w2], vec![[dz0, g[1] * lx / w2]]))
        } else if w > 0.0 {
            // τ − τ_end = −inward·w·lt, so `i_ww = lt²·i_ττ` and `i_www = −inward·lt³·i_τττ`.
            // With `s = w·t`, `d/dw ∫₀¹ (1 − t)·i_ww(w·t) dt = ∫₀¹ (1 − t)·t·i_www(w·t) dt`.
            let part = |t: f64| {
                let i = level_at([end - inward * w * t, z[1]])?;
                Some([
                    i.d([2, 0, 0]) * lt * lt,
                    -inward * i.d([3, 0, 0]) * lt * lt * lt,
                    i.d([2, 1, 0]) * lt * lt,
                ])
            };
            let panels = ((w * rate / TURN).ceil() as usize).max(1);
            let (mut g, mut dw, mut dx) = (0.0, 0.0, 0.0);
            for k in 0..panels {
                let (a, b) = (k as f64 / panels as f64, (k + 1) as f64 / panels as f64);
                for &(x, weight) in rule {
                    let t = 0.5 * (a + b) + 0.5 * (b - a) * x;
                    let [q, q3, qx] = part(t)?;
                    let k = 0.5 * (b - a) * weight * (1.0 - t);
                    g += k * q;
                    dw += k * t * q3;
                    dx += k * qx;
                }
            }
            Some((vec![g], vec![[-inward * dw, dx * lx]]))
        } else {
            let i = level_at([end, z[1]])?;
            let (i2, i3, i2x) = (i.d([2, 0, 0]), i.d([3, 0, 0]), i.d([2, 1, 0]));
            // τ − τ_end = −inward·w·lt.
            let g = 0.5 * i2 * lt * lt - inward * i3 * lt * lt * lt * w / 6.0;
            let dw = -inward * i3 * lt * lt * lt / 6.0;
            Some((vec![g], vec![[-inward * dw, 0.5 * i2x * lt * lt * lx]]))
        }
    }
}

/// The cusp edge's equation in the scaled plane coordinates.
pub(super) fn edge<'s>(sheet: &'s Sheet) -> impl Fn(&[f64; 2]) -> Values<2> + 's {
    move |z: &[f64; 2]| {
        let (c, g) = sheet.cusp(sheet.at(*z))?;
        Some((vec![c], vec![g]))
    }
}
