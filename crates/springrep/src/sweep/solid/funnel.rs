//! The funnel of a face under a motion: the points `(u, v, τ)` of the face's surface where it
//! grazes the boundary of the swept solid. In the body's own frame a point `p(u, v)` with normal
//! `n(u, v)` moves at `ω(τ) × p + v(τ)`, so the funnel is the zero set of
//!
//! `f(u, v, τ) = ⟨n(u, v), v(τ)⟩ + ⟨p(u, v) × n(u, v), ω(τ)⟩`,
//!
//! six products of a function of the surface's parameters and one of the motion's (B. Adsul,
//! J. Machchhar and M. Sohoni, "Local and global analysis of parametric solid sweeps", CAGD
//! 31(6), 2014, sec. 3). It is a surface in the prism `D × [τ₀, τ₁]` wherever the gradient of
//! `f` stands clear of zero, whatever shape the grazing curve takes at one instant: a torus
//! grazing along a whole meridian at one instant gives an ordinary piece of it. For a generic
//! motion the gradient never vanishes on the funnel: an instant where the grazing curve changes
//! its topology is a point where the funnel's tangent plane holds the parameters' plane, not a
//! singular one.
//!
//! A parametrization's own singular points are not the funnel's, though. At a pole of a sphere's
//! latitude and longitude every `u` is the one point, so where that point grazes for a while,
//! as it does whenever the motion keeps the sphere's center moving square to its axis, the whole
//! pole line of the prism is in the zero set and crosses the true funnel. A sphere is therefore
//! searched in two stereographic charts, one from each pole, rational and regular everywhere
//! ([`Chart::Stereo`]), where `f` is `⟨ñ, W(τ)⟩` exactly, `ñ = (2x, 2y, ±(1 − x² − y²))` a
//! multiple of the normal and `W` the velocity of the center.
//!
//! [`solve`] covers the prism by boxes, as the subdivision solvers of G. Elber's group do
//! (J. Machchhar, D. Plakhotnik and G. Elber, "Precise algebraic-based swept volumes for
//! arbitrary free-form shaped tools towards multi-axis CNC machining verification", CAD 90, 2017;
//! Mizrahi and Elber, "Topologically guaranteed bivariate solutions of under-constrained
//! multivariate piecewise polynomial systems", CAD 58, 2015). A box is set aside where a bound
//! of `f` over it clears zero. It is kept as a [`Sheet`] where a bound of one partial derivative
//! clears zero: `f` is then monotone along that parameter in the box, so the funnel there is the
//! graph of a function of the other two, over the part of their rectangle where `f` changes sign
//! between the box's two faces. Any other box is halved. One smaller than the tolerance in space
//! is a place where the gradient may vanish, which no bound here decides, and the search refuses
//! there: a singular curve would take more boxes of that size than its length over the tolerance.
//!
//! The bounds are proved: interval arithmetic with outward rounding ([`iv`]) for the motion and
//! for analytic surfaces, whose normals are closed forms, and Bernstein forms for a rational
//! B-spline patch, `W·N'` and `X × N'` with `X/W` the patch and
//! `N' = W·X_u × X_v − W_u·X × X_v − W_v·X_u × X = W³·S_u × S_v`, whose control values bound them
//! (R. T. Farouki and V. T. Rajan, "Algorithms for polynomials in Bernstein form", CAGD 5, 1988).

pub(crate) mod iv;
#[cfg(test)]
mod tests;

use self::iv::{Ad, D, D2, D3, Iv, Iv3};
use super::motion::Motion;
use crate::{
    Error, Result,
    ctx::Ctx as Run,
    geom::{Curve, NurbsSurface, Surface, bernstein::Net},
    math::{Frame, Point3, Vec2, Vec3},
    tol,
};

/// The coordinates a box of the prism is in, besides `τ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Chart {
    /// The surface's own `(u, v)`.
    Own,
    /// A sphere's stereographic chart about one pole: the point at `(x, y)` is the center plus
    /// the radius times `(2x, 2y, ±(1 − x² − y²)) / (1 + x² + y²)` in the sphere's frame, `−`
    /// for the chart about the pole at `−z`, `below`. Its origin is that pole, and the disc of
    /// radius 1 its hemisphere.
    Stereo { below: bool },
}

impl Chart {
    /// The surface's own parameters at the chart's `(x, y)`.
    pub(crate) fn uv(self, x: f64, y: f64) -> Vec2 {
        match self {
            Chart::Own => Vec2::new(x, y),
            Chart::Stereo { below } => {
                let s = 1.0 + x * x + y * y;
                let z = (1.0 - x * x - y * y) / s;
                let z = if below { -z } else { z };
                let u = if x == 0.0 && y == 0.0 {
                    0.0
                } else {
                    y.atan2(x).rem_euclid(std::f64::consts::TAU)
                };
                Vec2::new(u, z.clamp(-1.0, 1.0).asin())
            }
        }
    }
}

/// A box of the prism, in its chart, where the funnel is the graph of a function of two of the
/// coordinates: `f` is monotone along the third, `along` (0 for the first, 1 for the second, 2
/// for τ), rising with it where `rising`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sheet {
    pub chart: Chart,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub along: usize,
    pub rising: bool,
}

/// The funnel of a face over a span of the motion, as boxes of the prism: every zero of `f` in
/// the prism lies in a [`Sheet`].
#[derive(Clone, Debug, Default)]
pub(crate) struct Funnel {
    pub sheets: Vec<Sheet>,
}

/// The grazing rate `f` at one point: the normal's part of the velocity there, on the scale of
/// the surface's own normal.
pub(crate) fn rate(surface: &Surface, motion: &Motion, u: f64, v: f64, tau: f64) -> f64 {
    let tw = motion.body_twist(tau);
    surface.normal(u, v).dot(tw.at(surface.eval(u, v)))
}

/// The funnel of `surface` over the parameter box `uv` while `motion` runs over `span`, with
/// `run` polled between boxes.
pub(crate) fn solve(
    run: &Run,
    surface: &Surface,
    uv: (Vec2, Vec2),
    motion: &Motion,
    span: (f64, f64),
) -> Result<Funnel> {
    search(run, surface, uv, motion, span, None)
}

/// As [`solve`], with every sheet monotone along `along`, 0 for `u` and 1 for `v`: the funnel
/// is then the graph of that parameter over the other and τ. Where it is not, where the grazing
/// curve turns back along the other parameter, the search refuses.
pub(crate) fn solve_along(
    run: &Run,
    surface: &Surface,
    uv: (Vec2, Vec2),
    motion: &Motion,
    span: (f64, f64),
    along: usize,
) -> Result<Funnel> {
    search(run, surface, uv, motion, span, Some(along))
}

/// Whether the motion's velocity over `span` has the bounds a search needs: not where it runs
/// along a path.
pub(crate) fn bounded(motion: &Motion, span: (f64, f64)) -> bool {
    twist(motion, D::var(span.0, span.1)).is_some()
}

/// The surface as a rational B-spline surface with its own parameters over `uv`, where it is an
/// extrusion of a spline curve: the curve's net along `u`, and along `v` the line of degree one
/// from `v₀` to `v₁`.
pub(crate) fn spline_form(surface: &Surface, uv: (Vec2, Vec2)) -> Option<NurbsSurface> {
    let Surface::Extrusion(e) = surface else {
        return None;
    };
    let (degree, knots, ctrl, weights): (usize, Vec<f64>, Vec<Point3>, Option<Vec<f64>>) =
        match &e.curve {
            Curve::Nurbs(n) => (
                n.degree(),
                n.knots().to_vec(),
                n.control_points().to_vec(),
                n.weights().map(<[f64]>::to_vec),
            ),
            Curve::BSpline(b) if !b.is_periodic() => (
                b.degree(),
                b.knots().to_vec(),
                b.control_points().to_vec(),
                None,
            ),
            _ => return None,
        };
    let (v0, v1) = (uv.0.y, uv.1.y);
    if v0 >= v1 {
        return None;
    }
    let n = ctrl.len();
    // Row-major along `u`, the `v` index running fastest.
    let net: Vec<Point3> = ctrl
        .iter()
        .flat_map(|&p| [p + e.dir * v0, p + e.dir * v1])
        .collect();
    let weights = weights.map(|w| w.iter().flat_map(|&x| [x, x]).collect());
    NurbsSurface::new(
        (degree, 1),
        (knots, vec![v0, v0, v1, v1]),
        (n, 2),
        net,
        weights,
    )
    .ok()
}

fn search(
    run: &Run,
    surface: &Surface,
    uv: (Vec2, Vec2),
    motion: &Motion,
    span: (f64, f64),
    prefer: Option<usize>,
) -> Result<Funnel> {
    if twist(motion, D::var(span.0, span.1)).is_none() {
        return Err(Error::Unsupported(
            "a funnel of a motion along a path, whose velocity has no bound here".into(),
        ));
    }
    let spline;
    let surface = match spline_form(surface, uv) {
        Some(s) => {
            spline = Surface::Nurbs(Box::new(s));
            &spline
        }
        None => surface,
    };
    let mut stack: Vec<Cell> = match surface {
        Surface::Plane(_) | Surface::Cylinder(_) | Surface::Cone(_) | Surface::Torus(_) => {
            vec![Cell {
                chart: Chart::Own,
                lo: [uv.0.x, uv.0.y, span.0],
                hi: [uv.1.x, uv.1.y, span.1],
                nets: None,
            }]
        }
        // Each chart's square holds its hemisphere, the disc of radius 1, and some of the other.
        Surface::Sphere(_) => [false, true]
            .map(|below| Cell {
                chart: Chart::Stereo { below },
                lo: [-1.0, -1.0, span.0],
                hi: [1.0, 1.0, span.1],
                nets: None,
            })
            .into(),
        Surface::Nurbs(ns) => {
            let mut cells = Vec::new();
            for bz in ns.beziers() {
                if bz.hi.x <= uv.0.x || bz.lo.x >= uv.1.x || bz.hi.y <= uv.0.y || bz.lo.y >= uv.1.y
                {
                    continue;
                }
                let Some(nets) = Nets::of(bz) else {
                    return Err(Error::Unsupported(
                        "a funnel of a spline face whose weights are not all positive".into(),
                    ));
                };
                cells.push(Cell {
                    chart: Chart::Own,
                    lo: [bz.lo.x, bz.lo.y, span.0],
                    hi: [bz.hi.x, bz.hi.y, span.1],
                    nets: Some(Box::new(nets)),
                });
            }
            cells
        }
        _ => {
            return Err(Error::Unsupported(format!(
                "a funnel of a {} face",
                surface.kind()
            )));
        }
    };
    let mut out = Funnel::default();
    while let Some(cell) = stack.pop() {
        run.poll()?;
        let b = cell.bounds(surface, motion);
        if !b.g.holds_zero() {
            continue;
        }
        let width = cell.width();
        let best = (0..3)
            .filter(|&k| prefer.is_none_or(|p| p == k) && !b.grad[k].holds_zero())
            .max_by(|&i, &j| (b.grad[i].mig() * width[i]).total_cmp(&(b.grad[j].mig() * width[j])));
        if let Some(along) = best {
            out.sheets.push(Sheet {
                chart: cell.chart,
                lo: cell.lo,
                hi: cell.hi,
                along,
                rising: b.grad[along].lo > 0.0,
            });
            continue;
        }
        let k = (0..3)
            .max_by(|&i, &j| b.size[i].total_cmp(&b.size[j]))
            .unwrap_or(2);
        if b.size[k] < tol::LINEAR {
            let m = cell.mid();
            let at = cell.chart.uv(m[0], m[1]);
            return Err(Error::Unsupported(format!(
                "a funnel that may be singular at ({:.6}, {:.6}) at {:.6} of the motion",
                at.x, at.y, m[2]
            )));
        }
        for half in cell.halves(k) {
            let own = half.chart == Chart::Own;
            if own && k < 2 && (half.hi[k] <= uv_lo(uv, k) || half.lo[k] >= uv_hi(uv, k)) {
                continue;
            }
            stack.push(half);
        }
    }
    Ok(out)
}

fn uv_lo(uv: (Vec2, Vec2), k: usize) -> f64 {
    if k == 0 { uv.0.x } else { uv.0.y }
}

fn uv_hi(uv: (Vec2, Vec2), k: usize) -> f64 {
    if k == 0 { uv.1.x } else { uv.1.y }
}

/// A box of the prism being searched, with the Bernstein forms over it of a spline patch.
struct Cell {
    chart: Chart,
    lo: [f64; 3],
    hi: [f64; 3],
    nets: Option<Box<Nets>>,
}

/// Bounds over a box: of `f`, of its partial derivatives along u, v and τ, and the box's rough
/// extent in space along each, which chooses where to halve it and when to stop.
struct Bounds {
    g: Iv,
    grad: [Iv; 3],
    size: [f64; 3],
}

impl Cell {
    fn width(&self) -> [f64; 3] {
        std::array::from_fn(|k| self.hi[k] - self.lo[k])
    }

    fn mid(&self) -> [f64; 3] {
        std::array::from_fn(|k| 0.5 * (self.lo[k] + self.hi[k]))
    }

    fn halves(self, k: usize) -> [Cell; 2] {
        let m = 0.5 * (self.lo[k] + self.hi[k]);
        let (mut hi0, mut lo1) = (self.hi, self.lo);
        hi0[k] = m;
        lo1[k] = m;
        let (n0, n1) = match (&self.nets, k) {
            (Some(n), 0 | 1) => {
                let [a, b] = n.halves(k == 0);
                (Some(Box::new(a)), Some(Box::new(b)))
            }
            (n, _) => (n.clone(), n.clone()),
        };
        [
            Cell {
                chart: self.chart,
                lo: self.lo,
                hi: hi0,
                nets: n0,
            },
            Cell {
                chart: self.chart,
                lo: lo1,
                hi: self.hi,
                nets: n1,
            },
        ]
    }

    fn bounds(&self, surface: &Surface, motion: &Motion) -> Bounds {
        let w = self.width();
        let tw = twist(motion, D::var(self.lo[2], self.hi[2])).expect("checked in solve");
        match (&self.nets, self.chart, surface) {
            (Some(nets), _, _) => nets.bounds(surface, motion, self, &tw),
            (None, Chart::Stereo { below }, Surface::Sphere(s)) => stereo(
                s,
                below,
                self,
                &tw,
                &twist(motion, D::var(self.mid()[2], self.mid()[2])).expect("checked in solve"),
            ),
            _ => {
                let m = self.mid();
                let center = surface.eval(m[0], m[1]);
                let whole = Patch::of(
                    surface,
                    Iv::new(self.lo[0], self.hi[0]),
                    Iv::new(self.lo[1], self.hi[1]),
                );
                let at_mid = Patch::of(surface, Iv::point(m[0]), Iv::point(m[1]));
                let tw_mid = twist(motion, D::var(m[2], m[2])).expect("checked in solve");
                let (g, grad, speed) = whole.rates(center, &tw);
                let (g0, _, _) = at_mid.rates(center, &tw_mid);
                // The centered form: the value at the middle and the gradient over the box.
                let centered = (0..3).fold(g0, |s, k| {
                    s.add(grad[k].scale(0.5 * w[k]).mul(Iv::new(-1.0, 1.0)))
                });
                let g = g.meet(centered).unwrap_or(centered);
                Bounds {
                    g,
                    grad,
                    size: [whole.pu.mag() * w[0], whole.pv.mag() * w[1], speed * w[2]],
                }
            }
        }
    }
}

/// Bounds over a box of a sphere's stereographic chart. About the center the moment of the
/// normal vanishes, `(p − c) × ñ = 0`, so `f = 2x·Wₓ + 2y·W_y ± (1 − x² − y²)·W_z` with `W` the
/// center's velocity in the sphere's frame; `tw` is the twist over the box's span and `tw_mid`
/// at its middle instant.
fn stereo(
    s: &crate::geom::Sphere,
    below: bool,
    cell: &Cell,
    tw: &(D3, D3),
    tw_mid: &(D3, D3),
) -> Bounds {
    let f = &s.frame;
    let w = cell.width();
    let sign = if below { -1.0 } else { 1.0 };
    let along = |(omega, vel): &(D3, D3)| -> [D; 3] {
        let wv = vel.add(omega.cross(D3::constant(f.origin)));
        [f.x, f.y, f.z].map(|e| {
            wv.0[0]
                .scale(e.x)
                .add(wv.0[1].scale(e.y))
                .add(wv.0[2].scale(e.z))
        })
    };
    let value = |x: Iv, y: Iv, c: &[Iv; 3]| -> Iv {
        let zz = Iv::point(1.0).sub(x.sqr()).sub(y.sqr()).scale(sign);
        x.scale(2.0)
            .mul(c[0])
            .add(y.scale(2.0).mul(c[1]))
            .add(zz.mul(c[2]))
    };
    let (x, y) = (
        Iv::new(cell.lo[0], cell.hi[0]),
        Iv::new(cell.lo[1], cell.hi[1]),
    );
    let c = along(tw);
    let (cv, cd) = (c.map(|d| d.v), c.map(|d| d.d));
    let gx = cv[0].scale(2.0).sub(x.scale(2.0 * sign).mul(cv[2]));
    let gy = cv[1].scale(2.0).sub(y.scale(2.0 * sign).mul(cv[2]));
    let gt = value(x, y, &cd);
    let grad = [gx, gy, gt];
    let m = cell.mid();
    let g0 = value(
        Iv::point(m[0]),
        Iv::point(m[1]),
        &along(tw_mid).map(|d| d.v),
    );
    let centered = (0..3).fold(g0, |s, k| {
        s.add(grad[k].mul(Iv::new(-0.5 * w[k], 0.5 * w[k])))
    });
    let g = value(x, y, &cv).meet(centered).unwrap_or(centered);
    // A point of the chart moves by at most twice the radius per unit of `x` or `y`.
    let speed = Iv3(cv).mag() + tw.0.value().mag() * s.radius;
    Bounds {
        g,
        grad,
        size: [2.0 * s.radius * w[0], 2.0 * s.radius * w[1], speed * w[2]],
    }
}

/// An analytic surface over a box of its parameters: the point, the unit normal, and their
/// derivatives along u and v, each bounded.
struct Patch {
    p: Iv3,
    pu: Iv3,
    pv: Iv3,
    n: Iv3,
    nu: Iv3,
    nv: Iv3,
}

fn radial(f: &Frame, cu: Iv, su: Iv) -> Iv3 {
    Iv3::along(f.x, cu).add(Iv3::along(f.y, su))
}

impl Patch {
    fn of(surface: &Surface, u: Iv, v: Iv) -> Patch {
        let one = Iv::point(1.0);
        let (cu, su) = (u.cos(), u.sin());
        match surface {
            Surface::Plane(s) => {
                let f = &s.frame;
                Patch {
                    p: Iv3::point(f.origin)
                        .add(Iv3::along(f.x, u))
                        .add(Iv3::along(f.y, v)),
                    pu: Iv3::along(f.x, one),
                    pv: Iv3::along(f.y, one),
                    n: Iv3::along(f.z, one),
                    nu: Iv3::ZERO,
                    nv: Iv3::ZERO,
                }
            }
            Surface::Cylinder(s) => {
                let f = &s.frame;
                let (rad, drad) = (radial(f, cu, su), radial(f, su.neg(), cu));
                Patch {
                    p: Iv3::point(f.origin)
                        .add(rad.scale(Iv::point(s.radius)))
                        .add(Iv3::along(f.z, v)),
                    pu: drad.scale(Iv::point(s.radius)),
                    pv: Iv3::along(f.z, one),
                    n: rad,
                    nu: drad,
                    nv: Iv3::ZERO,
                }
            }
            Surface::Cone(s) => {
                let f = &s.frame;
                let (sa, ca) = s.half_angle.sin_cos();
                let (rad, drad) = (radial(f, cu, su), radial(f, su.neg(), cu));
                let r = Iv::point(s.radius).add(v.scale(sa));
                Patch {
                    p: Iv3::point(f.origin)
                        .add(rad.scale(r))
                        .add(Iv3::along(f.z, v.scale(ca))),
                    pu: drad.scale(r),
                    pv: rad.scale(Iv::point(sa)).add(Iv3::along(f.z, Iv::point(ca))),
                    n: rad.scale(Iv::point(ca)).sub(Iv3::along(f.z, Iv::point(sa))),
                    nu: drad.scale(Iv::point(ca)),
                    nv: Iv3::ZERO,
                }
            }
            Surface::Torus(s) => {
                let f = &s.frame;
                let (cv, sv) = (v.cos(), v.sin());
                let (rad, drad) = (radial(f, cu, su), radial(f, su.neg(), cu));
                let n = rad.scale(cv).add(Iv3::along(f.z, sv));
                let nu = drad.scale(cv);
                let nv = rad.scale(sv.neg()).add(Iv3::along(f.z, cv));
                let ring = Iv::point(s.major).add(cv.scale(s.minor));
                Patch {
                    p: Iv3::point(f.origin)
                        .add(rad.scale(ring))
                        .add(Iv3::along(f.z, sv.scale(s.minor))),
                    pu: drad.scale(ring),
                    pv: nv.scale(Iv::point(s.minor)),
                    n,
                    nu,
                    nv,
                }
            }
            _ => unreachable!("solve takes only these kinds"),
        }
    }

    /// Bounds of `f` and its gradient over the patch and the twist's span, about `center`, and
    /// of the speed of the patch's points.
    fn rates(&self, center: Point3, tw: &(D3, D3)) -> (Iv, [Iv; 3], f64) {
        let (omega, vel) = tw;
        // The velocity field about the center: `ω × (p − c) + (v + ω × c)`.
        let vc = vel.add(omega.cross(D3::constant(center)));
        let q = self.p.sub(Iv3::point(center));
        let b = q.cross(self.n);
        let bu = self.pu.cross(self.n).add(q.cross(self.nu));
        let bv = self.pv.cross(self.n).add(q.cross(self.nv));
        let (o, ov) = (omega.value(), vc.value());
        let (od, ovd) = (omega.rate(), vc.rate());
        let g = self.n.dot(ov).add(b.dot(o));
        let gu = self.nu.dot(ov).add(bu.dot(o));
        let gv = self.nv.dot(ov).add(bv.dot(o));
        let gt = self.n.dot(ovd).add(b.dot(od));
        let speed = o.mag() * q.mag() + ov.mag();
        (g, [gu, gv, gt], speed)
    }
}

/// A rational Bézier patch's six polynomials, `W·N'` and `X × N'` with `X` about `center`, in
/// Bernstein form over the box they are cut to.
#[derive(Clone)]
struct Nets {
    a: [Net; 3],
    b: [Net; 3],
    center: Point3,
}

fn times3(s: &Net, v: &[Net; 3]) -> [Net; 3] {
    v.each_ref().map(|n| s.times(n))
}

fn cross_nets(a: &[Net; 3], b: &[Net; 3]) -> [Net; 3] {
    [
        a[1].times(&b[2]).minus(&a[2].times(&b[1])),
        a[2].times(&b[0]).minus(&a[0].times(&b[2])),
        a[0].times(&b[1]).minus(&a[1].times(&b[0])),
    ]
}

fn minus3(a: &[Net; 3], b: &[Net; 3]) -> [Net; 3] {
    std::array::from_fn(|k| a[k].minus(&b[k]))
}

/// The greatest magnitude of a polynomial's control values.
fn mag(n: &Net) -> f64 {
    let (lo, hi) = n.range();
    lo.abs().max(hi.abs())
}

/// The greatest magnitude of a polynomial's derivative's control values, on its own unit square.
fn mag_d(n: &Net, across_u: bool) -> f64 {
    let (lo, hi) = n.derivative_range(across_u);
    lo.abs().max(hi.abs())
}

impl Nets {
    fn of(bz: &crate::geom::Bezier) -> Option<Nets> {
        let (rows, cols) = bz.shape();
        let pts = bz.points();
        let net = |f: &dyn Fn(&[f64; 4]) -> f64| Net {
            rows,
            cols,
            c: pts.iter().map(f).collect(),
        };
        let w = net(&|h| h[3]);
        if w.range().0 <= 0.0 {
            return None;
        }
        let bb = bz.bbox();
        let center = (bb.min + bb.max) * 0.5;
        let x: [Net; 3] = std::array::from_fn(|k| net(&|h| h[k] - center[k] * h[3]));
        let xu = x.each_ref().map(|n| n.derivative(true));
        let xv = x.each_ref().map(|n| n.derivative(false));
        let (wu, wv) = (w.derivative(true), w.derivative(false));
        let n = minus3(
            &minus3(
                &times3(&w, &cross_nets(&xu, &xv)),
                &times3(&wu, &cross_nets(&x, &xv)),
            ),
            &times3(&wv, &cross_nets(&xu, &x)),
        );
        Some(Nets {
            a: times3(&w, &n),
            b: cross_nets(&x, &n),
            center,
        })
    }

    fn halves(&self, across_u: bool) -> [Nets; 2] {
        let a = self.a.each_ref().map(|n| n.halves(across_u));
        let b = self.b.each_ref().map(|n| n.halves(across_u));
        std::array::from_fn(|h| Nets {
            a: std::array::from_fn(|k| a[k][h].clone()),
            b: std::array::from_fn(|k| b[k][h].clone()),
            center: self.center,
        })
    }

    /// Bounds over the cell: `Σ aₖ·Vₖ + bₖ·Ωₖ` is the polynomial with the twist's middles for
    /// `Vₖ` and `Ωₖ`, whose control values bound it, give or take each `aₖ` or `bₖ` times its
    /// twist's half width.
    fn bounds(&self, surface: &Surface, motion: &Motion, cell: &Cell, tw: &(D3, D3)) -> Bounds {
        let w = cell.width();
        let (omega, vel) = tw;
        let vc = vel.add(omega.cross(D3::constant(self.center)));
        let twv: [Iv; 6] = [
            vc.0[0].v,
            vc.0[1].v,
            vc.0[2].v,
            omega.0[0].v,
            omega.0[1].v,
            omega.0[2].v,
        ];
        let twd: [Iv; 6] = [
            vc.0[0].d,
            vc.0[1].d,
            vc.0[2].d,
            omega.0[0].d,
            omega.0[1].d,
            omega.0[2].d,
        ];
        let nets: [&Net; 6] = [
            &self.a[0], &self.a[1], &self.a[2], &self.b[0], &self.b[1], &self.b[2],
        ];
        let sum = |k: &[Iv; 6]| -> Net {
            let mut s = nets[0].scaled(k[0].mid());
            for i in 1..6 {
                s = s.plus(&nets[i].scaled(k[i].mid()));
            }
            s
        };
        // What rounding in building the polynomials and in these sums can move a value by: each
        // control value is a sum of products of the patch's, as many as there are control values.
        let terms = nets[0].c.len() as f64;
        let noise = |k: &[Iv; 6], m: &dyn Fn(&Net) -> f64| -> f64 {
            (0..6).map(|i| m(nets[i]) * k[i].mag()).sum::<f64>() * 8.0 * terms * f64::EPSILON
        };
        let spread = |k: &[Iv; 6], m: &dyn Fn(&Net) -> f64| -> f64 {
            (0..6).map(|i| m(nets[i]) * k[i].rad()).sum::<f64>()
        };
        let range = |(lo, hi): (f64, f64), scale: f64| Iv::new(lo * scale, hi * scale);
        let gm = sum(&twv);
        let g = range(gm.range(), 1.0).spread(spread(&twv, &mag) + noise(&twv, &mag));
        let gu = range(gm.derivative_range(true), 1.0 / w[0])
            .spread((spread(&twv, &|n| mag_d(n, true)) + noise(&twv, &|n| mag_d(n, true))) / w[0]);
        let gv = range(gm.derivative_range(false), 1.0 / w[1]).spread(
            (spread(&twv, &|n| mag_d(n, false)) + noise(&twv, &|n| mag_d(n, false))) / w[1],
        );
        let gd = sum(&twd);
        let gt = range(gd.range(), 1.0).spread(spread(&twd, &mag) + noise(&twd, &mag));
        // The extents, read at the middle: they steer the search and stop it, not decide.
        let m = cell.mid();
        let (p, su, sv) = surface.d1(m[0], m[1]);
        let tw_mid = motion.body_twist(m[2]);
        Bounds {
            g,
            grad: [gu, gv, gt],
            size: [
                su.norm() * w[0],
                sv.norm() * w[1],
                tw_mid.at(p).norm() * w[2],
            ],
        }
    }
}

/// A rigid move with entries bounded with their derivatives: `x ↦ r·x + t`.
struct Pose<T> {
    r: [[T; 3]; 3],
    t: [T; 3],
}

fn add3<T: Ad>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    std::array::from_fn(|k| a[k].add(b[k]))
}

fn sub3<T: Ad>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    std::array::from_fn(|k| a[k].sub(b[k]))
}

fn cross3<T: Ad>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

fn along3<T: Ad>(v: Vec3, k: T) -> [T; 3] {
    [k.scale(v.x), k.scale(v.y), k.scale(v.z)]
}

fn constant3<T: Ad>(v: Vec3) -> [T; 3] {
    [T::constant(v.x), T::constant(v.y), T::constant(v.z)]
}

impl<T: Ad> Pose<T> {
    fn translation(t: [T; 3]) -> Pose<T> {
        let (zero, one) = (T::constant(0.0), T::constant(1.0));
        Pose {
            r: [[one, zero, zero], [zero, one, zero], [zero, zero, one]],
            t,
        }
    }

    /// As [`super::motion`]'s jet of the same rotation, entry for entry.
    fn rotation(origin: Point3, k: Vec3, angle: T) -> Pose<T> {
        let (s, c) = (angle.sin(), angle.cos());
        let v = T::constant(1.0).sub(c);
        let r = [
            [
                c.add(v.scale(k.x * k.x)),
                v.scale(k.x * k.y).sub(s.scale(k.z)),
                v.scale(k.x * k.z).add(s.scale(k.y)),
            ],
            [
                v.scale(k.y * k.x).add(s.scale(k.z)),
                c.add(v.scale(k.y * k.y)),
                v.scale(k.y * k.z).sub(s.scale(k.x)),
            ],
            [
                v.scale(k.z * k.x).sub(s.scale(k.y)),
                v.scale(k.z * k.y).add(s.scale(k.x)),
                c.add(v.scale(k.z * k.z)),
            ],
        ];
        let o = constant3(origin);
        let turned = Pose {
            r,
            t: constant3(Vec3::ZERO),
        };
        Pose {
            r,
            t: sub3(o, turned.vector(o)),
        }
    }

    fn vector(&self, v: [T; 3]) -> [T; 3] {
        let r = &self.r;
        std::array::from_fn(|i| {
            r[i][0]
                .mul(v[0])
                .add(r[i][1].mul(v[1]))
                .add(r[i][2].mul(v[2]))
        })
    }

    fn back_vector(&self, v: [T; 3]) -> [T; 3] {
        let r = &self.r;
        std::array::from_fn(|i| {
            r[0][i]
                .mul(v[0])
                .add(r[1][i].mul(v[1]))
                .add(r[2][i].mul(v[2]))
        })
    }

    fn then(&self, next: &Pose<T>) -> Pose<T> {
        let r = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                next.r[i][0]
                    .mul(self.r[0][j])
                    .add(next.r[i][1].mul(self.r[1][j]))
                    .add(next.r[i][2].mul(self.r[2][j]))
            })
        });
        Pose {
            r,
            t: add3(next.vector(self.t), next.t),
        }
    }
}

fn pose<T: Ad>(m: &Motion, tau: T) -> Option<Pose<T>> {
    Some(match m {
        Motion::Slide(d) => Pose::translation(along3(*d, tau)),
        Motion::Turn {
            origin,
            axis,
            from,
            to,
        } => Pose::rotation(
            *origin,
            axis.unit_or_zero(),
            tau.scale(to - from).plus(*from),
        ),
        Motion::Screw { screw, from, to } => {
            let k = screw.axis.unit_or_zero();
            let turn = tau.scale(to - from).plus(*from);
            Pose::rotation(screw.origin, k, turn.scale(screw.sign))
                .then(&Pose::translation(along3(k * screw.rise, turn)))
        }
        Motion::Along { .. } => return None,
        Motion::Then(a, b) => pose(a, tau)?.then(&pose(b, tau)?),
    })
}

/// The body twist `(ω, v)` over the span `tau` runs over, with its derivatives: `None` for a
/// frame along a path. As [`Motion::body_twist_jet`], which it bounds.
fn twist(m: &Motion, tau: D) -> Option<(D3, D3)> {
    let (o, v) = twist_of(m, tau)?;
    Some((D3(o), D3(v)))
}

/// [`twist`] with its derivatives to the second order.
pub(crate) fn twist2(m: &Motion, tau: D2) -> Option<([D2; 3], [D2; 3])> {
    twist_of(m, tau)
}

fn twist_of<T: Ad>(m: &Motion, tau: T) -> Option<([T; 3], [T; 3])> {
    match m {
        Motion::Slide(_) | Motion::Turn { .. } | Motion::Screw { .. } => {
            // The same at every instant; widened past the rounding of its computation.
            let tw = m.body_twist(0.0);
            let wide = |v: Vec3| -> [T; 3] {
                let e = 16.0 * f64::EPSILON * v.norm();
                std::array::from_fn(|k| T::constant(v[k]).widen(e))
            };
            Some((wide(tw.omega), wide(tw.v)))
        }
        Motion::Along { .. } => None,
        Motion::Then(a, b) => {
            let pa = pose(a, tau)?;
            let (oa, va) = twist_of(a, tau)?;
            let (ob, vb) = twist_of(b, tau)?;
            let omega = add3(pa.back_vector(ob), oa);
            let v = add3(pa.back_vector(sub3(vb, cross3(pa.t, ob))), va);
            Some((omega, v))
        }
    }
}

/// The places `(u, τ)` where a torus over `u` in `us` grazes along its whole meridian at `u` while
/// `motion` runs over `span`: its rate is `a cos v + b sin v` on the meridian at `u`, with
/// `a = ⟨e(u), V⟩` and `b = ⟨z, V⟩ − R⟨t(u), ω⟩`, `V` the velocity of the frame's origin, `e` and
/// `t` the meridian's radial and tangent directions and `R` the core radius, so it grazes along
/// the whole meridian where `a` and `b` vanish together. Each is proved the one zero of `(a, b)`
/// in a box by Krawczyk's test (R. Krawczyk, "Newton-Algorithmen zur Bestimmung von Nullstellen
/// mit Fehlerschranken", Computing 4, 1969; Moore, Kearfott and Cloud, sec. 8.4), the rest of
/// the prism shown free of zeros by bounds of `a` and `b`. Where neither decides a box, as where
/// the two vanish together along a curve, the search refuses.
pub(crate) fn meridians(
    run: &Run,
    torus: &crate::geom::Torus,
    us: (f64, f64),
    motion: &Motion,
    span: (f64, f64),
) -> Result<Vec<[f64; 2]>> {
    if twist(motion, D::var(span.0, span.1)).is_none() {
        return Err(Error::Unsupported(
            "a funnel of a motion along a path, whose velocity has no bound here".into(),
        ));
    }
    let whole = (us.1 - us.0 - std::f64::consts::TAU).abs() <= 1e-12;
    // A zero on the box's side is in no box's inside: the box reaches a little past the face and
    // the span, and what lies past them is dropped after.
    let (du, dt) = if whole {
        (0.0, 1e-3 * (span.1 - span.0))
    } else {
        (1e-3 * (us.1 - us.0), 1e-3 * (span.1 - span.0))
    };
    let start = [
        Iv::new(us.0 - du, us.1 + du),
        Iv::new(span.0 - dt, span.1 + dt),
    ];
    let full = [start[0].hi - start[0].lo, start[1].hi - start[1].lo];
    let mut stack = vec![start];
    let mut out: Vec<[f64; 2]> = Vec::new();
    // The boxes each found zero is proved the one zero of: a zero in one is that zero.
    let mut proofs: Vec<[Iv; 2]> = Vec::new();
    let split = |x: [Iv; 2], stack: &mut Vec<[Iv; 2]>| -> Result<()> {
        let w = [x[0].hi - x[0].lo, x[1].hi - x[1].lo];
        if w[0] <= 1e-12 * full[0] && w[1] <= 1e-12 * full[1] {
            return Err(Error::Unsupported(
                "a sweep along a motion whose velocity changes on the body, of a torus that \
                 may graze along a whole meridian over a stretch of the motion"
                    .into(),
            ));
        }
        let k = usize::from(w[1] / full[1] > w[0] / full[0]);
        let mid = x[k].mid();
        let (mut a, mut b) = (x, x);
        a[k] = Iv::new(x[k].lo, mid);
        b[k] = Iv::new(mid, x[k].hi);
        stack.push(a);
        stack.push(b);
        Ok(())
    };
    while let Some(x) = stack.pop() {
        run.poll()?;
        let verdict = match krawczyk(torus, motion, x) {
            Krawczyk::Unknown(meet) => {
                // A zero on the box's side is in no box's inside, however far it is halved: the
                // box widened by a tenth each way may hold it inside.
                let wide: [Iv; 2] = std::array::from_fn(|i| {
                    let r = 0.55 * (x[i].hi - x[i].lo);
                    Iv::new(x[i].mid() - r, x[i].mid() + r)
                });
                match krawczyk(torus, motion, wide) {
                    Krawczyk::One(k) => Some((k, wide)),
                    _ => {
                        let shrunk =
                            (0..2).all(|i| meet[i].hi - meet[i].lo <= 0.5 * (x[i].hi - x[i].lo));
                        if shrunk {
                            stack.push(meet);
                        } else {
                            split(x, &mut stack)?;
                        }
                        None
                    }
                }
            }
            Krawczyk::One(k) => Some((k, x)),
            Krawczyk::None => None,
        };
        let Some((k, proof)) = verdict else {
            continue;
        };
        // The one zero, in `K`: Newton's steps from its middle stay in it.
        let mut p = [k[0].mid(), k[1].mid()];
        for _ in 0..8 {
            let (fp, jp) = coefficients(torus, motion, Iv::point(p[0]), Iv::point(p[1]));
            let (fp, jp) = (fp.map(Iv::mid), jp.map(|r| r.map(Iv::mid)));
            let d = jp[0][0] * jp[1][1] - jp[0][1] * jp[1][0];
            let s = [
                (jp[1][1] * fp[0] - jp[0][1] * fp[1]) / d,
                (jp[0][0] * fp[1] - jp[1][0] * fp[0]) / d,
            ];
            let next = [p[0] - s[0], p[1] - s[1]];
            if !(0..2).all(|i| k[i].lo <= next[i] && next[i] <= k[i].hi) {
                break;
            }
            p = next;
        }
        let held = |b: &[Iv; 2]| (0..2).all(|i| b[i].lo <= p[i] && p[i] <= b[i].hi);
        if proofs.iter().any(held) {
            continue;
        }
        proofs.push(proof);
        let u = if whole {
            us.0 + (p[0] - us.0).rem_euclid(std::f64::consts::TAU)
        } else {
            p[0]
        };
        // Whether the zero lies on the face and in the span is read from a box that holds it, not
        // from where Newton's last step put it: a zero at an end of the span, as where a motion
        // starts with both its axes in a meridian's plane, lands either side of the end as
        // rounding has it. `K` of a box that holds one zero holds that zero and is narrower, so
        // taken again until it stops narrowing it is the zero to rounding. (It narrows by the
        // square of the box each time, and stops of itself in a few: eight is no tuned count.)
        let mut tight = k;
        for _ in 0..8 {
            let Krawczyk::One(next) = krawczyk(torus, motion, tight) else {
                break;
            };
            let narrower = (0..2).any(|i| next[i].hi - next[i].lo < tight[i].hi - tight[i].lo);
            tight = next;
            if !narrower {
                break;
            }
        }
        // A box that never narrowed may reach an end with its zero past it: where the box alone
        // does not say, the part of it past the end is tested for a zero, and the part short
        // of it.
        let within = |i: usize, range: (f64, f64)| -> Result<bool> {
            if let Some(known) = placed(tight[i], range, 1e-12 * full[i]) {
                return Ok(known);
            }
            let part = |lo: f64, hi: f64| {
                let mut b = tight;
                b[i] = Iv::new(lo.max(tight[i].lo), hi.min(tight[i].hi));
                b
            };
            let empty = |b: [Iv; 2]| {
                b[i].lo > b[i].hi || matches!(krawczyk(torus, motion, b), Krawczyk::None)
            };
            let none_past =
                empty(part(f64::NEG_INFINITY, range.0)) && empty(part(range.1, f64::INFINITY));
            if none_past {
                return Ok(true);
            }
            if empty(part(range.0, range.1)) {
                return Ok(false);
            }
            Err(Error::Unsupported(
                "a sweep along a motion whose velocity changes on the body, of a torus that \
                 grazes along a whole meridian too near an end of its face or of the motion to \
                 tell which side of it"
                    .into(),
            ))
        };
        let inside = (whole || within(0, us)?) && within(1, span)?;
        let (u, tau) = (
            if whole { u } else { u.clamp(us.0, us.1) },
            p[1].clamp(span.0, span.1),
        );
        // Round a whole turn `u` and `u + 2π` are one meridian.
        let apart = |a: f64, b: f64| {
            let d = (a - b).abs();
            if whole {
                d.min(std::f64::consts::TAU - d)
            } else {
                d
            }
        };
        let again = out
            .iter()
            .any(|q| (q[1] - tau).abs() <= 1e-12 * full[1] && apart(q[0], u) <= 1e-12 * full[0]);
        if inside && !again {
            out.push([u, tau]);
        }
    }
    out.sort_by(|p, q| p[1].total_cmp(&q[1]));
    Ok(out)
}

/// Whether a zero held in the interval `x` lies in `range`: it does where all of `x` does, does
/// not where none of `x` does, and where `x` reaches an end it does only if `x` is no wider than
/// `narrow`, the zero then being at that end to rounding. None where `x` is wider and reaches an
/// end: the zero may lie either side of it.
fn placed(x: Iv, (lo, hi): (f64, f64), narrow: f64) -> Option<bool> {
    if x.hi < lo || x.lo > hi {
        Some(false)
    } else if (lo <= x.lo && x.hi <= hi) || x.hi - x.lo <= narrow {
        Some(true)
    } else {
        None
    }
}

/// What Krawczyk's test tells of a box `X` of `(u, τ)` for a torus's two rate coefficients.
enum Krawczyk {
    /// No zero in it.
    None,
    /// One zero in it, in `K(X)`, which lies inside it.
    One([Iv; 2]),
    /// Undecided: any zero lies in what `K(X)` leaves of it.
    Unknown([Iv; 2]),
}

/// Krawczyk's test on the box `x`: `K(X) = m − Y F(m) + (I − Y J(X)) (X − m)`, `Y` the inverse of
/// the Jacobian at the middle `m`.
fn krawczyk(torus: &crate::geom::Torus, motion: &Motion, x: [Iv; 2]) -> Krawczyk {
    let (f, jac) = coefficients(torus, motion, x[0], x[1]);
    if !f[0].holds_zero() || !f[1].holds_zero() {
        return Krawczyk::None;
    }
    let m = [x[0].mid(), x[1].mid()];
    let (fm, jm) = coefficients(torus, motion, Iv::point(m[0]), Iv::point(m[1]));
    let jm = jm.map(|row| row.map(Iv::mid));
    let det = jm[0][0] * jm[1][1] - jm[0][1] * jm[1][0];
    if det == 0.0 || !det.is_finite() {
        return Krawczyk::Unknown(x);
    }
    let y = [
        [jm[1][1] / det, -jm[0][1] / det],
        [-jm[1][0] / det, jm[0][0] / det],
    ];
    let k: [Iv; 2] = std::array::from_fn(|i| {
        let step = fm[0].scale(y[i][0]).add(fm[1].scale(y[i][1]));
        let mut s = Iv::point(m[i]).sub(step);
        for c in 0..2 {
            let yj = jac[0][c].scale(y[i][0]).add(jac[1][c].scale(y[i][1]));
            let e = Iv::point(if i == c { 1.0 } else { 0.0 }).sub(yj);
            s = s.add(e.mul(x[c].sub(Iv::point(m[c]))));
        }
        s
    });
    let meet: [Option<Iv>; 2] = std::array::from_fn(|i| k[i].meet(x[i]));
    let [Some(m0), Some(m1)] = meet else {
        return Krawczyk::None;
    };
    if (0..2).all(|i| k[i].lo > x[i].lo && k[i].hi < x[i].hi) {
        Krawczyk::One(k)
    } else {
        Krawczyk::Unknown([m0, m1])
    }
}

/// Bounds over `u` in `u` and `τ` in `tau` of a torus's two rate coefficients `(a, b)` and of
/// their Jacobian `[[a_u, a_τ], [b_u, b_τ]]`.
fn coefficients(
    torus: &crate::geom::Torus,
    motion: &Motion,
    u: Iv,
    tau: Iv,
) -> ([Iv; 2], [[Iv; 2]; 2]) {
    let fr = &torus.frame;
    let (om, v) = twist(motion, D::var(tau.lo, tau.hi)).expect("checked in meridians");
    // The velocity of the frame's origin.
    let vo = v.add(om.cross(D3::constant(fr.origin)));
    let (c, s) = (u.cos(), u.sin());
    let e = Iv3::along(fr.x, c).add(Iv3::along(fr.y, s));
    let t = Iv3::along(fr.x, s.neg()).add(Iv3::along(fr.y, c));
    let z = Iv3::point(fr.z);
    let r = torus.major;
    let a = e.dot(vo.value());
    let a_t = e.dot(vo.rate());
    let a_u = t.dot(vo.value());
    let b = z.dot(vo.value()).sub(t.dot(om.value()).scale(r));
    let b_t = z.dot(vo.rate()).sub(t.dot(om.rate()).scale(r));
    let b_u = e.dot(om.value()).scale(r);
    ([a, b], [[a_u, a_t], [b_u, b_t]])
}
