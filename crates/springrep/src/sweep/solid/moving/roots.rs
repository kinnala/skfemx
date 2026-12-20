//! Every place along a side of a region of a face's plane where the sheet the face sweeps folds,
//! each proved, none missed.
//!
//! The sheet is the map `(u, v, τ) ↦ M(τ)·S(u, v)` on the zero set of the face's rate
//! `F = (ω × p + V)·n`, `(ω, V)` the body twist. Where `F = 0` the velocity `w = ω × p + V` lies
//! in the tangent plane, `w = α p_u + β p_v`, and the map's derivative carries the tangent
//! `(du, dv, dτ)` of the zero set to `(du + α dτ) p_u + (dv + β dτ) p_v`: it loses rank, and the
//! sheet folds, where `(−α, −β, 1)` is tangent to the zero set, where
//! `F_τ − α F_u − β F_v = 0`. With `α` and `β` by Cramer's rule the invariant is
//!
//! `G = det(p_u, p_v, n)·F_τ − ((w × p_v)·n)·F_u − ((p_u × w)·n)·F_v`,
//!
//! no division in it, so it stays bounded near where the rate's coefficients vanish together.
//! Every plane's cusp function `(P_τ × P_x)·n` is `G` times a factor that keeps one sign where
//! the plane's map is regular, so the two vanish at the same places.
//!
//! At an end `τ_e` of a span where the motion holds the face in its own surface, as the sweep
//! takes it to ([`CharMap::still_ends`]), the rate vanishes all over the face: `F = d·F̃`, `d` the
//! time from the end into the span (`τ − τ_e` at the span's start, `τ_e − τ` at its end) and
//! `F̃ = ±∫₀¹ F_τ(τ_e + t(τ − τ_e)) dt`, and near the end the sheet is the zero set of `F̃`, on
//! which `w` still lies in the tangent plane. There `G` of `F` is `d` times `G` of `F̃`, the same
//! sign inside the span, but too small near the end for its bounds to settle; so `G` of `F̃` is
//! read beside it. `F̃`, `F̃_u` and `F̃_v` lie in the bounds of `±F_τ`, `±F_τu` and `±F_τv` over the
//! instants from `τ_e` to the piece's, `F̃_τ = ±∫₀¹ t·F_ττ dt` in half the bounds of `±F_ττ`, and
//! their rates along the segment in the same bounds with `τ'` taken over `[0, 1]·τ'`. Where `F_τ`
//! too vanishes at the end the curve there has no bound, and the search refuses.
//!
//! Along a straight segment of a side, `q(s)`, the face's point `(u, v, τ)(s)` is held in an
//! interval with its derivative ([`CharMap::enclose`]), and so are `G` and `dG/ds`, by interval
//! arithmetic with outward rounding (R. E. Moore, R. B. Kearfott and M. J. Cloud, *Introduction
//! to Interval Analysis*, SIAM, 2009, ch. 5–6, the centered form of sec. 6.4). A piece of the
//! segment where a bound of `G` leaves out zero holds no root; where a bound of `dG/ds` leaves out
//! zero `G` is monotone and holds at most one, which the signs at its ends, each proved by a bound
//! that leaves out zero, settle; any other piece is halved. A piece too short to halve that
//! neither settles, where a cusp curve touches the side or runs along it, is refused.
//!
//! Only a side that is straight in the plane, a span end's line of one instant, is searched so ([`super::region::Plane::exact`]). A side that is a curve, a grazing curve
//! along an edge or a double curve, is held as points on it, and the straight segments between
//! are not the side: where a cusp curve touches the side, as one does a double curve at its
//! swallowtail point, a segment cuts across it, and the roots it has are not the side's. The
//! planner samples those sides instead.

use super::charmap::CharMap;
use crate::{
    Error, Result,
    geom::Surface,
    math::{Point3, Vec2, Vec3},
    sweep::solid::{
        funnel::{
            iv::{D, D2, D3, Iv},
            twist2,
        },
        motion::Motion,
    },
};

/// A face's point and outward normal and their derivatives along `u` and `v`, as functions of a
/// segment's parameter over an interval of it.
pub(super) struct Patch {
    p: D3,
    pu: D3,
    pv: D3,
    n: D3,
    nu: D3,
    nv: D3,
}

fn along(v: Vec3, k: D) -> D3 {
    D3::along(v, k)
}

fn radial(x: Vec3, y: Vec3, c: D, s: D) -> D3 {
    along(x, c).add(along(y, s))
}

impl Patch {
    /// The patch of `surface` at the face's point `(u, v)`; `None` for a surface it has no
    /// closed form for.
    pub(super) fn of(surface: &Surface, u: D, v: D) -> Option<Patch> {
        let one = D::constant(1.0);
        let zero = D3::constant(Vec3::ZERO);
        let (cu, su) = (u.cos(), u.sin());
        Some(match surface {
            Surface::Plane(s) => {
                let f = &s.frame;
                Patch {
                    p: D3::constant(f.origin).add(along(f.x, u)).add(along(f.y, v)),
                    pu: along(f.x, one),
                    pv: along(f.y, one),
                    n: along(f.z, one),
                    nu: zero,
                    nv: zero,
                }
            }
            Surface::Cylinder(s) => {
                let f = &s.frame;
                let (rad, drad) = (radial(f.x, f.y, cu, su), radial(f.x, f.y, su.neg(), cu));
                Patch {
                    p: D3::constant(f.origin)
                        .add(rad.scale(D::constant(s.radius)))
                        .add(along(f.z, v)),
                    pu: drad.scale(D::constant(s.radius)),
                    pv: along(f.z, one),
                    n: rad,
                    nu: drad,
                    nv: zero,
                }
            }
            Surface::Cone(s) => {
                let f = &s.frame;
                let (sa, ca) = s.half_angle.sin_cos();
                let (rad, drad) = (radial(f.x, f.y, cu, su), radial(f.x, f.y, su.neg(), cu));
                let r = v.scale(sa).plus(s.radius);
                Patch {
                    p: D3::constant(f.origin)
                        .add(rad.scale(r))
                        .add(along(f.z, v.scale(ca))),
                    pu: drad.scale(r),
                    pv: rad.scale(D::constant(sa)).add(along(f.z, D::constant(ca))),
                    n: rad.scale(D::constant(ca)).sub(along(f.z, D::constant(sa))),
                    nu: drad.scale(D::constant(ca)),
                    nv: zero,
                }
            }
            Surface::Sphere(s) => {
                let f = &s.frame;
                let (cv, sv) = (v.cos(), v.sin());
                let (rad, drad) = (radial(f.x, f.y, cu, su), radial(f.x, f.y, su.neg(), cu));
                let n = rad.scale(cv).add(along(f.z, sv));
                let nu = drad.scale(cv);
                let nv = rad.scale(sv.neg()).add(along(f.z, cv));
                Patch {
                    p: D3::constant(f.origin).add(n.scale(D::constant(s.radius))),
                    pu: nu.scale(D::constant(s.radius)),
                    pv: nv.scale(D::constant(s.radius)),
                    n,
                    nu,
                    nv,
                }
            }
            Surface::Torus(s) => {
                let f = &s.frame;
                let (cv, sv) = (v.cos(), v.sin());
                let (rad, drad) = (radial(f.x, f.y, cu, su), radial(f.x, f.y, su.neg(), cu));
                let n = rad.scale(cv).add(along(f.z, sv));
                let nu = drad.scale(cv);
                let nv = rad.scale(sv.neg()).add(along(f.z, cv));
                let ring = cv.scale(s.minor).plus(s.major);
                Patch {
                    p: D3::constant(f.origin)
                        .add(rad.scale(ring))
                        .add(along(f.z, sv.scale(s.minor))),
                    pu: drad.scale(ring),
                    pv: nv.scale(D::constant(s.minor)),
                    n,
                    nu,
                    nv,
                }
            }
            _ => return None,
        })
    }
}
/// The body twist and its first two rates of change with `τ`, as functions of a segment's
/// parameter, about a center: `ω`, `V + ω × c`, and their rates; toward a held end, `inward` the
/// sign of the time into the span `F̃` is taken with.
pub(super) struct Twist {
    omega: D3,
    vel: D3,
    omega_t: D3,
    vel_t: D3,
    omega_tt: D3,
    vel_tt: D3,
    center: Point3,
    inward: f64,
}

impl Twist {
    /// The twist at the instant `tau`, a function of the segment's parameter, about `center`.
    pub(super) fn of(motion: &Motion, tau: D, center: Point3) -> Option<Twist> {
        let (o, v) = twist2(motion, D2::var(tau.v.lo, tau.v.hi))?;
        // Along the segment `ω(τ(s))` has the rate `ω_τ·τ'`, and so on up.
        let order = |x: [D2; 3], k: usize| {
            D3(x.map(|c| {
                let [a, b] = [[c.v, c.d], [c.d, c.dd], [c.dd, c.ddd]][k];
                D {
                    v: a,
                    d: b.mul(tau.d),
                }
            }))
        };
        let c = D3::constant(center);
        let (omega, omega_t, omega_tt) = (order(o, 0), order(o, 1), order(o, 2));
        Some(Twist {
            omega,
            vel: order(v, 0).add(omega.cross(c)),
            omega_t,
            vel_t: order(v, 1).add(omega_t.cross(c)),
            omega_tt,
            vel_tt: order(v, 2).add(omega_tt.cross(c)),
            center,
            inward: 1.0,
        })
    }

    /// The twist [`Twist::of`] over the instants from the held end `end` to `tau`, their rate
    /// along the segment taken over `[0, 1]·τ'`: what bounds `F̃` and its rates at the instant
    /// `tau`. `upper` where `end` is the span's end, not its start.
    pub(super) fn toward(
        motion: &Motion,
        (end, upper): (f64, bool),
        tau: D,
        center: Point3,
    ) -> Option<Twist> {
        let reach = D {
            v: tau.v.hull(Iv::point(end)),
            d: tau.d.mul(Iv::new(0.0, 1.0)),
        };
        Some(Twist {
            inward: if upper { -1.0 } else { 1.0 },
            ..Twist::of(motion, reach, center)?
        })
    }
}

/// The rate `F` and its partial derivatives `F_u`, `F_v`, `F_τ` at a patch, and the patch's
/// velocity `w` relative to the body. Over a [`Twist::toward`] a held end, read with `still`, the
/// same of `F̃`, `w` meaningless.
pub(super) struct Rates {
    pub f: D,
    pub fu: D,
    pub fv: D,
    pub ft: D,
    w: D3,
}

pub(super) fn rates(patch: &Patch, tw: &Twist, still: bool) -> Rates {
    let q = patch.p.sub(D3::constant(tw.center));
    let n = patch.n;
    let w = tw.omega.cross(q).add(tw.vel);
    let wt = tw.omega_t.cross(q).add(tw.vel_t);
    if still {
        let wtt = tw.omega_tt.cross(q).add(tw.vel_tt);
        let k = tw.inward;
        return Rates {
            f: wt.dot(n).scale(k),
            fu: tw
                .omega_t
                .cross(patch.pu)
                .dot(n)
                .add(wt.dot(patch.nu))
                .scale(k),
            fv: tw
                .omega_t
                .cross(patch.pv)
                .dot(n)
                .add(wt.dot(patch.nv))
                .scale(k),
            ft: wtt.dot(n).scale(0.5 * k),
            w,
        };
    }
    Rates {
        f: w.dot(n),
        fu: tw.omega.cross(patch.pu).dot(n).add(w.dot(patch.nu)),
        fv: tw.omega.cross(patch.pv).dot(n).add(w.dot(patch.nv)),
        ft: wt.dot(n),
        w,
    }
}

/// The fold invariant `G` at a patch, `tw` the twist at the instant; of `F̃` over `toward`, the
/// twist toward a held end, where given.
pub(super) fn fold(patch: &Patch, tw: &Twist, toward: Option<&Twist>) -> D {
    let here = rates(patch, tw, false);
    let r = match toward {
        Some(t) => rates(patch, t, true),
        None => rates(patch, tw, false),
    };
    let n = patch.n;
    let det = patch.pu.cross(patch.pv).dot(n);
    let a = here.w.cross(patch.pv).dot(n);
    let b = patch.pu.cross(here.w).dot(n);
    det.mul(r.ft).sub(a.mul(r.fu)).sub(b.mul(r.fv))
}

/// Bounds of one function `G` of a segment's parameter, and of its rate along it, over a piece of
/// the segment: as many as there are ways to bound it, each in one sign convention, each holding
/// where it is given. A test any of them passes is passed.
pub(super) trait Bound {
    fn over(&self, s: Iv) -> Vec<D>;
}

/// The fold invariant along a segment of a map's plane: `G` of `F`, and where the face is held at
/// an end of the span, `G` of `F̃` toward the nearer such end, which has the same sign.
struct Forms<'m, 'c, 'a> {
    map: &'m CharMap<'c, 'a>,
    q0: Vec2,
    q1: Vec2,
    toward: Option<(f64, bool)>,
}

impl Bound for Forms<'_, '_, '_> {
    /// Each narrowed by the centered form about the piece's middle.
    fn over(&self, s: Iv) -> Vec<D> {
        let mut out = Vec::new();
        let mut forms = vec![None];
        forms.extend(self.toward.map(Some));
        for still in forms {
            let Some(whole) = self.map.fold_over(self.q0, self.q1, still, s) else {
                continue;
            };
            if s.lo == s.hi {
                out.push(whole);
                continue;
            }
            let m = s.mid();
            out.push(
                match self.map.fold_over(self.q0, self.q1, still, Iv::point(m)) {
                    Some(mid) => {
                        let centered = mid.v.add(whole.d.mul(Iv::new(s.lo - m, s.hi - m)));
                        D {
                            v: whole.v.meet(centered).unwrap_or(centered),
                            d: whole.d,
                        }
                    }
                    None => whole,
                },
            );
        }
        out
    }
}

/// The sign `G` is proved to take at the point `s`: `Some(0)` where no bound clears zero, `None`
/// where there is no bound.
fn sign_at(g: &dyn Bound, s: f64) -> Option<i8> {
    let gs = g.over(Iv::point(s));
    if gs.is_empty() {
        return None;
    }
    Some(
        gs.iter()
            .find(|b| !b.v.holds_zero())
            .map_or(0, |b| if b.v.lo > 0.0 { 1 } else { -1 }),
    )
}

/// Whether `G` has a root within a hair of the point `e`, where its bound holds zero and `rate`,
/// a bound of its rate along the segment, clears zero: over `[e − k, e + k]`, `k` four times as
/// far as that rate carries `G` across its bound at `e`, `G` is proved monotone and of opposite
/// signs at the two ends, one root in between (`Some((true, _))`), or of one sign there, none
/// (`Some((false, sign))`, the sign `G` keeps). `None` where neither is shown.
fn root_at(g: &dyn Bound, e: f64, rate: Iv) -> Option<(bool, i8)> {
    let spread = g
        .over(Iv::point(e))
        .iter()
        .map(|b| b.v.rad())
        .fold(f64::INFINITY, f64::min);
    let slope = rate.mig();
    if slope == 0.0 || !spread.is_finite() {
        return None;
    }
    let k = (4.0 * spread / slope).max(64.0 * f64::EPSILON * (1.0 + e.abs()));
    if g.over(Iv::new(e - k, e + k))
        .iter()
        .all(|b| b.d.holds_zero())
    {
        return None;
    }
    match (sign_at(g, e - k)?, sign_at(g, e + k)?) {
        (0, _) | (_, 0) => None,
        (a, b) if a == b => Some((false, a)),
        (a, _) => Some((true, a)),
    }
}

/// What the search along a segment proves, in order along it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Event {
    /// A piece where `G` keeps this sign.
    Sign(i8),
    /// One simple root of `G` at this place, `G` changing sign across it.
    Root(f64),
}

/// Every root of `g` over `[0, 1]`, each simple, in order with the signs `g` keeps between them.
/// `Err(s)` where a piece too short to halve about `s` is not settled.
///
/// Where the bound of `g` at an end of a piece on which `g` is proved monotone holds zero, the
/// root there is proved, or ruled out, by [`root_at`]: a root is placed at a point only where one
/// is proved within a few times the rounding of `g` there, divided by its rate.
pub(super) fn isolate(g: &dyn Bound) -> std::result::Result<Vec<Event>, f64> {
    let mut events: Vec<Event> = Vec::new();
    let push = |events: &mut Vec<Event>, e: Event| {
        // A root at the end of one piece is found again at the start of the next.
        if events.last() != Some(&e) {
            events.push(e);
        }
    };
    // Halved pieces are taken first-half first, so the events come in order.
    let mut stack = vec![(0.0f64, 1.0f64)];
    while let Some((lo, hi)) = stack.pop() {
        let m = 0.5 * (lo + hi);
        // Too short to halve: the middle is one of the ends, to rounding.
        let tight = m <= lo || m >= hi || hi - lo <= 64.0 * f64::EPSILON;
        let halve = |stack: &mut Vec<(f64, f64)>| {
            stack.push((m, hi));
            stack.push((lo, m));
        };
        let gs = g.over(Iv::new(lo, hi));
        if let Some(b) = gs.iter().find(|b| !b.v.holds_zero()) {
            push(&mut events, Event::Sign(if b.v.lo > 0.0 { 1 } else { -1 }));
            continue;
        }
        let Some(rate) = gs.iter().find(|b| !b.d.holds_zero()).map(|b| b.d) else {
            if tight {
                return Err(m);
            }
            halve(&mut stack);
            continue;
        };
        // Monotone: at most one root, which the ends' signs place.
        let (Some(a), Some(b)) = (sign_at(g, lo), sign_at(g, hi)) else {
            if tight {
                return Err(m);
            }
            halve(&mut stack);
            continue;
        };
        // An end whose bound holds zero: a root proved there, or a sign proved just inside.
        let mut ends = [(lo, a), (hi, b)];
        let mut done = false;
        for (e, sign) in &mut ends {
            if *sign != 0 {
                continue;
            }
            match root_at(g, *e, rate) {
                Some((true, _)) => {
                    // Monotone: a root at an end is the piece's only one, and `G` keeps the
                    // other end's sign over the rest of it, where that is proved.
                    let other = if *e == lo { b } else { a };
                    if *e == hi && other != 0 {
                        push(&mut events, Event::Sign(other));
                    }
                    push(&mut events, Event::Root(*e));
                    if *e == lo && other != 0 {
                        push(&mut events, Event::Sign(other));
                    }
                    done = true;
                    break;
                }
                Some((false, keep)) => *sign = keep,
                None if tight => return Err(m),
                None => {
                    halve(&mut stack);
                    done = true;
                    break;
                }
            }
        }
        if done {
            continue;
        }
        let [(_, a), (_, b)] = ends;
        push(&mut events, Event::Sign(a));
        if a != b {
            push(&mut events, Event::Root(settle(g, (lo, a), hi).ok_or(m)?));
            push(&mut events, Event::Sign(b));
        }
    }
    Ok(events)
}

/// The one root of the monotone `g` between `lo`, where it has the sign `a`, and `hi`, where it
/// has the other, halved until the bound at the middle holds zero or the piece is too short to
/// halve. `None` where a bound fails.
fn settle(g: &dyn Bound, (mut lo, a): (f64, i8), mut hi: f64) -> Option<f64> {
    loop {
        let m = 0.5 * (lo + hi);
        if m <= lo || m >= hi {
            return Some(m);
        }
        match sign_at(g, m)? {
            0 => return Some(m),
            s if s == a => lo = m,
            _ => hi = m,
        }
    }
}

/// The bounds of the fold invariant along the segment from `q0` to `q1` of `map`'s plane: of `G`
/// in the form of `F`, and of `F̃` toward the nearer end of the span where the face is held.
pub(super) fn bounds_along<'m, 'c, 'a>(
    map: &'m CharMap<'c, 'a>,
    q0: Vec2,
    q1: Vec2,
) -> impl Bound + use<'m, 'c, 'a> {
    let [lower, upper] = map.still_ends();
    let mid = 0.5 * (q0.x + q1.x);
    let toward = [lower.map(|e| (e, false)), upper.map(|e| (e, true))]
        .into_iter()
        .flatten()
        .min_by(|a, b| (mid - a.0).abs().total_cmp(&(mid - b.0).abs()));
    Forms {
        map,
        q0,
        q1,
        toward,
    }
}

/// The events of [`isolate`] along the segment from `q0` to `q1` of `map`'s plane, the sign of
/// `G` in the form of `F`, one convention all over the plane, which tells the sides of a fold
/// apart. Refused where the search does not settle: a cusp curve that touches the segment, runs
/// along it, or where the bounds do not hold.
pub(super) fn on_segment(map: &CharMap, q0: Vec2, q1: Vec2) -> Result<Vec<Event>> {
    isolate(&bounds_along(map, q0, q1)).map_err(|s| {
        let q = q0.lerp(q1, s);
        Error::Unsupported(format!(
            "could not decide where a sheet's fold crosses a side of its plane near ({:.6}, \
             {:.6}): the fold may touch the side there",
            q.x, q.y
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A polynomial with the given roots, times `scale`, bounded by interval arithmetic.
    struct Poly {
        roots: Vec<f64>,
        scale: f64,
    }

    impl Bound for Poly {
        fn over(&self, s: Iv) -> Vec<D> {
            let x = D::var(s.lo, s.hi);
            let p = self
                .roots
                .iter()
                .fold(D::constant(self.scale), |p, &r| p.mul(x.plus(-r)));
            vec![p]
        }
    }

    fn roots(e: &[Event]) -> Vec<f64> {
        e.iter()
            .filter_map(|e| match e {
                Event::Root(r) => Some(*r),
                Event::Sign(_) => None,
            })
            .collect()
    }

    /// Signs flip at each root and only there.
    fn consistent(e: &[Event]) -> bool {
        let mut last: Option<i8> = None;
        let mut flips = 0;
        for ev in e {
            match ev {
                Event::Root(_) => flips += 1,
                Event::Sign(s) => {
                    if let Some(l) = last
                        && (flips % 2 == 1) != (l != *s)
                    {
                        return false;
                    }
                    last = Some(*s);
                    flips = 0;
                }
            }
        }
        true
    }

    // Two roots in one half of the segment, with the same sign at both ends: each found, to the
    // rounding of where they are.
    #[test]
    fn two_roots_in_one_half_are_both_found() {
        let e = isolate(&Poly {
            roots: vec![0.2, 0.3],
            scale: 1.0,
        })
        .unwrap();
        let r = roots(&e);
        assert_eq!(r.len(), 2, "{e:?}");
        assert!(
            (r[0] - 0.2).abs() < 1e-12 && (r[1] - 0.3).abs() < 1e-12,
            "{r:?}"
        );
        assert!(consistent(&e), "{e:?}");
    }

    // Three roots between ends of opposite signs, one on the first halving's middle.
    #[test]
    fn three_roots_one_on_a_halving_point_are_each_found_once() {
        let e = isolate(&Poly {
            roots: vec![0.1, 0.5, 0.875],
            scale: -2.0,
        })
        .unwrap();
        let r = roots(&e);
        assert_eq!(r.len(), 3, "{e:?}");
        for (got, want) in r.iter().zip([0.1, 0.5, 0.875]) {
            assert!((got - want).abs() < 1e-12, "{r:?}");
        }
        assert!(consistent(&e), "{e:?}");
    }

    // Roots at the segment's ends and one a hair inside an end: each proved where it is.
    #[test]
    fn roots_at_and_by_the_ends_are_proved() {
        for (rs, want) in [
            (vec![0.0], vec![0.0]),
            (vec![1.0], vec![1.0]),
            (vec![1e-14, 0.6], vec![1e-14, 0.6]),
            (vec![0.3, 1.0 - 1e-14], vec![0.3, 1.0 - 1e-14]),
        ] {
            let e = isolate(&Poly {
                roots: rs.clone(),
                scale: 61.0,
            })
            .unwrap();
            let r = roots(&e);
            assert_eq!(r.len(), want.len(), "{rs:?}: {e:?}");
            for (got, want) in r.iter().zip(&want) {
                assert!((got - want).abs() < 1e-12, "{rs:?}: {r:?}");
            }
            assert!(consistent(&e), "{rs:?}: {e:?}");
        }
    }

    // A double root, where the function touches zero without changing sign, is refused, not
    // read as one root or as none.
    #[test]
    fn a_touching_root_is_refused() {
        let s = isolate(&Poly {
            roots: vec![0.4, 0.4],
            scale: 1.0,
        })
        .unwrap_err();
        assert!((s - 0.4).abs() < 1e-6, "{s}");
    }

    // A function with no bound anywhere is refused, not read as having no root.
    #[test]
    fn a_segment_with_no_bound_is_refused() {
        struct Nothing;
        impl Bound for Nothing {
            fn over(&self, _: Iv) -> Vec<D> {
                Vec::new()
            }
        }
        assert!(isolate(&Nothing).is_err());
    }
}
