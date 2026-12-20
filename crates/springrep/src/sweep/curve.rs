//! A planar profile swept along a space curve, with its axes fixed or carried by the curve's
//! rotation-minimizing frame (`N′ = −(T′·N) T`, no turn about `T`) or Frenet frame. Twist and
//! scale vary evenly with arc length.
//!
//! Minimal uses double reflection (W. Wang, B. Jüttler, D. Zheng and Y. Liu,
//! "Computation of rotation minimizing frames", ACM Transactions on Graphics 27(1), 2008) in
//! steps fine enough to be exact to rounding. Each fitted side face is a rational B-spline whose
//! columns are cubics through each profile control point's track at stations along the path; the
//! stations double until every column stays within a tenth of the tolerance of its track between them.

use super::frenet;
use super::helix::{Helix, Motion, Seg, assemble, helix};
use crate::{
    Error, Result,
    error::invalid,
    geom::Curve,
    loft::rail::{Across, Hom, Rail, hom, interpolation_pieces, point},
    math::{Frame, Point3, Vec2, Vec3},
    profile::Profile,
    sweep::{extrude, revolve},
    tol,
};

/// How far a column may stray from its track, a tenth of the linear tolerance, while the
/// stations can still double; at their limit, the linear tolerance itself.
const FIT: f64 = tol::LINEAR / 10.0;

/// Reflection steps between neighbouring stations.
const STEPS: usize = 32;

/// The path's point and the profile's turned axes at one parameter, `along` the path's arc
/// length from the first station.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Station {
    at: Point3,
    t: Vec3,
    e1: Vec3,
    e2: Vec3,
    pub(crate) along: f64,
}

impl Station {
    pub(crate) fn frame(&self) -> Frame {
        Frame {
            origin: self.at,
            x: self.e1,
            y: self.e2,
            z: self.t,
        }
    }
}

/// `v` mirrored in the plane square to `n`; `v` itself where `n` is zero.
fn mirrored(v: Vec3, n: Vec3) -> Vec3 {
    let nn = n.dot(n);
    if nn == 0.0 {
        return v;
    }
    v - n * (2.0 / nn * n.dot(v))
}

/// The rotation-minimizing reference carried from `(x0, t0, r0)` to `(x1, t1)` by two mirrors,
/// fourth order in the step: the first, across the step, takes the frame to the new point; the
/// second takes the mirrored tangent onto the tangent there.
fn reflect(x0: Point3, t0: Vec3, r0: Vec3, x1: Point3, t1: Vec3) -> Vec3 {
    let step = x1 - x0;
    let (r_across, t_across) = (mirrored(r0, step), mirrored(t0, step));
    mirrored(r_across, t1 - t_across)
}

/// Arc length of `c` from `a` to `b`, by five-point Gauss–Legendre.
fn arc(c: &Curve, a: f64, b: f64) -> f64 {
    const X: [f64; 5] = [
        -0.906_179_845_938_664,
        -0.538_469_310_105_683,
        0.0,
        0.538_469_310_105_683,
        0.906_179_845_938_664,
    ];
    const W: [f64; 5] = [
        0.236_926_885_056_189,
        0.478_628_670_499_366,
        0.568_888_888_888_889,
        0.478_628_670_499_366,
        0.236_926_885_056_189,
    ];
    let (m, h) = (0.5 * (a + b), 0.5 * (b - a));
    X.iter()
        .zip(W)
        .map(|(&x, w)| w * h * c.d1(m + h * x).1.norm())
        .sum()
}

/// The frames at `us`, with the full twist at the path's `length`.
pub(crate) fn stations(
    path: &Curve,
    us: &[f64],
    r0: Vec3,
    options: &SweepOptions,
    length: f64,
) -> Result<Vec<Station>> {
    let tangent = |u: f64| path.d1(u).1.unit().unwrap_or(Vec3::Z);
    let (mut x, mut t) = (path.eval(us[0]), tangent(us[0]));
    let mut r = (r0 - t * r0.dot(t)).unit().unwrap_or(r0);
    let mut s = 0.0;
    let mut out = Vec::with_capacity(us.len());
    let mut last = us[0];
    for &u in us {
        for k in 1..=STEPS {
            let a = last + (u - last) * (k - 1) as f64 / STEPS as f64;
            let b = last + (u - last) * k as f64 / STEPS as f64;
            if b == a {
                continue;
            }
            if options.frame != FrameMode::Frenet {
                let (x1, t1) = (path.eval(b), tangent(b));
                r = reflect(x, t, r, x1, t1).unit().unwrap_or(r);
                (x, t) = (x1, t1);
            }
            s += arc(path, a, b);
        }
        last = u;
        if options.frame == FrameMode::Frenet {
            (x, t, r) = frenet::frame(path, u, length)?;
        }
        let n2 = t.cross(r);
        let phi = if length > 0.0 {
            options.twist * s / length
        } else {
            0.0
        };
        let (c, sn) = (phi.cos(), phi.sin());
        out.push(Station {
            at: x,
            t,
            e1: r * c + n2 * sn,
            e2: r * -sn + n2 * c,
            along: s,
        });
    }
    Ok(out)
}

/// The length of `path` over `[u0, u1]` where it runs straight: a line, or a spline whose control
/// points all lie on the line through its ends.
fn straight(path: &Curve, u0: f64, u1: f64) -> Option<f64> {
    let (a, b) = (path.d1(u0).0, path.d1(u1).0);
    let along = b - a;
    let on_line = |p: Point3| (p - a).cross(along).norm() <= tol::ANGULAR * along.norm2();
    match path {
        Curve::Line(_) => Some(along.norm()),
        Curve::BSpline(s)
            if s.domain() == (u0, u1) && s.control_points().iter().all(|&p| on_line(p)) =>
        {
            Some(along.norm())
        }
        _ => None,
    }
}

/// How a path sweep carries the sketch's axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FrameMode {
    /// Turn with the tangent without spinning about it.
    Minimal,
    /// Keep the axes fixed as the profile translates and scales. A twist is invalid.
    Fixed,
    /// Follow the principal normal and binormal at the sketch's starting angle to them.
    /// Returns [`Error::InvalidInput`] if curvature times path length is at or below
    /// [`tol::ANGULAR`] anywhere on the range.
    Frenet,
}

/// How [`along_curve_with`] carries the profile. The default is [`FrameMode::Minimal`] with
/// no twist and unit scale.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SweepOptions {
    /// The frame before any twist.
    pub frame: FrameMode,
    /// The finite angle in radians turned about the tangent by the end of the path.
    pub twist: f64,
    /// The finite, positive scale about the path point at the end of the path.
    pub scale: f64,
}

impl Default for SweepOptions {
    fn default() -> Self {
        Self {
            frame: FrameMode::Minimal,
            twist: 0.0,
            scale: 1.0,
        }
    }
}

impl SweepOptions {
    /// Sets the [`frame`](Self::frame).
    pub const fn frame(self, frame: FrameMode) -> Self {
        Self { frame, ..self }
    }

    /// Sets the end [`twist`](Self::twist), varying evenly with arc length from zero.
    pub const fn twist(self, twist: f64) -> Self {
        Self { twist, ..self }
    }

    /// Sets the end [`scale`](Self::scale), varying evenly with arc length from one.
    pub const fn scale(self, scale: f64) -> Self {
        Self { scale, ..self }
    }
}

fn path_start(path: &Curve, (u0, u1): (f64, f64)) -> Result<(Point3, Vec3)> {
    if u1.partial_cmp(&u0) != Some(std::cmp::Ordering::Greater) {
        return invalid("a path sweep runs over a range of the path");
    }
    let (start, d0) = path.d1(u0);
    let Some(t0) = d0.unit() else {
        return invalid("a path sweep's path must start moving");
    };
    Ok((start, t0))
}

/// Sweeps `profile`, drawn on `sketch`'s xy plane, along `path` over `range`, turning it through
/// `twist` radians by the end. The sketch lies at the path's start square to it. An untwisted
/// circular path gives [`revolve`]'s solid, and more than a turn is invalid input.
pub fn along_curve(
    profile: &Profile,
    sketch: &Frame,
    path: &Curve,
    range: (f64, f64),
    twist: f64,
    feature: &str,
) -> Result<Brep> {
    let (start, t0) = path_start(path, range)?;
    if start.dist(sketch.origin) > tol::LINEAR || sketch.z.cross(t0).norm() > tol::ANGULAR {
        return Err(Error::InvalidInput(
            "a path sweep's profile must lie at the path's start, square to it".into(),
        ));
    }
    let options = SweepOptions::default().twist(twist);
    along_curve_with(profile, sketch, path, range, &options, feature)
}

/// Sweeps `profile` on `sketch` along `path` over `range`. The sketch keeps its placement in the
/// starting frame and may lie anywhere unless its plane contains the start tangent's direction.
/// An untwisted circular path at unit scale in [`FrameMode::Minimal`] or [`FrameMode::Frenet`] whose
/// axis lies in the sketch's plane gives [`revolve`]'s solid.
pub fn along_curve_with(
    profile: &Profile,
    sketch: &Frame,
    path: &Curve,
    range: (f64, f64),
    options: &SweepOptions,
    feature: &str,
) -> Result<Brep> {
    let SweepOptions {
        frame: mode,
        twist,
        scale,
    } = *options;
    if !twist.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return invalid("a path sweep needs a finite twist and a finite positive scale");
    }
    if mode == FrameMode::Fixed && twist != 0.0 {
        return invalid("a path sweep with fixed axes cannot twist");
    }
    let (u0, u1) = range;
    let (start, t0) = path_start(path, range)?;
    if sketch.z.dot(t0).abs() <= tol::ANGULAR {
        return invalid("a path sweep's sketch plane contains the path's starting direction");
    }
    let square = sketch.z.cross(t0).norm() <= tol::ANGULAR;
    // A sketch at the start, square to the path, is placed on the path's own frame.
    let on_start = mode == FrameMode::Minimal && square && start.dist(sketch.origin) <= tol::LINEAR;
    if mode != FrameMode::Frenet
        && scale == 1.0
        && sketch.z.dot(t0) > 0.0
        && square
        && let Some(length) = straight(path, u0, u1)
    {
        let origin = if on_start { start } else { sketch.origin };
        let placed = Frame::new(origin, t0, sketch.x)?;
        if twist.abs() <= tol::ANGULAR {
            return extrude(profile, &placed, length, feature);
        }
        let motion = Helix {
            origin: start,
            axis: t0,
            rise: length / twist.abs(),
            sign: twist.signum(),
        };
        return helix(profile, &placed, &motion, twist.abs(), feature);
    }
    if mode != FrameMode::Fixed
        && scale == 1.0
        && twist.abs() <= tol::ANGULAR
        && let Curve::Circle(circle) = path
        && circle.frame.z.dot(sketch.z).abs() <= tol::ANGULAR
        && (circle.frame.origin - sketch.origin).dot(sketch.z).abs() <= tol::LINEAR
    {
        return revolve(
            profile,
            sketch,
            circle.frame.origin,
            circle.frame.z,
            u1 - u0,
            feature,
        );
    }
    let length = arc_length(path, u0, u1);
    let mut breaks = vec![u0];
    breaks.extend(path.breakpoints(u0, u1));
    breaks.push(u1);
    if mode == FrameMode::Frenet {
        frenet::check(path, &breaks, length)?;
    }
    let mut profile = profile.normalized_apart()?;
    // Loops run counter-clockwise about the motion, and the start cap's frame faces along it.
    let frame = if sketch.z.dot(t0) < 0.0 {
        for lp in &mut profile.loops {
            lp.reverse();
        }
        Frame::new(sketch.origin, -sketch.z, sketch.x)?
    } else {
        *sketch
    };
    let loops: Vec<Vec<Seg>> = profile
        .loops
        .iter()
        .map(|lp| {
            lp.segments
                .iter()
                .map(|s| {
                    let placed = s.segment.place(sketch);
                    let (a, b) = if placed.forward {
                        placed.range
                    } else {
                        (placed.range.1, placed.range.0)
                    };
                    Ok(Seg {
                        rail: Rail::of_curve(&placed.curve, a, b)?,
                        name: s.names.clone(),
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<_>>()?;
    let axes = |s: &Station| match mode {
        FrameMode::Minimal | FrameMode::Frenet => s.frame(),
        FrameMode::Fixed => Frame {
            origin: s.at,
            ..Frame::WORLD
        },
    };
    let first = axes(&stations(path, &[u0], sketch.x, options, length)?[0]);
    let local = |p| {
        let l = first.to_local(p);
        if on_start { Vec3 { z: 0.0, ..l } } else { l }
    };
    let controls: Vec<_> = loops
        .iter()
        .flatten()
        .flat_map(|s| s.rail.pw.iter().map(|&h| local(point(h))))
        .collect();
    // Stations double until every control point's column follows its track between them. Each
    // path span has its own run of them: the frame's second derivative jumps where the path's
    // third does, which one cubic across a breakpoint follows only at second order.
    let spans = breaks.len() - 1;
    let scale_at = |s: &Station| 1.0 + (scale - 1.0) * (s.along / length);
    let place = |s: &Station, p: Vec3| axes(s).to_world(p * scale_at(s));
    let mut per = 8;
    let (frames, across) = loop {
        let n = per * spans;
        let mut fine: Vec<f64> = breaks
            .windows(2)
            .flat_map(|b| {
                (0..2 * per).map(move |k| b[0] + (b[1] - b[0]) * k as f64 / (2 * per) as f64)
            })
            .collect();
        fine.push(u1);
        let all = stations(path, &fine, sketch.x, options, length)?;
        // Fixed axes never turn the section, so it cannot fold about the centre of curvature.
        for (&u, s) in fine.iter().zip(&all).filter(|_| mode != FrameMode::Fixed) {
            let Some((_, _, normal, radius)) = frenet::bend(path, u, length) else {
                continue;
            };
            // Read the inward normal back in the sketch, including the section's scale.
            let d = first.dir_to_world(axes(s).dir_to_local(normal)) * scale_at(s);
            let n = Vec2::new(d.dot(sketch.x), d.dot(sketch.y));
            let c = d.dot(sketch.origin - first.origin) - radius;
            // sides counts a point one tolerance past the line. Refuse one tolerance short.
            if super::across::sides(&profile, n, c + 2.0 * tol::LINEAR)?.0 {
                return invalid("sweep section crosses the centre of curvature");
            }
        }
        let us: Vec<f64> = fine.iter().step_by(2).copied().collect();
        let frames: Vec<Station> = all.iter().step_by(2).copied().collect();
        let across = interpolation_pieces(&us, per)?;
        let worst = controls
            .iter()
            .map(|&p| {
                let data: Vec<_> = frames.iter().map(|f| hom(place(f, p), 1.0)).collect();
                let ctrl = across.apply(&data);
                (0..n)
                    .map(|k| {
                        let got = point(column_at(&across, &ctrl, fine[2 * k + 1]));
                        got.dist(place(&all[2 * k + 1], p))
                    })
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max);
        if worst <= FIT {
            break (frames, across);
        }
        if n >= 512 {
            // At the limit, a wall short of the tenth but within the tolerance is still the
            // sweep to the kernel's accuracy; only one that misses by more is refused.
            if worst <= tol::LINEAR {
                break (frames, across);
            }
            return Err(Error::Numerical(format!(
                "path sweep misses its profile by {worst:e} mm at the fit limit"
            )));
        }
        per *= 2;
    };
    let last = &frames[frames.len() - 1];
    let end_direction = |d| axes(last).dir_to_world(first.dir_to_local(d));
    let at_end = |p| place(last, local(p));
    let column = |p: Point3| -> Vec<Point3> {
        let p = local(p);
        let data: Vec<_> = frames.iter().map(|f| hom(place(f, p), 1.0)).collect();
        across.apply(&data).into_iter().map(point).collect()
    };
    let motion = Motion {
        degree: across.degree,
        knots: across.knots.clone(),
        range,
        column: Box::new(column),
        at_end: Box::new(at_end),
        velocity: Box::new(move |_| t0),
        end_frame: if on_start {
            Frame::new(last.at, last.t, last.e1)?
        } else {
            Frame::new(
                at_end(frame.origin),
                end_direction(frame.z),
                end_direction(frame.x),
            )?
        },
        screw: None,
    };
    assemble(&loops, frame, &motion, feature)
}

/// `across.eval(ctrl, t)`, the column through `ctrl` at `t`, from the basis functions of `t`'s
/// own span alone, to the last bit.
///
/// [`Across::eval`] runs the Cox–de Boor recurrence (de Boor, "A Practical Guide to Splines",
/// 1978, ch. IX) over every knot, which costs as many steps as the column has knots at each of
/// its points. Only the `degree + 1` functions on the span `knots[i] ≤ t < knots[i + 1]` can be
/// other than zero there: the recurrence starts from one at `i` and zero elsewhere, and each step
/// mixes a function only with its right neighbour, so after `d` steps every function outside
/// `i − d ..= i` is a multiple of zeros. This works out the functions on the span with the same
/// expressions in the same order, a neighbour outside it taken as zero, so each that is not zero
/// is the same to the bit; a zero can differ only in its sign, since `x · 0` is `±0` and a
/// nonzero `y + ±0` is `y`. The sum over the control points then adds the same products in the
/// same order and leaves out only signed zeros: it starts at `+0`, `+0 + ±0` is `+0`, and a sum
/// of nonzero terms is never `−0`, so adding a signed zero changes nothing. A `t` outside the
/// interior spans, where the recurrence's last span takes the domain's end, goes to
/// [`Across::eval`] itself.
pub(crate) fn column_at(across: &Across, ctrl: &[Hom], t: f64) -> Hom {
    let (p, knots) = (across.degree, &across.knots[..]);
    let n = knots.len() - p - 1;
    if ctrl.len() != n || !(t >= knots[p] && t < knots[n]) {
        return across.eval(ctrl, t);
    }
    // The span: the last `i` below `n` with `knots[i] ≤ t`, which has `t < knots[i + 1]`.
    let i = knots[..n].partition_point(|&k| k <= t) - 1;
    if i < p {
        return across.eval(ctrl, t);
    }
    // `nb[j]` is the recurrence's function `i − p + j`.
    let mut nb = [0.0; 8];
    if p >= nb.len() {
        return across.eval(ctrl, t);
    }
    nb[p] = 1.0;
    for d in 1..=p {
        for j in 0..=p {
            let g = i - p + j;
            let here = nb[j];
            let right = if j < p { nb[j + 1] } else { 0.0 };
            let l = knots[g + d] - knots[g];
            let r = knots[g + d + 1] - knots[g + 1];
            let a = if l > 0.0 {
                (t - knots[g]) / l * here
            } else {
                0.0
            };
            let b = if r > 0.0 {
                (knots[g + d + 1] - t) / r * right
            } else {
                0.0
            };
            nb[j] = a + b;
        }
    }
    let mut out = [0.0; 4];
    for j in 0..=p {
        let c = ctrl[i - p + j];
        for k in 0..4 {
            out[k] += nb[j] * c[k];
        }
    }
    out
}

/// The path's arc length from `a` to `b`.
fn arc_length(path: &Curve, a: f64, b: f64) -> f64 {
    let n = 256 * (path.breakpoints(a, b).len() + 1);
    (0..n)
        .map(|k| {
            let (x, y) = (
                a + (b - a) * k as f64 / n as f64,
                a + (b - a) * (k + 1) as f64 / n as f64,
            );
            arc(path, x, y)
        })
        .sum()
}

use crate::topo::Brep;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        geom::{BSpline, Circle, Line},
        measure,
    };
    use std::f64::consts::PI;

    fn path(ctrl: &[[f64; 3]]) -> Curve {
        let n = ctrl.len();
        let mut knots = vec![0.0; 4];
        knots.extend((1..n - 3).map(|i| i as f64 / (n - 3) as f64));
        knots.extend([1.0; 4]);
        let pts = ctrl.iter().map(|c| Vec3::new(c[0], c[1], c[2])).collect();
        Curve::BSpline(BSpline::new(3, knots, pts).unwrap())
    }

    #[test]
    fn a_column_from_its_span_alone_is_the_column_from_every_knot_to_the_last_bit() {
        // A hand-written LCG, so every run draws the same stations and data.
        let mut s = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for per in [3, 4, 8, 16, 32] {
            for pieces in 1..=4 {
                // Uneven stations, as a path's spans give, and data of mixed signs and sizes.
                let mut us = vec![0.0];
                for _ in 0..per * pieces {
                    let last = us[us.len() - 1];
                    us.push(last + 0.01 + next());
                }
                let across = interpolation_pieces(&us, per).unwrap();
                let data: Vec<Hom> = us
                    .iter()
                    .map(|_| [next() - 0.5, 1e3 * next(), -next(), 1.0])
                    .collect();
                let ctrl = across.apply(&data);
                let (lo, hi) = (us[0], us[us.len() - 1]);
                let mut ts: Vec<f64> = (0..200).map(|_| lo + (hi - lo) * next()).collect();
                // The knots themselves, either side of them, and the ends.
                for &k in &across.knots {
                    ts.extend([k, k.next_up(), k.next_down()]);
                }
                ts.extend([lo, hi, hi.next_down()]);
                for t in ts.into_iter().filter(|t| (lo..=hi).contains(t)) {
                    let (got, want) = (column_at(&across, &ctrl, t), across.eval(&ctrl, t));
                    assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "at {t}");
                }
            }
        }
    }

    fn rising_arc(radius: f64) -> Curve {
        Curve::Circle(Circle {
            frame: Frame::new(-Vec3::X * radius, -Vec3::Y, Vec3::X).unwrap(),
            radius,
        })
    }

    #[test]
    fn default_options_give_exactly_the_same_solid_as_along_curve() {
        let profile = Profile::rect(Vec2::new(0.3, -0.2), 1.0, 0.8);
        let spline = path(&[
            [5.0, 5.0, 0.0],
            [5.0, 7.0, 3.0],
            [6.0, 8.0, 6.0],
            [4.0, 10.0, 9.0],
            [3.0, 11.0, 13.0],
        ]);
        let (start, tangent) = spline.d1(0.0);
        let offset = Frame::new(start + Vec3::Z * (tol::LINEAR / 2.0), tangent, Vec3::X).unwrap();
        let arc = rising_arc(10.0);
        let reversed = Frame::new(Vec3::ZERO, -Vec3::Z, Vec3::X).unwrap();
        let opts = SweepOptions::default();
        for (path, sketch, twist, options) in [
            (&spline, offset, 0.0, opts),
            (&arc, reversed, 0.5, opts.twist(0.5)),
            (&arc, Frame::WORLD, 0.0, opts),
        ] {
            let range = (0.0, 1.0);
            assert_eq!(
                along_curve_with(&profile, &sketch, path, range, &options, "sw").unwrap(),
                along_curve(&profile, &sketch, path, range, twist, "sw").unwrap()
            );
        }
    }

    #[test]
    fn a_frenet_sweep_follows_the_normal_and_binormal_in_either_knot_unit() {
        // 10(t, t², t³) starts with N = Y and B = Z. At t = 1, B ∝ (3, −3, 1), N = B × T.
        let square = Profile::rect(Vec2::ZERO, 1.0, 1.0);
        let sketch = Frame::new(Vec3::ZERO, Vec3::X, Vec3::Y).unwrap();
        let end = Vec3::new(10.0, 10.0, 10.0);
        let controls = vec![
            Vec3::ZERO,
            Vec3::X * (10.0 / 3.0),
            Vec3::new(20.0, 10.0, 0.0) / 3.0,
            end,
        ];
        let n = Vec3::new(-11.0, -8.0, 9.0) / 266f64.sqrt();
        let b = Vec3::new(3.0, -3.0, 1.0) / 19f64.sqrt();
        for top in [1.0, 1e6] {
            let knots = [[0.0; 4], [top; 4]].concat();
            let c = Curve::BSpline(BSpline::new(3, knots, controls.clone()).unwrap());
            let opts = SweepOptions::default().frame(FrameMode::Frenet);
            let frenet = along_curve_with(&square, &sketch, &c, (0.0, top), &opts, "sw").unwrap();
            let corners = || frenet.vertex_ids().map(|v| frenet.vertex(v).point);
            for d in [n + b, n - b, b - n, -n - b] {
                assert!(corners().any(|p| p.dist(end + d * 0.5) < 1e-14));
            }
            let length = arc_length(&c, 0.0, top);
            assert!((measure::volume(&frenet) - length).abs() < tol::LINEAR);
        }
    }

    // The blossom of (20t, k(t − a)³, h(t − a)²) on the given knots.
    fn cubic(a: f64, k: f64, h: f64, inner: &[f64]) -> Curve {
        let knots = [&[0.0; 4], inner, &[1.0; 4]].concat();
        let ctrl = knots[1..knots.len() - 1]
            .windows(3)
            .map(|w| {
                let (u, v, s) = (w[0] - a, w[1] - a, w[2] - a);
                Vec3::new(
                    20.0 * w.iter().sum::<f64>() / 3.0,
                    k * u * v * s,
                    h * (u * v + v * s + s * u) / 3.0,
                )
            })
            .collect();
        Curve::BSpline(BSpline::new(3, knots, ctrl).unwrap())
    }

    #[test]
    fn a_frenet_sweep_refuses_zero_curvature_anywhere_on_the_range() {
        let opts = SweepOptions::default().frame(FrameMode::Frenet);
        let section = Profile::rect(Vec2::ZERO, 0.04, 0.02);
        let refuse = |c: Curve| {
            let (p, t) = c.d1(0.0);
            let sketch = Frame::new(p, t, Vec3::Z.cross(t)).unwrap();
            let r = along_curve_with(&section, &sketch, &c, (0.0, 1.0), &opts, "sw");
            assert!(matches!(r, Err(Error::InvalidInput(_))), "{c:?}");
        };
        refuse(Curve::Line(Line {
            origin: Vec3::ZERO,
            dir: Vec3::X,
        }));
        refuse(path(&[
            [0.0, 5.0, 0.0],
            [5.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [15.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
        ]));
        for a in [0.0, 1.0, 1.0 / 3.0] {
            refuse(cubic(a, 5.0, 0.0, &[]));
        }
        refuse(cubic(1.0 / 3.0, 1e5, 0.0, &[]));
        refuse(cubic(0.5, 5.0, tol::ANGULAR, &[]));

        // y = u⁴ − 6h²u², u = t − a. Its second derivative vanishes at a ± h.
        let a = 17.0 / 32.0;
        for h in [0.0, 1.0 / 64.0] {
            let ctrl = (0..=4)
                .map(|i| {
                    let [u, v, s, t] = [0, 1, 2, 3].map(|j| f64::from(j < i) - a);
                    let y = u * v * s * t - h * h * (u * v + u * s + u * t + v * s + v * t + s * t);
                    Vec3::new(5.0 * i as f64, y, 0.0)
                })
                .collect();
            let knots = [[0.0; 5], [1.0; 5]].concat();
            refuse(Curve::Nurbs(Box::new(
                crate::geom::NurbsCurve::new(4, knots, ctrl, None).unwrap(),
            )));
        }
    }

    #[test]
    fn a_frenet_sweep_gives_area_times_length_through_sharp_turns_and_a_seam() {
        let opts = SweepOptions::default().frame(FrameMode::Frenet);
        let check = |c: Curve, range: (f64, f64), w, h| {
            let (p, t) = c.d1(range.0);
            let sketch = Frame::new(p, t, Vec3::Z).unwrap();
            let section = Profile::rect(Vec2::ZERO, w, h);
            let solid = along_curve_with(&section, &sketch, &c, range, &opts, "sw").unwrap();
            let want = w * h * arc_length(&c, range.0, range.1);
            assert!((measure::volume(&solid) - want).abs() < tol::LINEAR);
        };
        let arc = Circle {
            frame: Frame::WORLD,
            radius: 500.0,
        };
        check(Curve::Circle(arc), (0.0, 2.0 * PI), 2.0, 2.0);
        let ring = (0..8)
            .map(|i| {
                let (s, c) = (i as f64 * PI / 4.0).sin_cos();
                Vec3::new(20.0 * c, 20.0 * s, 0.0)
            })
            .collect::<Vec<_>>();
        let seam = BSpline::periodic_uniform(3, &ring).unwrap();
        check(Curve::BSpline(seam), (7.65, 8.25), 1.0, 1.0);
        let a = 0.5 + 1.0 / 2048.0;
        let mut knots = vec![a];
        for j in 0..10 {
            let d = 2f64.powi(j) / 2048.0;
            knots.extend([a - d, a + d]);
        }
        knots.sort_by(f64::total_cmp);
        check(cubic(a, 5.0, 0.007, &knots), (0.0, 1.0), 0.04, 0.02);
    }

    #[test]
    fn a_fixed_section_sweeps_its_area_times_the_rise() {
        let square = Profile::rect(Vec2::ZERO, 2.0, 2.0);
        let path = rising_arc(10.0);
        let angle = PI / 3.0;
        let opts = SweepOptions::default().frame(FrameMode::Fixed);
        let b = along_curve_with(&square, &Frame::WORLD, &path, (0.0, angle), &opts, "sw").unwrap();
        assert!((measure::volume(&b) - 40.0 * angle.sin()).abs() < tol::LINEAR);
    }

    #[test]
    fn a_taper_sweeps_the_mean_square_scale_times_area_and_length() {
        let square = Profile::rect(Vec2::ZERO, 10.0, 10.0);
        let line = Curve::Line(Line {
            origin: Vec3::ZERO,
            dir: Vec3::Z,
        });
        let opts = SweepOptions::default().scale(0.5);
        for (path, end, length) in [(line, 6.0, 6.0), (rising_arc(20.0), PI / 2.0, 10.0 * PI)] {
            let b =
                along_curve_with(&square, &Frame::WORLD, &path, (0.0, end), &opts, "sw").unwrap();
            let want = 100.0 * length * (1.0 + 0.5 + 0.25) / 3.0;
            assert!((measure::volume(&b) - want).abs() < tol::LINEAR);
        }
    }

    #[test]
    fn a_scaled_square_must_stay_short_of_the_centre_of_curvature() {
        let square = Profile::rect(Vec2::ZERO, 4.0, 4.0);
        let arc = rising_arc(10.0);
        let sweep = |scale| {
            let opts = SweepOptions::default().scale(scale);
            along_curve_with(&square, &Frame::WORLD, &arc, (0.0, PI / 2.0), &opts, "sw")
        };
        let k = 4.99;
        let want = 16.0 * (10.0 * PI / 2.0) * (1.0 + k + k * k) / 3.0;
        assert!((measure::volume(&sweep(k).unwrap()) - want).abs() < tol::LINEAR);
        assert!(matches!(sweep(6.0), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn a_disc_along_a_spline_must_stay_short_of_the_centre_of_curvature() {
        let disc = Profile::circle(Vec2::ZERO, 2.0);
        let bend = path(&[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0],
            [0.0, 0.0, 5.0],
            [0.3, 0.0, 5.3],
            [3.0, 0.0, 5.3],
        ]);
        let r = along_curve(&disc, &Frame::WORLD, &bend, (0.0, 1.0), 1e-3, "sw");
        assert!(matches!(r, Err(Error::InvalidInput(_))));
    }

    #[test]
    fn an_offset_section_scales_about_the_path_point() {
        let square = Profile::rect(Vec2::new(4.0, 0.0), 2.0, 2.0);
        let path = Curve::Line(Line {
            origin: Vec3::new(1.0, 0.0, 2.0),
            dir: Vec3::Z,
        });
        let opts = SweepOptions::default().scale(0.5);
        let b = along_curve_with(&square, &Frame::WORLD, &path, (0.0, 6.0), &opts, "sw").unwrap();
        let end = *crate::pick::faces_named(&b, "sw.end").first().unwrap();
        let centre = Vec3::new(1.0, 0.0, 8.0) + Vec3::new(3.0, 0.0, -2.0) * 0.5;
        assert!(measure::face_centroid(&b, end).dist(centre) < tol::LINEAR);
    }

    #[test]
    fn a_path_sweep_refuses_bad_options_or_a_sketch_along_the_tangent() {
        let square = Profile::rect(Vec2::ZERO, 2.0, 2.0);
        let path = rising_arc(10.0);
        let opts = SweepOptions::default();
        let upright = Frame::new(Vec3::ZERO, Vec3::Y, Vec3::X).unwrap();
        for (sketch, options) in [
            (Frame::WORLD, opts.frame(FrameMode::Fixed).twist(1.0)),
            (Frame::WORLD, opts.scale(0.0)),
            (Frame::WORLD, opts.twist(f64::NAN)),
            (upright, opts),
        ] {
            let r = along_curve_with(&square, &sketch, &path, (0.0, 1.0), &options, "sw");
            assert!(matches!(r, Err(Error::InvalidInput(_))));
        }
    }

    #[test]
    fn a_disc_along_a_straight_path_is_a_cylinder_whatever_its_twist() {
        let p = path(&[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 3.0],
            [0.0, 0.0, 6.0],
        ]);
        let disc = Profile::circle(Vec2::ZERO, 2.0);
        let b = along_curve(&disc, &Frame::WORLD, &p, (0.0, 1.0), 1.3, "sw").unwrap();
        assert!((measure::volume(&b) - PI * 6.0).abs() < 1e-7);
    }

    #[test]
    fn a_disc_along_a_bent_path_keeps_its_volume_by_pappus() {
        // A disc centred on the path sweeps π r² per unit of arc length, however the path bends,
        // while it stays within the least radius of curvature.
        let p = path(&[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.5, 4.0],
            [2.0, -0.5, 6.0],
            [2.5, 0.0, 8.0],
        ]);
        let disc = Profile::circle(Vec2::ZERO, 0.6);
        let b = along_curve(&disc, &Frame::WORLD, &p, (0.0, 1.0), 0.7, "sw").unwrap();
        let want = PI * 0.09 * arc_length(&p, 0.0, 1.0);
        let got = measure::volume(&b);
        assert!((got - want).abs() < 1e-6 * want, "{got} against {want}");
    }

    #[test]
    fn a_sweep_along_a_spline_stays_smooth_across_the_paths_breakpoints() {
        // The swept surface is C¹ where the path's third derivative jumps; its pieces join there
        // with no crease.
        let p = path(&[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.7],
            [1.0, 0.7, 4.5],
            [-0.4, 1.1, 7.5],
            [-0.8, 0.3, 9.9],
            [-1.9, 1.4, 12.8],
        ]);
        let disc = Profile::circle(Vec2::new(0.3, 0.0), 0.6);
        let b = along_curve(&disc, &Frame::WORLD, &p, (0.0, 1.0), 0.0, "sw").unwrap();
        let mut joins = 0;
        for f in b.face_ids() {
            let crate::geom::Surface::Nurbs(s) = &b.face(f).surface else {
                continue;
            };
            let (ku, kv) = s.knots();
            let (u0, u1, v0, v1) = (ku[0], ku[ku.len() - 1], kv[0], kv[kv.len() - 1]);
            let mut at: Vec<f64> = ku
                .windows(3)
                .filter(|w| w[0] == w[2] && w[0] > u0 && w[0] < u1)
                .map(|w| w[0])
                .collect();
            at.dedup();
            for u in at {
                joins += 1;
                for k in 0..=8 {
                    let v = v0 + (v1 - v0) * k as f64 / 8.0;
                    let normal = |u: f64| {
                        let (_, du, dv) = s.d1(u, v);
                        du.cross(dv).unit().unwrap()
                    };
                    let turn = normal(u - 1e-12).cross(normal(u + 1e-12)).norm();
                    assert!(turn <= tol::ANGULAR, "a crease of {turn} rad at u = {u}");
                }
            }
        }
        assert!(
            joins > 0,
            "the path's breakpoints join pieces of the surface"
        );
    }
}
