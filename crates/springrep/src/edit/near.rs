//! The points within a distance of chosen faces, edges and vertices of a solid, as the union of a
//! piece for each (Rossignac and Requicha 1986): the slab a face sweeps moving along its normal,
//! the tube of points about an edge, and the ball about a vertex. Every point near the solid is
//! near some face, edge or vertex at its foot, so the union over all of them, with the solid,
//! is the solid grown; each piece is exact, and the booleans resolve where pieces meet.

use crate::hash::HashMap;
use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

use crate::{
    boolean,
    ctx::Ctx,
    edit::parallel,
    error::{Error, Result},
    geom::{Curve, Surface},
    math::{Frame, Point3, Vec2, Vec3},
    primitive::{cylinder, sphere},
    profile::{
        NamedSegment, Profile, ProfileLoop, Segment,
        region::{Geom, Loop, Op, Region, Seg},
    },
    sweep::{extrude, revolve},
    tol,
    topo::{Brep, EdgeId, FaceId, FaceName, VertexId},
};

fn unsupported<T>(why: &str) -> Result<T> {
    Err(Error::Unsupported(why.to_string()))
}

/// The solid of the points swept by `f` moving `by` along its outward normal (inward where `by`
/// is negative), every face of it named as `f` is.
pub(crate) fn slab(ctx: &Ctx, s: &Brep, f: FaceId, by: f64, feature: &str) -> Result<Brep> {
    let mut out = slab_of(ctx, s, f, by, feature)?;
    let names = s.face(f).names.clone();
    for g in out.face_ids().collect::<Vec<_>>() {
        out.set_face_names(g, names.clone());
    }
    Ok(out)
}

/// The slabs of faces `fs` of `s` moved `by`: one for each face ([`slab`]), but one for each set
/// of faces on one closed extrusion that run round its whole curve between them, whose slab past
/// the curve's radius of curvature is trimmed only as a whole ([`extruded_slab_of`]). Each slab's
/// faces are named as all the faces it is of.
pub(crate) fn slabs(
    ctx: &Ctx,
    s: &Brep,
    fs: impl IntoIterator<Item = FaceId>,
    by: f64,
    feature: &str,
) -> Result<Vec<Brep>> {
    let mut out = Vec::new();
    for g in slab_groups(s, fs) {
        ctx.poll()?;
        if g.len() == 1 {
            out.push(slab(ctx, s, g[0], by, feature)?);
            continue;
        }
        // Faces that do not make one band round the curve (bands stacked along it) take a slab
        // each, where each has one.
        let mut b = match group_slab_of(ctx, s, &g, by, feature) {
            Ok(b) => b,
            Err(Error::Canceled) => return Err(Error::Canceled),
            Err(e) => {
                for &f in &g {
                    out.push(
                        slab(ctx, s, f, by, feature)
                            .map_err(crate::error::unless_canceled(e.clone()))?,
                    );
                }
                continue;
            }
        };
        let names: BTreeSet<FaceName> = g.iter().flat_map(|&f| s.face(f).names.clone()).collect();
        for h in b.face_ids().collect::<Vec<_>>() {
            b.set_face_names(h, names.clone());
        }
        out.push(b);
    }
    Ok(out)
}

/// Faces `fs` of `s` in the sets that take one slab between them: the faces on one closed
/// extrusion, facing one way, together (an ellipse drawn in two halves), whose parallel past the
/// curve's radius of curvature is trimmed only as a whole; every other face alone.
pub(crate) fn slab_groups(s: &Brep, fs: impl IntoIterator<Item = FaceId>) -> Vec<Vec<FaceId>> {
    let mut groups: Vec<Vec<FaceId>> = Vec::new();
    for f in fs {
        let face = s.face(f);
        let closed = matches!(&face.surface, Surface::Extrusion(e) if e.curve.period().is_some());
        let with = groups.iter_mut().find(|g| {
            let h = s.face(g[0]);
            closed && h.surface == face.surface && h.reversed == face.reversed
        });
        match with {
            Some(g) => g.push(f),
            None => groups.push(vec![f]),
        }
    }
    groups
}

/// The slab of a set of faces [`slab_groups`] gives, its faces named as the pieces it is built
/// from name them: [`slab_of`] for one face, [`extruded_slab_of`] for faces on one closed
/// extrusion.
pub(crate) fn group_slab_of(
    ctx: &Ctx,
    s: &Brep,
    g: &[FaceId],
    by: f64,
    feature: &str,
) -> Result<Brep> {
    match g {
        [f] => slab_of(ctx, s, *f, by, feature),
        _ => extruded_slab_of(ctx, s, g, by, feature),
    }
}

/// [`slab`] with the faces named as the pieces it is built from name them.
pub(crate) fn slab_of(ctx: &Ctx, s: &Brep, f: FaceId, by: f64, feature: &str) -> Result<Brep> {
    Ok(match &s.face(f).surface {
        Surface::Plane(_) => plane_slab(s, f, by, feature)?,
        Surface::Cylinder(_) | Surface::Cone(_) | Surface::Sphere(_) | Surface::Torus(_) => {
            turned_slab(s, f, by, feature)?
        }
        Surface::Extrusion(_) => extruded_slab(ctx, s, f, by, feature)?,
        Surface::Revolution(_) => revolved_slab(ctx, s, f, by, feature)?,
        other => {
            return unsupported(&format!(
                "the points near {} face: its slab is not built",
                other.a_kind()
            ));
        }
    })
}

/// The profile segment `curve` makes over `(t0, t1)`, run from `t0`, drawn in `fr`'s xy plane.
pub(crate) fn segment_on(fr: &Frame, curve: &Curve, (t0, t1): (f64, f64)) -> Result<Segment> {
    let flat = |p: Point3| {
        let l = fr.to_local(p);
        Vec2::new(l.x, l.y)
    };
    Ok(match curve {
        Curve::Line(_) => Segment::Line {
            a: flat(curve.eval(t0)),
            b: flat(curve.eval(t1)),
        },
        Curve::Circle(c) => {
            let center = flat(c.frame.origin);
            let sense = c.frame.z.dot(fr.z).signum();
            let start = flat(curve.eval(t0)) - center;
            let sweep = (t1 - t0) * sense;
            if (sweep.abs() - TAU).abs() <= tol::ANGULAR {
                // A whole circle runs from angle 0: its loop is that circle alone.
                Segment::Circle {
                    center,
                    radius: c.radius,
                    ccw: sweep > 0.0,
                }
            } else {
                Segment::Arc {
                    center,
                    radius: c.radius,
                    start: start.y.atan2(start.x),
                    sweep,
                }
            }
        }
        Curve::Ellipse(e) => {
            let sense = e.frame.z.dot(fr.z).signum();
            let m = fr.dir_to_local(e.frame.x);
            Segment::Ellipse {
                center: flat(e.frame.origin),
                rotation: m.y.atan2(m.x),
                major: e.major,
                minor: e.minor,
                start: t0 * sense,
                sweep: (t1 - t0) * sense,
            }
        }
        // One rational Bézier span, its knots only at its two ends: the part of it between the
        // ends, cut exactly (de Casteljau), run either way.
        Curve::Nurbs(n) if n.knots().len() == 2 * (n.degree() + 1) => {
            let weights = n
                .weights()
                .map_or_else(|| vec![1.0; n.control_points().len()], <[f64]>::to_vec);
            let (k0, k1) = (n.knots()[0], n.knots()[n.knots().len() - 1]);
            let (a, z) = ((t0.min(t1) - k0) / (k1 - k0), (t0.max(t1) - k0) / (k1 - k0));
            let (mut ctrl, mut weights) = if a <= 1e-12 && z >= 1.0 - 1e-12 {
                (n.control_points().to_vec(), weights)
            } else {
                bezier_part(n.control_points(), &weights, a.max(0.0), z.min(1.0))
            };
            if t1 < t0 {
                ctrl.reverse();
                weights.reverse();
            }
            Segment::Bezier {
                ctrl: ctrl.iter().map(|&p| flat(p)).collect(),
                weights,
            }
        }
        // A whole spline (a closed one round its period), run either way.
        Curve::BSpline(b)
            if {
                let (lo, hi) = b.domain();
                let (a, z) = (t0.min(t1), t0.max(t1));
                (a - lo).abs() <= 1e-12 * (hi - lo) && (z - hi).abs() <= 1e-12 * (hi - lo)
            } =>
        {
            Segment::Spline {
                curve: b.transformed(&fr.to_transform().inverse()),
                reversed: t1 < t0,
            }
        }
        // Part of a spline, within one period of a closed one: that stretch cut out exactly, its
        // ends' knots raised to the degree by knot insertion (Piegl and Tiller, The NURBS Book,
        // 2nd ed., §5.2 and §5.3).
        Curve::BSpline(b) => {
            let (lo, hi) = b.domain();
            let (mut a, mut z) = (t0.min(t1), t0.max(t1));
            if let Some(p) = b.period() {
                let k = ((a - lo) / p + 1e-12).floor() * p;
                (a, z) = (a - k, z - k);
            }
            let slack = 1e-12 * (hi - lo);
            if a < lo - slack || z > hi + slack || z - a <= slack {
                return unsupported("the slab of a face on a stretch of a spline across its seam");
            }
            let pts: Vec<[f64; 4]> = b
                .control_points()
                .iter()
                .map(|c| [c.x, c.y, c.z, 1.0])
                .collect();
            let (knots, pts) =
                crate::geom::spline_piece(b.degree(), b.knots(), &pts, (a.max(lo), z.min(hi)));
            let ctrl = pts.iter().map(|h| Vec3::new(h[0], h[1], h[2])).collect();
            Segment::Spline {
                curve: crate::geom::BSpline::new(b.degree(), knots, ctrl)?
                    .transformed(&fr.to_transform().inverse()),
                reversed: t1 < t0,
            }
        }
        other => {
            return unsupported(&format!(
                "the slab of a plane face bounded by {} edge",
                other.a_kind()
            ));
        }
    })
}

/// A plane face's slab: the face extruded along its normal.
fn plane_slab(s: &Brep, f: FaceId, by: f64, feature: &str) -> Result<Brep> {
    let face = s.face(f);
    let Surface::Plane(p) = &face.surface else {
        unreachable!("a plane face")
    };
    let outward = if face.reversed { -p.frame.z } else { p.frame.z };
    let fr = Frame::new(p.frame.origin, outward * by.signum(), p.frame.x)?;
    let mut loops = Vec::new();
    for &lp in &face.loops {
        let mut segments = Vec::new();
        for &c in &s.lp(lp).coedges {
            let co = s.coedge(c);
            let x = s.edge(co.edge);
            let Some(curve) = &x.curve else { continue };
            let range = if co.reversed {
                (x.range.1, x.range.0)
            } else {
                x.range
            };
            segments.push(NamedSegment::new(segment_on(&fr, curve, range)?, "slab"));
        }
        if !segments.is_empty() {
            loops.push(ProfileLoop { segments });
        }
    }
    // The outer loop first: it bounds the most area.
    loops.sort_by(|a, b| b.signed_area2().abs().total_cmp(&a.signed_area2().abs()));
    extrude(&Profile { loops }, &fr, by.abs(), feature)
}

/// An extrusion face's slab, where the face is a whole closed plane curve extruded square to its
/// plane between two copies of the curve: the region the curve sweeps moving `by` along its
/// normal, bounded by the curve and its parallel at that distance with the parallel's loops past
/// the curve's radius of curvature trimmed where it crosses itself (Farouki and Neff 1990),
/// extruded. The points of those loops lie nearer the curve elsewhere, so the trim loses nothing.
fn extruded_slab(ctx: &Ctx, s: &Brep, f: FaceId, by: f64, feature: &str) -> Result<Brep> {
    extruded_slab_of(ctx, s, &[f], by, feature)
}

/// [`extruded_slab`] of faces `fs` together, all on one extrusion and facing one way, which
/// between them run round its whole curve: a closed curve split into stretches, as an ellipse
/// drawn in two halves, whose parallel past its radius of curvature can only be trimmed whole.
fn extruded_slab_of(ctx: &Ctx, s: &Brep, fs: &[FaceId], by: f64, feature: &str) -> Result<Brep> {
    let f = fs[0];
    let face = s.face(f);
    let Surface::Extrusion(ex) = &face.surface else {
        unreachable!("an extrusion face")
    };
    if fs[1..]
        .iter()
        .any(|&g| s.face(g).surface != face.surface || s.face(g).reversed != face.reversed)
    {
        return unsupported("the slab of extrusion faces on different surfaces");
    }
    let curve = &ex.curve;
    let Some(up) = ex.dir.unit() else {
        return unsupported("the slab of an extrusion along no direction");
    };
    let Some(period) = curve.period() else {
        if fs.len() > 1 {
            return unsupported("the slab of extrusion faces of an open curve together");
        }
        return open_extruded_slab(ctx, s, f, curve, up, by, feature);
    };
    let u0 = curve.domain().0;
    let base = curve.eval(u0);
    let height = |p: Point3| (p - base).dot(up);
    let length = |c: &Curve, (t0, t1): (f64, f64)| {
        let at = |j: usize| c.eval(t0 + (t1 - t0) * j as f64 / 256.0);
        (0..256).map(|k| at(k).dist(at(k + 1))).sum::<f64>()
    };
    if (0..64).any(|k| height(curve.eval(u0 + period * k as f64 / 64.0)).abs() > tol::LINEAR) {
        return unsupported("the slab of an extrusion of a curve off the plane square to it");
    }
    // The face must run between two copies of the whole curve, joined by its seam.
    let mut rims: Vec<(f64, f64)> = Vec::new();
    for &lp in fs.iter().flat_map(|&g| &s.face(g).loops) {
        for &c in &s.lp(lp).coedges {
            let x = s.edge(s.coedge(c).edge);
            let Some(c) = &x.curve else {
                return unsupported("the slab of an extrusion face with a pole");
            };
            let (t0, t1) = x.range;
            let hs = [t0, 0.5 * (t0 + t1), t1].map(|t| height(c.eval(t)));
            if hs.iter().all(|h| (h - hs[0]).abs() <= tol::LINEAR) {
                rims.push((hs[0], length(c, x.range)));
            } else if !matches!(c, Curve::Line(l) if l.dir.cross(up).norm() <= tol::ANGULAR) {
                return unsupported(
                    "the slab of an extrusion face bounded by other than copies of its curve",
                );
            }
        }
    }
    let (Some(lo), Some(hi)) = (
        rims.iter().map(|r| r.0).min_by(f64::total_cmp),
        rims.iter().map(|r| r.0).max_by(f64::total_cmp),
    ) else {
        return unsupported("the slab of an extrusion face with no rim");
    };
    let whole = length(curve, (u0, u0 + period));
    let rim = |h: f64| {
        rims.iter()
            .filter(|r| (r.0 - h).abs() <= tol::LINEAR)
            .map(|r| r.1)
            .sum::<f64>()
    };
    let off = |h: f64| (h - lo).abs() > tol::LINEAR && (h - hi).abs() > tol::LINEAR;
    // One face on a stretch of the closed curve is the slab of that stretch.
    let short = |h: f64| rim(h) < (1.0 - 1e-3) * whole;
    if fs.len() == 1 && hi - lo > tol::LINEAR && !rims.iter().any(|r| off(r.0)) && short(lo) {
        return open_extruded_slab(ctx, s, f, curve, up, by, feature);
    }
    if hi - lo <= tol::LINEAR
        || rims.iter().any(|r| off(r.0))
        || (rim(lo) - whole).abs() > 1e-3 * whole
        || (rim(hi) - whole).abs() > 1e-3 * whole
    {
        return unsupported("the slab of an extrusion face round less than its whole curve");
    }
    let fr = Frame::from_axis(base + up * lo, up)?;
    let flat = |v: Vec3| {
        let l = fr.dir_to_local(v);
        Vec2::new(l.x, l.y)
    };
    let eval = |u: f64| {
        let (p, d, dd) = curve.d2(u);
        let l = fr.to_local(p);
        (Vec2::new(l.x, l.y), flat(d), flat(dd))
    };
    let own = curve.breakpoints(u0, u0 + period);
    let closed = parallel::Stretch {
        eval: &eval,
        start: u0,
        end: u0 + period,
        closed: true,
        breaks: &own,
    };
    let mut breaks = own.clone();
    // The surface's normal is q′ × up, the right side of the curve's direction in the frame.
    let side = if face.reversed { 1.0 } else { -1.0 } * by.signum();
    let d = by.abs();
    breaks.extend(breaks.clone().iter().map(|b| b + period));
    let mut loops = vec![whole_loop(&fr, curve, u0, period)?];
    for ranges in parallel::trimmed(&closed, side, d)? {
        let at = |u: f64| {
            let q = closed.parallel(u, side, d).0;
            Point3::new(q.x, q.y, 0.0)
        };
        let mut segments = Vec::new();
        // A loop of one piece that closes where the parallel crosses itself (a lobe left where a
        // neck is cut through) is no closed curve: it is drawn in two halves.
        let ranges: Vec<(f64, f64)> = match ranges[..] {
            [(a, b)] if b - a < period - 1e-12 => {
                let m = 0.5 * (a + b);
                vec![(a, m), (m, b)]
            }
            _ => ranges,
        };
        for &(a, b) in &ranges {
            let fit = super::tweak::fit_offset_curve(
                &at,
                (a, b),
                (b - a >= period - 1e-12).then_some(b - a),
                &breaks,
            )?;
            segments.push(NamedSegment::new(
                Segment::Spline {
                    curve: fit,
                    reversed: false,
                },
                "slab",
            ));
        }
        loops.push(ProfileLoop { segments });
    }
    loops.sort_by(|a, b| b.signed_area2().abs().total_cmp(&a.signed_area2().abs()));
    extrude(&Profile { loops }, &fr, hi - lo, feature)
}

/// An extrusion face's slab, where the face is a stretch of an open plane curve extruded square to
/// its plane, bounded by two copies of the stretch and the two lines its ends sweep: the region
/// between the stretch and its parallel at `by` along its normal, joined by the normals at its
/// ends, extruded. The parallel must not run past the curve's radius of curvature anywhere, where
/// it would turn back on itself.
fn open_extruded_slab(
    ctx: &Ctx,
    s: &Brep,
    f: FaceId,
    curve: &Curve,
    up: Vec3,
    by: f64,
    feature: &str,
) -> Result<Brep> {
    let face = s.face(f);
    let mut ends: Vec<f64> = Vec::new();
    let mut rims: Vec<f64> = Vec::new();
    let (u0, u1) = curve.domain();
    let base = curve.eval(u0);
    let height = |p: Point3| (p - base).dot(up);
    for &lp in &face.loops {
        for &c in &s.lp(lp).coedges {
            let x = s.edge(s.coedge(c).edge);
            let Some(c) = &x.curve else {
                return unsupported("the slab of an extrusion face with a pole");
            };
            let (t0, t1) = x.range;
            let hs = [t0, 0.5 * (t0 + t1), t1].map(|t| height(c.eval(t)));
            if hs.iter().all(|h| (h - hs[0]).abs() <= tol::LINEAR) {
                if !rims.iter().any(|r| (r - hs[0]).abs() <= tol::LINEAR) {
                    rims.push(hs[0]);
                }
            } else if matches!(c, Curve::Line(l) if l.dir.cross(up).norm() <= tol::ANGULAR) {
                let u = face.surface.project(c.eval(t0)).x;
                if !ends.iter().any(|e| (e - u).abs() <= 1e-9 * (u1 - u0)) {
                    ends.push(u);
                }
            } else {
                return unsupported(
                    "the slab of an extrusion face bounded by other than copies of its curve",
                );
            }
        }
    }
    let (&[lo, hi], &[ua, ub]) = (&rims[..], &ends[..]) else {
        return unsupported("the slab of an extrusion face other than one stretch of its curve");
    };
    let ((lo, hi), (ua, ub)) = ((lo.min(hi), lo.max(hi)), (ua.min(ub), ua.max(ub)));
    // On a closed curve the stretch is the one between the ends that holds the face's inside.
    let (ua, ub) = match curve.period() {
        Some(p) => {
            let Some(uv) = boolean::face_domain(s, f).interior_point() else {
                return unsupported("the slab of a face with no inside");
            };
            let m = uv.x;
            // The arc from one end forward to the other that `m` lies on.
            let (from, to) = if (m - ua).rem_euclid(p) < (ub - ua).rem_euclid(p) {
                (ua, ub)
            } else {
                (ub, ua)
            };
            let start = m - (m - from).rem_euclid(p);
            (start, start + (to - from).rem_euclid(p))
        }
        None => (ua, ub),
    };
    if (0..=64).any(|k| height(curve.eval(ua + (ub - ua) * k as f64 / 64.0)).abs() > tol::LINEAR) {
        return unsupported("the slab of an extrusion of a curve off the plane square to it");
    }
    let fr = Frame::from_axis(base + up * lo, up)?;
    let flat = |v: Vec3| {
        let l = fr.dir_to_local(v);
        Vec2::new(l.x, l.y)
    };
    // The surface's normal is q′ × up, the right side of the curve's direction in the frame.
    let side = if face.reversed { 1.0 } else { -1.0 } * by.signum();
    let d = by.abs();
    let parallel = |u: f64| {
        let (p, dp, ddp) = curve.d2(u);
        let l = fr.to_local(p);
        let (dp, ddp) = (flat(dp), flat(ddp));
        let n = dp.perp() * (side / dp.norm());
        (Vec2::new(l.x, l.y) + n * d, n.dot(ddp) / dp.dot(dp))
    };
    let point_at = |p: Point3| {
        let l = fr.to_local(p);
        Vec2::new(l.x, l.y)
    };
    let eval = |u: f64| {
        let (p, dp, ddp) = curve.d2(u);
        (point_at(p), flat(dp), flat(ddp))
    };
    let breaks = curve.breakpoints(ua, ub);
    let stretch_of = |a: f64, b: f64| parallel::Stretch {
        eval: &eval,
        start: a,
        end: b,
        closed: false,
        breaks: &breaks,
    };
    // Where distant parts of the stretch come within `d` of each other (an arch's legs moved
    // together), the parallel crosses a distant part of itself and the region the stretch sweeps
    // overlaps itself: the slab is then the union of the slabs of the pieces of the stretch cut
    // between the parameters of each such crossing. Each piece is drawn exactly, a Bézier span by
    // de Casteljau's subdivision (Farin 2002, §4.6), a spline's by knot insertion.
    let ranges = parted(ua, ub, stretch_of, side, d)?;
    let mut parts = Vec::new();
    for &(a, b) in &ranges {
        let folds =
            (0..=1024).any(|k| d * parallel(a + (b - a) * k as f64 / 1024.0).1 >= 1.0 - 1e-6);
        let stretch = segment_on(&fr, curve, (a, b))?;
        let at = |u: f64| {
            let q = parallel(u).0;
            Point3::new(q.x, q.y, 0.0)
        };
        // Past the curve's radius of curvature the parallel loops over itself: it is trimmed where
        // it crosses itself, and each piece between crossings fitted on its own, its ends on the
        // exact crossings, so the pieces meet there.
        let pieces = if folds {
            let mut chains = parallel::trimmed(&stretch_of(a, b), side, d)?;
            chains.pop().unwrap_or_default()
        } else {
            vec![(a, b)]
        };
        let point = |u: f64| point_at(curve.eval(u));
        let line = |p: Vec2, q: Vec2| NamedSegment::new(Segment::Line { a: p, b: q }, "slab");
        let mut segments = vec![
            NamedSegment::new(stretch, "slab"),
            line(point(b), parallel(b).0),
        ];
        for &(s, t) in pieces.iter().rev() {
            let fit = super::tweak::fit_offset_curve(&at, (s, t), None, &breaks)?;
            segments.push(NamedSegment::new(
                Segment::Spline {
                    curve: fit,
                    reversed: true,
                },
                "slab",
            ));
        }
        segments.push(line(parallel(a).0, point(a)));
        parts.push(extrude(
            &Profile {
                loops: vec![ProfileLoop { segments }],
            },
            &fr,
            hi - lo,
            feature,
        )?);
    }
    union_of(ctx, parts)
}

/// The rational Bézier `ctrl`, `weights` over `s ∈ [0, 1]`, cut to `[s0, s1]` and run over
/// `[0, 1]` again: de Casteljau's algorithm on the homogeneous points, split at `s0` keeping the
/// right part, then at where `s1` falls in it keeping the left (Farin 2002, §4.6 and §13.2).
fn bezier_part(ctrl: &[Point3], weights: &[f64], s0: f64, s1: f64) -> (Vec<Point3>, Vec<f64>) {
    let split = |pts: &[(Vec3, f64)], s: f64, right: bool| -> Vec<(Vec3, f64)> {
        let mut row: Vec<(Vec3, f64)> = pts.to_vec();
        let mut left = vec![row[0]];
        let mut rightmost = vec![row[row.len() - 1]];
        while row.len() > 1 {
            row = row
                .windows(2)
                .map(|w| {
                    (
                        w[0].0 * (1.0 - s) + w[1].0 * s,
                        w[0].1 * (1.0 - s) + w[1].1 * s,
                    )
                })
                .collect();
            left.push(row[0]);
            rightmost.push(row[row.len() - 1]);
        }
        if right {
            rightmost.reverse();
            rightmost
        } else {
            left
        }
    };
    let homogeneous: Vec<(Vec3, f64)> = ctrl
        .iter()
        .zip(weights)
        .map(|(&p, &w)| (p * w, w))
        .collect();
    let tail = split(&homogeneous, s0, true);
    let part = split(&tail, (s1 - s0) / (1.0 - s0), false);
    (
        part.iter().map(|&(p, w)| p * (1.0 / w)).collect(),
        part.iter().map(|&(_, w)| w).collect(),
    )
}

/// A face of a surface of revolution's slab, where its turned curve lies in a half plane bounded
/// by its axis and the face turns a whole turn between parallels about the axis (and poles), or
/// part of a turn between two meridians as well: the region in that half plane between the
/// meridian's stretch, its parallel at `by` along its normal and the normals at the stretch's
/// ends, turned as the face turns. The surface's normals lie in its meridian half planes, so a
/// part of a turn sweeps only the points between its two meridians' half planes, which bound the
/// slab. Past the meridian's radius of curvature its parallel loops over itself and is trimmed
/// where it crosses itself (Farouki and Neff 1990), as an extrusion's is. A region reaching past
/// the axis is refused.
fn revolved_slab(ctx: &Ctx, s: &Brep, f: FaceId, by: f64, feature: &str) -> Result<Brep> {
    let face = s.face(f);
    let surface = &face.surface;
    let Surface::Revolution(r) = surface else {
        unreachable!("a revolution face")
    };
    if !super::tweak::in_meridian_plane(r) {
        return unsupported("the slab of a revolution of a curve off every plane through its axis");
    }
    let Some(axis) = r.axis.unit() else {
        return unsupported("the slab of a revolution about no direction");
    };
    let curve = &r.curve;
    // The face's stretch of the meridian, and the turn it makes: a whole one, or from the
    // meridian at angle `lo.x` round to the one at `hi.x`.
    let (lo, hi) = super::tweak::face_params(s, f);
    let (v0, v1) = (lo.y, hi.y);
    let Some(period) = surface.u_period() else {
        return unsupported("the slab of a face of revolution with no period round its axis");
    };
    if v1 - v0 <= 0.0 || hi.x - lo.x <= 0.0 {
        return unsupported("the slab of a face of revolution with no extent");
    }
    let whole = hi.x - lo.x >= period - 1e-9 * period;
    let (from, turn) = if whole {
        (0.0, TAU)
    } else {
        (lo.x, hi.x - lo.x)
    };
    // The meridian half planes a part of a turn runs between, each by its unit normal: the
    // direction the turn sweeps there.
    let meridians: Vec<Vec3> = if whole {
        Vec::new()
    } else {
        [lo.x, hi.x]
            .iter()
            .map(|&u| {
                let (_, du, _) = surface.d1(u, 0.5 * (v0 + v1));
                du.unit().unwrap_or(Vec3::ZERO)
            })
            .collect()
    };
    let on_meridian = |c: &Curve, (t0, t1): (f64, f64)| {
        meridians.iter().any(|&m| {
            m != Vec3::ZERO
                && (0..=4).all(|k| {
                    let p = c.eval(t0 + (t1 - t0) * k as f64 / 4.0);
                    (p - r.origin).dot(m).abs() <= tol::LINEAR
                })
        })
    };
    let mut uses: HashMap<EdgeId, usize> = HashMap::default();
    for &lp in &face.loops {
        for &c in &s.lp(lp).coedges {
            *uses.entry(s.coedge(c).edge).or_default() += 1;
        }
    }
    for (&e, &n) in &uses {
        let x = s.edge(e);
        match &x.curve {
            None => {}
            Some(_) if n == 2 => {}
            Some(Curve::Circle(c))
                if c.frame.z.cross(axis).norm() <= tol::ANGULAR
                    && (c.frame.origin - r.origin).cross(axis).norm() <= tol::LINEAR => {}
            Some(c) if on_meridian(c, x.range) => {}
            Some(_) => {
                return unsupported(
                    "the slab of a face of revolution bounded by other than its parallels and \
                     two meridians",
                );
            }
        }
    }
    // The half plane the meridian lies in: ρ out along `radial`, h along the axis.
    let off = |p: Point3| {
        let q = p - r.origin;
        q - axis * q.dot(axis)
    };
    let Some(radial) = (0..=8)
        .map(|k| off(curve.eval(v0 + (v1 - v0) * k as f64 / 8.0)))
        .max_by(|a, b| a.norm().total_cmp(&b.norm()))
        .and_then(|v| v.unit())
    else {
        return unsupported("the slab of a revolution whose meridian lies on its axis");
    };
    let plane = Frame::new(r.origin, radial.cross(axis), radial)?;
    // The half plane the turn starts from, where the profile drawn in `plane` is placed: a point
    // the turn carries past the axis lies outside a part of a turn, but that is refused below.
    let starts = crate::math::Transform::rotation(r.origin, axis, from).vector(radial);
    let start = Frame::new(r.origin, starts.cross(axis), starts)?;
    let flat = |v: Vec3| {
        let l = plane.dir_to_local(v);
        Vec2::new(l.x, l.y)
    };
    let point_at = |p: Point3| {
        let l = plane.to_local(p);
        Vec2::new(l.x, l.y)
    };
    let eval = |v: f64| {
        let (p, dp, ddp) = curve.d2(v);
        (point_at(p), flat(dp), flat(ddp))
    };
    if (0..=64).any(|k| eval(v0 + (v1 - v0) * k as f64 / 64.0).0.x < -tol::LINEAR) {
        return unsupported("the slab of a revolution whose meridian crosses its axis");
    }
    // The side the slab lies on: the face's outward normal, `by`'s way, at a point inside it,
    // against the meridian's left normal there.
    let dom = boolean::face_domain(s, f);
    let Some(uv) = dom.interior_point() else {
        return unsupported("the slab of a face with no inside");
    };
    if !whole && !(uv.x > lo.x && uv.x < hi.x) {
        return unsupported("the slab of part of a turn whose inside lies off its meridians");
    }
    let p = surface.eval(uv.x, uv.y);
    let n3 = surface.normal(uv.x, uv.y) * if face.reversed { -1.0 } else { 1.0 };
    let Some(out) = off(p).unit() else {
        return unsupported("the slab of a face of revolution whose inside lies on its axis");
    };
    let n2 = Vec2::new(n3.dot(out), n3.dot(axis));
    let side = n2.dot(eval(uv.y).1.perp()).signum() * by.signum();
    let d = by.abs();
    let breaks = curve.breakpoints(v0, v1);
    let stretch_of = |a: f64, b: f64| parallel::Stretch {
        eval: &eval,
        start: a,
        end: b,
        closed: false,
        breaks: &breaks,
    };
    // Where distant parts of the meridian come within `d` of each other the region it sweeps
    // overlaps itself, and the slab is the union of its pieces' slabs, as an extrusion's is.
    let ranges = parted(v0, v1, stretch_of, side, d)?;
    let mut parts = Vec::new();
    for &(v0, v1) in &ranges {
        let stretch = stretch_of(v0, v1);
        let pieces = parallel::trimmed(&stretch, side, d)?
            .pop()
            .unwrap_or_default();
        let at = |v: f64| {
            let q = stretch.parallel(v, side, d).0;
            Point3::new(q.x, q.y, 0.0)
        };
        if pieces
            .iter()
            .any(|&(a, b)| (0..=64).any(|k| at(a + (b - a) * k as f64 / 64.0).x < -tol::LINEAR))
        {
            return unsupported("the slab of a face of revolution carried past its axis");
        }
        let own = segment_on(&plane, curve, (v0, v1))?;
        let line = |a: Vec2, b: Vec2| NamedSegment::new(Segment::Line { a, b }, "slab");
        let ends = |v: f64| (eval(v).0, stretch.parallel(v, side, d).0);
        let mut segments = vec![NamedSegment::new(own, "slab")];
        let (c1, q1) = ends(v1);
        segments.push(line(c1, q1));
        for &(a, b) in pieces.iter().rev() {
            let fit = super::tweak::fit_offset_curve(&at, (a, b), None, &breaks)?;
            segments.push(NamedSegment::new(
                Segment::Spline {
                    curve: fit,
                    reversed: true,
                },
                "slab",
            ));
        }
        let (c0, q0) = ends(v0);
        segments.push(line(q0, c0));
        parts.push(revolve(
            &Profile {
                loops: vec![ProfileLoop { segments }],
            },
            &start,
            r.origin,
            axis,
            turn,
            feature,
        )?);
    }
    union_of(ctx, parts)
}

/// `(t0, t1)` cut where the parallel of the stretch `stretch_of` gives over it crosses a distant
/// part of itself, so that no piece holds both parameters of any such crossing: each crossing
/// `(a, b)` is a parameter interval the cuts must part, and the fewest cuts that part them all are
/// found greedily, the intervals taken by their far ends as in scheduling them (Kleinberg and
/// Tardos, Algorithm Design, 2006, §4.1), each cut in the middle of the stretch the intervals it
/// parts share. A piece's crossings are some of the whole's, all parted, so no piece crosses itself
/// so; that is checked on each piece's own, finer samples, and an error where one still does.
fn parted<'a>(
    t0: f64,
    t1: f64,
    stretch_of: impl Fn(f64, f64) -> parallel::Stretch<'a>,
    side: f64,
    d: f64,
) -> Result<Vec<(f64, f64)>> {
    // A crossing not closed by Newton's method is taken as none, as the fit's own test takes it.
    let pairs =
        |a: f64, b: f64| parallel::far_pairs(&stretch_of(a, b), side, d).unwrap_or_default();
    let mut intervals = pairs(t0, t1);
    if intervals.is_empty() {
        return Ok(vec![(t0, t1)]);
    }
    intervals.sort_by(|x, y| x.1.total_cmp(&y.1));
    let mut cuts = Vec::new();
    let mut group: Option<(f64, f64)> = None;
    for (a, b) in intervals {
        group = match group {
            Some((lo, hi)) if a < hi => Some((lo.max(a), hi)),
            Some((lo, hi)) => {
                cuts.push(0.5 * (lo + hi));
                Some((a, b))
            }
            None => Some((a, b)),
        };
    }
    if let Some((lo, hi)) = group {
        cuts.push(0.5 * (lo + hi));
    }
    let mut ranges = Vec::new();
    let mut at = t0;
    for c in cuts {
        ranges.push((at, c));
        at = c;
    }
    ranges.push((at, t1));
    if ranges.iter().any(|&(a, b)| !pairs(a, b).is_empty()) {
        return unsupported("the slab of a face whose parallel crosses a distant part of itself");
    }
    Ok(ranges)
}

/// The union of `parts`, or the one part.
fn union_of(ctx: &Ctx, mut parts: Vec<Brep>) -> Result<Brep> {
    if parts.len() == 1 {
        return Ok(parts.pop().expect("one part"));
    }
    boolean::twins::union_all_in(ctx, &parts.iter().collect::<Vec<_>>())
}

/// The loop of the whole closed `curve` drawn in `fr`'s xy plane, in two halves where it is no
/// closed profile segment on its own.
fn whole_loop(fr: &Frame, curve: &Curve, u0: f64, period: f64) -> Result<ProfileLoop> {
    let segments = match curve {
        Curve::BSpline(b) => vec![Segment::Spline {
            curve: b.transformed(&fr.to_transform().inverse()),
            reversed: false,
        }],
        _ => vec![
            segment_on(fr, curve, (u0, u0 + 0.5 * period))?,
            segment_on(fr, curve, (u0 + 0.5 * period, u0 + period))?,
        ],
    };
    Ok(ProfileLoop {
        segments: segments
            .into_iter()
            .map(|g| NamedSegment::new(g, "slab"))
            .collect(),
    })
}

/// A stretch of a parameter, from its first value to its second.
type Span = (f64, f64);

/// Where a face of revolution lies in its meridian half plane, `(ρ, h)` out from and along its
/// axis: a line (a cylinder's or cone's) or a circle (a sphere's or torus's).
enum Meridian {
    Line { a: Vec2, dir: Vec2 },
    Circle { c: Vec2, r: f64 },
}

/// A face of revolution's slab, every point `p + s·n` for `p` on it and `s` from 0 to `by`: the
/// region its meridian sweeps moving along its normal, each part of the meridian the face holds
/// turned as far as the face holds it. What the sweep carries past the axis is that part of the
/// region mirrored across the axis and turned over the opposite angles; over part of a turn it
/// touches the rest only along the axis.
fn turned_slab(s: &Brep, f: FaceId, by: f64, feature: &str) -> Result<Brep> {
    let face = s.face(f);
    let surface = &face.surface;
    let (sf, meridian) = match surface {
        Surface::Cylinder(c) => (
            c.frame,
            Meridian::Line {
                a: Vec2::new(c.radius, 0.0),
                dir: Vec2::new(0.0, 1.0),
            },
        ),
        Surface::Cone(c) => {
            let (sa, ca) = c.half_angle.sin_cos();
            (
                c.frame,
                Meridian::Line {
                    a: Vec2::new(c.radius, 0.0),
                    dir: Vec2::new(sa, ca),
                },
            )
        }
        Surface::Sphere(sp) => (
            sp.frame,
            Meridian::Circle {
                c: Vec2::ZERO,
                r: sp.radius,
            },
        ),
        Surface::Torus(t) => (
            t.frame,
            Meridian::Circle {
                c: Vec2::new(t.major, 0.0),
                r: t.minor,
            },
        ),
        _ => unreachable!("a surface of revolution"),
    };
    let half_plane = |p: Point3| {
        let l = sf.to_local(p);
        Vec2::new(l.x.hypot(l.y), l.z)
    };
    // The face must be bounded by parallels about its axis, its seam and its poles, and meridians,
    // none or at least two: each part of it turns a whole turn, or from one meridian to the next,
    // between two parallels' places on the meridian.
    let angle_of = |p: Point3| {
        let l = sf.to_local(p);
        l.y.atan2(l.x)
    };
    let meridian_at = |c: &Curve, (t0, t1): (f64, f64)| {
        let ps: Vec<Point3> = (0..=4)
            .map(|k| c.eval(t0 + (t1 - t0) * k as f64 / 4.0))
            .collect();
        let off = ps
            .iter()
            .copied()
            .find(|&p| half_plane(p).x > tol::LINEAR)?;
        let n = sf.z.cross(off - sf.origin).unit()?;
        ps.iter()
            .all(|&p| (p - sf.origin).dot(n).abs() <= tol::LINEAR)
            .then(|| angle_of(off))
    };
    let mut meridians: Vec<f64> = Vec::new();
    let mut uses: HashMap<EdgeId, usize> = HashMap::default();
    for &lp in &face.loops {
        for &c in &s.lp(lp).coedges {
            *uses.entry(s.coedge(c).edge).or_default() += 1;
        }
    }
    let mut ends: Vec<Vec2> = Vec::new();
    for (&e, &n) in &uses {
        let x = s.edge(e);
        let at = match &x.curve {
            None => half_plane(s.vertex(x.start).point),
            Some(Curve::Circle(c))
                if c.frame.z.cross(sf.z).norm() <= tol::ANGULAR
                    && sf
                        .to_local(c.frame.origin)
                        .x
                        .hypot(sf.to_local(c.frame.origin).y)
                        <= tol::LINEAR =>
            {
                Vec2::new(c.radius, (c.frame.origin - sf.origin).dot(sf.z))
            }
            // A seam runs along the meridian, its ends on the parallels.
            Some(_) if n == 2 => continue,
            Some(c) => {
                let Some(a) = meridian_at(c, x.range) else {
                    return unsupported(
                        "the slab of a face of revolution bounded by other than its parallels",
                    );
                };
                let apart = |b: &f64| (a - b + PI).rem_euclid(TAU) - PI;
                if !meridians.iter().any(|b| apart(b).abs() <= tol::ANGULAR) {
                    meridians.push(a);
                }
                continue;
            }
        };
        if !ends.iter().any(|q| q.dist(at) <= tol::LINEAR) {
            ends.push(at);
        }
    }
    let dom = boolean::face_domain(s, f);
    let Some(uv) = dom.interior_point() else {
        return unsupported("the slab of a face with no inside");
    };
    let inner = half_plane(surface.eval(uv.x, uv.y));
    let n3 = surface.normal(uv.x, uv.y);
    let radial = {
        let l = sf.to_local(surface.eval(uv.x, uv.y));
        sf.x * l.x + sf.y * l.y
    };
    let n = Vec2::new(n3.dot(radial.unit().unwrap_or(sf.x)), n3.dot(sf.z))
        * if face.reversed {
            -by.signum()
        } else {
            by.signum()
        };
    let t = by.abs();
    // The face's bounding meridians cut the turn into wedges, and its parallels cut the meridian
    // into stretches. No boundary crosses a cell, a wedge by a stretch, so the cell's middle
    // decides whether the face holds all of it or none: the same parallels and meridians can
    // enclose one cell or every other one.
    let mut ms = meridians.clone();
    ms.sort_by(f64::total_cmp);
    let wedges: Vec<Span> = match ms.len() {
        0 => vec![(0.0, TAU)],
        1 => {
            return unsupported("the slab of a face of revolution bounded by a single meridian");
        }
        k => (0..k)
            .map(|i| (ms[i], (ms[(i + 1) % k] - ms[i]).rem_euclid(TAU)))
            .collect(),
    };
    // The stretches, each from one parallel's place on the meridian to the next's, by the
    // surface's second parameter. A circle runs round, its last stretch back to its first
    // parallel, except a sphere's, whose half from pole to pole covers the sphere.
    let along = |p: Vec2| match meridian {
        Meridian::Line { a, dir } => (p - a).dot(dir),
        Meridian::Circle { c, .. } => (p.y - c.y).atan2(p.x - c.x),
    };
    let mut cuts: Vec<f64> = ends.iter().map(|&p| along(p)).collect();
    let sphere = matches!(surface, Surface::Sphere(_));
    if sphere {
        cuts.extend([-0.5 * PI, 0.5 * PI]);
    }
    let gap = match meridian {
        Meridian::Line { .. } => tol::LINEAR,
        Meridian::Circle { .. } => tol::ANGULAR,
    };
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|x, y| (*x - *y).abs() <= gap);
    let round = matches!(meridian, Meridian::Circle { .. }) && !sphere;
    let stretches: Vec<Span> = match (&meridian, cuts.len()) {
        (Meridian::Line { .. }, 0) => return unsupported("the slab of an unbounded face"),
        (Meridian::Line { .. }, 1) => {
            return unsupported("the slab of a face with no length along its meridian");
        }
        (_, 0) => vec![(along(inner), along(inner) + TAU)],
        (_, 1) => vec![(cuts[0], cuts[0] + TAU)],
        _ => {
            let mut s: Vec<Span> = cuts.windows(2).map(|w| (w[0], w[1])).collect();
            if round {
                s.push((cuts[cuts.len() - 1], cuts[0] + TAU));
            }
            s
        }
    };
    // Each wedge's runs of consecutive stretches the face holds, a run round the end of a circle
    // joined across it.
    let runs_in = |(u, span): Span| {
        let held: Vec<bool> = stretches
            .iter()
            .map(|&(v, w)| {
                let p = surface.eval(u + 0.5 * span, 0.5 * (v + w));
                dom.locate(p) != boolean::domain::Where::Outside
            })
            .collect();
        let mut runs: Vec<Span> = Vec::new();
        for (i, &(v, w)) in stretches.iter().enumerate() {
            if !held[i] {
                continue;
            }
            match runs.last_mut() {
                Some(run) if i > 0 && held[i - 1] => run.1 = w,
                _ => runs.push((v, w)),
            }
        }
        if round && runs.len() > 1 && held[0] && held[held.len() - 1] {
            let last = runs.pop().expect("two runs");
            runs[0] = (last.0, runs[0].1 + TAU);
        }
        runs
    };
    // Neighbouring wedges that hold the same runs turn as one.
    let mut turns: Vec<(Span, Vec<Span>)> = Vec::new();
    for w in wedges {
        let runs = runs_in(w);
        match turns.last_mut() {
            Some(((_, span), prev)) if *prev == runs => *span += w.1,
            _ => turns.push((w, runs)),
        }
    }
    if turns.len() > 1 && turns[0].1 == turns[turns.len() - 1].1 {
        let ((from, span), _) = turns.pop().expect("two turns");
        turns[0].0 = (from, span + turns[0].0.1);
    }
    let mut pieces = Vec::new();
    for (turn, runs) in turns {
        for (lo, hi) in runs {
            match meridian {
                Meridian::Line { a, dir } => {
                    if hi - lo <= tol::LINEAR {
                        return unsupported("the slab of a face with no length along its meridian");
                    }
                    let (p, q) = (a + dir * lo, a + dir * hi);
                    let m = Vec2::new(-dir.y, dir.x);
                    let m = if m.dot(n) > 0.0 { m } else { -m };
                    pieces.push((Region::polygon(&[p, q, q + m * t, p + m * t]), turn));
                }
                Meridian::Circle { c, r } => {
                    let out = n.dot(inner - c) > 0.0;
                    let (r0, r1) = if out { (r, r + t) } else { (r - t, r) };
                    // Pieces of at most half a turn, so each is simply connected. Moved inward
                    // past the meridian's center, by s > r, a point at angle a comes out at the
                    // angle opposite, s - r from the center: a fan of radius t - r over the
                    // opposite angles, inside the fan of radius r only where the run is the whole
                    // circle and t - r is at most r.
                    let past = r0 < -tol::LINEAR
                        && (hi - lo < TAU - tol::ANGULAR || -r0 > r1 + tol::LINEAR);
                    let k = ((hi - lo) / PI).ceil().max(1.0) as usize;
                    let at = |i| lo + (hi - lo) * i as f64 / k as f64;
                    for i in 0..k {
                        pieces.push((sector(c, r0.max(0.0), r1, at(i), at(i + 1)), turn));
                        if past {
                            pieces.push((sector(c, 0.0, -r0, at(i) + PI, at(i + 1) + PI), turn));
                        }
                    }
                }
            }
        }
    }
    let mut parts = Vec::new();
    for (piece, (from, turn)) in pieces {
        // A point carried past the axis, at ρ < 0, is the point at -ρ half a turn round: the
        // piece mirrored across the axis, turned over the opposite angles. Over a whole turn those
        // are the same angles, and the piece is joined with its mirror before it is turned.
        let mut sides = vec![(piece, from)];
        if crosses_axis(&sides[0].0) {
            let mirror = mirrored(&sides[0].0);
            if turn >= TAU - tol::ANGULAR {
                sides[0].0 = sides[0].0.combine(&mirror, Op::Add)?;
            } else {
                sides.push((mirror, from + PI));
            }
        }
        for (piece, from) in sides {
            let radial = sf.x * from.cos() + sf.y * from.sin();
            let plane = Frame::new(sf.origin, -sf.z.cross(radial), radial)?;
            for profile in clipped(&piece)? {
                parts.push(revolve(&profile, &plane, sf.origin, sf.z, turn, feature)?);
            }
        }
    }
    let refs: Vec<&Brep> = parts.iter().collect();
    boolean::union_all(&refs)
}

/// The part of the ring about `c` between radii `r0` and `r1` from angle `a0` to `a1`; the
/// sector of the disk when `r0` is nothing.
fn sector(c: Vec2, r0: f64, r1: f64, a0: f64, a1: f64) -> Region {
    let arc = |radius: f64, x: f64, y: f64| Geom::Arc {
        c,
        r: radius,
        a0: x,
        sweep: y - x,
    };
    let polar = |radius: f64, a: f64| c + Vec2::new(a.cos(), a.sin()) * radius;
    let geoms = if r0 > tol::LINEAR {
        vec![
            arc(r1, a0, a1),
            Geom::Line {
                a: polar(r1, a1),
                b: polar(r0, a1),
            },
            arc(r0, a1, a0),
            Geom::Line {
                a: polar(r0, a0),
                b: polar(r1, a0),
            },
        ]
    } else {
        vec![
            arc(r1, a0, a1),
            Geom::Line {
                a: polar(r1, a1),
                b: c,
            },
            Geom::Line {
                a: c,
                b: polar(r1, a0),
            },
        ]
    };
    let segs = geoms
        .into_iter()
        .map(|geom| Seg {
            geom,
            names: BTreeSet::new(),
        })
        .collect();
    Region {
        loops: vec![Loop { segs }],
    }
}

/// Whether `region` reaches past the axis, `ρ < 0`: the points a turn of less than a whole one
/// carries there lie on the far side, outside the turn.
fn crosses_axis(region: &Region) -> bool {
    region
        .loops
        .iter()
        .flat_map(|l| &l.segs)
        .any(|s| match s.geom {
            Geom::Line { a, b } => a.x.min(b.x) < -tol::LINEAR,
            Geom::Arc { c, r, a0, sweep } => {
                let (lo, span) = if sweep >= 0.0 {
                    (a0, sweep)
                } else {
                    (a0 + sweep, -sweep)
                };
                let left = if (PI - lo).rem_euclid(TAU) <= span {
                    c.x - r
                } else {
                    (c.x + r * a0.cos()).min(c.x + r * (a0 + sweep).cos())
                };
                left < -tol::LINEAR
            }
        })
}

/// `region` mirrored across the axis, `ρ` to `-ρ`, its loops still with material on their left.
fn mirrored(region: &Region) -> Region {
    let mirror = |p: Vec2| Vec2::new(-p.x, p.y);
    Region {
        loops: region
            .loops
            .iter()
            .map(|l| Loop {
                segs: l
                    .segs
                    .iter()
                    .rev()
                    .map(|s| Seg {
                        geom: match s.geom {
                            Geom::Line { a, b } => Geom::Line {
                                a: mirror(b),
                                b: mirror(a),
                            },
                            Geom::Arc { c, r, a0, sweep } => Geom::Arc {
                                c: mirror(c),
                                r,
                                a0: PI - (a0 + sweep),
                                sweep,
                            },
                        },
                        names: s.names.clone(),
                    })
                    .collect(),
            })
            .collect(),
    }
}

/// The profiles of `region` where `ρ ≥ 0`, the side of the axis it turns about.
pub(crate) fn clipped(region: &Region) -> Result<Vec<Profile>> {
    let (mut lo, mut hi) = (
        Vec2::new(f64::INFINITY, f64::INFINITY),
        Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for s in region.segs() {
        for k in 0..=16 {
            let p = s.geom.at(k as f64 / 16.0);
            lo = Vec2::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = Vec2::new(hi.x.max(p.x), hi.y.max(p.y));
        }
    }
    if lo.x >= -tol::LINEAR {
        return region.profiles();
    }
    if hi.x <= tol::LINEAR {
        return Ok(Vec::new());
    }
    let pad = 1.0 + (hi - lo).x.abs() + (hi - lo).y.abs();
    let half = Region::polygon(&[
        Vec2::new(0.0, lo.y - pad),
        Vec2::new(hi.x + pad, lo.y - pad),
        Vec2::new(hi.x + pad, hi.y + pad),
        Vec2::new(0.0, hi.y + pad),
    ]);
    region.combine(&half, Op::Intersect)?.profiles()
}

/// The solid of the points within `r` of edge `e`'s curve, its ends cut square: a cylinder about
/// a line, about a circle the disk of radius `r` turned along it, clipped at its axis, and about
/// any other plane curve the pipe ([`crate::sweep::tube_along`]).
pub(crate) fn tube(s: &Brep, e: EdgeId, r: f64, feature: &str) -> Result<Brep> {
    let x = s.edge(e);
    let mut out = match &x.curve {
        Some(Curve::Line(l)) => {
            let from = l.origin + l.dir * x.range.0;
            let fr = Frame::from_axis(from, l.dir)?;
            cylinder(&fr, r, x.range.1 - x.range.0, feature)?
        }
        Some(Curve::Circle(c)) => {
            let (t0, t1) = x.range;
            let x0 = c.frame.radial(t0);
            let plane = Frame::new(c.frame.origin, -c.frame.z.cross(x0), x0)?;
            let disk = Region {
                loops: vec![Loop {
                    segs: vec![Seg {
                        geom: Geom::Arc {
                            c: Vec2::new(c.radius, 0.0),
                            r,
                            a0: 0.0,
                            sweep: TAU,
                        },
                        names: BTreeSet::new(),
                    }],
                }],
            };
            let angle = (t1 - t0).min(TAU);
            let mut parts = Vec::new();
            for profile in clipped(&disk)? {
                parts.push(revolve(
                    &profile,
                    &plane,
                    c.frame.origin,
                    c.frame.z,
                    angle,
                    feature,
                )?);
            }
            let refs: Vec<&Brep> = parts.iter().collect();
            boolean::union_all(&refs)?
        }
        // Any other plane curve: the pipe about it, capped square at its ends.
        Some(other) => crate::sweep::tube_along(other, x.range, r, feature)?,
        None => return unsupported("the tube of an edge with no curve"),
    };
    let name: BTreeSet<FaceName> = std::iter::once(FaceName::new(feature, "round")).collect();
    for g in out.face_ids().collect::<Vec<_>>() {
        out.set_face_names(g, name.clone());
    }
    Ok(out)
}

/// The ball of radius `r` about `p`, its face named `<feature>.round`.
pub(crate) fn ball(p: Point3, r: f64, feature: &str) -> Result<Brep> {
    let mut out = sphere(&Frame::WORLD.translated(p - Point3::ZERO), r, feature)?;
    let name: BTreeSet<FaceName> = std::iter::once(FaceName::new(feature, "round")).collect();
    for g in out.face_ids().collect::<Vec<_>>() {
        out.set_face_names(g, name.clone());
    }
    Ok(out)
}

/// The vertices of `s` whose balls the tubes about `edges` and the slabs leave uncovered: those
/// where the edges of `edges` do not just run on into each other tangentially, and the apexes of
/// cones `apex` says are corners.
pub(crate) fn corners(s: &Brep, edges: &[EdgeId], apex: impl Fn(FaceId) -> bool) -> Vec<VertexId> {
    let mut leaving: HashMap<VertexId, Vec<Vec3>> = HashMap::default();
    for &e in edges {
        let x = s.edge(e);
        let Some(c) = &x.curve else { continue };
        let (_, d0) = c.d1(x.range.0);
        let (_, d1) = c.d1(x.range.1);
        leaving.entry(x.start).or_default().push(d0);
        leaving.entry(x.end).or_default().push(-d1);
    }
    let mut out: BTreeSet<VertexId> = BTreeSet::new();
    for (v, dirs) in leaving {
        let smooth = dirs.len() == 2
            && dirs[0]
                .unit()
                .zip(dirs[1].unit())
                .is_some_and(|(a, b)| a.dot(b) <= -1.0 + tol::ANGULAR);
        if !smooth {
            out.insert(v);
        }
    }
    for c in s.coedge_ids() {
        let x = s.edge(s.coedge(c).edge);
        if x.curve.is_none() && apex(s.coedge_face(c)) {
            out.insert(x.start);
        }
    }
    out.into_iter().collect()
}
