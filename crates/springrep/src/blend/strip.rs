//! A piece's blend face built alone, as the strip its section sweeps, trimmed where it ends: for
//! the sewing, with no solid tool and no boolean. A strip ends square on its own section; on a
//! plane, along the plane's cut of its surface; or at a corner it shares with another strip.
//! Two pieces whose edges are one curve parted at a vertex, as a wall's foot is by a ball's
//! seam, are one strip.
//!
//! At such a corner the two blend surfaces cross on one curve, the crease, whose ends are known
//! outright. Its far end is where the two strips' contact curves on the face they share meet:
//! there both surfaces touch that face, and so each other. Its near end lies where the two
//! contact curves on the walls come to the edge between the walls. Where a plane mirrors one
//! strip onto the other, both come to that edge at one point, and the crease, which lies in the
//! plane, starts there. Otherwise one strip, the lower, comes to the edge nearer the corner. Its
//! contact curve runs on past the edge, over the plane of its own wall, until it meets the other
//! strip's surface, and the crease starts there; the other strip ends on that plane from the
//! edge to that point. Walls that are not both planes are crossed only where both strips come
//! to the edge between them at one point. Between its ends the crease is followed section by section along the
//! lower strip: each section crosses the other surface once, between its two contacts, and that
//! crossing is solved on the section itself, so no step along the crease is taken and its
//! touching end is given, never searched for.

use std::cell::Cell;
use std::f64::consts::{PI, TAU};

use super::{
    Clip, Outline, Path, Picked, SIDES, Section, angle, end_reach, meridian_past, nearest_axis,
    ring_frame, ring_turn, sew::Use,
};
use crate::{
    boolean::{
        csi::{curve_distance, curve_surface, signed_distance},
        ssi::{Ssi, intersect, intersect_closed},
    },
    geom::{Curve, IntersectionCurve, Plane, Surface},
    math::{Aabb, Frame, Point3, Vec2, Vec3},
    profile::Segment,
    sweep, tol,
    topo::{Brep, CoedgeId, CoedgeSpec, EdgeId, FaceId, PCurve, VertexId},
};

/// How a strip ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Close {
    /// On its own section, where its edge ends.
    Square,
    /// On the plane through `origin` square to `normal`.
    Plane { origin: Point3, normal: Vec3 },
    /// At a corner with end `end` of piece `other`: across the edge between their two walls,
    /// this piece's wall being the plane through `wall.0` square to `wall.1`. A `mirror` plane
    /// takes each of the two strips onto the other. The blends run on `past` the edge between
    /// the walls where it bends the other way from them.
    Cross {
        other: usize,
        end: usize,
        wall: (Point3, Vec3),
        mirror: Option<(Point3, Vec3)>,
        past: bool,
    },
    /// At a corner with end `end` of piece `other`, across the edge `upright` between their two
    /// walls. At a slight kink or a cylindrical wall the two rounds cross on a
    /// crease from where both wall contacts come to `upright` to where their contacts on the face
    /// they share meet.
    Kink {
        other: usize,
        end: usize,
        upright: EdgeId,
    },
    /// At a corner with end `end` of piece `other`, across the edge `upright` between their two
    /// walls, which are not both planes and bend the other way from the blends: a block's side
    /// against a cylinder's wall, under two chamfers of the face on top of both. Both wall
    /// contacts come to `upright` at one point, and the two blend surfaces cross on a curve from
    /// there to where their contacts on the face they share meet.
    Hollow {
        other: usize,
        end: usize,
        upright: EdgeId,
    },
    /// At a corner with end `end` of piece `other`, on the plane through `origin` square to
    /// `normal`, where the two strips' sections are one within the tolerance: both pieces run on
    /// to it, as round a sharp edge the ball swings too little to part from them.
    Miter {
        other: usize,
        end: usize,
        origin: Point3,
        normal: Vec3,
    },
}

/// A piece's blend face alone in an arena, and what each of its edges is to the sewing.
pub(super) struct Strip {
    pub face: Brep,
    pub uses: Vec<(EdgeId, Use)>,
}

/// A curve from `from` to `to`, at its parameters `t.0` and `t.1`.
#[derive(Clone, Debug)]
struct Run {
    curve: Curve,
    t: (f64, f64),
    from: Point3,
    to: Point3,
}

impl Run {
    fn reversed(&self) -> Run {
        Run {
            curve: self.curve.clone(),
            t: (self.t.1, self.t.0),
            from: self.to,
            to: self.from,
        }
    }
}

/// A piece's section swept past both ends of its edge: the strip before it is trimmed.
struct Lane {
    section: Section,
    blend: Segment,
    swept: Brep,
    face: FaceId,
    /// The blend face's coedges in the order of its loop.
    order: Vec<CoedgeId>,
    /// The coedge along the contact with the picked edge's face `k`.
    contacts: [CoedgeId; 2],
    /// The coedge across each end.
    caps: [CoedgeId; 2],
}

fn plane(origin: Point3, normal: Vec3) -> Result<Surface, String> {
    let frame = Frame::from_axis(origin, normal).map_err(|e| e.to_string())?;
    Ok(Surface::Plane(Plane { frame }))
}

impl Lane {
    fn swept(
        s: &Section,
        o: &Outline,
        closes: [Close; 2],
        reach: [f64; 2],
        walls: [Option<(Point3, Vec3, f64)>; 2],
        feature: &str,
    ) -> Result<Lane, String> {
        let blend = o
            .profile
            .loops
            .iter()
            .flat_map(|l| &l.segments)
            .find(|sg| sg.names.contains("blend"))
            .ok_or("a section with no blend side")?
            .segment
            .clone();
        // A ring's swept turns, from where it starts about its circle: which end a cap is at is
        // read from them, where a long run on past one end reaches past the half turn opposite
        // the edge's middle.
        let mut turned: Option<(Frame, f64, f64)> = None;
        let swept = match s.path {
            // Only the blend face is kept, and the solid it is sewn into is checked whole.
            Path::Prism { frame, length } => sweep::extrude_unchecked(
                &o.profile,
                &frame.translated(frame.z * -reach[0]),
                length + reach[0] + reach[1],
                feature,
            ),
            Path::Ring {
                circle,
                t0,
                span,
                full,
            } => {
                if full {
                    return Err("a blend all round a circle has no ends".into());
                }
                let inner = nearest_axis(&o.profile.loops[0].segments);
                if inner <= tol::LINEAR {
                    return Err("a blend reaching its circular edge's axis".into());
                }
                let mut turn = reach.map(|e| e / inner);
                for k in 0..2 {
                    if let Close::Plane { origin, normal } = closes[k]
                        && let Some(past) = meridian_past(&circle, t0, span, k, origin, normal)
                    {
                        turn[k] = past;
                    }
                }
                // Where the bound by the nearest point would go most of the way round, the turn
                // each plane end needs; and where it would come back out through the plane a piece
                // ends on, the turn that end needs.
                let wide = span + turn[0] + turn[1] >= TAU - 1e-3;
                for k in 0..2 {
                    let plane = match closes[k] {
                        Close::Plane { origin, normal } => Some((origin, normal, 0.0)),
                        Close::Miter { origin, normal, .. } if wide => Some((origin, normal, 0.0)),
                        Close::Cross { .. } | Close::Hollow { .. } if wide => walls[k],
                        _ => None,
                    };
                    let Some((origin, normal, past)) = plane else {
                        continue;
                    };
                    if meridian_past(&circle, t0, span, k, origin, normal).is_some() {
                        continue;
                    }
                    let wall = Clip::Plane {
                        origin,
                        keep: normal,
                    };
                    // Past a corner's wall the strip runs as far on as its section can, up to
                    // its reach there; one that cannot reach the plane at all runs on under it.
                    match ring_turn(&circle, (t0, span), k, &o.profile, &wall, past) {
                        Some([_, on, out]) if wide || turn[k] >= out => turn[k] = turn[k].min(on),
                        None if wide => return Err(super::UNDER_END.into()),
                        _ => {}
                    }
                }
                let total = span + turn[0] + turn[1];
                if total >= TAU - 1e-3 {
                    return Err("a blend on most of a circle that ends on other faces".into());
                }
                let f = ring_frame(&circle, t0 - turn[0]);
                turned = Some((circle, t0 - turn[0], total));
                sweep::revolve_unchecked(&o.profile, &f, circle.origin, circle.z, total, feature)
            }
        }
        .map_err(|e| e.to_string())?;
        let named =
            |b: &Brep, f: FaceId, name: &str| b.face(f).names.iter().any(|n| n.face == name);
        let mut faces = swept.face_ids().filter(|&f| named(&swept, f, "blend"));
        let (Some(face), None) = (faces.next(), faces.next()) else {
            return Err("a blend swept into other than one face".into());
        };
        let [lp] = swept.face(face).loops.as_slice() else {
            return Err("a blend face with a hole".into());
        };
        let order = swept.lp(*lp).coedges.clone();
        let mut lane = Lane {
            section: *s,
            blend,
            face,
            contacts: [order[0]; 2],
            caps: [order[0]; 2],
            order,
            swept,
        };
        let mut found = [[false; 2]; 2];
        for &c in &lane.order.clone() {
            let e = lane.swept.coedge(c).edge;
            let edge = lane.swept.edge(e);
            let Some(curve) = &edge.curve else {
                return Err("a blend face that reaches a pole".into());
            };
            let beside = lane
                .swept
                .edge_uses(e)
                .iter()
                .map(|&x| lane.swept.coedge_face(x))
                .find(|&f| f != face)
                .ok_or("a blend face with a seam")?;
            if let Some(k) = (0..2).find(|&k| named(&lane.swept, beside, SIDES[k])) {
                lane.contacts[k] = c;
                found[0][k] = true;
            } else {
                let mid = curve.eval(0.5 * (edge.range.0 + edge.range.1));
                let k = match turned {
                    Some((circle, start, total)) => {
                        let l = circle.to_local(mid);
                        let from = (l.y.atan2(l.x) - start).rem_euclid(TAU);
                        // Past the middle of the swept turn, short of where it would come round
                        // to its start again, the cap is the far end's.
                        usize::from(from > 0.5 * total && from < 0.5 * (total + TAU))
                    }
                    None => usize::from(lane.locate(mid).1 > 0.5),
                };
                lane.caps[k] = c;
                found[1][k] = true;
            }
        }
        if lane.order.len() != 4 || found != [[true; 2]; 2] {
            return Err("a blend face bounded other than by two contacts and two ends".into());
        }
        Ok(lane)
    }

    fn surface(&self) -> &Surface {
        &self.swept.face(self.face).surface
    }

    /// The point of the strip `tau` of the way across its section from the contact with face 0 to
    /// the contact with face 1, on the section `f` of the way along the edge.
    fn point(&self, tau: f64, f: f64) -> Point3 {
        self.section.path.place_along(self.blend.at(tau), f)
    }

    /// Where `p`, on the strip, lies across its section and along its edge.
    fn locate(&self, p: Point3) -> (f64, f64) {
        let (q, f) = match self.section.path {
            Path::Prism { frame, length } => {
                let l = frame.to_local(p);
                (Vec2::new(l.x, l.y), l.z / length)
            }
            Path::Ring {
                circle, t0, span, ..
            } => {
                let l = circle.to_local(p);
                let mid = t0 + 0.5 * span;
                let off = (l.y.atan2(l.x) - mid + PI).rem_euclid(TAU) - PI;
                (Vec2::new(l.x.hypot(l.y), l.z), 0.5 + off / span)
            }
        };
        let tau = match self.blend {
            Segment::Line { a, b } => (q - a).dot(b - a) / (b - a).dot(b - a),
            Segment::Arc {
                center,
                start,
                sweep,
                ..
            } => {
                let m = sweep.abs();
                let mut d = ((angle(q - center) - start) * sweep.signum()).rem_euclid(TAU);
                if d > m + 0.5 * (TAU - m) {
                    d -= TAU;
                }
                d / m
            }
            _ => f64::NAN,
        };
        (tau, f)
    }

    /// The length of the blend's section, and of the edge's path where the blend runs.
    fn lengths(&self) -> (f64, f64) {
        let across = match self.blend {
            Segment::Arc { radius, sweep, .. } => radius * sweep.abs(),
            _ => self.blend.at(0.0).dist(self.blend.at(1.0)),
        };
        let along = match self.section.path {
            Path::Prism { length, .. } => length,
            Path::Ring { span, .. } => span * self.blend.at(0.5).x,
        };
        (across, along)
    }

    fn contact(&self, k: usize) -> (&Curve, (f64, f64)) {
        let edge = self.swept.edge(self.swept.coedge(self.contacts[k]).edge);
        (edge.curve.as_ref().expect("checked when swept"), edge.range)
    }

    /// Where the contact with face `k` meets `s`, nearest `near`.
    fn contact_on(&self, k: usize, s: &Surface, near: Point3) -> Option<Point3> {
        let (curve, range) = self.contact(k);
        let hits = curve_surface(curve, range, s);
        if hits.on_surface {
            return None;
        }
        hits.ts
            .into_iter()
            .map(|t| curve.eval(t))
            .min_by(|a, b| a.dist(near).total_cmp(&b.dist(near)))
    }

    /// The surface a contact curve on a face square to `up` sweeps along `up`: the cylinder over a
    /// circle in that face, or the plane through a line.
    fn contact_wall(&self, k: usize, up: Vec3) -> Result<Surface, String> {
        match self.contact(k).0 {
            Curve::Circle(c) if c.frame.z.cross(up).norm() <= tol::ANGULAR => {
                Ok(Surface::Cylinder(crate::geom::Cylinder {
                    frame: c.frame,
                    radius: c.radius,
                }))
            }
            Curve::Line(l) => plane(l.origin, l.dir.cross(up)),
            other => Err(format!("a blend whose contact is {}", other.a_kind())),
        }
    }

    /// Where the contact with face `k`, on a wall, comes to the edge `upright` of that wall: on
    /// the plane through the edge's tangent and the wall's normal, the plane taken again at the
    /// point of the edge nearest each crossing until the crossing lies on the edge. A straight
    /// edge lies in its plane, and the first crossing is the point.
    fn contact_at_edge(
        &self,
        k: usize,
        body: &Brep,
        wall: FaceId,
        upright: EdgeId,
        near: Point3,
    ) -> Option<Point3> {
        let edge = body.edge(upright);
        let (curve, range) = (edge.curve.as_ref()?, edge.range);
        let mut at = near;
        for _ in 0..32 {
            let (_, t) = curve_distance(curve, range, at);
            let (q, d) = curve.d1(t);
            let n = super::outward(body, wall, q);
            let cut = plane(q, d.cross(n).unit()?).ok()?;
            let hit = self.contact_on(k, &cut, q)?;
            let (gap, _) = curve_distance(curve, range, hit);
            if gap <= 1e-3 * tol::LINEAR {
                return Some(hit);
            }
            if hit.dist(at) <= 1e-3 * tol::LINEAR {
                return (gap <= tol::LINEAR).then_some(hit);
            }
            at = hit;
        }
        None
    }

    /// The plane a contact curve lies in: a circle's own, or a line's with the direction `up`.
    fn contact_plane(&self, k: usize, up: Vec3) -> Result<Surface, String> {
        match self.contact(k).0 {
            Curve::Circle(c) => Ok(Surface::Plane(Plane { frame: c.frame })),
            Curve::Line(l) => plane(l.origin, l.dir.cross(up)),
            other => Err(format!("a blend whose contact is {}", other.a_kind())),
        }
    }
}

/// The root of `h` between `lo` and `hi`, where it changes sign: false position, halving the
/// kept end's weight when it is kept twice (the Illinois rule; G. Dahlquist and Å. Björck,
/// "Numerical Methods", 1974, section 6.4).
/// The root of `h` within `(lo, hi)` nearest `u`, in steps out from it either way that start at
/// four times `h(u)` over its slope's scale (`size`) and double, so of two roots on either side
/// the nearer is taken, where one wide bracket holding three roots gives any of them.
fn nearest_root(h: impl Fn(f64) -> f64, u: f64, (lo, hi): (f64, f64), size: f64) -> Option<f64> {
    let u = u.clamp(lo, hi);
    let mut step = (4.0 * h(u).abs()).max(1e-9 * size);
    let (mut below, mut above) = (u, u);
    while below > lo || above < hi {
        let (b, a) = ((below - step).max(lo), (above + step).min(hi));
        let up = (a > above).then(|| root(&h, above, a)).flatten();
        let down = (b < below).then(|| root(&h, b, below)).flatten();
        match (down, up) {
            (Some(d), Some(x)) => return Some(if u - d <= x - u { d } else { x }),
            (Some(d), None) => return Some(d),
            (None, Some(x)) => return Some(x),
            (None, None) => {}
        }
        (below, above) = (b, a);
        step *= 2.0;
    }
    None
}

/// Where `h`, falling to its least within `(lo, hi)` and rising either side of it, is least:
/// golden-section search (J. Kiefer, "Sequential minimax search for a maximum", Proceedings of
/// the American Mathematical Society 4, 1953).
fn nearest_touch(h: impl Fn(f64) -> f64, (mut lo, mut hi): (f64, f64)) -> f64 {
    let g = 0.5 * (5f64.sqrt() - 1.0);
    let (mut x1, mut x2) = (hi - g * (hi - lo), lo + g * (hi - lo));
    let (mut h1, mut h2) = (h(x1), h(x2));
    while hi - lo > 4.0 * f64::EPSILON * (1.0 + lo.abs().max(hi.abs())) {
        if h1 <= h2 {
            (hi, x2, h2) = (x2, x1, h1);
            x1 = hi - g * (hi - lo);
            h1 = h(x1);
        } else {
            (lo, x1, h1) = (x1, x2, h2);
            x2 = lo + g * (hi - lo);
            h2 = h(x2);
        }
    }
    if h1 <= h2 { x1 } else { x2 }
}

fn root(h: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> Option<f64> {
    let (mut a, mut b) = (h(lo), h(hi));
    if a == 0.0 {
        return Some(lo);
    }
    if b == 0.0 {
        return Some(hi);
    }
    if a * b > 0.0 || a.is_nan() || b.is_nan() {
        return None;
    }
    let mut side = 0;
    for _ in 0..200 {
        let x = (lo * b - hi * a) / (b - a);
        let x = if x > lo.min(hi) && x < lo.max(hi) {
            x
        } else {
            0.5 * (lo + hi)
        };
        let y = h(x);
        if y == 0.0 || (hi - lo).abs() <= 4.0 * f64::EPSILON * (1.0 + x.abs()) {
            return Some(x);
        }
        if y * b < 0.0 {
            (lo, a) = (hi, b);
            side = 0;
        } else if side == -1 {
            a *= 0.5;
        } else {
            side = -1;
        }
        (hi, b) = (x, y);
    }
    Some(0.5 * (lo + hi))
}

/// The curve where the lane's strip crosses `other`, from `a` to `b`, both on the two surfaces.
/// A conic where the pair has one; otherwise the curve held on both surfaces, through points
/// each solved on a line across the strip.
///
/// Where the two surfaces all but coincide, as two rounds across a slight kink do, `touching`:
/// near the end where both are tangent to the face they share, the distance to `other` along a
/// line across the strip sinks to rounding and changes sign nowhere that can be told, and a point
/// within the tolerance of both is taken there instead.
fn crossing(
    lane: &Lane,
    other: &Surface,
    a: Point3,
    b: Point3,
    touching: bool,
) -> Result<Run, String> {
    // The strip laid flat, each point by its length across the section and along the edge. The
    // curve is met once by each line square to the chord from `a` to `b`, between them.
    let (across, along) = lane.lengths();
    let flat = |p: Point3| {
        let (tau, f) = lane.locate(p);
        Vec2::new(tau * across, f * along)
    };
    let (fa, fb) = (flat(a), flat(b));
    let chord = fb - fa;
    let length = chord.norm();
    if length <= tol::LINEAR {
        return Err("a blend whose end has no length".into());
    }
    let square = Vec2::new(-chord.y, chord.x) * (1.0 / length);
    // From one contact to the other the curve mostly stays in the box the two points are corners
    // of, which then parts the strip's two sides of it. Where two blend surfaces touch at `b`
    // they cross on a second curve through it, which lies outside that box.
    let on_contact = |q: Vec2| q.x.abs() <= tol::LINEAR || (q.x - across).abs() <= tol::LINEAR;
    let cornered = on_contact(fa) && on_contact(fb) && (fa.x - fb.x).abs() > 0.5 * across;
    let lost = Cell::new(false);
    // The point last taken: one asked for with no seed starts from it, so the first points, taken
    // in order from `a`, follow the curve through `a` where a line across the strip meets the
    // other surface twice.
    let last = Cell::new(None::<Point3>);
    // Every point taken, by its place along the chord: a point asked for between two of them
    // starts from the chord between those, which lies on the crease's own side where a seed off
    // the fit so far, swinging between its points, can fall nearer another curve.
    let taken = std::cell::RefCell::new(vec![(0.0, a), (1.0, b)]);
    let sample = |s: f64, near: Option<Point3>| -> Point3 {
        if s <= 0.0 {
            last.set(Some(a));
            return a;
        }
        if s >= 1.0 {
            return b;
        }
        let between = {
            let t = taken.borrow();
            let below = t
                .iter()
                .filter(|x| x.0 < s)
                .max_by(|x, y| x.0.total_cmp(&y.0));
            let above = t
                .iter()
                .filter(|x| x.0 > s)
                .min_by(|x, y| x.0.total_cmp(&y.0));
            match (below, above) {
                // Only where the two are close enough that the chord between follows the crease.
                (Some(&(s0, p0)), Some(&(s1, p1))) if s1 - s0 < 0.2 => {
                    Some(p0.lerp(p1, (s - s0) / (s1 - s0)))
                }
                _ => None,
            }
        };
        let near = between.or(near).or(last.get());
        let base = fa + chord * s;
        let at = |u: f64| {
            let q = base + square * u;
            lane.point(q.x / across, q.y / along)
        };
        let gap = |u: f64| signed_distance(other, at(u));
        let boxed = cornered.then(|| {
            // The line leaves the box by one side of each pair that meets at `a` or at `b`.
            let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
            for (x, d, (min, max)) in [
                (base.x, square.x, (0.0, across)),
                (base.y, square.y, (fa.y.min(fb.y), fa.y.max(fb.y))),
            ] {
                if d.abs() > 1e-300 {
                    let (t0, t1) = ((min - x) / d, (max - x) / d);
                    lo = lo.max(t0.min(t1));
                    hi = hi.min(t0.max(t1));
                }
            }
            // The one crossing in the box is bracketed first about a point known to be near it,
            // as far out as that point is off the other surface, and then further.
            // Seeded, the root nearest the seed, which may bow out of the box near `a`: taken
            // nearest, a second curve through `b` is not mistaken for it.
            let wide = (lo.min(-length), hi.max(length));
            let beside = near
                .filter(|_| lo <= hi)
                .and_then(|q| nearest_root(gap, (flat(q) - base).dot(square), wide, length));
            beside.or_else(|| root(gap, lo, hi))
        });
        // A curve that bows out of the box, or stops inside the strip, is taken at the nearest
        // change of side.
        let found = boxed.flatten().or_else(|| {
            let mut pad = 0.125 * length;
            (0..8).find_map(|_| {
                let u = root(gap, -pad, pad);
                pad *= 2.0;
                u
            })
        });
        // Where the surfaces all but coincide, the seed where it lies within the tolerance of
        // both; otherwise the point nearest the other surface in the first window the roots were
        // looked for in.
        let found = found.or_else(|| {
            if !touching {
                return None;
            }
            let u0 = near.map_or(0.0, |q| (flat(q) - base).dot(square));
            if gap(u0).abs() <= tol::LINEAR {
                return Some(u0);
            }
            let pad = 0.125 * length;
            let u = nearest_touch(|u| gap(u).abs(), (u0 - pad, u0 + pad));
            (gap(u).abs() <= tol::LINEAR).then_some(u)
        });
        let p = found.map(at).unwrap_or_else(|| {
            lost.set(true);
            a.lerp(b, s)
        });
        last.set(Some(p));
        if !lost.get() {
            taken.borrow_mut().push((s, p));
        }
        p
    };
    let middle = sample(0.5, None);
    if lost.get() {
        return Err("a blend whose end no section of it crosses".into());
    }
    last.set(None);
    taken.borrow_mut().retain(|x| x.0 == 0.0 || x.0 == 1.0);
    let reach = a.dist(b) + a.dist(middle) + tol::LINEAR;
    let pad = Vec3::new(reach, reach, reach);
    let region = Aabb {
        min: a - pad,
        max: a + pad,
    };
    if let Some(Ssi::Curves { curves, .. }) = intersect_closed(lane.surface(), other, &region) {
        for c in curves {
            let on = |p: Point3| {
                let (d, t) = curve_distance(&c.curve, c.range, p);
                (d <= tol::LINEAR).then_some(t)
            };
            let (Some(t0), Some(t1)) = (on(a), on(b)) else {
                continue;
            };
            let period = match &c.curve {
                Curve::Circle(_) | Curve::Ellipse(_) => Some(TAU),
                _ => None,
            };
            // A closed conic joins the two points by two arcs: the one through the middle.
            let mut arcs = vec![(t0, t1)];
            if let Some(p) = period {
                arcs.push(if t0 < t1 { (t0 + p, t1) } else { (t0, t1 + p) });
            }
            let off =
                |t: (f64, f64)| curve_distance(&c.curve, (t.0.min(t.1), t.0.max(t.1)), middle).0;
            let best = arcs
                .into_iter()
                .map(|t| (off(t), t))
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .expect("one arc or two");
            if best.0 <= tol::LINEAR {
                return Ok(Run {
                    curve: c.curve,
                    t: best.1,
                    from: a,
                    to: b,
                });
            }
        }
    }
    let fitted = IntersectionCurve::fit_sampled_seeded(
        &sample,
        (0.0, 1.0),
        lane.surface().clone(),
        other.clone(),
        false,
        8,
    );
    if lost.get() {
        return Err("a blend whose end no section of it crosses".into());
    }
    // Where the crease leaves an end nearly along the lines across the strip, a point's place
    // along the chord barely moves it there and the fit by those places does not settle: the
    // points taken, refined onto both surfaces as they lie, are fitted instead.
    let fitted = fitted.or_else(|e| {
        let mut pts = taken.borrow().clone();
        pts.sort_by(|x, y| x.0.total_cmp(&y.0));
        // Near the far end, where the two blends and the face they cross over are tangent, a
        // line across the strip can miss the crease and meet another curve: only points in a
        // chain from `a`, none farther from the last kept than a few steps of the chain, are kept.
        let steps: Vec<f64> = pts.windows(2).map(|w| w[0].1.dist(w[1].1)).collect();
        let mut sorted = steps.clone();
        sorted.sort_by(f64::total_cmp);
        let typical = sorted.get(sorted.len() / 2).copied().unwrap_or(length);
        let mut along: Vec<Point3> = Vec::with_capacity(pts.len());
        for (_, p) in pts {
            let Some(q) = along.last() else {
                along.push(p);
                continue;
            };
            if q.dist(p) > 1e3 * tol::LINEAR && q.dist(p) <= 8.0 * typical {
                along.push(p);
            }
        }
        if along.last().is_some_and(|q| q.dist(b) > tol::LINEAR) {
            along.push(b);
        }
        IntersectionCurve::fit(&along, lane.surface().clone(), other.clone(), false).map_err(|_| e)
    });
    // Where neither settles, the samples have followed another curve of the two surfaces out
    // of `a`, which the crease leaves where the two blends turn tangent toward `b`: the crease
    // is traced from `a` along the two surfaces instead, the branch that reaches `b`.
    let fitted = match fitted {
        Ok(c) => Ok(c),
        Err(e) => match traced_crease(lane.surface(), other, a, b, &region) {
            Some(run) => return Ok(run),
            None => Err(e),
        },
    };
    let curve = fitted.map_err(|e| e.to_string())?;
    let t = curve.approx.domain();
    Ok(Run {
        curve: Curve::Intersection(Box::new(curve)),
        t,
        from: a,
        to: b,
    })
}

/// The curve where surfaces `s` and `other` cross from `a` to `b`, traced along them from `a`
/// within `region`: the branch that passes within the tolerance of both, run from one to the other.
fn traced_crease(s: &Surface, other: &Surface, a: Point3, b: Point3, region: &Aabb) -> Option<Run> {
    let Ok(Ssi::Curves { curves, .. }) = intersect(s, other, region, &mut || vec![a]) else {
        return None;
    };
    curves.into_iter().find_map(|c| {
        let on = |p: Point3| {
            let (d, t) = curve_distance(&c.curve, c.range, p);
            (d <= tol::LINEAR).then_some(t)
        };
        let (t0, t1) = (on(a)?, on(b)?);
        // Fitted again through points of the branch to end exactly at `a` and `b`: traced, it
        // ends only near `b`, where it runs on tangent to the contacts that meet there.
        const POINTS: usize = 64;
        let mut pts: Vec<Point3> = (0..POINTS)
            .map(|k| c.curve.eval(t0 + (t1 - t0) * k as f64 / POINTS as f64))
            .collect();
        pts[0] = a;
        pts.push(b);
        let fitted = IntersectionCurve::fit(&pts, s.clone(), other.clone(), false).ok()?;
        let t = fitted.approx.domain();
        Some(Run {
            curve: Curve::Intersection(Box::new(fitted)),
            t,
            from: a,
            to: b,
        })
    })
}

/// How far apart two rounds may come to the edge between their walls and still share one corner
/// there: each then ends within the tolerance of the point between the two, which lies on both.
/// Farther apart, the higher has an end of its own from one to the other, longer than the
/// tolerance. Blends that are not tangent to their walls share a corner only within the tolerance.
const LEVEL: f64 = 1.5 * tol::LINEAR;

/// One end of a strip, trimmed: where each contact stops, and the curves across the end from the
/// contact with face `first` to the other.
struct Trim {
    stops: [Point3; 2],
    first: usize,
    runs: Vec<Run>,
}

/// The two strips' ends at the corner they share, each piece with its own.
#[allow(clippy::too_many_arguments)]
fn corner(
    body: &Brep,
    picked: &[Picked],
    lanes: &[&Lane],
    (i, wall_i, on_i): (usize, (Point3, Vec3), Vec3),
    (j, wall_j, on_j): (usize, (Point3, Vec3), Vec3),
    mirror: Option<(Point3, Vec3)>,
    past: bool,
    at: Point3,
) -> Result<[Trim; 2], String> {
    let shared = |a: usize, b: usize| {
        (0..2)
            .find(|&k| picked[b].faces.contains(&picked[a].faces[k]))
            .ok_or("blends at a corner that share no face")
    };
    // The side of each strip on the face both share, and the side on its own wall.
    let (ci, cj) = (shared(i, j)?, shared(j, i)?);
    let (wi, wj) = (1 - ci, 1 - cj);
    let common = picked[i].faces[ci];
    let up = super::outward(body, common, at);
    let far = lanes[i]
        .contact_on(ci, &lanes[j].contact_plane(cj, up)?, at)
        .ok_or("blends so wide that their contacts on the face they share pass without meeting")?;
    let (other, _) = lanes[j].contact(cj);
    if curve_distance(other, lanes[j].contact(cj).1, far).0 > tol::LINEAR {
        return Err(
            "blends so wide that their contacts on the face they share pass without meeting".into(),
        );
    }
    let (plane_i, plane_j) = (plane(wall_i.0, wall_i.1)?, plane(wall_j.0, wall_j.1)?);
    let missed = "a blend whose contact does not reach the edge between the walls";
    let edge_i = lanes[i].contact_on(wi, &plane_j, at).ok_or(missed)?;
    let edge_j = lanes[j].contact_on(wj, &plane_i, at).ok_or(missed)?;
    // Two rounds that nearly agree: each is tangent to its wall where it comes to the edge, so
    // the point between the two lies on both surfaces, and within the tolerance of both ends.
    let between = edge_i.lerp(edge_j, 0.5);
    let on_both = [i, j]
        .iter()
        .all(|&k| signed_distance(lanes[k].surface(), between).abs() <= 1e-3 * tol::LINEAR);
    let sep = edge_i.dist(edge_j);
    if mirror.is_some() || sep <= tol::LINEAR || (sep <= LEVEL && on_both) {
        // Both come to the edge at one point, and the crease runs from it.
        let (other, edge_i) = match mirror {
            Some((origin, normal)) => (plane(origin, normal)?, edge_i),
            None if on_both => (lanes[j].surface().clone(), between),
            None => (lanes[j].surface().clone(), edge_i),
        };
        let crease = crossing(lanes[i], &other, edge_i, far, false)?;
        let trim = |w: usize| Trim {
            stops: if w == 0 { [edge_i, far] } else { [far, edge_i] },
            first: w,
            runs: vec![crease.clone()],
        };
        return Ok([trim(wi), trim(wj)]);
    }
    // The lower strip comes to the edge nearer the corner. Where the edge between the walls
    // bends the other way from the blends, air or material lies past both walls, and the lower
    // strip's contact runs on past the edge to the higher's surface; where it bends the same
    // way, the higher strip has taken the edge that far, and the lower's contact stops short.
    let i_low = edge_i.dist(at) < edge_j.dist(at);
    let (low, high) = if i_low { (i, j) } else { (j, i) };
    let (w_low, w_high) = if i_low { (wi, wj) } else { (wj, wi) };
    let (edge_low, edge_high) = if i_low {
        (edge_i, edge_j)
    } else {
        (edge_j, edge_i)
    };
    let (plane_low, on_low) = if i_low {
        (&plane_i, on_i)
    } else {
        (&plane_j, on_j)
    };
    let (curve, range) = lanes[low].contact(w_low);
    let hits = curve_surface(curve, range, lanes[high].surface());
    let near = hits
        .ts
        .into_iter()
        .map(|t| curve.eval(t))
        .filter(|p| {
            // Nearly level with the higher strip, the point lies within rounding of the edge.
            let on = (*p - edge_low).dot(on_low);
            if past {
                on > -tol::LINEAR
            } else {
                on < tol::LINEAR
            }
        })
        .min_by(|a, b| a.dist(edge_low).total_cmp(&b.dist(edge_low)))
        .ok_or("a blend whose contact runs past a corner without meeting the other blend")?;
    let crease = crossing(lanes[low], lanes[high].surface(), near, far, false)?;
    let step = crossing(lanes[high], plane_low, edge_high, near, false)?;
    let stops = |w: usize, wall: Point3| if w == 0 { [wall, far] } else { [far, wall] };
    let lower = Trim {
        stops: stops(w_low, near),
        first: w_low,
        runs: vec![crease.clone()],
    };
    let higher = Trim {
        stops: stops(w_high, edge_high),
        first: w_high,
        runs: vec![step, crease],
    };
    Ok(if i_low {
        [lower, higher]
    } else {
        [higher, lower]
    })
}

/// The two strips' ends at a corner across a kink between their
/// walls ([`Close::Kink`]): both wall contacts come to the edge `upright` between the walls at one
/// point, and the crease runs from there to where the contacts on the face both share meet. The
/// two blend surfaces part there by no more than the kink turns them through, so where they cross
/// is held to both by each point solved on a line across the one strip, never by a step along
/// the two.
///
/// Where the kink is not `slight` but a sharp edge bent the other way from the blends
/// ([`Close::Hollow`]), the corner is the same, and the two surfaces cross outright.
fn kink_corner(
    body: &Brep,
    picked: &[Picked],
    lanes: &[&Lane],
    (i, j): (usize, usize),
    upright: EdgeId,
    at: Point3,
    slight: bool,
) -> Result<[Trim; 2], String> {
    let shared = |a: usize, b: usize| {
        (0..2)
            .find(|&k| picked[b].faces.contains(&picked[a].faces[k]))
            .ok_or("blends at a corner that share no face")
    };
    let (ci, cj) = (shared(i, j)?, shared(j, i)?);
    let (wi, wj) = (1 - ci, 1 - cj);
    let common = picked[i].faces[ci];
    let up = super::outward(body, common, at);
    let wide = "blends so wide that their contacts on the face they share pass without meeting";
    let far = match (lanes[i].contact(ci).0, lanes[j].contact(cj).0) {
        (Curve::Circle(a), Curve::Circle(b)) => circles_crossing(a, b, at),
        _ => None,
    };
    let far = match far {
        Some(p) => p,
        None => lanes[i]
            .contact_on(ci, &lanes[j].contact_wall(cj, up)?, at)
            .ok_or(wide)?,
    };
    let (other, range) = lanes[j].contact(cj);
    if curve_distance(other, range, far).0 > tol::LINEAR {
        return Err(wide.into());
    }
    if crate::boolean::face_domain(body, common).locate(far)
        == crate::boolean::domain::Where::Outside
    {
        return Err("a miter extending past the rim of the shared face".into());
    }
    let missed = "a blend whose contact does not reach the edge between the walls";
    let edge_i = lanes[i]
        .contact_at_edge(wi, body, picked[i].faces[wi], upright, at)
        .ok_or(missed)?;
    let edge_j = lanes[j]
        .contact_at_edge(wj, body, picked[j].faces[wj], upright, at)
        .ok_or(missed)?;
    if edge_i.dist(edge_j) > tol::LINEAR {
        return Err(if slight {
            "blends of different sizes across a kink".into()
        } else {
            "blends that come to the edge between their walls, which are not both planes, at \
             different points"
                .into()
        });
    }
    let crease = crossing(lanes[i], lanes[j].surface(), edge_i, far, slight)?;
    let trim = |w: usize| Trim {
        stops: if w == 0 { [edge_i, far] } else { [far, edge_i] },
        first: w,
        runs: vec![crease.clone()],
    };
    Ok([trim(wi), trim(wj)])
}

pub(super) const MISSED_END: &str = "a blend whose contact does not reach the face it ends on";

/// The part of a cut between two square end sections, when a wall at
/// the far end clips one round before its contact reaches that wall.
/// Use the same intersection as the sewn strips, not a swept patch.
pub(super) fn kink_tool(
    body: &Brep,
    picked: &[Picked],
    sections: &[Section],
    outlines: &[Outline],
    closes: &[[Close; 2]],
    names: &[std::collections::BTreeSet<crate::topo::FaceName>],
    feature: &str,
) -> Result<Brep, String> {
    use super::corner::{ToolFace, assemble};
    use crate::{
        geom::{Circle, Line},
        topo::FaceName,
    };
    let k = closes[0]
        .iter()
        .position(|c| matches!(c, Close::Kink { .. }))
        .ok_or("missing kink")?;
    let Close::Kink { upright, end, .. } = closes[0][k] else {
        unreachable!()
    };
    if ![closes[0][1 - k], closes[1][1 - end]]
        .iter()
        .all(|c| matches!(c, Close::Square | Close::Plane { .. }))
    {
        return Err("a miter beside another corner that cannot be sewn".into());
    }
    let v = if k == 0 {
        body.edge(picked[0].edge).start
    } else {
        body.edge(picked[0].edge).end
    };
    let at = body.vertex(v).point;
    let common = *picked[0]
        .faces
        .iter()
        .find(|f| picked[1].faces.contains(f))
        .ok_or("no common face")?;
    let n = super::outward(body, common, at);
    // Only the kink needs extra reach. The two ordinary cutting tools
    // handle their own far ends, including the cut by the toe plane.
    let lane = |i: usize| {
        let mut reach = reaches(body, picked, sections, outlines, closes, i)?;
        reach[1 - [k, end][i]] = 0.;
        Lane::swept(
            &sections[i],
            &outlines[i],
            closes[i],
            reach,
            [None; 2],
            feature,
        )
    };
    let lanes = [lane(0)?, lane(1)?];
    let trims = kink_corner(
        body,
        picked,
        &[&lanes[0], &lanes[1]],
        (0, 1),
        upright,
        at,
        true,
    )?;
    let crease = &trims[0].runs[0];
    let mut tool = Brep::new();
    let top = tool.add_vertex(at);
    let root = tool.add_vertex(crease.from);
    let tip = tool.add_vertex(crease.to);
    let line = |tool: &mut Brep, a, b| {
        let (l, d) =
            Line::through(tool.vertex(a).point, tool.vertex(b).point).ok_or("empty miter edge")?;
        Ok::<_, String>(tool.add_edge(Curve::Line(l), (0., d), a, b))
    };
    let axis = line(&mut tool, top, root)?;
    let forward = crease.t.0 < crease.t.1;
    let seam = if forward {
        tool.add_edge(crease.curve.clone(), crease.t, root, tip)
    } else {
        tool.add_edge(crease.curve.clone(), (crease.t.1, crease.t.0), tip, root)
    };
    // Each extension is bounded by its quarter circle at the upright,
    // the plate contact to the tip and the common crease. Close the
    // two extensions with their flat end sections and a single base.
    let mut faces = Vec::new();
    let mut base = Vec::new();
    for i in 0..2 {
        let side = usize::from(picked[i].faces[0] != common);
        let p = lanes[i].point(side as f64, [k, end][i] as f64);
        let corner = tool.add_vertex(p);
        let radial = line(&mut tool, top, corner)?;
        let (curve, range) = lanes[i].contact(side);
        let t = curve.project(p, range.0, range.1);
        let u = curve.project(crease.to, range.0, range.1);
        let rim = if t < u {
            tool.add_edge(curve.clone(), (t, u), corner, tip)
        } else {
            tool.add_edge(curve.clone(), (u, t), tip, corner)
        };
        let r = outlines[i].radius;
        let center = p - n * r;
        let x = crease.from - center;
        let frame = Frame::new(center, x.cross(n), x).map_err(|e| e.to_string())?;
        let arc = tool.add_edge(
            Curve::Circle(Circle { frame, radius: r }),
            (0., PI / 2.),
            root,
            corner,
        );
        let out = super::leaving(body, picked[i].edge, v).ok_or("no tangent at miter")?;
        faces.push(ToolFace {
            surface: plane(at, out)?,
            out,
            at,
            names: Default::default(),
            walk: vec![(axis, true, None), (arc, true, None), (radial, false, None)],
        });
        faces.push(ToolFace {
            surface: lanes[i].surface().clone(),
            out: -n,
            at: p,
            names: names[i].clone(),
            walk: vec![
                (arc, true, None),
                (rim, t < u, None),
                (seam, !forward, None),
            ],
        });
        if i == 0 {
            base.extend([(radial, true, None), (rim, t < u, None)])
        } else {
            base.extend([(rim, t > u, None), (radial, false, None)])
        }
    }
    faces.push(ToolFace {
        surface: plane(at, n)?,
        out: n,
        at,
        names: [FaceName::new(
            super::SIDE_MARK,
            format!("r_{}", common.index()),
        )]
        .into(),
        walk: base,
    });
    assemble(tool, faces, "a miter between square ends").map_err(|e| e.to_string())
}

/// The two strips' ends at a corner where both run on to the plane `cut` ([`Close::Miter`]): each
/// contact of strip `i` crosses it where the other strip's does, within the tolerance, and the
/// crease is strip `i`'s section on it, which lies within the tolerance of strip `j` too.
fn miter_corner(
    picked: &[Picked],
    lanes: &[&Lane],
    (i, j): (usize, usize),
    cut: Surface,
    at: Point3,
) -> Result<[Trim; 2], String> {
    let shared = |a: usize, b: usize| {
        (0..2)
            .find(|&k| picked[b].faces.contains(&picked[a].faces[k]))
            .ok_or("blends at a corner that share no face")
    };
    let (ci, cj) = (shared(i, j)?, shared(j, i)?);
    let (wi, wj) = (1 - ci, 1 - cj);
    let missed = "a blend whose contact does not reach the plane it ends on";
    let on = |k: usize, side: usize| lanes[k].contact_on(side, &cut, at).ok_or(missed);
    let (far, edge) = (on(i, ci)?, on(i, wi)?);
    if on(j, cj)?.dist(far) > tol::LINEAR || on(j, wj)?.dist(edge) > tol::LINEAR {
        return Err("blends whose sections part on the plane they meet on".into());
    }
    let crease = crossing(lanes[i], &cut, edge, far, false)?;
    let trim = |w: usize| Trim {
        stops: if w == 0 { [edge, far] } else { [far, edge] },
        first: w,
        runs: vec![crease.clone()],
    };
    Ok([trim(wi), trim(wj)])
}

/// Where circles `a` and `b`, in one plane, cross on the side of the line through their centers
/// that `side` lies on: the crossing of two contacts across a slight kink, which grows out of the
/// crossing of the rims there as the ball's radius grows from nothing. Solved outright, as two
/// contacts that all but touch over a stretch cannot be told apart by their distance there.
/// None where the circles are not in one plane, are concentric or do not cross.
fn circles_crossing(
    a: &crate::geom::Circle,
    b: &crate::geom::Circle,
    side: Point3,
) -> Option<Point3> {
    let z = a.frame.z;
    let flat = z.cross(b.frame.z).norm() <= tol::ANGULAR
        && (b.frame.origin - a.frame.origin).dot(z).abs() <= tol::LINEAR;
    if !flat {
        return None;
    }
    let apart = b.frame.origin - a.frame.origin;
    let d = apart.norm();
    if d <= tol::LINEAR {
        return None;
    }
    let e = apart * (1.0 / d);
    let n = z.cross(e);
    // From `a`'s center along the line of centers, and square to it.
    let along = (d * d + a.radius * a.radius - b.radius * b.radius) / (2.0 * d);
    let off2 = a.radius * a.radius - along * along;
    if off2 < 0.0 {
        return None;
    }
    let sign = if (side - a.frame.origin).dot(n) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    Some(a.frame.origin + e * along + n * (sign * off2.sqrt()))
}

/// The direction piece `i`'s edge runs on in past its end `k`.
/// The wall a piece's end `k` crosses past at a corner: the other piece's, as a point and a
/// normal toward the side the piece's edge lies on, and how far past it the strip runs, the
/// piece's reach there seen square to the wall. None for an end that crosses nothing, or crosses
/// a wall that is no plane.
#[allow(clippy::too_many_arguments)]
fn cross_wall(
    body: &Brep,
    picked: &[Picked],
    sections: &[Section],
    outlines: &[Outline],
    closes: &[[Close; 2]],
    i: usize,
    k: usize,
    reach: f64,
) -> Option<(Point3, Vec3, f64)> {
    let wall = match closes[i][k] {
        Close::Cross { other, end, .. } => {
            let Close::Cross { wall, .. } = closes[other][end] else {
                return None;
            };
            wall
        }
        Close::Hollow { other, .. } => {
            // The edge comes to the wall from the side it leaves the vertex on: a ring's middle,
            // most of a turn away, may lie on the other.
            let edge = body.edge(picked[i].edge);
            let v = if k == 0 { edge.start } else { edge.end };
            let (origin, normal) =
                super::wall_plane(body, &picked[other], &picked[i], body.vertex(v).point)?;
            let along = onward(body, picked, i, k).ok()?;
            let normal = if normal.dot(along) <= 0.0 {
                normal
            } else {
                -normal
            };
            // The crease ends on the other strip's contact with the face both lie on, no
            // farther past that strip's wall than the strip is wide there.
            let shared = (0..2).find(|&c| picked[i].faces.contains(&picked[other].faces[c]))?;
            let width = outlines[other].reach[shared].1;
            let past = (1.25 * width).min(reach * normal.dot(along).abs());
            return Some((origin, normal, past));
        }
        _ => return None,
    };
    let middle = sections[i].path.place_along(sections[i].p, 0.5);
    let normal = if (middle - wall.0).dot(wall.1) >= 0.0 {
        wall.1
    } else {
        -wall.1
    };
    let along = onward(body, picked, i, k).ok()?;
    Some((wall.0, normal, reach * normal.dot(along).abs()))
}

fn onward(body: &Brep, picked: &[Picked], i: usize, k: usize) -> Result<Vec3, String> {
    let edge = body.edge(picked[i].edge);
    let v = if k == 0 { edge.start } else { edge.end };
    super::leaving(body, picked[i].edge, v)
        .map(|d| -d)
        .ok_or_else(|| "an edge with no tangent".into())
}

/// How far past each end a piece's section is swept so its strip can be trimmed there.
fn reaches(
    body: &Brep,
    picked: &[Picked],
    sections: &[Section],
    outlines: &[Outline],
    closes: &[[Close; 2]],
    i: usize,
) -> Result<[f64; 2], String> {
    let mut reach = [0.0; 2];
    for k in 0..2 {
        reach[k] = match closes[i][k] {
            Close::Square => 0.0,
            Close::Plane { origin, normal } | Close::Miter { origin, normal, .. } => {
                let clip = super::Clip::Plane {
                    origin,
                    keep: normal,
                };
                end_reach(&sections[i], &outlines[i], super::End::Trim(clip), k)
                    .map_err(|e| e.to_string())?
                    .1
            }
            // At an acute angle a, even straight contacts meet r cot(a/2)
            // past the vertex. Allow for the turn of the circular contact too.
            Close::Kink { other, end, .. } => {
                let a = onward(body, picked, i, k)?;
                let b = onward(body, picked, other, end)?;
                let r = outlines[i].radius.max(outlines[other].radius);
                r * ((1. + a.dot(b)) / a.cross(b).norm().max(super::GLANCING)).max(1.)
            }
            Close::Hollow { other, .. } => {
                // Past the other piece's wall by all of both sections, at the angle the edge
                // meets that wall where it ends.
                let along = onward(body, picked, i, k)?;
                let edge = body.edge(picked[i].edge);
                let v = if k == 0 { edge.start } else { edge.end };
                let wall = picked[other]
                    .faces
                    .into_iter()
                    .find(|f| !picked[i].faces.contains(f))
                    .ok_or("blends at a corner that share both faces")?;
                let c = super::outward(body, wall, body.vertex(v).point)
                    .dot(along)
                    .abs();
                if c < super::GLANCING {
                    return Err("blends that meet at a corner at a glancing angle".into());
                }
                let size = outlines[i].radius.max(outlines[other].radius);
                1.25 * size * (1.0 + (1.0 - c * c).max(0.0).sqrt()) / c + 0.25 * size
            }
            Close::Cross { other, end, .. } => {
                // Past the other piece's wall by all of both sections, at the angle the edge
                // meets that wall.
                let along = onward(body, picked, i, k)?;
                let Close::Cross { wall, .. } = closes[other][end] else {
                    return Err("a corner one of its two blends does not know".into());
                };
                let c = wall.1.dot(along).abs();
                if c < super::GLANCING {
                    return Err("blends that meet at a corner at a glancing angle".into());
                }
                let size = outlines[i].radius.max(outlines[other].radius);
                1.25 * size * (1.0 + (1.0 - c * c).max(0.0).sqrt()) / c + 0.25 * size
            }
        };
    }
    Ok(reach)
}

/// Pieces `a` and `b`, joined where `a`'s edge ends and `b`'s starts, as one section swept along
/// both edges: the two edges are stretches of one line or circle, between the same two faces in
/// the same order, blended alike. None where they are not.
fn as_one(picked: &[Picked], sections: &[Section], a: usize, b: usize) -> Option<Section> {
    let (sa, sb) = (&sections[a], &sections[b]);
    let near = |p: Vec2, q: Vec2| p.dist(q) <= tol::LINEAR;
    let turned = |p: Vec2, q: Vec2| p.dist(q) <= tol::ANGULAR;
    let alike = picked[a].faces == picked[b].faces
        && picked[a].pairs == picked[b].pairs
        && sa.convex == sb.convex
        && near(sa.p, sb.p)
        && (0..2).all(|k| turned(sa.m[k], sb.m[k]) && turned(sa.n[k], sb.n[k]));
    if !alike {
        return None;
    }
    let same = |f: &Frame, g: &Frame| {
        [(f.x, g.x), (f.y, g.y), (f.z, g.z)]
            .iter()
            .all(|(u, v)| (*u - *v).norm() <= tol::ANGULAR)
    };
    let path = match (sa.path, sb.path) {
        (
            Path::Prism { frame, length },
            Path::Prism {
                frame: next,
                length: more,
            },
        ) if same(&frame, &next)
            && next.origin.dist(frame.origin + frame.z * length) <= tol::LINEAR =>
        {
            Path::Prism {
                frame,
                length: length + more,
            }
        }
        (
            Path::Ring {
                circle,
                t0,
                span,
                full: false,
            },
            Path::Ring {
                circle: next,
                t0: from,
                span: more,
                full: false,
            },
        ) if same(&circle, &next)
            && circle.origin.dist(next.origin) <= tol::LINEAR
            && (from - t0 - span + PI).rem_euclid(TAU) - PI <= tol::ANGULAR
            && (from - t0 - span + PI).rem_euclid(TAU) - PI >= -tol::ANGULAR =>
        {
            Path::Ring {
                circle,
                t0,
                span: span + more,
                full: false,
            }
        }
        _ => return None,
    };
    Some(Section { path, ..*sa })
}

/// Every piece's strip, each end closed as `closes` gives, and the piece whose strip each piece
/// lies on: its own, or that of the piece it is one strip with ([`as_one`]), which has none of
/// its own. Or why they cannot be built.
pub(super) fn strips(
    body: &Brep,
    picked: &[Picked],
    sections: &[Section],
    outlines: &[Outline],
    closes: &[[Close; 2]],
    joints: &[(usize, usize)],
    feature: &str,
) -> Result<(Vec<Option<Strip>>, Vec<usize>), String> {
    let n = picked.len();
    // Each lane: the piece at its start and the piece at its end, its section, and where its
    // contact with each face is parted, at a vertex another edge of that face ends on.
    struct Run {
        ends: [usize; 2],
        section: Section,
        parts: [Option<Point3>; 2],
    }
    let mut runs: Vec<Run> = Vec::new();
    let mut hosts: Vec<usize> = (0..n).collect();
    let mut taken = vec![false; n];
    for &(i, j) in joints {
        if taken[i] || taken[j] {
            continue;
        }
        let (ei, ej) = (body.edge(picked[i].edge), body.edge(picked[j].edge));
        let (a, b) = if ei.end == ej.start && ei.start != ej.end {
            (i, j)
        } else if ej.end == ei.start && ej.start != ei.end {
            (j, i)
        } else {
            continue;
        };
        if closes[a][1] != Close::Square || closes[b][0] != Close::Square {
            continue;
        }
        let Some(section) = as_one(picked, sections, a, b) else {
            continue;
        };
        let v = body.edge(picked[a].edge).end;
        let parted = |k: usize| {
            body.coedge_ids().any(|c| {
                let e = body.coedge(c).edge;
                let edge = body.edge(e);
                body.coedge_face(c) == picked[a].faces[k]
                    && (edge.start == v || edge.end == v)
                    && picked.iter().all(|pk| pk.edge != e)
            })
        };
        let across = |k: usize| -> Option<Point3> {
            let blend = outlines[a].profile.loops.iter().flat_map(|l| &l.segments);
            let blend = blend.clone().find(|sg| sg.names.contains("blend"))?;
            Some(sections[a].path.place(blend.segment.at(k as f64), true))
        };
        let parts = [0, 1].map(|k| if parted(k) { across(k) } else { None });
        if (0..2).any(|k| parted(k) && parts[k].is_none()) {
            continue;
        }
        taken[i] = true;
        taken[j] = true;
        hosts[b] = a;
        runs.push(Run {
            ends: [a, b],
            section,
            parts,
        });
    }
    for i in (0..n).filter(|&i| !taken[i]) {
        runs.push(Run {
            ends: [i, i],
            section: sections[i],
            parts: [None, None],
        });
    }
    let mut lanes = Vec::with_capacity(runs.len());
    for run in &runs {
        let [a, b] = run.ends;
        let reach = [
            reaches(body, picked, sections, outlines, closes, a)?[0],
            reaches(body, picked, sections, outlines, closes, b)?[1],
        ];
        let walls = [(a, 0), (b, 1)]
            .map(|(i, k)| cross_wall(body, picked, sections, outlines, closes, i, k, reach[k]));
        lanes.push(Lane::swept(
            &run.section,
            &outlines[a],
            [closes[a][0], closes[b][1]],
            reach,
            walls,
            feature,
        )?);
    }
    let mut lane_of = vec![0; n];
    for (l, run) in runs.iter().enumerate() {
        lane_of[run.ends[0]] = l;
        lane_of[run.ends[1]] = l;
    }
    let by_piece: Vec<&Lane> = lane_of.iter().map(|&l| &lanes[l]).collect();
    let mut trims: Vec<[Option<Trim>; 2]> = (0..n).map(|_| [None, None]).collect();
    for i in 0..n {
        for k in 0..2 {
            if trims[i][k].is_some() {
                continue;
            }
            let edge = body.edge(picked[i].edge);
            let at = body
                .vertex(if k == 0 { edge.start } else { edge.end })
                .point;
            match closes[i][k] {
                Close::Square => {}
                Close::Plane { origin, normal } => {
                    // A ring swept to the half plane through its axis ends there square.
                    if let Path::Ring {
                        circle, t0, span, ..
                    } = sections[i].path
                        && meridian_past(&circle, t0, span, k, origin, normal).is_some()
                    {
                        continue;
                    }
                    let cut = plane(origin, normal)?;
                    let a = by_piece[i].contact_on(0, &cut, at).ok_or(MISSED_END)?;
                    let b = by_piece[i].contact_on(1, &cut, at).ok_or(MISSED_END)?;
                    trims[i][k] = Some(Trim {
                        stops: [a, b],
                        first: 0,
                        runs: vec![crossing(by_piece[i], &cut, a, b, false)?],
                    });
                }
                Close::Cross {
                    other,
                    end,
                    wall,
                    mirror,
                    past,
                } => {
                    let Close::Cross { wall: theirs, .. } = closes[other][end] else {
                        return Err("a corner one of its two blends does not know".into());
                    };
                    let [mine, yours] = corner(
                        body,
                        picked,
                        &by_piece,
                        (i, wall, onward(body, picked, i, k)?),
                        (other, theirs, onward(body, picked, other, end)?),
                        mirror,
                        past,
                        at,
                    )?;
                    trims[i][k] = Some(mine);
                    trims[other][end] = Some(yours);
                }
                Close::Kink {
                    other,
                    end,
                    upright,
                } => {
                    let [mine, yours] =
                        kink_corner(body, picked, &by_piece, (i, other), upright, at, true)?;
                    trims[i][k] = Some(mine);
                    trims[other][end] = Some(yours);
                }
                Close::Hollow {
                    other,
                    end,
                    upright,
                } => {
                    let [mine, yours] =
                        kink_corner(body, picked, &by_piece, (i, other), upright, at, false)?;
                    trims[i][k] = Some(mine);
                    trims[other][end] = Some(yours);
                }
                Close::Miter {
                    other,
                    end,
                    origin,
                    normal,
                } => {
                    let [mine, yours] =
                        miter_corner(picked, &by_piece, (i, other), plane(origin, normal)?, at)?;
                    trims[i][k] = Some(mine);
                    trims[other][end] = Some(yours);
                }
            }
        }
    }
    let mut out: Vec<Option<Strip>> = (0..n).map(|_| None).collect();
    for (run, lane) in runs.iter().zip(&lanes) {
        let [a, b] = run.ends;
        let ends = [trims[a][0].take(), trims[b][1].take()];
        out[a] = Some(trimmed(lane, &ends, run.parts)?);
    }
    Ok((out, hosts))
}

/// The lane's blend face with each end cut back to its trim, and its contact with face `k` in
/// two edges that meet at `parts[k]`.
fn trimmed(
    lane: &Lane,
    trims: &[Option<Trim>; 2],
    parts: [Option<Point3>; 2],
) -> Result<Strip, String> {
    let swept = &lane.swept;
    let surface = lane.surface();
    let mut face = Brep::new();
    let mut made: Vec<VertexId> = Vec::new();
    let mut vertex = |face: &mut Brep, p: Point3| -> VertexId {
        if let Some(&v) = made
            .iter()
            .find(|&&v| face.vertex(v).point.dist(p) <= tol::LINEAR)
        {
            return v;
        }
        let v = face.add_vertex(p);
        made.push(v);
        v
    };
    let mut uses: Vec<(EdgeId, Use)> = Vec::new();
    let mut specs: Vec<CoedgeSpec> = Vec::new();
    // The parameters the last coedge ended at, which the next one's projection starts from.
    let mut seed: Option<Vec2> = None;
    let n = lane.order.len();
    // Start on a contact, so every end's curves follow the contact they leave.
    let first = lane
        .order
        .iter()
        .position(|c| lane.contacts.contains(c))
        .expect("two contacts");
    for step in 0..n {
        let c = lane.order[(first + step) % n];
        let co = swept.coedge(c);
        let edge = swept.edge(co.edge);
        let curve = edge.curve.as_ref().expect("checked when swept");
        if let Some(k) = lane.contacts.iter().position(|&x| x == c) {
            let mut range = edge.range;
            // A stop two strips share within the tolerance is the vertex itself for both.
            let mut tips = [curve.eval(range.0), curve.eval(range.1)];
            for (end, trim) in trims.iter().enumerate() {
                let Some(trim) = trim else { continue };
                // The contact's end at this end of the piece is its nearer one to the stop.
                let t = curve.project(trim.stops[k], edge.range.0, edge.range.1);
                let at_end = lane.locate(curve.eval(edge.range.1)).1 > 0.5;
                if (end == 1) == at_end {
                    range.1 = t;
                    tips[1] = trim.stops[k];
                } else {
                    range.0 = t;
                    tips[0] = trim.stops[k];
                }
            }
            let speed = curve.d1(0.5 * (range.0 + range.1)).1.norm();
            if (range.1 - range.0) * speed <= tol::LINEAR {
                return Err("a blend whose ends take its whole contact".into());
            }
            let (s, t) = (vertex(&mut face, tips[0]), vertex(&mut face, tips[1]));
            let inside = |x: f64| (x - range.0).min(range.1 - x) * speed > tol::LINEAR;
            let cut = parts[k]
                .map(|q| (q, curve.project(q, range.0, range.1)))
                .filter(|&(_, x)| inside(x));
            // The contact's stretches along its curve, and in the order the loop runs them.
            let mut stretches = match cut {
                Some((q, x)) => {
                    let m = vertex(&mut face, q);
                    vec![((range.0, x), s, m), ((x, range.1), m, t)]
                }
                None => vec![(range, s, t)],
            };
            if co.reversed {
                stretches.reverse();
            }
            for (stretch, s, t) in stretches {
                let e = face.add_edge(curve.clone(), stretch, s, t);
                uses.push((e, Use::Contact(k)));
                let (from, to) = if co.reversed {
                    (stretch.1, stretch.0)
                } else {
                    stretch
                };
                let uvs = swept.coedge_uvs(c, &[from, to]);
                let pcurve = match &co.pcurve {
                    PCurve::Projected { .. } => PCurve::Projected { seed: uvs[0] },
                    other => other.clone(),
                };
                seed = Some(uvs[1]);
                specs.push(CoedgeSpec {
                    edge: e,
                    reversed: co.reversed,
                    pcurve,
                });
            }
            continue;
        }
        let end = usize::from(lane.caps[1] == c);
        let Some(trim) = &trims[end] else {
            let (s, t) = (
                vertex(&mut face, swept.vertex(edge.start).point),
                vertex(&mut face, swept.vertex(edge.end).point),
            );
            let e = face.add_edge(curve.clone(), edge.range, s, t);
            uses.push((e, Use::Cross));
            let (from, to) = if co.reversed {
                (edge.range.1, edge.range.0)
            } else {
                edge.range
            };
            let uvs = swept.coedge_uvs(c, &[from, to]);
            let pcurve = match &co.pcurve {
                PCurve::Projected { .. } => PCurve::Projected { seed: uvs[0] },
                other => other.clone(),
            };
            seed = Some(uvs[1]);
            specs.push(CoedgeSpec {
                edge: e,
                reversed: co.reversed,
                pcurve,
            });
            continue;
        };
        // The contact the loop has just left is the one these curves start from, or end at.
        let before = lane.order[(first + step + n - 1) % n];
        let leaving = lane
            .contacts
            .iter()
            .position(|&x| x == before)
            .ok_or("a blend face whose two ends meet")?;
        let runs: Vec<Run> = if leaving == trim.first {
            trim.runs.clone()
        } else {
            trim.runs.iter().rev().map(Run::reversed).collect()
        };
        for run in runs {
            let reversed = run.t.0 > run.t.1;
            let range = if reversed { (run.t.1, run.t.0) } else { run.t };
            let (from, to) = (vertex(&mut face, run.from), vertex(&mut face, run.to));
            let (s, t) = if reversed { (to, from) } else { (from, to) };
            let e = face.add_edge(run.curve, range, s, t);
            uses.push((e, Use::Cross));
            let hint = seed.ok_or("a blend face that starts on an end")?;
            let here = surface.project_near(run.from, hint);
            seed = Some(surface.project_near(run.to, here));
            specs.push(CoedgeSpec {
                edge: e,
                reversed,
                pcurve: PCurve::Projected { seed: here },
            });
        }
    }
    let old = swept.face(lane.face);
    let f = face.add_face(surface.clone(), old.reversed, old.names.clone());
    face.add_loop(f, specs);
    Ok(Strip { face, uses })
}
