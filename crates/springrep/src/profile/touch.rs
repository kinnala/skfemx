//! Where a profile's loops touch at isolated points without crossing: a hole that touches the
//! outline, two holes that touch, or an outline that passes through one point twice. Round each
//! such point the arms of the loops that pass through it, taken in turn, run into it and out of it
//! by turns; a loop that crosses another, or itself, leaves two arms of one kind side by side, and
//! two that run on along each other leave two arms on one curve. Material lies clockwise of each
//! arm that runs in, up to the arm next to it, which runs out: the sweep's caps follow that turn,
//! and so its faces round the point meet in pairs across the material between them.

use std::f64::consts::TAU;

use super::{NamedSegment, Profile, ProfileLoop, Segment, along};
use crate::{
    Error, Result,
    geom::{NurbsCurve, spline_piece},
    math::{Frame, Point3, Vec2},
    tol,
};

/// How far from a point a segment may pass and still pass through it.
pub(super) const REACH: f64 = 2.0 * tol::LINEAR;

/// Arms closer in direction than this are tangent, and told apart by how they bend.
const TANGENT: f64 = 1e-8;

/// A segment `(loop, index)` in a profile.
pub(crate) type At = (usize, usize);

/// One arm at a point: a segment leaving it (`out`) or arriving at it, at fraction `s` along the
/// segment, with the direction it leaves the point in and its curvature as it leaves, positive
/// where it turns left.
#[derive(Clone, Copy, Debug)]
pub(super) struct Arm {
    pub at: At,
    pub out: bool,
    pub s: f64,
    angle: f64,
    bend: f64,
}

/// The arms at a point do not only touch: two segments cross there, or run on along each other.
pub(super) struct Fault;

/// The fraction along `segment`, in its direction, of its point nearest `p`, and the distance to
/// that point.
pub(super) fn locate(segment: &Segment, p: Vec2) -> (f64, f64) {
    let placed = segment.place(&Frame::WORLD);
    let (t0, t1) = placed.range;
    let t = placed.curve.project(Point3::new(p.x, p.y, 0.0), t0, t1);
    let q = placed.curve.eval(t);
    let s = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
    let s = if placed.forward { s } else { 1.0 - s };
    (s, Vec2::new(q.x, q.y).dist(p))
}

fn arm(segment: &Segment, at: At, s: f64, out: bool) -> Arm {
    let placed = segment.place(&Frame::WORLD);
    let (t0, t1) = placed.range;
    let t = if placed.forward {
        t0 + (t1 - t0) * s
    } else {
        t1 - (t1 - t0) * s
    };
    let (_, d1, d2) = placed.curve.d2(t);
    let (d1, d2) = (Vec2::new(d1.x, d1.y), Vec2::new(d2.x, d2.y));
    // The direction of travel away from the point; turning the travel round leaves the second
    // derivative as it is, so the curvature's sign follows the travel.
    let d = if placed.forward == out { d1 } else { -d1 };
    let speed = d.norm();
    Arm {
        at,
        out,
        s,
        angle: d.y.atan2(d.x),
        bend: d.cross(d2) / (speed * speed * speed),
    }
}

/// The arms of `profile` at `p`: one out of each segment starting there, one into each ending
/// there, and both of each segment passing through it.
pub(super) fn arms_at(profile: &Profile, p: Vec2) -> Vec<Arm> {
    let mut out = Vec::new();
    for (l, lp) in profile.loops.iter().enumerate() {
        for (i, seg) in lp.segments.iter().enumerate() {
            let segment = &seg.segment;
            let (at_start, at_end) = (
                segment.start().dist(p) <= REACH,
                segment.end().dist(p) <= REACH,
            );
            if at_start {
                out.push(arm(segment, (l, i), 0.0, true));
            }
            if at_end {
                out.push(arm(segment, (l, i), 1.0, false));
            }
            if at_start || at_end {
                continue;
            }
            let (s, d) = locate(segment, p);
            if d <= REACH {
                out.push(arm(segment, (l, i), s, true));
                out.push(arm(segment, (l, i), s, false));
            }
        }
    }
    out
}

/// `arms` counter-clockwise round their point, from the one after the widest gap between them;
/// tangent arms by how they bend, the one turning further right first. Refused where two arms
/// run on along each other, or two of one kind lie side by side, so that loops cross.
pub(super) fn ordered(mut arms: Vec<Arm>) -> std::result::Result<Vec<Arm>, Fault> {
    arms.sort_by(|a, b| a.angle.total_cmp(&b.angle));
    let n = arms.len();
    let gap = |k: usize| (arms[(k + 1) % n].angle - arms[k].angle).rem_euclid(TAU);
    let widest = (0..n)
        .max_by(|&j, &k| gap(j).total_cmp(&gap(k)))
        .unwrap_or(0);
    arms.rotate_left((widest + 1) % n.max(1));
    let first = arms.first().map_or(0.0, |a| a.angle);
    let mut keyed: Vec<(f64, Arm)> = arms
        .into_iter()
        .map(|a| ((a.angle - first).rem_euclid(TAU), a))
        .collect();
    // Within each run of tangent arms, by how they bend.
    let mut k = 0;
    while k < keyed.len() {
        let mut end = k + 1;
        while end < keyed.len() && keyed[end].0 - keyed[end - 1].0 <= TANGENT {
            end += 1;
        }
        keyed[k..end].sort_by(|a, b| a.1.bend.total_cmp(&b.1.bend));
        for w in keyed[k..end].windows(2) {
            let (a, b) = (w[0].1, w[1].1);
            if (a.bend - b.bend).abs() <= tol::TANGENT * (1.0 + a.bend.abs().max(b.bend.abs())) {
                return Err(Fault);
            }
        }
        k = end;
    }
    let arms: Vec<Arm> = keyed.into_iter().map(|(_, a)| a).collect();
    for k in 0..arms.len() {
        let next = arms[(k + 1) % arms.len()];
        if arms[k].out == next.out {
            return Err(Fault);
        }
    }
    Ok(arms)
}

/// A profile whose loops touch, cut where they do: every point where loops touch is a vertex of
/// each loop through it.
#[derive(Clone, Debug)]
pub(crate) struct Touching {
    /// The profile, normalized and cut.
    pub profile: Profile,
    /// For each segment, the index of the point it starts at; loops share those where they touch.
    pub starts: Vec<Vec<usize>>,
    /// For each point, whether loops touch there.
    pub touch: Vec<bool>,
    /// For each segment, the segment after it round the boundary of the region on its left: the
    /// next of its loop, but where loops touch, the arm clockwise of it there.
    pub next: Vec<Vec<At>>,
    /// Each segment ending where loops touch, with the segment starting there counter-clockwise
    /// of it: the two bound an empty wedge.
    pub beside: Vec<(At, At)>,
}

impl Touching {
    /// The closed chains of segments that [`Touching::next`] makes, each from its first segment
    /// in profile order: the boundaries of the region's faces.
    pub(crate) fn cycles(&self) -> Vec<Vec<At>> {
        let mut seen: Vec<Vec<bool>> = self.next.iter().map(|l| vec![false; l.len()]).collect();
        let mut out = Vec::new();
        for (l, lp) in self.next.iter().enumerate() {
            for i in 0..lp.len() {
                let mut at = (l, i);
                let mut cycle = Vec::new();
                while !seen[at.0][at.1] {
                    seen[at.0][at.1] = true;
                    cycle.push(at);
                    at = self.next[at.0][at.1];
                }
                if !cycle.is_empty() {
                    out.push(cycle);
                }
            }
        }
        out
    }

    pub(crate) fn segment(&self, (l, i): At) -> &NamedSegment {
        &self.profile.loops[l].segments[i]
    }

    /// The profile with each loop run the other way, and how its loops touch then: a segment
    /// that ran on to another round its region's boundary now follows it.
    pub(crate) fn reversed(&self) -> Touching {
        let mut profile = self.profile.clone();
        for lp in &mut profile.loops {
            lp.reverse();
        }
        let len: Vec<usize> = self.next.iter().map(Vec::len).collect();
        let flip = |(l, i): At| (l, len[l] - 1 - i);
        let starts = self
            .starts
            .iter()
            .map(|ids| {
                (0..ids.len())
                    .rev()
                    .map(|i| ids[(i + 1) % ids.len()])
                    .collect()
            })
            .collect();
        let mut next: Vec<Vec<At>> = len.iter().map(|&k| vec![(0, 0); k]).collect();
        for (l, lp) in self.next.iter().enumerate() {
            for (i, &n) in lp.iter().enumerate() {
                let (nl, ni) = flip(n);
                next[nl][ni] = flip((l, i));
            }
        }
        let beside = self
            .beside
            .iter()
            .map(|&(a, b)| (flip(b), flip(a)))
            .collect();
        Touching {
            profile,
            starts,
            touch: self.touch.clone(),
            next,
            beside,
        }
    }

    /// `cycle` of this profile as it runs in [`Touching::reversed`].
    pub(crate) fn reversed_cycle(&self, cycle: &[At]) -> Vec<At> {
        cycle
            .iter()
            .rev()
            .map(|&(l, i)| (l, self.next[l].len() - 1 - i))
            .collect()
    }

    /// The segments of `cycle` as a loop.
    pub(crate) fn as_loop(&self, cycle: &[At]) -> ProfileLoop {
        ProfileLoop {
            segments: cycle.iter().map(|&at| self.segment(at).clone()).collect(),
        }
    }
}

/// `profile`, normalized, cut at the points `touches` where its loops touch, which
/// [`super::crossing::refuse_crossings`] found and proved do not cross.
pub(super) fn cut(profile: Profile, touches: &[Vec2]) -> Result<Touching> {
    let mut loops = Vec::with_capacity(profile.loops.len());
    for lp in &profile.loops {
        let mut segments = Vec::new();
        for seg in &lp.segments {
            let segment = &seg.segment;
            let at_start = touches.iter().any(|&p| segment.start().dist(p) <= REACH);
            let at_end = touches.iter().any(|&p| segment.end().dist(p) <= REACH);
            let mut cuts: Vec<f64> = touches
                .iter()
                .filter(|&&p| segment.start().dist(p) > REACH && segment.end().dist(p) > REACH)
                .filter_map(|&p| {
                    let (s, d) = locate(segment, p);
                    (d <= REACH).then_some(s)
                })
                .collect();
            // A closed segment touched at its start as well is cut there too, so its pieces keep
            // that vertex.
            if segment.is_closed() && (at_start || at_end) && !cuts.is_empty() {
                cuts.push(0.0);
            }
            cuts.sort_by(f64::total_cmp);
            cuts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            if cuts.is_empty() {
                segments.push(seg.clone());
                continue;
            }
            let pieces = pieces(segment, &cuts).ok_or_else(|| {
                Error::Unsupported(format!(
                    "a profile whose loops touch inside its spline segment {}",
                    seg.label()
                ))
            })?;
            segments.extend(pieces.into_iter().map(|s| NamedSegment {
                segment: s,
                names: seg.names.clone(),
            }));
        }
        loops.push(ProfileLoop { segments });
    }
    let profile = Profile { loops };

    let mut points: Vec<Vec2> = touches.to_vec();
    let mut touch = vec![true; points.len()];
    let mut starts = Vec::with_capacity(profile.loops.len());
    for lp in &profile.loops {
        let mut ids = Vec::with_capacity(lp.segments.len());
        for seg in &lp.segments {
            let p = seg.segment.start();
            let id = match touches.iter().position(|q| q.dist(p) <= 2.0 * REACH) {
                Some(id) => id,
                None => {
                    points.push(p);
                    touch.push(false);
                    points.len() - 1
                }
            };
            ids.push(id);
        }
        starts.push(ids);
    }
    let mut next: Vec<Vec<At>> = profile
        .loops
        .iter()
        .enumerate()
        .map(|(l, lp)| {
            let k = lp.segments.len();
            (0..k).map(|i| (l, (i + 1) % k)).collect()
        })
        .collect();
    let mut beside = Vec::new();
    for &p in touches {
        let arms = arms_at(&profile, p);
        if arms.iter().any(|a| a.s > 0.0 && a.s < 1.0) {
            return Err(cannot_cut());
        }
        let arms = ordered(arms).map_err(|_| cannot_cut())?;
        let n = arms.len();
        for (k, a) in arms.iter().enumerate() {
            if a.out {
                continue;
            }
            next[a.at.0][a.at.1] = arms[(k + n - 1) % n].at;
            beside.push((a.at, arms[(k + 1) % n].at));
        }
    }
    Ok(Touching {
        profile,
        starts,
        touch,
        next,
        beside,
    })
}

fn cannot_cut() -> Error {
    Error::Unsupported("a profile whose loops touch where they could not be cut".into())
}

/// `segment` cut at the fractions `cuts`, sorted and inside it, in its direction; a closed one
/// from its first cut round to it again. `None` for a spline that cannot be cut.
fn pieces(segment: &Segment, cuts: &[f64]) -> Option<Vec<Segment>> {
    let mut bounds = vec![0.0];
    bounds.extend_from_slice(cuts);
    bounds.push(1.0);
    let spans = |f: &dyn Fn(f64, f64) -> Segment| -> Vec<Segment> {
        bounds.windows(2).map(|w| f(w[0], w[1])).collect()
    };
    let out = match segment {
        Segment::Line { a, b } => spans(&|s0, s1| Segment::Line {
            a: if s0 == 0.0 { *a } else { a.lerp(*b, s0) },
            b: if s1 == 1.0 { *b } else { a.lerp(*b, s1) },
        }),
        Segment::Arc {
            center,
            radius,
            start,
            sweep,
        } => spans(&|s0, s1| Segment::Arc {
            center: *center,
            radius: *radius,
            start: start + sweep * s0,
            sweep: sweep * (s1 - s0),
        }),
        Segment::Ellipse {
            center,
            rotation,
            major,
            minor,
            start,
            sweep,
        } => spans(&|s0, s1| Segment::Ellipse {
            center: *center,
            rotation: *rotation,
            major: *major,
            minor: *minor,
            start: start + sweep * s0,
            sweep: sweep * (s1 - s0),
        }),
        Segment::Circle {
            center,
            radius,
            ccw,
        } => {
            let turn = if *ccw { TAU } else { -TAU };
            let mut ends = cuts.to_vec();
            ends.push(cuts[0] + 1.0);
            ends.windows(2)
                .map(|w| Segment::Arc {
                    center: *center,
                    radius: *radius,
                    start: turn * w[0],
                    sweep: turn * (w[1] - w[0]),
                })
                .collect()
        }
        Segment::Bezier { ctrl, weights } => {
            let mut out = Vec::new();
            let mut rest = (ctrl.clone(), weights.clone());
            let mut done = 0.0;
            for &c in cuts {
                let (left, right) = halves(&rest.0, &rest.1, (c - done) / (1.0 - done));
                out.push(Segment::Bezier {
                    ctrl: left.0,
                    weights: left.1,
                });
                rest = right;
                done = c;
            }
            out.push(Segment::Bezier {
                ctrl: rest.0,
                weights: rest.1,
            });
            out
        }
        Segment::Spline { curve, reversed } => {
            let (a, b) = curve.domain();
            let param = |s| along((a, b), *reversed, s);
            let mut ts: Vec<f64> = cuts.iter().map(|&s| param(s)).collect();
            ts.sort_by(f64::total_cmp);
            let (open, ends) = match curve.period() {
                Some(period) => {
                    let first = param(cuts[0]);
                    let mut ends: Vec<f64> = ts
                        .iter()
                        .map(|&t| first + (t - first).rem_euclid(period))
                        .collect();
                    ends.sort_by(f64::total_cmp);
                    ends.push(first + period);
                    (curve.opened_at(first).ok()?, ends)
                }
                None => {
                    let mut ends = vec![a];
                    ends.extend(ts);
                    ends.push(b);
                    (curve.clone(), ends)
                }
            };
            let mut out = ends
                .windows(2)
                .map(|w| {
                    open.segment(w[0], w[1]).ok().map(|c| Segment::Spline {
                        curve: c,
                        reversed: *reversed,
                    })
                })
                .collect::<Option<Vec<_>>>()?;
            if *reversed {
                out.reverse();
            }
            out
        }
        Segment::Nurbs { curve, reversed } => {
            let (a, b) = curve.domain();
            let mut ends: Vec<f64> = cuts.iter().map(|&s| along((a, b), *reversed, s)).collect();
            ends.sort_by(f64::total_cmp);
            let (knots, points) = if let Some(period) = curve.period() {
                ends.push(ends.first()? + period);
                curve.unrolled()
            } else {
                ends.insert(0, a);
                ends.push(b);
                (curve.knots().to_vec(), curve.homogeneous())
            };
            let p = curve.degree();
            let mut out = ends
                .windows(2)
                .map(|w| {
                    if w[0] >= w[1] {
                        return None;
                    }
                    let (knots, h) = spline_piece(p, &knots, &points, (w[0], w[1]));
                    let ctrl = h
                        .iter()
                        .map(|q| Point3::new(q[0] / q[3], q[1] / q[3], q[2] / q[3]));
                    let weights = h.iter().map(|q| q[3]).collect();
                    NurbsCurve::new(p, knots, ctrl.collect(), Some(weights))
                        .ok()
                        .map(|curve| Segment::Nurbs {
                            curve,
                            reversed: *reversed,
                        })
                })
                .collect::<Option<Vec<_>>>()?;
            if *reversed {
                out.reverse();
            }
            out
        }
    };
    Some(out)
}

/// A rational Bézier's control points and weights.
type Bezier = (Vec<Vec2>, Vec<f64>);

/// The rational Bézier on `ctrl` and `weights` cut at `s` into its two halves, by de Casteljau's
/// construction on the homogeneous points.
#[allow(clippy::type_complexity)]
fn halves(
    ctrl: &[Vec2],
    weights: &[f64],
    s: f64,
) -> ((Vec<Vec2>, Vec<f64>), (Vec<Vec2>, Vec<f64>)) {
    let mut h: Vec<(Vec2, f64)> = ctrl
        .iter()
        .zip(weights)
        .map(|(&p, &w)| (p * w, w))
        .collect();
    let n = h.len();
    let (mut left, mut right) = (vec![h[0]], vec![h[n - 1]]);
    for k in (1..n).rev() {
        for i in 0..k {
            h[i] = (
                h[i].0 * (1.0 - s) + h[i + 1].0 * s,
                h[i].1 * (1.0 - s) + h[i + 1].1 * s,
            );
        }
        left.push(h[0]);
        right.push(h[k - 1]);
    }
    right.reverse();
    let unmade =
        |v: Vec<(Vec2, f64)>| -> Bezier { v.into_iter().map(|(p, w)| (p * (1.0 / w), w)).unzip() };
    (unmade(left), unmade(right))
}
