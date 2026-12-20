//! Where the segments of a profile meet away from the vertices they share. Lines, arcs and circles
//! meet in closed form, as a region's do; an ellipse or a spline meets a line where it meets planes
//! through the line; a segment whose ends meet, or a conic past a full turn, meets itself; and any
//! other two curves, or a spline and itself, are refused where subdivision proves they cross. Two
//! such curves that touch without crossing over are not searched. Where lines, arcs and circles
//! meet each other, or a line meets a curve, the arms of the loops through the point decide
//! whether they cross or run along each other there, which is refused, or only touch, which is
//! kept ([`super::touch`]).

use std::f64::consts::TAU;

use super::{
    NamedSegment, Profile, Segment,
    region::{Geom, meetings},
    touch,
};
use crate::{
    Result,
    error::invalid,
    geom::{
        Curve, plane_meets,
        spline_crossing::{SPLIT, Search, Spline, box_of, boxes_meet, search},
    },
    math::{Aabb, Frame, Point3, Vec2, Vec3},
    tol,
};

/// Refuses a profile two of whose segments cross, or run along each other, or one of which meets
/// itself; returns the points where loops touch without crossing, which are vertices of no loop
/// yet or of more than one pass of the loops through them. `oriented` is `profile` with its
/// outline counter-clockwise and its holes clockwise, which the arms at a point are read from.
pub(super) fn refuse_crossings(profile: &Profile, oriented: &Profile) -> Result<Vec<Vec2>> {
    check(profile, true, Some(oriented))
}

/// [`refuse_crossings`] of loops that close only when `closed`. With no `oriented` profile every
/// touch is refused, as a sheet swept through it would use an edge more than twice.
pub(super) fn check(
    profile: &Profile,
    closed: bool,
    oriented: Option<&Profile>,
) -> Result<Vec<Vec2>> {
    let segments: Vec<(usize, usize, &NamedSegment)> = profile
        .loops
        .iter()
        .enumerate()
        .flat_map(|(l, lp)| lp.segments.iter().enumerate().map(move |(i, s)| (l, i, s)))
        .collect();
    for (_, _, s) in &segments {
        if let Some(p) = self_crossing(&s.segment) {
            let name = s.label();
            return invalid(format!(
                "profile segment {name} meets itself at ({:.6}, {:.6})",
                p.x, p.y
            ));
        }
    }
    let meet = |a: &NamedSegment, b: &NamedSegment, p: Vec2| {
        let (first, second) = (a.label(), b.label());
        invalid(format!(
            "profile segments {first} and {second} meet at ({:.6}, {:.6})",
            p.x, p.y
        ))
    };
    // Where two segments meet off a vertex they share: each such point, and the two.
    let mut met: Vec<(Vec2, usize, usize)> = Vec::new();
    let boxes: Vec<Aabb> = segments.iter().map(|s| segment_box(&s.2.segment)).collect();
    for (i, j) in pairs_of_meeting_boxes(&boxes) {
        let ((la, ia, a), (lb, ib, b)) = (segments[i], segments[j]);
        let corners = profile.loops[la].segments.len() + usize::from(!closed);
        let (a_then_b, b_then_a) = (
            la == lb && ib == (ia + 1) % corners,
            la == lb && ia == (ib + 1) % corners,
        );
        let mut shared = Vec::new();
        if a_then_b {
            shared.extend([a.segment.end(), b.segment.start()]);
        }
        if b_then_a {
            shared.extend([b.segment.end(), a.segment.start()]);
        }
        let off_shared = |p: &Vec2| shared.iter().all(|v| v.dist(*p) > tol::LINEAR);
        match meeting_points(&a.segment, &b.segment, (a_then_b, b_then_a), &off_shared) {
            // Two curves found to cross by subdivision cross.
            Meetings::Crossing(Some(p)) => return meet(a, b, p),
            Meetings::Crossing(None) => {}
            Meetings::Points(points) => {
                met.extend(points.into_iter().filter(off_shared).map(|p| (p, i, j)));
            }
        }
    }
    // Each point the arms of the loops through it show they only touch at.
    let mut touches: Vec<Vec2> = Vec::new();
    for (p, i, j) in met {
        if touches.iter().any(|q| q.dist(p) <= 2.0 * touch::REACH) {
            continue;
        }
        if oriented.is_none_or(|o| touch::ordered(touch::arms_at(o, p)).is_err()) {
            return meet(segments[i].2, segments[j].2, p);
        }
        touches.push(p);
    }
    Ok(touches)
}

fn segment_box(segment: &Segment) -> Aabb {
    let square = |c: Vec2, r: f64| box_of([c - Vec2::new(r, r), c + Vec2::new(r, r)]);
    match segment {
        Segment::Line { a, b } => box_of([*a, *b]),
        Segment::Arc { center, radius, .. } | Segment::Circle { center, radius, .. } => {
            square(*center, *radius)
        }
        Segment::Ellipse {
            center,
            major,
            minor,
            ..
        } => square(*center, major.max(*minor)),
        Segment::Spline { curve, .. } => {
            box_of(curve.control_points().iter().map(|q| Vec2::new(q.x, q.y)))
        }
        Segment::Nurbs { curve, .. } => {
            box_of(curve.control_points().iter().map(|q| Vec2::new(q.x, q.y)))
        }
        Segment::Bezier { ctrl, .. } => box_of(ctrl.iter().copied()),
    }
}

/// The pairs `(i, j)`, `i < j`, of `boxes` that meet, sorted.
fn pairs_of_meeting_boxes(boxes: &[Aabb]) -> Vec<(usize, usize)> {
    let mut by_left: Vec<usize> = (0..boxes.len()).collect();
    by_left.sort_by(|&i, &j| boxes[i].min.x.total_cmp(&boxes[j].min.x));
    let mut out = Vec::new();
    for (k, &i) in by_left.iter().enumerate() {
        let reach = boxes[i].max.x + tol::LINEAR;
        for &j in by_left[k + 1..]
            .iter()
            .take_while(|&&j| boxes[j].min.x <= reach)
        {
            if boxes_meet(&boxes[i], &boxes[j]) {
                out.push((i.min(j), i.max(j)));
            }
        }
    }
    out.sort_unstable();
    out
}

/// Where two segments meet: points that may be touches or crossings, or a crossing proven.
enum Meetings {
    Points(Vec<Vec2>),
    Crossing(Option<Vec2>),
}

/// The points where two segments meet, their ends included, for lines and arcs; where a line meets
/// a curve; and where two other curves are proven to cross at a point `keep` takes, the first's
/// end the second's start when `joins` says so.
fn meeting_points(
    a: &Segment,
    b: &Segment,
    joins: (bool, bool),
    keep: &dyn Fn(&Vec2) -> bool,
) -> Meetings {
    match (Geom::of(a), Geom::of(b)) {
        (Some(g), Some(h)) => {
            Meetings::Points(meetings(&g, &h).into_iter().map(|(s, _)| g.at(s)).collect())
        }
        (Some(Geom::Line { a: p, b: q }), _) => Meetings::Points(line_meetings(p, q, b, keep)),
        (_, Some(Geom::Line { a: p, b: q })) => Meetings::Points(line_meetings(p, q, a, keep)),
        _ => {
            let (x, y) = (Spline::of(a), Spline::of(b));
            let pair = match joins {
                (true, _) => Search::pair(x.whole(), y.whole(), true),
                (_, true) => Search::pair(y.whole(), x.whole(), true),
                _ => Search::pair(x.whole(), y.whole(), false),
            };
            Meetings::Crossing(search(vec![pair], keep))
        }
    }
}

/// Where an ellipse or a spline comes within the tolerance of the line from `a` to `b`: where it
/// meets the plane through the line square to the sketch, or the planes square to the line at its
/// ends, which a stretch running along the line onto it crosses, and its own ends; of those `keep`
/// takes, each moved to where the curve touches the line, if it does there.
fn line_meetings(a: Vec2, b: Vec2, curve: &Segment, keep: &dyn Fn(&Vec2) -> bool) -> Vec<Vec2> {
    let line = Geom::Line { a, b };
    let along = (b - a) / a.dist(b);
    let placed = curve.place(&Frame::WORLD);
    let plane = |o: Vec2, n: Vec2| (Point3::new(o.x, o.y, 0.0), Vec3::new(n.x, n.y, 0.0));
    let (t0, t1) = placed.range;
    [plane(a, along.perp()), plane(a, along), plane(b, along)]
        .into_iter()
        .flat_map(|pl| plane_meets(&placed.curve, placed.range, pl, tol::LINEAR))
        .chain([t0, t1])
        .filter(|&t| {
            let p = placed.curve.eval(t);
            let p = Vec2::new(p.x, p.y);
            line.closest(p).0 <= tol::LINEAR && keep(&p)
        })
        .map(|t| {
            let p = placed
                .curve
                .eval(tangency(&placed.curve, (t0, t1), t, along, &line));
            Vec2::new(p.x, p.y)
        })
        .collect()
}

/// Where the curve runs nearly along the line at `t`, the parameter nearby where it runs exactly
/// along it, if the curve there still lies within the tolerance of the line: the point where it
/// touches the line, which a search for where it meets the line finds only to within a span
/// along which it lies within the tolerance. Newton's method on the cross product of the curve's
/// direction with the line's. `t` itself elsewhere.
fn tangency(curve: &Curve, (t0, t1): (f64, f64), t: f64, along: Vec2, line: &Geom) -> f64 {
    let flat = |v: Vec3| Vec2::new(v.x, v.y);
    let (_, d, _) = curve.d2(t);
    let d = flat(d);
    if d.cross(along).abs() > 1e-2 * d.norm() {
        return t;
    }
    let mut s = t;
    for _ in 0..32 {
        let (_, d1, d2) = curve.d2(s);
        let (f, df) = (flat(d1).cross(along), flat(d2).cross(along));
        if df == 0.0 || !df.is_finite() {
            return t;
        }
        let next = (s - f / df).clamp(t0, t1);
        let done = (next - s).abs() <= 1e-15 * (1.0 + s.abs());
        s = next;
        if done {
            break;
        }
    }
    let p = curve.eval(s);
    if line.closest(Vec2::new(p.x, p.y)).0 <= tol::LINEAR {
        s
    } else {
        t
    }
}

fn self_crossing(segment: &Segment) -> Option<Vec2> {
    let ends_meet = !segment.is_closed() && segment.start().dist(segment.end()) <= tol::LINEAR;
    match segment {
        _ if ends_meet => Some(segment.start()),
        Segment::Arc { sweep, .. } if sweep.abs() >= TAU => Some(segment.start()),
        Segment::Ellipse { sweep, .. } if sweep.abs() > TAU => Some(segment.start()),
        Segment::Spline { .. } | Segment::Nurbs { .. } | Segment::Bezier { .. } => {
            search(vec![Search::Alone(Spline::of(segment).whole())], &|_| true)
        }
        _ => None,
    }
}

impl Spline {
    /// The spline `segment` is, running its way, or a rational quadratic one through each quarter
    /// turn of a conic; a closed spline unrolled over two periods and taken over one starting
    /// `SPLIT` of a period in, and a whole circle from `SPLIT` of a turn, so a seam, where a design
    /// may put a crossing, is never a split.
    fn of(segment: &Segment) -> Spline {
        let polar = |r: f64| (Vec2::new(r, 0.0), Vec2::new(0.0, r));
        match *segment {
            Segment::Arc {
                center,
                radius,
                start,
                sweep,
            } => Spline::conic(center, polar(radius), start, sweep),
            Segment::Circle {
                center,
                radius,
                ccw,
            } => Spline::conic(
                center,
                polar(radius),
                TAU * SPLIT,
                if ccw { TAU } else { -TAU },
            ),
            Segment::Ellipse {
                center,
                rotation,
                major,
                minor,
                start,
                sweep,
            } => {
                let m = Vec2::new(rotation.cos(), rotation.sin());
                Spline::conic(center, (m * major, m.perp() * minor), start, sweep)
            }
            Segment::Spline {
                ref curve,
                reversed,
            } => Spline::bspline(curve, reversed),
            Segment::Nurbs {
                ref curve,
                reversed,
            } => Spline::nurbs(curve, reversed),
            Segment::Bezier {
                ref ctrl,
                ref weights,
            } => {
                let (degree, most) = (ctrl.len() - 1, weights.iter().copied().fold(0.0, f64::max));
                let points = ctrl.iter().zip(weights).map(|(q, w)| {
                    let w = w / most;
                    [w * q.x, w * q.y, 0.0, w]
                });
                Spline {
                    degree,
                    knots: [vec![0.0; degree + 1], vec![1.0; degree + 1]].concat(),
                    homogeneous: points.collect(),
                    domain: (0.0, 1.0),
                }
            }
            Segment::Line { .. } => unreachable!("a line is met in closed form"),
        }
    }
}
