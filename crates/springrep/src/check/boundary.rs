//! Where the edges of one face meet away from the vertices they share, or an edge crosses itself:
//! the face's boundary crosses or touches itself there, so the solid passes through itself.

use std::f64::consts::TAU;

use super::{IdMap, PairCache, boxes_meet, in_box, own_seams};
use crate::{
    boolean::csi::{curve_curve, curve_distance, within},
    geom::{Circle, Curve, Line, plane_meets, spline_crossing, spline_piece, spline_plane_hits},
    math::{Aabb, Frame, Point3, Vec3},
    tol,
    topo::{Brep, Edge, EdgeId, FaceId, VertexId},
};

pub(super) struct BoundaryMeeting {
    pub face: FaceId,
    pub edges: (EdgeId, EdgeId),
    pub at: Point3,
}

pub(super) fn boundary_meetings(
    b: &Brep,
    cache: &mut PairCache,
    first: bool,
) -> Vec<BoundaryMeeting> {
    let mut crossed_by_itself: IdMap<EdgeId, Option<Point3>> = IdMap::default();
    let mut out = Vec::new();
    for face in b.face_ids() {
        if let Some((edges, at)) = face_meeting(b, face, cache, &mut crossed_by_itself) {
            out.push(BoundaryMeeting { face, edges, at });
            if first {
                break;
            }
        }
    }
    out
}

/// The seams are left out: [`super::seam_crossing`] searches them in the structure check.
fn face_meeting(
    b: &Brep,
    f: FaceId,
    cache: &mut PairCache,
    crossed_by_itself: &mut IdMap<EdgeId, Option<Point3>>,
) -> Option<((EdgeId, EdgeId), Point3)> {
    let seams: Vec<EdgeId> = own_seams(b, f).into_iter().map(|(e, _)| e).collect();
    let mut edges: Vec<EdgeId> = b
        .face(f)
        .loops
        .iter()
        .flat_map(|&lp| b.lp(lp).coedges.iter().map(|&c| b.coedge(c).edge))
        .filter(|e| !seams.contains(e))
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let boxed: Vec<(EdgeId, Aabb)> = edges
        .into_iter()
        .filter_map(|e| cache.edge_box(b, e).map(|held| (e, held)))
        .collect();
    for &(e, _) in &boxed {
        if let Some(at) = *crossed_by_itself
            .entry(e)
            .or_insert_with(|| edge_crosses_itself(b, e))
        {
            return Some(((e, e), at));
        }
    }
    let boxes: Vec<Aabb> = boxed.iter().map(|&(_, held)| held).collect();
    pairs_of_meeting_boxes(&boxes)
        .into_iter()
        .find_map(|(i, j)| {
            let (first, second) = (boxed[i], boxed[j]);
            edges_meet(b, first, second).map(|at| ((first.0, second.0), at))
        })
}

fn pairs_of_meeting_boxes(boxes: &[Aabb]) -> Vec<(usize, usize)> {
    let mut by_left: Vec<usize> = (0..boxes.len()).collect();
    by_left.sort_by(|&i, &j| boxes[i].min.x.total_cmp(&boxes[j].min.x));
    let mut out = Vec::new();
    for (k, &i) in by_left.iter().enumerate() {
        for &j in by_left[k + 1..]
            .iter()
            .take_while(|&&j| boxes[j].min.x <= boxes[i].max.x)
        {
            if boxes_meet(&boxes[i], &boxes[j]) {
                out.push((i.min(j), i.max(j)));
            }
        }
    }
    out
}

fn edge_crosses_itself(b: &Brep, e: EdgeId) -> Option<Point3> {
    let edge = b.edge(e);
    let curve = edge.curve.as_ref()?;
    let (t0, t1) = edge.range;
    if matches!(curve, Curve::Circle(_) | Curve::Ellipse(_)) {
        return (t1 - t0 > TAU * (1.0 + 1e-12)).then(|| curve.eval(t0));
    }
    match SplineInItsPlane::of(curve, edge.range, edge.start == edge.end) {
        SplineInItsPlane::PastAFullTurn => Some(curve.eval(t0)),
        SplineInItsPlane::Unsearched => None,
        SplineInItsPlane::Searched(spline, frame) => {
            let whole = spline_crossing::Search::Alone(spline.whole());
            spline_crossing::search(vec![whole], &|_| true)
                .map(|p| frame.to_world(Vec3::new(p.x, p.y, 0.0)))
        }
    }
}

/// An edge's spline, rational or not, laid in the plane it lies in, for the search of
/// [`spline_crossing`]. A closed edge whose curve's ends meet within the tolerance is unrolled over
/// two turns and searched over one from [`spline_crossing::SPLIT`] of the way round, so its own
/// closing vertex, where a figure of eight may cross, lies inside the stretch searched; joining
/// ends further apart would bend the curve, so such an edge is searched as it runs.
enum SplineInItsPlane {
    PastAFullTurn,
    Searched(spline_crossing::Spline, Frame),
    /// A line, a conic, a spline that doesn't lie in one plane, or one with a point not finite.
    Unsearched,
}

impl SplineInItsPlane {
    fn of(curve: &Curve, (t0, t1): (f64, f64), closed: bool) -> SplineInItsPlane {
        let (degree, knots, ctrl, weights, period) = match curve {
            Curve::Nurbs(n) => (
                n.degree(),
                n.knots(),
                n.control_points(),
                n.weights(),
                n.period(),
            ),
            _ => match curve.spline() {
                Some(s) => (s.degree(), s.knots(), s.control_points(), None, s.period()),
                None => return SplineInItsPlane::Unsearched,
            },
        };
        if !(t0.is_finite() && t1.is_finite()) {
            return SplineInItsPlane::Unsearched;
        }
        let p = degree;
        let most = weights.map_or(1.0, |w| w.iter().copied().fold(0.0, f64::max));
        let homogeneous: Vec<[f64; 4]> = ctrl
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let w = weights.map_or(1.0, |w| w[i] / most);
                [w * q.x, w * q.y, w * q.z, w]
            })
            .collect();
        if !homogeneous.iter().flatten().all(|c| c.is_finite()) {
            return SplineInItsPlane::Unsearched;
        }
        let (mut knots, mut homogeneous, mut range) = (knots.to_vec(), homogeneous, (t0, t1));
        if let Some(period) = period {
            if t1 - t0 > period * (1.0 + 1e-12) {
                return SplineInItsPlane::PastAFullTurn;
            }
            let (lo, hi) = (knots[p], knots[homogeneous.len()]);
            let (one_turn, points) = spline_piece(p, &knots, &homogeneous, (lo, hi));
            (knots, homogeneous) = twice_round(p, &one_turn, &points);
            let start = lo + (t0 - lo).rem_euclid(period);
            range = (start, start + (t1 - t0));
        }
        let (lo, hi) = (knots[p], knots[homogeneous.len()]);
        let range = (range.0.clamp(lo, hi), range.1.clamp(lo, hi));
        if range.0.partial_cmp(&range.1) != Some(std::cmp::Ordering::Less) {
            return SplineInItsPlane::Unsearched;
        }
        let (mut knots, mut homogeneous) = spline_piece(p, &knots, &homogeneous, range);
        let mut domain = range;
        let ends_meet = curve.eval(t0).dist(curve.eval(t1)) <= tol::LINEAR;
        if closed && ends_meet {
            (knots, homogeneous) = twice_round(p, &knots, &homogeneous);
            let length = range.1 - range.0;
            domain = (
                range.0 + length * spline_crossing::SPLIT,
                range.0 + length * (1.0 + spline_crossing::SPLIT),
            );
        }
        let Some(frame) = plane_holding(&homogeneous) else {
            return SplineInItsPlane::Unsearched;
        };
        let in_plane = homogeneous
            .iter()
            .map(|h| {
                let q = frame.to_local(Point3::new(h[0] / h[3], h[1] / h[3], h[2] / h[3]));
                [h[3] * q.x, h[3] * q.y, 0.0, h[3]]
            })
            .collect();
        let spline = spline_crossing::Spline {
            degree: p,
            knots,
            homogeneous: in_plane,
            domain,
        };
        SplineInItsPlane::Searched(spline, frame)
    }
}

/// A spline whose knots start and end `p + 1` deep, as [`spline_piece`] gives one, run twice: the
/// second time shifted along by its length, its points scaled to join the first's last weight.
fn twice_round(p: usize, knots: &[f64], homogeneous: &[[f64; 4]]) -> (Vec<f64>, Vec<[f64; 4]>) {
    let length = knots[knots.len() - 1] - knots[0];
    let mut twice = knots[..knots.len() - 1].to_vec();
    twice.extend(knots[p + 1..].iter().map(|k| k + length));
    let joining = homogeneous[homogeneous.len() - 1][3] / homogeneous[0][3];
    let mut points = homogeneous.to_vec();
    points.extend(homogeneous[1..].iter().map(|h| h.map(|c| c * joining)));
    (twice, points)
}

/// A plane that holds the control points of `homogeneous` within the tolerance either side, and so
/// holds the curve: parallel to the plane through three of them far apart, midway between the
/// farthest either side of it. `None` where no such plane does.
fn plane_holding(homogeneous: &[[f64; 4]]) -> Option<Frame> {
    let points: Vec<Point3> = homogeneous
        .iter()
        .map(|h| Point3::new(h[0] / h[3], h[1] / h[3], h[2] / h[3]))
        .collect();
    let farthest_by = |gap: &dyn Fn(Point3) -> f64| {
        points
            .iter()
            .copied()
            .max_by(|&p, &q| gap(p).total_cmp(&gap(q)))
            .expect("control points")
    };
    let a = points[0];
    let b = farthest_by(&|q| q.dist(a));
    let along = (b - a).unit()?;
    let c = farthest_by(&|q| (q - a).cross(along).norm());
    let normal = along
        .cross(c - a)
        .unit()
        .unwrap_or_else(|| along.any_perpendicular());
    let heights = points.iter().map(|&q| (q - a).dot(normal));
    let (low, high) = heights.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), d| {
        (l.min(d), h.max(d))
    });
    (high - low <= 2.0 * tol::LINEAR)
        .then(|| Frame::from_axis(a + normal * (0.5 * (low + high)), normal).ok())
        .flatten()
}

fn is_spline(c: &Curve) -> bool {
    matches!(
        c,
        Curve::BSpline(_) | Curve::Intersection(_) | Curve::Nurbs(_)
    )
}

struct Meeting {
    walk_from_shared_vertex_along: EdgeId,
    at: Point3,
}

fn edges_meet(b: &Brep, (e1, box1): (EdgeId, Aabb), (e2, box2): (EdgeId, Aabb)) -> Option<Point3> {
    let (first, second) = (b.edge(e1), b.edge(e2));
    let (c1, c2) = (first.curve.as_ref()?, second.curve.as_ref()?);
    let mut shared: Vec<VertexId> = [first.start, first.end]
        .into_iter()
        .filter(|&v| v == second.start || v == second.end)
        .collect();
    shared.dedup();
    let at_vertex = |v: VertexId, p: &Point3| b.vertex(v).point.dist(*p) <= b.vertex_tolerance(v);
    let at_an_end = |e: &Edge, p: &Point3| at_vertex(e.start, p) || at_vertex(e.end, p);
    let at_an_end_of_each = |p: &Point3| at_an_end(first, p) && at_an_end(second, p);
    let away_from_vertices =
        |p: &Point3| shared.iter().all(|&v| !at_vertex(v, p)) && !at_an_end_of_each(p);
    if one_carrier(c1, c2) {
        return [(first, second, &box2), (second, first, &box1)]
            .into_iter()
            .flat_map(|(e, other, other_box)| {
                let middle = e.curve.as_ref()?.eval(0.5 * (e.range.0 + e.range.1));
                let ends = unshared_ends(b, e, &shared);
                Some(
                    ends.chain([middle])
                        .filter(|&p| in_box(p, other_box) && on_edge(other, p)),
                )
            })
            .flatten()
            .find(away_from_vertices);
    }
    let meetings: Vec<Meeting> = match (c1, c2) {
        (Curve::Line(_), Curve::Line(_) | Curve::Circle(_) | Curve::Ellipse(_))
        | (Curve::Circle(_) | Curve::Ellipse(_), Curve::Line(_))
        | (Curve::Circle(_), Curve::Circle(_)) => {
            let ends =
                ends_on(b, (e1, e2, &box2), &shared).chain(ends_on(b, (e2, e1, &box1), &shared));
            let crossings = closed_form_meetings((c1, first.range), (c2, second.range))
                .into_iter()
                .filter(|&p| on_edge(first, p) && on_edge(second, p))
                .map(|at| Meeting {
                    walk_from_shared_vertex_along: e1,
                    at,
                });
            ends.chain(crossings).collect()
        }
        (Curve::Line(_), s) if is_spline(s) => line_spline_meetings(b, e1, (e2, &box2), &shared),
        (s, Curve::Line(_)) if is_spline(s) => line_spline_meetings(b, e2, (e1, &box1), &shared),
        _ => Vec::new(),
    };
    let other = |walk: EdgeId| if walk == e1 { e2 } else { e1 };
    meetings
        .into_iter()
        .find(|m| {
            let walk = m.walk_from_shared_vertex_along;
            away_from_vertices(&m.at) && !reached_from_shared(b, (walk, other(walk)), &shared, m.at)
        })
        .map(|m| m.at)
}

fn on_edge(e: &Edge, p: Point3) -> bool {
    within(e.curve.as_ref().expect("a curve"), e.range, p, tol::LINEAR)
}

fn unshared_ends<'a>(
    b: &'a Brep,
    e: &'a Edge,
    shared: &'a [VertexId],
) -> impl Iterator<Item = Point3> + 'a {
    [e.start, e.end]
        .into_iter()
        .filter(|v| !shared.contains(v))
        .map(|v| b.vertex(v).point)
}

fn ends_on<'a>(
    b: &'a Brep,
    (e, other, other_box): (EdgeId, EdgeId, &'a Aabb),
    shared: &'a [VertexId],
) -> impl Iterator<Item = Meeting> + 'a {
    unshared_ends(b, b.edge(e), shared)
        .filter(move |&p| in_box(p, other_box) && on_edge(b.edge(other), p))
        .map(move |at| Meeting {
            walk_from_shared_vertex_along: e,
            at,
        })
}

/// Whether `p`, where edges `walk` and `other` meet, is reached from a vertex in `shared` along
/// `walk` without leaving `other` by more than the edges' tolerance: that vertex, however far along
/// rounding put the meeting, as where two edges leave it tangent to each other. The same rule as a
/// meeting of an edge and a face near a vertex they share.
fn reached_from_shared(
    b: &Brep,
    (walk, other): (EdgeId, EdgeId),
    shared: &[VertexId],
    p: Point3,
) -> bool {
    let (walked, beside) = (b.edge(walk), b.edge(other));
    let (Some(c1), Some(c2)) = (&walked.curve, &beside.curve) else {
        return false;
    };
    let along = b.edge_tolerance(walk).max(b.edge_tolerance(other));
    let t = c1.project(p, walked.range.0, walked.range.1);
    [(walked.range.0, walked.start), (walked.range.1, walked.end)]
        .into_iter()
        .filter(|(_, v)| shared.contains(v))
        .any(|(tv, _)| {
            (0..=8).all(|k| {
                let q = c1.eval(t + (tv - t) * k as f64 / 8.0);
                curve_distance(c2, beside.range, q).0 <= along
            })
        })
}

fn one_carrier(c1: &Curve, c2: &Curve) -> bool {
    let parallel = |a: Vec3, b: Vec3| a.cross(b).norm() <= tol::ANGULAR;
    let near = |a: f64, b: f64| (a - b).abs() <= tol::LINEAR;
    match (c1, c2) {
        (Curve::Line(a), Curve::Line(b)) => {
            let off = b.origin - a.origin;
            parallel(a.dir, b.dir) && (off - a.dir * off.dot(a.dir)).norm() <= tol::LINEAR
        }
        (Curve::Circle(a), Curve::Circle(b)) => {
            parallel(a.frame.z, b.frame.z)
                && a.frame.origin.dist(b.frame.origin) <= tol::LINEAR
                && near(a.radius, b.radius)
        }
        (Curve::Ellipse(a), Curve::Ellipse(b)) => {
            let round = near(a.major, a.minor) && near(b.major, b.minor) && near(a.major, b.major);
            let same_axes =
                parallel(a.frame.x, b.frame.x) && near(a.major, b.major) && near(a.minor, b.minor);
            let swapped_axes =
                parallel(a.frame.x, b.frame.y) && near(a.major, b.minor) && near(a.minor, b.major);
            parallel(a.frame.z, b.frame.z)
                && a.frame.origin.dist(b.frame.origin) <= tol::LINEAR
                && (round || same_axes || swapped_axes)
        }
        _ => false,
    }
}

/// Where a line, circle or ellipse meets a line or a circle, in `curve_curve`'s closed forms. A
/// line within the tolerance of a conic's plane, or a circle within it of another's whose own plane
/// holds the first within it too, is laid into that plane first: `curve_curve` takes either as
/// lying in the plane only within the angular tolerance, and would otherwise miss the meeting or
/// search the two circles by samples.
fn closed_form_meetings(
    (c1, r1): (&Curve, (f64, f64)),
    (c2, r2): (&Curve, (f64, f64)),
) -> Vec<Point3> {
    match (c1, c2) {
        (Curve::Circle(_) | Curve::Ellipse(_), Curve::Line(l)) => {
            let (laid, length) = laid_into_plane(l, r2, conic_frame(c1));
            curve_curve(c1, r1, &laid, length)
        }
        (Curve::Line(l), Curve::Circle(_) | Curve::Ellipse(_)) => {
            let (laid, length) = laid_into_plane(l, r1, conic_frame(c2));
            curve_curve(&laid, length, c2, r2)
        }
        (Curve::Circle(a), Curve::Circle(c)) if each_within_the_others_plane(a, c) => {
            let laid = Circle {
                frame: Frame::new(
                    c.frame.origin - a.frame.z * (c.frame.origin - a.frame.origin).dot(a.frame.z),
                    a.frame.z,
                    c.frame.x,
                )
                .unwrap_or(a.frame),
                radius: c.radius,
            };
            curve_curve(c1, r1, &Curve::Circle(laid), (0.0, TAU))
        }
        _ => curve_curve(c1, r1, c2, r2),
    }
}

fn conic_frame(c: &Curve) -> &Frame {
    match c {
        Curve::Circle(ci) => &ci.frame,
        Curve::Ellipse(e) => &e.frame,
        _ => unreachable!("a conic"),
    }
}

fn laid_into_plane(l: &Line, (s0, s1): (f64, f64), frame: &Frame) -> (Curve, (f64, f64)) {
    let (start, end) = (l.origin + l.dir * s0, l.origin + l.dir * s1);
    let height = |q: Point3| (q - frame.origin).dot(frame.z);
    let onto = |q: Point3| q - frame.z * height(q);
    let near_plane = height(start).abs() <= tol::LINEAR && height(end).abs() <= tol::LINEAR;
    match Line::through(onto(start), onto(end)).filter(|_| near_plane) {
        Some((laid, length)) => (Curve::Line(laid), (0.0, length)),
        None => (Curve::Line(l.clone()), (s0, s1)),
    }
}

fn each_within_the_others_plane(a: &Circle, c: &Circle) -> bool {
    let in_plane = |c: &Circle, f: &Frame| {
        let tilt = c.radius * c.frame.x.dot(f.z).hypot(c.frame.y.dot(f.z));
        tilt <= tol::LINEAR && (c.frame.origin - f.origin).dot(f.z).abs() <= tol::LINEAR
    };
    let coplanar = a.frame.z.cross(c.frame.z).norm() <= tol::ANGULAR
        && (c.frame.origin - a.frame.origin).dot(a.frame.z).abs() <= tol::LINEAR;
    !coplanar && in_plane(a, &c.frame) && in_plane(c, &a.frame)
}

/// An end of the line on the spline is found on the plane square to the line at that end.
fn line_spline_meetings(
    b: &Brep,
    line: EdgeId,
    (spline, spline_box): (EdgeId, &Aabb),
    shared: &[VertexId],
) -> Vec<Meeting> {
    let (l, s) = (b.edge(line), b.edge(spline));
    let (Some(Curve::Line(carrier)), Some(curve)) = (&l.curve, &s.curve) else {
        return Vec::new();
    };
    let on_line = |p: &Point3| on_edge(l, *p);
    let line_ends = unshared_ends(b, l, shared)
        .filter(|&p| in_box(p, spline_box))
        .flat_map(|p| plane_meets(curve, s.range, (p, carrier.dir), tol::LINEAR))
        .map(|t| curve.eval(t))
        .filter(on_line)
        .map(|at| Meeting {
            walk_from_shared_vertex_along: line,
            at,
        });
    let crossings = spline_meets_carrier(carrier, curve, s.range)
        .into_iter()
        .map(|t| curve.eval(t))
        .filter(on_line)
        .map(|at| Meeting {
            walk_from_shared_vertex_along: spline,
            at,
        });
    let spline_ends = unshared_ends(b, s, shared)
        .filter(on_line)
        .map(|at| Meeting {
            walk_from_shared_vertex_along: spline,
            at,
        });
    line_ends.chain(spline_ends).chain(crossings).collect()
}

/// Where `curve` over `range` meets the two planes through `carrier` it must both meet to meet the
/// line: the one through a point of the curve off the line, and the one square to that. Where the
/// curve lies in the first, as a curve in a plane face with the line does, the first gives nothing
/// and the second finds where it meets the line. A curve lying along the line all the way is read
/// there by one point.
fn spline_meets_carrier(carrier: &Line, curve: &Curve, range: (f64, f64)) -> Vec<f64> {
    let square_from_line = |t: f64| {
        let q = curve.eval(t) - carrier.origin;
        q - carrier.dir * q.dot(carrier.dir)
    };
    let farthest = [range.0, 0.5 * (range.0 + range.1), range.1]
        .map(square_from_line)
        .into_iter()
        .max_by(|a, c| a.norm().total_cmp(&c.norm()))
        .expect("three points");
    let towards = farthest
        .unit()
        .unwrap_or_else(|| carrier.dir.any_perpendicular());
    let (holding, across) = (carrier.dir.cross(towards), towards);
    let (mut out, _lies_in_it) =
        spline_plane_hits(curve, range, (carrier.origin, holding), tol::LINEAR);
    out.extend(plane_meets(
        curve,
        range,
        (carrier.origin, across),
        tol::LINEAR,
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{BSpline, Ellipse, NurbsCurve};
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

    /// Edges by their curves, each end a vertex of its own unless an earlier edge ends there.
    #[derive(Default)]
    struct Sketch {
        b: Brep,
        vertices: Vec<(Point3, VertexId)>,
    }

    impl Sketch {
        fn vertex(&mut self, p: Point3) -> VertexId {
            if let Some(&(_, v)) = self.vertices.iter().find(|(q, _)| q.dist(p) <= 1e-12) {
                return v;
            }
            let v = self.b.add_vertex(p);
            self.vertices.push((p, v));
            v
        }

        fn edge(&mut self, curve: Curve, (t0, t1): (f64, f64)) -> EdgeId {
            let (v, w) = (self.vertex(curve.eval(t0)), self.vertex(curve.eval(t1)));
            self.b.add_edge(curve, (t0, t1), v, w)
        }

        fn line(&mut self, p: Point3, q: Point3) -> EdgeId {
            let (l, length) = Line::through(p, q).unwrap();
            self.edge(Curve::Line(l), (0.0, length))
        }

        fn meeting(&self, e1: EdgeId, e2: EdgeId) -> Option<Point3> {
            let held = |e: EdgeId| {
                let edge = self.b.edge(e);
                let curve = edge.curve.as_ref().unwrap();
                super::super::padded_box(curve.bbox(edge.range.0, edge.range.1))
            };
            edges_meet(&self.b, (e1, held(e1)), (e2, held(e2)))
        }

        fn crossing(&self, e: EdgeId) -> Option<Point3> {
            edge_crosses_itself(&self.b, e)
        }
    }

    fn at(x: f64, y: f64) -> Point3 {
        Point3::new(x, y, 0.0)
    }

    fn circle(centre: Point3, radius: f64) -> Curve {
        Curve::Circle(Circle {
            frame: Frame::WORLD.translated(centre),
            radius,
        })
    }

    fn cubic(ctrl: [(f64, f64); 4]) -> Curve {
        let ctrl = ctrl.iter().map(|&(x, y)| at(x, y)).collect();
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        Curve::BSpline(BSpline::new(3, knots, ctrl).unwrap())
    }

    fn assert_near(got: Option<Point3>, want: Point3, within: f64) {
        assert_near_one_of(got, &[want], within);
    }

    fn assert_near_one_of(got: Option<Point3>, wanted: &[Point3], within: f64) {
        let got = got.expect("a meeting");
        assert!(
            wanted.iter().any(|want| got.dist(*want) <= within),
            "{got:?} against {wanted:?}"
        );
    }

    #[test]
    fn two_lines_crossing_meet() {
        let mut s = Sketch::default();
        let (a, b) = (
            s.line(at(0.0, 0.0), at(2.0, 2.0)),
            s.line(at(0.0, 2.0), at(2.0, 0.0)),
        );
        assert_near(s.meeting(a, b), at(1.0, 1.0), 1e-12);
    }

    #[test]
    fn a_line_across_an_ellipse_meets_it() {
        // x = 1 meets x²/4 + y² = 1 at y = √3/2.
        let mut s = Sketch::default();
        let ellipse = Curve::Ellipse(Ellipse {
            frame: Frame::WORLD,
            major: 2.0,
            minor: 1.0,
        });
        let (arc, line) = (
            s.edge(ellipse, (0.0, PI)),
            s.line(at(1.0, 0.5), at(1.0, 2.0)),
        );
        assert_near(s.meeting(arc, line), at(1.0, 0.75f64.sqrt()), 1e-12);
    }

    #[test]
    fn two_circles_crossing_meet() {
        let mut s = Sketch::default();
        let a = s.edge(circle(at(0.0, 0.0), 1.0), (0.0, PI));
        let b = s.edge(circle(at(1.0, 0.0), 1.0), (0.0, PI));
        assert_near(s.meeting(a, b), at(0.5, 0.75f64.sqrt()), 1e-12);
    }

    #[test]
    fn a_line_tilted_out_of_a_circles_plane_within_the_tolerance_meets_it() {
        // Tilted 1e-8 rad, the line passes the circle at (1, 0) 1e-8 off its plane.
        let mut s = Sketch::default();
        let arc = s.edge(circle(at(0.0, 0.0), 1.0), (-0.5, 0.5));
        let line = s.line(Point3::new(-2.0, 0.0, -2e-8), Point3::new(2.0, 0.0, 2e-8));
        assert_near(s.meeting(arc, line), at(1.0, 0.0), 1e-7);
    }

    #[test]
    fn circles_tilted_within_the_tolerance_of_each_others_plane_meet() {
        // The second circle, about (1, 0, 0), is tilted 5e-8 rad: they meet near (1/2, √3/2).
        let mut s = Sketch::default();
        let a = s.edge(circle(at(0.0, 0.0), 1.0), (0.0, PI));
        let tilted = Frame::from_axis(at(1.0, 0.0), Vec3::new(0.0, 5e-8, 1.0).unit().unwrap());
        let tilted = Curve::Circle(Circle {
            frame: tilted.unwrap(),
            radius: 1.0,
        });
        let b = s.edge(tilted, (0.0, TAU));
        assert_near(s.meeting(a, b), at(0.5, 0.75f64.sqrt()), 1e-7);
    }

    #[test]
    fn edges_on_one_line_overlapping_meet() {
        let mut s = Sketch::default();
        let (a, b) = (
            s.line(at(0.0, 0.0), at(4.0, 0.0)),
            s.line(at(2.0, 0.0), at(6.0, 0.0)),
        );
        assert_near_one_of(s.meeting(a, b), &[at(2.0, 0.0), at(4.0, 0.0)], 1e-12);
        // Two edges on one line sharing both their vertices.
        let mut s = Sketch::default();
        let (a, b) = (
            s.line(at(0.0, 0.0), at(4.0, 0.0)),
            s.line(at(4.0, 0.0), at(0.0, 0.0)),
        );
        assert_near(s.meeting(a, b), at(2.0, 0.0), 1e-12);
    }

    #[test]
    fn arcs_of_one_ellipse_overlapping_meet() {
        let ellipse = |x: Vec3, (major, minor): (f64, f64)| {
            Curve::Ellipse(Ellipse {
                frame: Frame::new(Point3::ZERO, Vec3::Z, x).unwrap(),
                major,
                minor,
            })
        };
        let mut s = Sketch::default();
        let a = s.edge(ellipse(Vec3::X, (2.0, 1.0)), (0.0, PI));
        let b = s.edge(ellipse(Vec3::X, (2.0, 1.0)), (FRAC_PI_2, 1.5 * PI));
        assert_near_one_of(s.meeting(a, b), &[at(0.0, 1.0), at(-2.0, 0.0)], 1e-12);
        // One circle as two ellipses whose axes are turned an eighth of a turn apart: the second
        // starts a quarter turn in from the first's end, which lies on it.
        let mut s = Sketch::default();
        let a = s.edge(ellipse(Vec3::X, (2.0, 2.0)), (0.0, PI));
        let turned = Vec3::new(1.0, 1.0, 0.0).unit().unwrap();
        let b = s.edge(ellipse(turned, (2.0, 2.0)), (FRAC_PI_2, 1.5 * PI));
        let start = at(-(2.0f64.sqrt()), 2.0f64.sqrt());
        assert_near_one_of(s.meeting(a, b), &[start, at(-2.0, 0.0)], 1e-12);
    }

    #[test]
    fn a_conic_past_a_full_turn_meets_itself() {
        let mut s = Sketch::default();
        let circle = s.edge(circle(at(0.0, 0.0), 1.0), (0.0, 2.5 * PI));
        assert_near(s.crossing(circle), at(1.0, 0.0), 1e-12);
    }

    #[test]
    fn a_line_ending_on_a_spline_and_a_spline_ending_on_a_line_meet_them() {
        // The straight cubic along y = 1 from x = 0 to 3.
        let along = cubic([(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]);
        let mut s = Sketch::default();
        let (spline, line) = (
            s.edge(along.clone(), (0.0, 1.0)),
            s.line(at(1.5, 3.0), at(1.5, 1.0)),
        );
        assert_near(s.meeting(spline, line), at(1.5, 1.0), 1e-12);
        let mut s = Sketch::default();
        let (spline, line) = (
            s.edge(along, (0.0, 1.0)),
            s.line(at(3.0, 0.0), at(3.0, 2.0)),
        );
        assert_near(s.meeting(line, spline), at(3.0, 1.0), 1e-12);
    }

    #[test]
    fn a_spline_lying_in_the_plane_square_to_the_one_through_its_far_point_meets_the_line() {
        // A polyline as a spline of degree 1 from (4, 3, 0), farthest from the x axis, to
        // (5, 0, 1), then down the plane y = 0 through the axis at (5, 0, 0) to (5, 0, -1).
        let ctrl = vec![
            Point3::new(4.0, 3.0, 0.0),
            Point3::new(5.0, 0.0, 1.0),
            Point3::new(5.0, 0.0, -1.0),
        ];
        let bent = Curve::BSpline(BSpline::new(1, vec![0.0, 0.0, 1.0, 2.0, 2.0], ctrl).unwrap());
        let mut s = Sketch::default();
        let (spline, line) = (
            s.edge(bent, (0.0, 2.0)),
            s.line(at(0.0, 0.0), at(10.0, 0.0)),
        );
        assert_near(s.meeting(line, spline), at(5.0, 0.0), 1e-12);
    }

    #[test]
    fn a_meeting_reached_from_a_shared_vertex_along_both_edges_is_that_vertex() {
        // An arc of radius 100 leaves (0, 0) along the x axis and ends 0.003 along, 4.5e-8 above
        // it: within the tolerance of the line the whole way.
        let mut s = Sketch::default();
        let line = s.line(at(0.0, 0.0), at(10.0, 0.0));
        let arc = s.edge(
            circle(at(0.0, 100.0), 100.0),
            (-FRAC_PI_2, -FRAC_PI_2 + 3e-5),
        );
        assert_eq!(s.meeting(line, arc), None);
    }

    #[test]
    fn a_line_crossing_an_arc_within_the_tolerance_of_the_arcs_end_meets_it() {
        // The line x = 5e-8 crosses the quarter circle from (1, 0) to (0, 1) in its own middle,
        // within the tolerance of the arc's end alone.
        let mut s = Sketch::default();
        let arc = s.edge(circle(at(0.0, 0.0), 1.0), (0.0, FRAC_PI_2));
        let line = s.line(at(5e-8, 0.5), at(5e-8, 1.5));
        assert_near(s.meeting(arc, line), at(0.0, 1.0), 1e-7);
    }

    #[test]
    fn edges_meeting_within_the_tolerance_of_an_end_of_each_are_left_to_the_vertex_check() {
        let mut s = Sketch::default();
        let along = s.line(at(0.0, 0.0), at(1.0, 0.0));
        let up = s.line(at(1.0, 5e-8), at(1.0, 1.0));
        assert_eq!(s.meeting(along, up), None);
    }

    #[test]
    fn a_looped_cubic_crosses_itself() {
        // x = 9t - 21t² + 14t³ takes one value at t and 1 - t where 7t(1 - t) = 1, at (1, 6/7).
        let mut s = Sketch::default();
        let looped = s.edge(
            cubic([(0.0, 0.0), (3.0, 2.0), (-1.0, 2.0), (2.0, 0.0)]),
            (0.0, 1.0),
        );
        assert_near(s.crossing(looped), at(1.0, 6.0 / 7.0), 1e-6);
    }

    #[test]
    fn a_rational_looped_cubic_crosses_itself_where_its_mirror_halves_meet() {
        // Weights 1, 2, 2, 1 keep the loop mirrored about x = 1, so it crosses itself there.
        let ctrl = vec![at(0.0, 0.0), at(3.0, 2.0), at(-1.0, 2.0), at(2.0, 0.0)];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let weights = Some(vec![1.0, 2.0, 2.0, 1.0]);
        let looped = Curve::Nurbs(Box::new(NurbsCurve::new(3, knots, ctrl, weights).unwrap()));
        let (mut lo, mut hi) = (0.0, 0.5);
        while hi - lo > 1e-15 {
            let t = 0.5 * (lo + hi);
            if looped.eval(t).x > 1.0 {
                hi = t
            } else {
                lo = t
            }
        }
        let want = looped.eval(lo);
        let mut s = Sketch::default();
        let looped = s.edge(looped, (0.0, 1.0));
        assert_near(s.crossing(looped), want, 1e-6);
    }

    fn figure_of_eight() -> Curve {
        let pts = [
            (-2.0, -2.0),
            (0.0, 0.0),
            (2.0, 2.0),
            (4.0, 0.0),
            (2.0, -2.0),
            (0.0, 0.0),
            (-2.0, 2.0),
            (-4.0, 0.0),
        ];
        let pts: Vec<Point3> = pts.iter().map(|&(x, y)| at(x, y)).collect();
        Curve::BSpline(BSpline::periodic_uniform(3, &pts).unwrap())
    }

    #[test]
    fn a_closed_figure_of_eight_crosses_itself_at_its_own_vertex() {
        // Its middle points mirror through the origin, so it passes the origin twice.
        let eight = figure_of_eight();
        let (lo, hi) = eight.domain();
        let mut s = Sketch::default();
        let closed = s.edge(eight, (lo, hi));
        assert_near(s.crossing(closed), at(0.0, 0.0), 1e-6);
    }

    #[test]
    fn a_figure_of_eight_crosses_itself_on_an_edge_running_past_its_seam() {
        let eight = figure_of_eight();
        let (lo, hi) = eight.domain();
        let period = hi - lo;
        let mut s = Sketch::default();
        let open = s.edge(eight, (lo + 0.3 * period, lo + 1.2 * period));
        assert_near(s.crossing(open), at(0.0, 0.0), 1e-6);
    }

    #[test]
    fn a_cusp_does_not_cross_itself() {
        // x = s², y = s³ for s from -1 to 1.
        let mut s = Sketch::default();
        let cusp = s.edge(
            cubic([
                (1.0, 1.0),
                (-1.0 / 3.0, -1.0),
                (-1.0 / 3.0, 1.0),
                (1.0, -1.0),
            ]),
            (0.0, 1.0),
        );
        assert_eq!(s.crossing(cusp), None);
    }

    #[test]
    fn a_smooth_spline_with_spans_shorter_than_the_tolerance_does_not_cross_itself() {
        let (m0, m1) = (PI / 7.0, (PI / 7.0).powi(2));
        let ctrl = [
            (11.0, -10.0),
            (5.0, 0.0),
            (11.0, 10.0),
            (2e-8, 10.0),
            (1e-8, 10.0),
            (0.0, 10.0),
            (-10.0, 10.0),
            (-5.0, 0.0),
            (-10.0, -10.0),
        ];
        let knots = vec![
            0.0,
            0.0,
            0.0,
            0.25 * m1,
            0.5 * m1,
            m1,
            m0,
            0.5 * (m0 + 1.0),
            0.25 * (m0 + 3.0),
            1.0,
            1.0,
            1.0,
        ];
        let ctrl = ctrl.iter().map(|&(x, y)| at(x, y)).collect();
        let arch = Curve::BSpline(BSpline::new(2, knots, ctrl).unwrap());
        let mut s = Sketch::default();
        let arch = s.edge(arch, (0.0, 1.0));
        assert_eq!(s.crossing(arch), None);
    }

    #[test]
    fn a_spline_of_huge_weights_is_searched_to_an_end() {
        let ctrl = vec![at(2.0, 0.0), at(2.0, 2.0), at(0.0, 2.0), at(0.0, 0.0)];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let weights = Some(vec![1e308, 0.5e308, 1e308, 1e308]);
        let arc = Curve::Nurbs(Box::new(NurbsCurve::new(3, knots, ctrl, weights).unwrap()));
        let mut s = Sketch::default();
        let arc = s.edge(arc, (0.0, 1.0));
        assert_eq!(s.crossing(arc), None);
    }

    #[test]
    fn a_closed_rational_spline_is_searched_across_its_seam() {
        // A whole circle as rational quadratic quarters over parameters 0 to 1/3, its ends meeting
        // at (1, 0), read from a rounding short of three periods on.
        let r = FRAC_1_SQRT_2;
        let ctrl = vec![
            at(1.0, 0.0),
            at(1.0, 1.0),
            at(0.0, 1.0),
            at(-1.0, 1.0),
            at(-1.0, 0.0),
            at(-1.0, -1.0),
            at(0.0, -1.0),
            at(1.0, -1.0),
            at(1.0, 0.0),
        ];
        let quarters = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0];
        let knots = quarters.iter().map(|k| k / 12.0).collect();
        let weights = Some(vec![1.0, r, 1.0, r, 1.0, r, 1.0, r, 1.0]);
        let round = Curve::Nurbs(Box::new(NurbsCurve::new(2, knots, ctrl, weights).unwrap()));
        let mut s = Sketch::default();
        let start = 1.0 - 1e-16;
        let half = s.edge(round, (start, start + 1.0 / 6.0));
        assert_eq!(s.crossing(half), None);
    }

    #[test]
    fn a_spiral_of_two_turns_on_uneven_knots_crosses_itself() {
        // A quadratic spiral turning 30 degrees a span for 26 spans, in from radius 3 to 1.5 and
        // out again, one span much longer than the others: its turns going in and coming out
        // cross where their radii pass each other.
        let ctrl: Vec<Point3> = (0..28)
            .map(|k| {
                let (turn, radius) = (
                    k as f64 * PI / 6.0,
                    3.0 - 1.5 * (PI * k as f64 / 27.0).sin(),
                );
                at(radius * turn.cos(), radius * turn.sin())
            })
            .collect();
        let mut knots = vec![0.0, 0.0, 0.0, 10000.0];
        knots.extend((1..=25).map(|k| 10000.0 + k as f64 / 25.0));
        knots.extend([10001.0, 10001.0]);
        let spiral = Curve::BSpline(BSpline::new(2, knots, ctrl).unwrap());
        let mut s = Sketch::default();
        let spiral = s.edge(spiral, (0.0, 10001.0));
        assert!(s.crossing(spiral).is_some());
    }

    fn polyline(points: &[(f64, f64, f64)]) -> Curve {
        let ctrl: Vec<Point3> = points
            .iter()
            .map(|&(x, y, z)| Point3::new(x, y, z))
            .collect();
        let n = ctrl.len();
        let mut knots = vec![0.0];
        knots.extend((0..n).map(|k| k as f64));
        knots.push((n - 1) as f64);
        Curve::BSpline(BSpline::new(1, knots, ctrl).unwrap())
    }

    #[test]
    fn a_line_ending_on_a_spline_lying_along_it_meets_it() {
        // The spline comes down x = 1 onto the line and runs along it past the line's end at (2, 0).
        let mut s = Sketch::default();
        let spline = s.edge(
            polyline(&[(1.0, 1.0, 0.0), (1.0, 0.0, 0.0), (3.0, 0.0, 0.0)]),
            (0.0, 2.0),
        );
        let line = s.line(at(0.0, 0.0), at(2.0, 0.0));
        assert_near(s.meeting(line, spline), at(2.0, 0.0), 1e-12);
    }

    #[test]
    fn arcs_of_one_ellipse_with_its_axes_swapped_overlapping_meet() {
        // x²/4 + y² = 1 with its major axis along x, and again with its minor axis along x.
        let mut s = Sketch::default();
        let along_x = Curve::Ellipse(Ellipse {
            frame: Frame::WORLD,
            major: 2.0,
            minor: 1.0,
        });
        let along_y = Curve::Ellipse(Ellipse {
            frame: Frame::new(Point3::ZERO, Vec3::Z, Vec3::Y).unwrap(),
            major: 1.0,
            minor: 2.0,
        });
        let (a, b) = (
            s.edge(along_x, (0.0, PI)),
            s.edge(along_y, (0.0, FRAC_PI_2)),
        );
        let middle = at(-(2.0f64.sqrt()), FRAC_1_SQRT_2);
        assert_near_one_of(s.meeting(a, b), &[at(0.0, 1.0), middle], 1e-12);
    }

    #[test]
    fn an_edge_running_past_a_period_of_a_closed_spline_meets_itself() {
        let eight = figure_of_eight();
        let (lo, hi) = eight.domain();
        let mut s = Sketch::default();
        let past = s.edge(eight, (lo, lo + 1.5 * (hi - lo)));
        assert_near(s.crossing(past), at(0.0, 0.0), 1e-12);
    }

    #[test]
    fn a_spline_edge_of_a_range_not_finite_is_left_unsearched() {
        let mut s = Sketch::default();
        let looped = cubic([(0.0, 0.0), (3.0, 2.0), (-1.0, 2.0), (2.0, 0.0)]);
        let (v, w) = (s.vertex(at(0.0, 0.0)), s.vertex(at(2.0, 0.0)));
        let unread = s.b.add_edge(looped, (f64::NAN, 1.0), v, w);
        assert_eq!(s.crossing(unread), None);
    }

    #[test]
    fn a_spline_within_the_tolerance_either_side_of_a_plane_is_searched_in_it() {
        // The looped cubic with its last control point 1.2e-7 below the others: all lie within
        // 6e-8 of z = 0.
        let ctrl = vec![
            Point3::new(0.0, 0.0, 6e-8),
            Point3::new(3.0, 2.0, 6e-8),
            Point3::new(-1.0, 2.0, 6e-8),
            Point3::new(2.0, 0.0, -6e-8),
        ];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let looped = Curve::BSpline(BSpline::new(3, knots, ctrl).unwrap());
        let mut s = Sketch::default();
        let looped = s.edge(looped, (0.0, 1.0));
        assert_near(s.crossing(looped), at(1.0, 6.0 / 7.0), 1e-6);
    }

    #[test]
    fn a_closed_edge_whose_curve_ends_apart_within_its_vertex_is_not_unrolled_across_the_gap() {
        // A clamped cubic from (0, 0) round a square 2 across back to (0, 5e-5), its two ends one
        // vertex of tolerance 3e-5: no part of it comes within 1e-5 of another but at its ends.
        let ctrl = [
            (0.0, 0.0),
            (1.5e-4, 0.0),
            (3e-4, 0.0),
            (2.0, 0.0),
            (2.0, 2.0),
            (5e-5, 2.0),
            (5e-5, 1e-5),
            (5e-5, 1e-5),
            (5e-5, 1e-5),
            (0.0, 5e-5),
        ];
        let ctrl = ctrl.iter().map(|&(x, y)| at(x, y)).collect();
        let knots = vec![
            0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0, 7.0, 7.0,
        ];
        let square = Curve::BSpline(BSpline::new(3, knots, ctrl).unwrap());
        let mut s = Sketch::default();
        let v = s.vertex(at(0.0, 2.5e-5));
        s.b.set_vertex_tolerance(v, 3e-5);
        let closed = s.b.add_edge(square, (0.0, 7.0), v, v);
        assert_eq!(s.crossing(closed), None);
    }

    #[test]
    fn a_spline_doubling_back_along_its_line_from_their_shared_vertex_meets_it_where_it_ends() {
        // From the line's start (0, 0) back to (-5, 0), off the line, then forward over it to end
        // at (5, 0) on it.
        let mut s = Sketch::default();
        let line = s.line(at(0.0, 0.0), at(10.0, 0.0));
        let back = polyline(&[(0.0, 0.0, 0.0), (-5.0, 0.0, 0.0), (5.0, 0.0, 0.0)]);
        let spline = s.edge(back, (0.0, 2.0));
        assert_near(s.meeting(line, spline), at(5.0, 0.0), 1e-12);
    }
}
