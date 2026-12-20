//! Where splines in a plane cross, alone or in pairs, proven by subdivision: each stretch of a
//! spline lies in the strip about its chord that holds its control points, and two stretches each
//! running from one side of the other's strip to the other side cross.

use std::f64::consts::{PI, TAU};

use crate::{
    geom::{BSpline, NurbsCurve, spline_piece},
    math::{Aabb, Vec2, Vec3},
    tol,
};

pub(crate) fn box_of(points: impl IntoIterator<Item = Vec2>) -> Aabb {
    let mut out = Aabb::EMPTY;
    for p in points {
        out.add(Vec3::new(p.x, p.y, 0.0));
    }
    out
}

pub(crate) fn boxes_meet(a: &Aabb, b: &Aabb) -> bool {
    (0..2).all(|k| a.min[k] <= b.max[k] + tol::LINEAR && b.min[k] <= a.max[k] + tol::LINEAR)
}

/// A spline in the plane, rational or not, by its control points scaled by their weights, each with
/// its weight, searched over `domain`.
pub(crate) struct Spline {
    pub(crate) degree: usize,
    pub(crate) knots: Vec<f64>,
    pub(crate) homogeneous: Vec<[f64; 4]>,
    pub(crate) domain: (f64, f64),
}

/// A stretch of a spline: the spline, its parameters, its control points with their box and strip, and how
/// many splits made it.
#[derive(Clone)]
pub(crate) struct Stretch<'a> {
    spline: &'a Spline,
    range: (f64, f64),
    points: Vec<Vec2>,
    bounds: Aabb,
    strip: Option<Strip>,
    depth: u32,
}

/// The strip between two lines parallel to a chord that holds some points: its unit normal and
/// their least and greatest offsets along it. A chord of no length has none.
#[derive(Clone)]
struct Strip {
    origin: Vec2,
    normal: Vec2,
    offsets: (f64, f64),
}

impl Strip {
    fn about(points: &[Vec2]) -> Option<Strip> {
        let (start, end) = (points[0], points[points.len() - 1]);
        let normal = (end - start).perp() / start.dist(end);
        let along = points.iter().map(|&p| normal.dot(p - start));
        let offsets = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
            (l.min(x), h.max(x))
        });
        normal.x.is_finite().then_some(Strip {
            origin: start,
            normal,
            offsets,
        })
    }

    fn side(&self, p: Vec2) -> i8 {
        let x = self.normal.dot(p - self.origin);
        i8::from(x > self.offsets.1) - i8::from(x < self.offsets.0)
    }

    fn holds_none_of(&self, points: &[Vec2]) -> bool {
        let side = self.side(points[0]);
        side != 0 && points.iter().all(|&p| self.side(p) == side)
    }
}

impl Stretch<'_> {
    fn is_finite(&self) -> bool {
        self.points
            .iter()
            .all(|p| p.x.is_finite() && p.y.is_finite())
    }

    fn ends(&self) -> (Vec2, Vec2) {
        (self.points[0], self.points[self.points.len() - 1])
    }

    fn is_flat(&self) -> bool {
        let width = self.strip.as_ref().map(|s| s.offsets.1 - s.offsets.0);
        width.unwrap_or_else(|| self.bounds.diagonal()) <= tol::LINEAR
    }
}

/// Whether the steps between consecutive control points of `stretches` all point forward along one
/// direction: their directions leave a gap of more than half a turn, past rounding.
fn steps_point_one_way(stretches: &[&Stretch]) -> bool {
    let mut angles: Vec<f64> = stretches
        .iter()
        .flat_map(|s| s.points.windows(2).map(|w| w[1] - w[0]))
        .filter(|&step| step != Vec2::ZERO)
        .map(|step| step.y.atan2(step.x))
        .collect();
    angles.sort_by(f64::total_cmp);
    let (Some(&first), Some(&last)) = (angles.first(), angles.last()) else {
        return false;
    };
    let widest_gap = angles
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(first + TAU - last, f64::max);
    widest_gap > PI + tol::ANGULAR
}

fn apart(x: &Stretch, y: &Stretch) -> bool {
    let strip_parts = |s: &Stretch, t: &Stretch| {
        s.strip
            .as_ref()
            .is_some_and(|strip| strip.holds_none_of(&t.points))
    };
    !boxes_meet(&x.bounds, &y.bounds) || strip_parts(x, y) || strip_parts(y, x)
}

/// Where `x` and `y` cross, when each runs from one side of the other's strip to the other side:
/// within the strips' overlap, each then joins the two sides of it the other joins not, so they
/// meet there. Their chords meet there too.
fn proven_crossing(x: &Stretch, y: &Stretch) -> Option<Vec2> {
    let (sx, sy) = (x.strip.as_ref()?, y.strip.as_ref()?);
    let crosses = |s: &Strip, (p, q): (Vec2, Vec2)| s.side(p) * s.side(q) == -1;
    if !(crosses(sx, y.ends()) && crosses(sy, x.ends())) {
        return None;
    }
    let ((p, p1), (q, q1)) = (x.ends(), y.ends());
    let (r, s) = (p1 - p, q1 - q);
    Some(p + r * ((q - p).cross(s) / r.cross(s)))
}

pub(crate) enum Search<'a> {
    Alone(Stretch<'a>),
    Pair {
        first: Stretch<'a>,
        second: Stretch<'a>,
        first_ends_where_second_starts: bool,
    },
}

impl<'a> Search<'a> {
    pub(crate) fn pair(
        first: Stretch<'a>,
        second: Stretch<'a>,
        first_ends_where_second_starts: bool,
    ) -> Self {
        Search::Pair {
            first,
            second,
            first_ends_where_second_starts,
        }
    }
}

/// A stretch is split this far along its parameters: a transcendental fraction, so no knot, seam
/// or simple fraction of a spline, where a design would put a crossing, ever becomes a split,
/// where no strip shows it.
pub(crate) const SPLIT: f64 = PI / 7.0;

/// No stretch is split more often than this, so the search ends on any input.
const MOST_SPLITS: u32 = 64;

impl Spline {
    /// `center + u cos θ + v sin θ` from `start` through `sweep`, each piece of a quarter turn or
    /// less a rational quadratic whose middle point is the tangents' meeting, weighted by the
    /// cosine of half the piece's turn.
    pub(crate) fn conic(center: Vec2, (u, v): (Vec2, Vec2), start: f64, sweep: f64) -> Spline {
        let pieces = (sweep.abs() / (PI / 2.0)).ceil().max(1.0) as usize;
        let turn = sweep / pieces as f64;
        let w = (turn / 2.0).cos();
        let at = |a: f64, w: f64| {
            let p = center + (u * a.cos() + v * a.sin()) * (1.0 / w);
            [w * p.x, w * p.y, 0.0, w]
        };
        let mut homogeneous = vec![at(start, 1.0)];
        let mut knots = vec![0.0; 3];
        for k in 0..pieces {
            let a = start + turn * k as f64;
            homogeneous.extend([at(a + turn / 2.0, w), at(a + turn, 1.0)]);
            knots.extend([(k + 1) as f64; 2]);
        }
        knots.push(pieces as f64);
        Spline {
            degree: 2,
            knots,
            homogeneous,
            domain: (0.0, pieces as f64),
        }
    }

    pub(crate) fn bspline(curve: &BSpline, reversed: bool) -> Spline {
        let (p, (lo, hi)) = (curve.degree(), curve.domain());
        let (mut knots, mut ctrl) = (curve.knots().to_vec(), curve.control_points().to_vec());
        let mut domain = (lo, hi);
        if let Some(period) = curve.period() {
            let n = ctrl.len() - p;
            let later: Vec<f64> = knots[knots.len() - n..]
                .iter()
                .map(|k| k + period)
                .collect();
            knots.extend(later);
            ctrl.extend_from_within(p..);
            domain = (lo + period * SPLIT, lo + period * (1.0 + SPLIT));
        }
        if reversed {
            knots = knots.iter().rev().map(|k| -k).collect();
            ctrl.reverse();
            domain = (-domain.1, -domain.0);
        }
        Spline {
            degree: p,
            knots,
            homogeneous: ctrl.iter().map(|q| [q.x, q.y, 0.0, 1.0]).collect(),
            domain,
        }
    }

    pub(crate) fn nurbs(curve: &NurbsCurve, reversed: bool) -> Spline {
        let (lo, hi) = curve.domain();
        let mut domain = (lo, hi);
        let (mut knots, mut homogeneous) = if let Some(period) = curve.period() {
            domain = (lo + period * SPLIT, hi + period * SPLIT);
            curve.unrolled()
        } else {
            (curve.knots().to_vec(), curve.homogeneous())
        };
        if reversed {
            knots = knots.iter().rev().map(|k| -k).collect();
            homogeneous.reverse();
            domain = (-domain.1, -domain.0);
        }
        Spline {
            degree: curve.degree(),
            knots,
            homogeneous,
            domain,
        }
    }

    pub(crate) fn whole(&self) -> Stretch<'_> {
        self.stretch(self.domain, 0)
    }

    fn stretch(&self, (s, e): (f64, f64), depth: u32) -> Stretch<'_> {
        let p = self.degree;
        let first = self.knots.partition_point(|&k| k <= s).max(p + 1) - 1;
        let last = (self.knots.partition_point(|&k| k < e) - 1).min(self.homogeneous.len() - 1);
        let knots = &self.knots[first - p..=last + p + 1];
        let (_, points) = spline_piece(p, knots, &self.homogeneous[first - p..=last], (s, e));
        let points: Vec<Vec2> = points
            .iter()
            .map(|h| Vec2::new(h[0] / h[3], h[1] / h[3]))
            .collect();
        Stretch {
            spline: self,
            range: (s, e),
            bounds: box_of(points.iter().copied()),
            strip: Strip::about(&points),
            points,
            depth,
        }
    }
}

impl<'a> Stretch<'a> {
    fn split(&self) -> Option<(Stretch<'a>, Stretch<'a>)> {
        let (s, e) = self.range;
        let m = s + (e - s) * SPLIT;
        (self.depth < MOST_SPLITS && s < m && m < e).then(|| {
            (
                self.spline.stretch((s, m), self.depth + 1),
                self.spline.stretch((m, e), self.depth + 1),
            )
        })
    }
}

/// Where the stretches in `searches` cross, alone or in pairs, at a point `keep` takes, by
/// subdivision. A stretch whose
/// control steps all point forward along one direction runs forward along it, rational or not, so
/// it can't meet itself: inserting knots keeps its pieces' steps among positive sums of its steps,
/// and a rational Bézier's derivative is a positive sum of its steps (M. S. Floater, "Derivatives
/// of rational Bézier curves", CAGD 9, 1992). Two joined stretches whose steps together do meet
/// only at their join, and stretches whose boxes, or strips, part can't meet. The larger stretch of
/// any other pair is split, until a crossing is proven, or both lie within the tolerance of their
/// chords, where a touch is left unsearched.
pub(crate) fn search(mut searches: Vec<Search>, keep: &dyn Fn(&Vec2) -> bool) -> Option<Vec2> {
    let mut finest: Option<(f64, Vec2)> = None;
    while let Some(search) = searches.pop() {
        match search {
            Search::Alone(x) => {
                if !x.is_finite() || x.is_flat() || steps_point_one_way(&[&x]) {
                    continue;
                }
                if let Some((a, b)) = x.split() {
                    searches.push(Search::Alone(a.clone()));
                    searches.push(Search::Alone(b.clone()));
                    searches.push(Search::pair(a, b, true));
                }
            }
            Search::Pair {
                first: x,
                second: y,
                first_ends_where_second_starts: joined,
            } => {
                if !(x.is_finite() && y.is_finite())
                    || apart(&x, &y)
                    || (joined && steps_point_one_way(&[&x, &y]))
                {
                    continue;
                }
                let both_flat = x.is_flat() && y.is_flat();
                match proven_crossing(&x, &y).filter(|p| !joined && keep(p)) {
                    Some(p) if both_flat => return Some(p),
                    Some(p) => {
                        let size = x.bounds.diagonal().max(y.bounds.diagonal());
                        finest = finest.filter(|&(s, _)| s <= size).or(Some((size, p)));
                    }
                    None if both_flat => continue,
                    None => {}
                }
                if x.bounds.diagonal() >= y.bounds.diagonal() {
                    if let Some((a, b)) = x.split() {
                        searches.push(Search::pair(a, y.clone(), false));
                        searches.push(Search::pair(b, y, joined));
                    }
                } else if let Some((c, d)) = y.split() {
                    searches.push(Search::pair(x.clone(), d, false));
                    searches.push(Search::pair(x, c, joined));
                }
            }
        }
    }
    finest.map(|(_, p)| p)
}
