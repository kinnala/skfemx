//! Whether a profile crosses the axis it turns about, decided from each segment's exact extremes
//! across the axis line rather than from points sampled along it; and a profile that touches the
//! axis inside a segment, cut there.

use std::f64::consts::TAU;

use crate::{
    Result,
    error::invalid,
    geom::{
        BSpline, NurbsCurve,
        bernstein::{bernstein_roots, binomial, halves},
        spline_piece,
    },
    math::{Vec2, Vec3},
    profile::{NamedSegment, Profile, Segment},
    tol,
};

/// Whether some point `p` of `seg` has `n·p + c` above the tolerance, decided from the segment's
/// exact extremes of that linear function: a line's ends; an arc's, a circle's or an ellipse's
/// ends and the stationary point of `A cos t + B sin t` in its sweep; a spline's ends and the
/// stationary points of its pieces, of degree at most three, solved exactly; and a rational
/// spline from its Bézier pieces, each decided from its control values, between which it lies,
/// halved where they alone cannot tell.
fn beyond(seg: &Segment, n: Vec2, c: f64) -> Result<bool> {
    let g = |p: Vec2| n.dot(p) + c;
    let past = |v: f64| v > tol::LINEAR;
    let ends = past(g(seg.start())) || past(g(seg.end()));
    Ok(ends
        || match seg {
            Segment::Line { .. } => false,
            Segment::Arc {
                center,
                radius,
                start,
                sweep,
            } => within(n.y.atan2(n.x), *start, *sweep) && past(g(*center) + radius * n.norm()),
            Segment::Circle { center, radius, .. } => past(g(*center) + radius * n.norm()),
            Segment::Ellipse {
                center,
                rotation,
                major,
                minor,
                start,
                sweep,
            } => {
                let (ca, cb) = ellipse_terms(*rotation, *major, *minor, n);
                within(cb.atan2(ca), *start, *sweep) && past(g(*center) + ca.hypot(cb))
            }
            Segment::Spline { curve, .. } => {
                let (t0, t1) = curve.domain();
                curve
                    .extremes(Vec3::new(n.x, n.y, 0.0), t0, t1)
                    .into_iter()
                    .any(|t| {
                        let p = curve.eval(t);
                        past(g(Vec2::new(p.x, p.y)))
                    })
            }
            Segment::Nurbs { curve, reversed } => {
                for piece in nurbs_pieces(curve, *reversed) {
                    if beyond(&piece, n, c)? {
                        return Ok(true);
                    }
                }
                false
            }
            Segment::Bezier { ctrl, weights } => {
                check_weights(ctrl, weights)?;
                let h: Vec<Weighted<f64>> = ctrl
                    .iter()
                    .zip(weights)
                    .map(|(&p, &w)| Weighted(w * g(p), w))
                    .collect();
                hull_beyond(&h, 60)
            }
        })
}

/// Whether some point of `profile` lies past the line `n·p + c = 0` on each side of it.
pub(super) fn sides(profile: &Profile, n: Vec2, c: f64) -> Result<(bool, bool)> {
    let (mut above, mut below) = (false, false);
    for s in profile.loops.iter().flat_map(|lp| &lp.segments) {
        above = above || beyond(&s.segment, n, c)?;
        below = below || beyond(&s.segment, -n, -c)?;
    }
    Ok((above, below))
}

fn check_weights(ctrl: &[Vec2], weights: &[f64]) -> Result<()> {
    if weights.len() != ctrl.len() || weights.iter().any(|&w| !(w > 0.0 && w.is_finite())) {
        return invalid("a Bézier's weights must be positive, one for each point");
    }
    Ok(())
}

/// Whether angle `t` lies in the sweep from `start` through `sweep`.
fn within(t: f64, start: f64, sweep: f64) -> bool {
    sweep.abs() >= TAU || fraction(t, start, sweep) <= 1.0
}

/// How far along the sweep from `start` through `sweep` angle `t` lies, as a fraction of it.
fn fraction(t: f64, start: f64, sweep: f64) -> f64 {
    let d = if sweep >= 0.0 {
        (t - start).rem_euclid(TAU)
    } else {
        (start - t).rem_euclid(TAU)
    };
    d / sweep.abs()
}

/// `n·p` along an ellipse is `A cos t + B sin t` about its centre: `(A, B)`.
fn ellipse_terms(rotation: f64, major: f64, minor: f64, n: Vec2) -> (f64, f64) {
    let m = Vec2::new(rotation.cos(), rotation.sin());
    (major * n.dot(m), minor * n.dot(Vec2::new(-m.y, m.x)))
}

/// Whether the rational Bézier of homogeneous scalar control values `h` (`w·v` and `w`, every weight
/// positive) rises above the tolerance. It lies within its control values: past it at an end, it
/// does; within it at every control value, it does not; otherwise it is halved, by de Casteljau,
/// until either holds. A hull that rises above its ends by under a thousandth of the tolerance
/// is taken as within it, which misjudges a rise past the tolerance by no more than that.
fn hull_beyond(h: &[Weighted<f64>], depth: u32) -> bool {
    let v = |k: usize| h[k].0 / h[k].1;
    let ends = v(0).max(v(h.len() - 1));
    if ends > tol::LINEAR {
        return true;
    }
    let top = (0..h.len()).map(v).fold(f64::NEG_INFINITY, f64::max);
    if top <= tol::LINEAR || top - ends <= 1e-3 * tol::LINEAR || depth == 0 {
        return false;
    }
    let [left, right] = halves(h, 0.5);
    hull_beyond(&left, depth - 1) || hull_beyond(&right, depth - 1)
}

/// A homogeneous control value of a rational Bézier: the value times its weight, and the weight.
#[derive(Clone, Copy)]
struct Weighted<T>(T, f64);

impl<T: std::ops::Mul<f64, Output = T>> std::ops::Mul<f64> for Weighted<T> {
    type Output = Weighted<T>;
    fn mul(self, k: f64) -> Weighted<T> {
        Weighted(self.0 * k, self.1 * k)
    }
}

impl<T: std::ops::Add<Output = T>> std::ops::Add for Weighted<T> {
    type Output = Weighted<T>;
    fn add(self, o: Weighted<T>) -> Weighted<T> {
        Weighted(self.0 + o.0, self.1 + o.1)
    }
}

/// The Bézier `ctrl`, `weights` from fraction `s0` to `s1` of it.
fn bezier_part(ctrl: &[Vec2], weights: &[f64], s0: f64, s1: f64) -> Segment {
    let h: Vec<Weighted<Vec2>> = ctrl
        .iter()
        .zip(weights)
        .map(|(&p, &w)| Weighted(p * w, w))
        .collect();
    let [head, _] = halves(&h, s1);
    let part = if s0 > 0.0 {
        let [_, tail] = halves(&head, s0 / s1);
        tail
    } else {
        head
    };
    Segment::Bezier {
        ctrl: part.iter().map(|w| w.0 * (1.0 / w.1)).collect(),
        weights: part.iter().map(|w| w.1).collect(),
    }
}

/// The spline as the Bézier pieces of its knot spans, in its direction: each distinct knot of its
/// domain inserted (W. Boehm, "Inserting new knots into B-spline curves", CAD 12, 1980) until it
/// is `degree` times a knot, when the control points of each span are its Bézier's.
fn bezier_pieces(curve: &BSpline, reversed: bool) -> Vec<Segment> {
    let p = curve.degree();
    let (a, b) = curve.domain();
    let mut knots = curve.knots().to_vec();
    let mut ctrl: Vec<Vec2> = curve
        .control_points()
        .iter()
        .map(|q| Vec2::new(q.x, q.y))
        .collect();
    let mut at: Vec<f64> = knots
        .iter()
        .copied()
        .filter(|&u| (a..=b).contains(&u))
        .collect();
    at.dedup();
    for u in at {
        while knots.iter().filter(|&&k| k == u).count() < p {
            let k = knots.iter().rposition(|&x| x <= u).expect("u is a knot");
            let mut q = Vec::with_capacity(ctrl.len() + 1);
            for i in 0..=ctrl.len() {
                q.push(if i + p <= k {
                    ctrl[i]
                } else if i > k {
                    ctrl[i - 1]
                } else {
                    let r = (u - knots[i]) / (knots[i + p] - knots[i]);
                    ctrl[i - 1] * (1.0 - r) + ctrl[i] * r
                });
            }
            knots.insert(k + 1, u);
            ctrl = q;
        }
    }
    let mut out: Vec<Segment> = (p..ctrl.len())
        .filter(|&i| knots[i] < knots[i + 1] && knots[i] >= a && knots[i + 1] <= b)
        .map(|i| {
            let mut pts = ctrl[i - p..=i].to_vec();
            if reversed {
                pts.reverse();
            }
            Segment::Bezier {
                weights: vec![1.0; pts.len()],
                ctrl: pts,
            }
        })
        .collect();
    if reversed {
        out.reverse();
    }
    out
}

fn nurbs_pieces(curve: &NurbsCurve, reversed: bool) -> Vec<Segment> {
    let p = curve.degree();
    let weighted = curve.homogeneous();
    let knots = curve.knots();
    let mut out: Vec<Segment> = (p..weighted.len())
        .filter(|&i| knots[i] < knots[i + 1])
        .map(|i| {
            let (_, mut h) = spline_piece(
                p,
                &knots[i - p..=i + p + 1],
                &weighted[i - p..=i],
                (knots[i], knots[i + 1]),
            );
            if reversed {
                h.reverse();
            }
            Segment::Bezier {
                ctrl: h
                    .iter()
                    .map(|h| Vec2::new(h[0] / h[3], h[1] / h[3]))
                    .collect(),
                weights: h.iter().map(|h| h[3]).collect(),
            }
        })
        .collect();
    if reversed {
        out.reverse();
    }
    out
}

/// `seg` from fraction `s0` to `s1` of it.
fn part(seg: &Segment, s0: f64, s1: f64) -> Segment {
    match seg {
        Segment::Line { a, b } => Segment::Line {
            a: a.lerp(*b, s0),
            b: a.lerp(*b, s1),
        },
        Segment::Arc {
            center,
            radius,
            start,
            sweep,
        } => Segment::Arc {
            center: *center,
            radius: *radius,
            start: start + sweep * s0,
            sweep: sweep * (s1 - s0),
        },
        Segment::Circle {
            center,
            radius,
            ccw,
        } => {
            let sweep = if *ccw { TAU } else { -TAU };
            Segment::Arc {
                center: *center,
                radius: *radius,
                start: sweep * s0,
                sweep: sweep * (s1 - s0),
            }
        }
        Segment::Ellipse {
            center,
            rotation,
            major,
            minor,
            start,
            sweep,
        } => Segment::Ellipse {
            center: *center,
            rotation: *rotation,
            major: *major,
            minor: *minor,
            start: start + sweep * s0,
            sweep: sweep * (s1 - s0),
        },
        Segment::Bezier { ctrl, weights } => bezier_part(ctrl, weights, s0, s1),
        Segment::Spline { .. } | Segment::Nurbs { .. } => {
            unreachable!("a spline that touches is cut as its Bézier pieces")
        }
    }
}

/// The fractions inside `seg` where it touches the line `n·p + c = 0`: its stationary points
/// across the line that lie on it, within the tolerance, away from its ends. An arc's, a circle's
/// or an ellipse's are the two angles where `A cos t + B sin t` is extreme; a Bézier's are where
/// the numerator N′D − ND′ of the derivative of `N/D`, `N` its weighted values and `D` its weights,
/// changes sign. A spline is cut as its Bézier pieces first.
fn touches(seg: &Segment, n: Vec2, c: f64) -> Vec<f64> {
    let g = |p: Vec2| n.dot(p) + c;
    let extremes = |k: f64, r: f64, phi: f64, start: f64, sweep: f64| -> Vec<f64> {
        [(phi, k + r), (phi + 0.5 * TAU, k - r)]
            .into_iter()
            .filter(|&(t, v)| v.abs() <= tol::LINEAR && within(t, start, sweep))
            .map(|(t, _)| fraction(t, start, sweep))
            .collect()
    };
    let at = match seg {
        Segment::Line { .. } | Segment::Spline { .. } | Segment::Nurbs { .. } => Vec::new(),
        Segment::Arc {
            center,
            radius,
            start,
            sweep,
        } => extremes(
            g(*center),
            radius * n.norm(),
            n.y.atan2(n.x),
            *start,
            *sweep,
        ),
        Segment::Circle {
            center,
            radius,
            ccw,
        } => {
            let sweep = if *ccw { TAU } else { -TAU };
            extremes(g(*center), radius * n.norm(), n.y.atan2(n.x), 0.0, sweep)
        }
        Segment::Ellipse {
            center,
            rotation,
            major,
            minor,
            start,
            sweep,
        } => {
            let (ca, cb) = ellipse_terms(*rotation, *major, *minor, n);
            extremes(g(*center), ca.hypot(cb), cb.atan2(ca), *start, *sweep)
        }
        Segment::Bezier { ctrl, weights } => {
            let num: Vec<f64> = ctrl.iter().zip(weights).map(|(&p, &w)| w * g(p)).collect();
            let deriv = |b: &[f64]| -> Vec<f64> {
                let d = (b.len() - 1) as f64;
                b.windows(2).map(|w| d * (w[1] - w[0])).collect()
            };
            let p = bernstein_product(&deriv(&num), weights);
            let q = bernstein_product(&num, &deriv(weights));
            let diff: Vec<f64> = p.iter().zip(&q).map(|(a, b)| a - b).collect();
            let mut out = Vec::new();
            bernstein_roots(&diff, 0.0, 1.0, 52, &mut out);
            out.retain(|&s| g(seg.at(s)).abs() <= tol::LINEAR);
            out
        }
    };
    let (a, b) = (seg.start(), seg.end());
    let mut at: Vec<f64> = at
        .into_iter()
        .filter(|&s| {
            let p = seg.at(s);
            p.dist(a) > tol::LINEAR && p.dist(b) > tol::LINEAR
        })
        .collect();
    at.sort_by(f64::total_cmp);
    at
}

/// The product of two polynomials in Bernstein form, of degrees p and q, in Bernstein form of
/// degree p + q: c_k = Σ_{i+j=k} C(p, i)·C(q, j)/C(p + q, k)·a_i·b_j (Farouki and Rajan, 1988).
fn bernstein_product(a: &[f64], b: &[f64]) -> Vec<f64> {
    let (p, q) = (a.len() - 1, b.len() - 1);
    let mut c = vec![0.0; p + q + 1];
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            c[i + j] += binomial(p, i) * binomial(q, j) / binomial(p + q, i + j) * ai * bj;
        }
    }
    c
}

/// `profile`, on one side of the line `n·p + c = 0`, with each segment that touches the line
/// inside it cut where it does, so that the point is a vertex: there the caps of a partial turn
/// and the side it sweeps meet in that one point, as at the apex of a cone. A whole circle cut is
/// the arc from that point round to it again; a spline that touches is cut as its Bézier pieces.
pub(super) fn split_at_touches(profile: &Profile, n: Vec2, c: f64) -> Result<Profile> {
    let mut out = profile.clone();
    for lp in &mut out.loops {
        let mut segments = Vec::with_capacity(lp.segments.len());
        for s in &lp.segments {
            let segs = match &s.segment {
                Segment::Spline { curve, reversed } => {
                    let (t0, t1) = curve.domain();
                    let touching = curve
                        .extremes(Vec3::new(n.x, n.y, 0.0), t0, t1)
                        .into_iter()
                        .any(|t| {
                            let p = curve.eval(t);
                            (n.dot(Vec2::new(p.x, p.y)) + c).abs() <= tol::LINEAR
                        });
                    if touching {
                        bezier_pieces(curve, *reversed)
                    } else {
                        vec![s.segment.clone()]
                    }
                }
                Segment::Nurbs { curve, reversed } => {
                    let pieces = nurbs_pieces(curve, *reversed);
                    let on_line = |p: Vec2| (n.dot(p) + c).abs() <= tol::LINEAR;
                    let touching = pieces.iter().any(|piece| !touches(piece, n, c).is_empty())
                        || pieces.iter().skip(1).any(|piece| on_line(piece.start()));
                    if touching {
                        pieces
                    } else {
                        vec![s.segment.clone()]
                    }
                }
                other => vec![other.clone()],
            };
            for seg in segs {
                if let Segment::Bezier { ctrl, weights } = &seg {
                    check_weights(ctrl, weights)?;
                }
                let mut at = touches(&seg, n, c);
                let seg = match (&seg, at.first()) {
                    (Segment::Circle { .. }, Some(&s0)) => {
                        at.clear();
                        part(&seg, s0, s0 + 1.0)
                    }
                    _ => seg,
                };
                let mut from = 0.0;
                for to in at.into_iter().chain([1.0]) {
                    let piece = if from == 0.0 && to == 1.0 {
                        seg.clone()
                    } else {
                        part(&seg, from, to)
                    };
                    segments.push(NamedSegment {
                        segment: piece,
                        names: s.names.clone(),
                    });
                    from = to;
                }
            }
        }
        lp.segments = segments;
    }
    Ok(out)
}
