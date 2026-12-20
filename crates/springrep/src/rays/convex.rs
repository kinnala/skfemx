//! Whether a solid is convex, proved from its exact faces, and the regions that then decide where
//! a point lies.
//!
//! Each face here lies on a plane, or on a sphere, cylinder or cone with the solid inside it, and
//! bounds a convex region: the half-space under the plane, the ball, the tube, or the solid cone
//! of the nappe the face lies on. Let `K` be the intersection of the regions, a convex set. A
//! solid `S` that is the closure of its interior and whose boundary lies in `K` is `K` itself:
//!
//! - every point of `S` lies on a segment between two points of its boundary (along any line
//!   through it), so `S` lies in the convex hull of its boundary, and so in `K`;
//! - a point of a face lies on its region's surface and in `K`, which lies in that region, so it
//!   lies on the boundary of `K`; so the interior of `S` meets the boundary of `K` nowhere, and is
//!   both open and closed in the interior of `K`;
//! - the interior of `K`, a convex set, is connected, so the interior of `S` is all of it, and the
//!   closures of the two are equal.
//!
//! So convexity comes down to the boundary lying in `K`, which is proved face by face against
//! every region but the face's own. A distance outside a convex region is a convex function of
//! the point, so along any segment it peaks at an end. A plane face lies in the convex hull of its
//! edges. A cylinder or cone face is ruled by lines, and the segment of a ruling through any point
//! of the face runs to the face's boundary with the function no lower at one end, so the face
//! peaks on its edges too. A sphere face peaks on its edges, or at the one point where the
//! function, restricted to the sphere, has its maximum, which counts only where it lies on the
//! face. A straight edge peaks at its ends; any other edge is bounded piece by piece, by the
//! function's slope (Piyavskii, 1972) and, where the function's bend is bounded over the piece, by
//! the chord between the piece's ends plus that bend, from the curve's speed and acceleration:
//! a circle's and an ellipse's in closed form, a B-spline's from its derivatives' control points,
//! which hold the derivatives in their convex hull (Piegl and Tiller 1997, §3.3). A piece neither
//! bound settles is halved, within a budget, and a solid the budget does not settle is not taken
//! to be convex. A cone face must also stay on its own nappe: its edges lie on the apex's side.
//!
//! The edges lie within the linear tolerance of their faces' surfaces, which is what validity
//! asks, so the boundary lies in `K` grown by the tolerance, and the proof allows that much.

use crate::{
    boolean::domain::{Cells, DomainOf, Run, Where},
    geom::{BSpline, Curve, Surface},
    math::{Frame, Point3, Vec3},
    tol,
    topo::{Brep, EdgeId, FaceId},
};

/// How far outside a region the boundary may lie: the tolerance edges keep to their faces.
const SLACK: f64 = tol::LINEAR;

/// The most pieces the bounds on the edges may halve, over a whole solid.
const BUDGET: usize = 1 << 16;

/// The convex region a face's surface bounds, on the side the solid lies on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Region {
    /// Points with `(p − origin)·out ≤ 0`.
    Half { origin: Point3, out: Vec3 },
    /// Points within `radius` of the centre.
    Ball { centre: Point3, radius: f64 },
    /// Points within `radius` of the axis through `origin` along `axis`.
    Tube {
        origin: Point3,
        axis: Vec3,
        radius: f64,
    },
    /// The solid cone with its apex at `apex`, opening along `axis` at the half angle whose
    /// cosine and sine are `cos` and `sin`.
    Cone {
        apex: Point3,
        axis: Vec3,
        cos: f64,
        sin: f64,
    },
}

/// How far `w` lies from the line through the origin along the unit `axis`.
fn off_axis(w: Vec3, axis: Vec3) -> f64 {
    (w - axis * w.dot(axis)).norm()
}

impl Region {
    /// The signed distance of `p` outside the region: the distance to it outside, less the
    /// distance to its boundary inside. Convex, and changing by no more than `p` moves.
    pub(crate) fn outside(&self, p: Point3) -> f64 {
        match *self {
            Region::Half { origin, out } => (p - origin).dot(out),
            Region::Ball { centre, radius } => p.dist(centre) - radius,
            Region::Tube {
                origin,
                axis,
                radius,
            } => off_axis(p - origin, axis) - radius,
            Region::Cone {
                apex,
                axis,
                cos,
                sin,
            } => {
                // In the half-plane through the axis and `p`: `a` along the axis, `r` across it.
                let w = p - apex;
                let (a, r) = (w.dot(axis), off_axis(w, axis));
                if a * cos + r * sin < 0.0 {
                    // Behind the apex, which is the nearest point.
                    w.norm()
                } else {
                    r * cos - a * sin
                }
            }
        }
    }

    /// A bound on the second derivative of [`Region::outside`] along any unit direction, over the
    /// ball of radius `reach` about `p`; `None` where the ball reaches the centre or the axis,
    /// where the function has a crease. Off them it bends no more than one over the distance.
    fn bend(&self, p: Point3, reach: f64) -> Option<f64> {
        let clear = match *self {
            Region::Half { .. } => return Some(0.0),
            Region::Ball { centre, .. } => p.dist(centre),
            Region::Tube { origin, axis, .. } => off_axis(p - origin, axis),
            Region::Cone { apex, axis, .. } => off_axis(p - apex, axis),
        } - reach;
        (clear > 0.0).then(|| 1.0 / clear)
    }

    /// The region face `f` bounds, where its surface is one of the four and its outward normal
    /// points out of the region; `domain` gives faces' domains, whose loops say which nappe of a
    /// cone a face lies on.
    fn of<'d, T: Run + 'd, C: Cells + 'd>(
        b: &Brep,
        f: FaceId,
        domain: impl Fn(FaceId) -> &'d DomainOf<T, C>,
    ) -> Option<Region> {
        let face = b.face(f);
        // The natural normal of a sphere, cylinder or cone points away from its centre or axis in
        // a right-handed frame (a cone's while its half angle is acute), and the outward normal is
        // the natural one unless reversed.
        let outward = |right: bool| right != face.reversed;
        match &face.surface {
            Surface::Plane(s) => {
                let (x, y, ..) = axes(&s.frame)?;
                let n = x.cross(y);
                Some(Region::Half {
                    origin: s.frame.origin,
                    out: if face.reversed { -n } else { n },
                })
            }
            Surface::Sphere(s) => {
                let (.., right) = axes(&s.frame)?;
                (s.radius > 0.0 && outward(right)).then_some(Region::Ball {
                    centre: s.frame.origin,
                    radius: s.radius,
                })
            }
            Surface::Cylinder(s) => {
                let (_, _, z, right) = axes(&s.frame)?;
                (s.radius > 0.0 && outward(right)).then_some(Region::Tube {
                    origin: s.frame.origin,
                    axis: z,
                    radius: s.radius,
                })
            }
            Surface::Cone(s) => {
                let (_, _, z, right) = axes(&s.frame)?;
                // The signed half angle may pass a right angle, turning the generators back
                // down the axis; the natural normal then points towards the axis.
                let (sin, cos) = s.half_angle.sin_cos();
                if !outward(right == (cos > 0.0)) || cos.abs() < 1e-6 || sin.abs() < 1e-6 {
                    return None;
                }
                // `v` is length along a generator, and the radius vanishes at the apex.
                let apex_v = -s.radius / sin;
                let along: Vec<f64> = domain(f)
                    .samples()
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|uv| uv.y - apex_v)
                    .collect();
                let far = along
                    .iter()
                    .fold(0.0f64, |m, &t| if t.abs() > m.abs() { t } else { m });
                // Every sample of the loops on the side of the farthest: a sample on the other
                // side, past rounding at the apex, is on the other nappe.
                if far == 0.0 || along.iter().any(|&t| t * far.signum() < -1e-9 * far.abs()) {
                    return None;
                }
                // A point `t` along the generators from the apex lies `t·cos a` up the axis.
                Some(Region::Cone {
                    apex: s.frame.origin + z * (apex_v * cos),
                    axis: z * (far * cos).signum(),
                    cos: cos.abs(),
                    sin: sin.abs(),
                })
            }
            _ => None,
        }
    }
}

/// The frame's axes as units, and whether they turn right-handed; `None` where they are not unit
/// and square to each other to within rounding.
fn axes(f: &Frame) -> Option<(Vec3, Vec3, Vec3, bool)> {
    let unit = [f.x, f.y, f.z]
        .iter()
        .all(|v| (v.norm() - 1.0).abs() <= 1e-9);
    let square = [f.x.dot(f.y), f.y.dot(f.z), f.z.dot(f.x)]
        .iter()
        .all(|d| d.abs() <= 1e-9);
    if !(unit && square) {
        return None;
    }
    let (x, y, z) = (f.x.unit()?, f.y.unit()?, f.z.unit()?);
    Some((x, y, z, x.cross(y).dot(z) > 0.0))
}

/// The regions of the faces of a convex solid, each once, where the arena is one solid of one
/// shell whose boundary is proved to lie in all of them (see the module's notes); `None` for any
/// other arena, and for a convex solid the proof does not reach. `domain` gives each face's.
pub(crate) fn regions<'d, T: Run + 'd, C: Cells + 'd>(
    b: &Brep,
    domain: impl Fn(FaceId) -> &'d DomainOf<T, C>,
) -> Option<Vec<Region>> {
    let mut solids = b.solid_ids();
    let s = solids.next()?;
    if solids.next().is_some() || b.has_tolerances() {
        return None;
    }
    let shells = &b.solid(s).shells;
    if shells.len() != 1 || b.shell(shells[0]).faces.len() != b.face_count() {
        return None;
    }
    let mut regions: Vec<Region> = Vec::new();
    let mut of_face: Vec<usize> = Vec::with_capacity(b.face_count());
    for f in b.face_ids() {
        if b.face(f).loops.iter().any(|&lp| b.is_vertex_loop(lp)) {
            return None;
        }
        let r = Region::of(b, f, &domain)?;
        // Faces cut from one surface share its region.
        let k = match regions.iter().position(|q| *q == r) {
            Some(k) => k,
            None => {
                regions.push(r);
                regions.len() - 1
            }
        };
        of_face.push(k);
    }

    let mut budget = BUDGET;
    // The regions of the faces at each vertex, which its edges' checks leave out.
    let mut at_vertex: Vec<Vec<usize>> = vec![Vec::new(); b.vertex_ids().count()];
    for e in b.edge_ids() {
        let edge = b.edge(e);
        let faces = edge_faces(b, e);
        let own: Vec<usize> = faces.iter().map(|f| of_face[f.index()]).collect();
        for v in [edge.start, edge.end] {
            at_vertex[v.index()].extend(&own);
        }
        let Some(c) = &edge.curve else {
            // A pole: one coedge, on a sphere or at a cone's apex, where the surface holds it.
            let pole =
                |f: &FaceId| matches!(b.face(*f).surface, Surface::Sphere(_) | Surface::Cone(_));
            if faces.len() != 1 || !faces.iter().all(pole) {
                return None;
            }
            continue;
        };
        // Two uses, or a seam's two uses of one face.
        if faces.len() != 2 {
            return None;
        }
        for (k, r) in regions.iter().enumerate() {
            if !own.contains(&k) && !curve_within(c, edge.range, r, &mut budget) {
                return None;
            }
        }
        for &k in &own {
            if let Region::Cone { apex, axis, .. } = regions[k] {
                let behind = Region::Half {
                    origin: apex,
                    out: -axis,
                };
                if !curve_within(c, edge.range, &behind, &mut budget) {
                    return None;
                }
            }
        }
    }
    for v in b.vertex_ids() {
        let p = b.vertex(v).point;
        let own = &at_vertex[v.index()];
        let clear = |(k, r): (usize, &Region)| own.contains(&k) || r.outside(p) <= SLACK;
        if !regions.iter().enumerate().all(clear) {
            return None;
        }
    }
    for f in b.face_ids() {
        let Region::Ball { centre, radius } = regions[of_face[f.index()]] else {
            continue;
        };
        let own = of_face[f.index()];
        let dom = domain(f);
        let within = |(k, r): (usize, &Region)| k == own || sphere_within(centre, radius, dom, r);
        if !regions.iter().enumerate().all(within) {
            return None;
        }
    }
    Some(regions)
}

/// A solid torus: the points within `minor` of the circle of radius `major` about `axis` through
/// `centre`, `major` more than `minor`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Ring {
    pub centre: Point3,
    /// A unit vector.
    pub axis: Vec3,
    pub major: f64,
    pub minor: f64,
}

/// The solid torus the arena is, where it is one solid of one shell whose every face lies on one
/// ring torus, with its outward normal pointing away from the tube's core circle; `None` for any
/// other arena.
///
/// The surface `Σ` of a ring torus (its major radius more than its minor) splits space in two: the
/// open solid torus `T` and an unbounded rest. A solid `S` that is the closure of its interior and
/// whose boundary lies on `Σ` is the closure of `T`, as a convex solid is `K` in the module's
/// notes: the points of its interior off `Σ` are open in space less `Σ`, and closed there too,
/// since a limit of them off `Σ` lies in `S` and off its boundary; so they are all of `T`, all of
/// the rest, both or none. The rest is unbounded and the solid is not; and none would leave the
/// interior, an open set, inside `Σ`, which has none. So `S`'s interior holds `T`, and a point of
/// `Σ` inside it would bring points of the rest, which lie beside every point of `Σ`. The interior
/// is `T`, and `S` its closure. Unlike a convex solid's, no edge enters: the faces lie on `Σ`.
pub(crate) fn ring(b: &Brep) -> Option<Ring> {
    let mut solids = b.solid_ids();
    let s = solids.next()?;
    if solids.next().is_some() || b.has_tolerances() {
        return None;
    }
    let shells = &b.solid(s).shells;
    if shells.len() != 1 || b.shell(shells[0]).faces.len() != b.face_count() {
        return None;
    }
    let mut ring: Option<(Frame, f64, f64)> = None;
    for f in b.face_ids() {
        let face = b.face(f);
        let Surface::Torus(t) = &face.surface else {
            return None;
        };
        let (.., right) = axes(&t.frame)?;
        // The natural normal points away from the core circle in a right-handed frame, as a
        // sphere's from its centre.
        if !(t.minor > 0.0 && t.major > t.minor) || right == face.reversed {
            return None;
        }
        // Faces cut from one torus share it exactly.
        match ring {
            None => ring = Some((t.frame, t.major, t.minor)),
            Some(r) if r == (t.frame, t.major, t.minor) => {}
            Some(_) => return None,
        }
    }
    let (frame, major, minor) = ring?;
    Some(Ring {
        centre: frame.origin,
        axis: frame.z.unit()?,
        major,
        minor,
    })
}

/// The faces using edge `e`, one for each coedge: a seam's face twice.
fn edge_faces(b: &Brep, e: EdgeId) -> Vec<FaceId> {
    b.edge_uses(e).iter().map(|&c| b.coedge_face(c)).collect()
}

/// Whether the sphere face on the sphere about `centre` of `radius`, whose domain is `dom`, lies
/// within [`SLACK`] of region `r`, given that its edges do. On the sphere the distance outside a
/// plane, or the squared distance from a point or an axis, has one local maximum, where the
/// sphere's outward normal leans furthest towards it: off the face, the face peaks on its edges.
fn sphere_within<T: Run, C: Cells>(
    centre: Point3,
    radius: f64,
    dom: &DomainOf<T, C>,
    r: &Region,
) -> bool {
    // The whole sphere lies within its radius of its centre.
    if r.outside(centre) + radius <= SLACK {
        return true;
    }
    let toward = match *r {
        Region::Half { out, .. } => out,
        Region::Ball { centre: c, .. } => centre - c,
        Region::Tube { origin, axis, .. } => {
            let w = centre - origin;
            w - axis * w.dot(axis)
        }
        Region::Cone { .. } => return false,
    };
    // Where rounding loses the direction, the maximum runs round a whole circle of the sphere,
    // and the bound above was all there is.
    let Some(toward) = toward.unit().filter(|_| toward.norm() > 1e-6 * radius) else {
        return false;
    };
    let peak = centre + toward * radius;
    r.outside(peak) <= SLACK || matches!(dom.locate(peak), Where::Outside)
}

/// Bounds on the speed and the acceleration of a curve by its parameter, over any range;
/// `None` for a curve without them here.
fn rates(c: &Curve) -> Option<(f64, f64)> {
    // `|cos t·x + sin t·y|` is at most the root of `|x|² + |y|²`.
    let plane = |f: &Frame| (f.x.dot(f.x) + f.y.dot(f.y)).sqrt();
    match c {
        Curve::Line(l) => Some((l.dir.norm(), 0.0)),
        Curve::Circle(c) => {
            let k = c.radius.abs() * plane(&c.frame);
            Some((k, k))
        }
        Curve::Ellipse(e) => {
            let k = e.major.abs().max(e.minor.abs()) * plane(&e.frame);
            Some((k, k))
        }
        Curve::BSpline(s) => spline_rates(s),
        Curve::Intersection(c) => spline_rates(&c.approx),
        Curve::Nurbs(_) => None,
    }
}

/// A B-spline's speed and acceleration, bounded by its derivatives' control points: the first
/// derivative of a degree-`p` spline is the degree-`p − 1` spline on the same knots with control
/// points `p·(P[i+1] − P[i]) / (u[i+p+1] − u[i+1])`, and the second is that again (Piegl and
/// Tiller 1997, eq. 3.4). A control point of a basis function that vanishes everywhere counts
/// for nothing.
fn spline_rates(s: &BSpline) -> Option<(f64, f64)> {
    let (p, u, c) = (s.degree(), s.knots(), s.control_points());
    if p == 0 || c.len() < 2 || u.len() != c.len() + p + 1 {
        return None;
    }
    let step = |a: Vec3, b: Vec3, scale: f64, span: f64| {
        if span > 0.0 {
            (b - a) * (scale / span)
        } else {
            Vec3::ZERO
        }
    };
    let first: Vec<Vec3> = (0..c.len() - 1)
        .map(|i| step(c[i], c[i + 1], p as f64, u[i + p + 1] - u[i + 1]))
        .collect();
    let speed = first.iter().fold(0.0f64, |m, q| m.max(q.norm()));
    if p == 1 {
        // Straight between knots, which the bounds split at.
        return Some((speed, 0.0));
    }
    let accel = (0..first.len() - 1)
        .map(|i| {
            step(
                first[i],
                first[i + 1],
                (p - 1) as f64,
                u[i + p + 1] - u[i + 2],
            )
        })
        .fold(0.0f64, |m, q| m.max(q.norm()));
    Some((speed, accel))
}

/// Whether curve `c` over `(t0, t1)` lies within [`SLACK`] of region `r`, proved; `budget` is how
/// many more pieces may be halved. A straight curve peaks at an end. Any other is split at its
/// breakpoints, where it may lose smoothness, and each piece `[a, z]` about its middle `m` is
/// settled by `f(m) + S·h/2`, the slope bound, or by `max(f(a), f(z)) + (A + S²·k)·h²/8`, the
/// chord bound, where `f` is the distance outside along the curve, `h = z − a`, `S` and `A` bound
/// the curve's speed and acceleration, and `k` the region's bend over the ball the piece lies in.
fn curve_within(c: &Curve, (t0, t1): (f64, f64), r: &Region, budget: &mut usize) -> bool {
    let at = |t: f64| {
        let p = c.eval(t);
        (p, r.outside(p))
    };
    if let Curve::Line(_) = c {
        return at(t0).1 <= SLACK && at(t1).1 <= SLACK;
    }
    let Some((speed, accel)) = rates(c) else {
        return false;
    };
    let mut cuts = vec![t0];
    cuts.extend(c.breakpoints(t0, t1));
    cuts.push(t1);
    let ends: Vec<(f64, f64)> = cuts.iter().map(|&t| (t, at(t).1)).collect();
    if ends.iter().any(|e| e.1 > SLACK) {
        return false;
    }
    let mut todo: Vec<[(f64, f64); 2]> = ends.windows(2).map(|w| [w[0], w[1]]).collect();
    while let Some([(a, fa), (z, fz)]) = todo.pop() {
        let m = 0.5 * (a + z);
        let (pm, fm) = at(m);
        if fm > SLACK {
            return false;
        }
        let h = z - a;
        // Every point of the piece lies within this of the middle's.
        let reach = speed * 0.5 * h;
        if fm + reach <= SLACK {
            continue;
        }
        let chord = |k: f64| fa.max(fz) + (accel + speed * speed * k) * h * h / 8.0;
        if r.bend(pm, reach).is_some_and(|k| chord(k) <= SLACK) {
            continue;
        }
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        todo.push([(a, fa), (m, fm)]);
        todo.push([(m, fm), (z, fz)]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cone_reads_the_distance_to_its_side_or_its_apex() {
        // The 45° cone opening up the z axis from the origin.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let cone = Region::Cone {
            apex: Point3::ZERO,
            axis: Vec3::Z,
            cos: h,
            sin: h,
        };
        let close = |p: Point3, want: f64| {
            let got = cone.outside(p);
            assert!((got - want).abs() < 1e-12, "{p:?}: {got} for {want}");
        };
        // Up the axis, as far from the side as `a·sin 45°`.
        close(Point3::new(0.0, 0.0, 2.0), -2.0 * h);
        // Out from the side, square to it.
        close(Point3::new(2.0, 0.0, 0.0), 2.0 * h);
        // Behind the apex, the apex is nearest.
        close(Point3::new(0.0, 3.0, -4.0), 5.0);
        // On the side.
        close(Point3::new(0.0, 1.5, 1.5), 0.0);
    }

    #[test]
    fn a_quarter_circle_lies_in_the_half_space_it_touches_at_an_end() {
        // The quarter of the unit circle from (1, 0) to (0, 1), against x ≤ 1, which it meets at
        // its start, and against x ≤ 0.9, which it leaves.
        let quarter = Curve::Circle(crate::geom::Circle {
            frame: Frame::WORLD,
            radius: 1.0,
        });
        let range = (0.0, std::f64::consts::FRAC_PI_2);
        let half = |x: f64| Region::Half {
            origin: Point3::new(x, 0.0, 0.0),
            out: Vec3::X,
        };
        let mut budget = BUDGET;
        assert!(curve_within(&quarter, range, &half(1.0), &mut budget));
        assert!(budget > BUDGET - 200, "{} pieces", BUDGET - budget);
        assert!(!curve_within(&quarter, range, &half(0.9), &mut budget));
        // Nor does a quarter that only bulges past the plane in its middle lie inside.
        let tilted = Region::Half {
            origin: Point3::new(0.70, 0.70, 0.0),
            out: Vec3::new(1.0, 1.0, 0.0).unit().unwrap(),
        };
        assert!(!curve_within(&quarter, range, &tilted, &mut budget));
    }
}
